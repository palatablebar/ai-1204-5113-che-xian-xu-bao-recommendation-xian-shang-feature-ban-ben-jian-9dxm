"""M6 特征帧缓存引擎：多阶段特征 DAG 环检测与契约/分箱/漂移/基线摘要失效重建。

缓存键按依赖通道显式拆分：

- ``input_digest``：单保单自身对齐特征帧摘要，与同批其他保单无关；
- ``drift_digest``：该帧构建时实际消费的 M4 逐单熔断判决摘要（内含批次
  熔断特征集合），批次漂移结论一旦改变本帧有效判决即换键，杜绝复用旧
  熔断置信；
- ``cohort_digest``：M5 群体基线内容/版本摘要，基线换版即换键；
- 其余为 ``policy_id / edition_id / config_digest / binning_digest / dag_digest``。

陈旧条目清理严格限定在同一 ``(policy_id, edition_id)`` 内，单个契约版本
升版或重建不会误删同一保单在其他版本（如历史复盘帧）的缓存。TTL 过期
条目在内存与 WAL 两层均不得命中。
"""

from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timedelta, timezone
import json
from typing import Any, Callable, Mapping, Sequence

from insure_rec_features.actuarial_schema_map.contracts import SchemaEditionSnapshot
from insure_rec_features.binning_compat_bridge.contracts import BinningArtifact
from insure_rec_features.cohort_fallback_bank.contracts import MaterializedFeatureFrame
from insure_rec_features.core.feature_wal_db import FeatureWalStore, canonical_sha256
from insure_rec_features.underwrite_feat_cache.contracts import (
    CacheDisposition,
    CacheLookupResult,
    CacheStatsSnapshot,
    FeatureGraphCycleError,
)


DEFAULT_FEATURE_DAG: dict[str, tuple[str, ...]] = {
    "vehicle_age_years": (),
    "prior_claims_3y": (),
    "annual_mileage_km": (),
    "ncd_factor": (),
    "insured_amount_cny": (),
    "vehicle_age_bin": ("vehicle_age_years",),
    "claims_bin": ("prior_claims_3y",),
    "mileage_bin": ("annual_mileage_km",),
    "risk_intensity": ("prior_claims_3y", "vehicle_age_years", "annual_mileage_km"),
    "renewal_feature_frame": (
        "vehicle_age_bin",
        "claims_bin",
        "mileage_bin",
        "risk_intensity",
        "ncd_factor",
        "insured_amount_cny",
    ),
}


def validate_and_toposort_feature_dag(
    dependency_graph: Mapping[str, Sequence[str]],
) -> tuple[tuple[str, ...], str]:
    """执行三色 DFS 环检测与确定性拓扑排序，存在环依赖立即抛出路径。"""
    all_nodes: set[str] = set(dependency_graph.keys())
    for deps in dependency_graph.values():
        all_nodes.update(deps)

    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    stack: list[str] = []
    topo_order: list[str] = []

    def dfs(node: str) -> None:
        state[node] = 1
        stack.append(node)
        for dep in sorted(dependency_graph.get(node, ())):
            st = state.get(dep, 0)
            if st == 1:
                idx = stack.index(dep)
                raise FeatureGraphCycleError(stack[idx:] + [dep])
            if st == 0:
                dfs(dep)
        stack.pop()
        state[node] = 2
        topo_order.append(node)

    for node in sorted(all_nodes):
        if state.get(node, 0) == 0:
            dfs(node)

    canonical_graph = {
        node: sorted(str(d) for d in dependency_graph.get(node, ()))
        for node in sorted(all_nodes)
    }
    dag_digest = canonical_sha256(canonical_graph)
    return tuple(topo_order), dag_digest


def build_frame_cache_key(
    *,
    policy_id: str,
    edition_id: str,
    config_digest: str,
    binning_digest: str,
    dag_digest: str,
    input_digest: str,
    drift_digest: str = "",
    cohort_digest: str = "",
    circuit_digest: str | None = None,
    baseline_digest: str | None = None,
) -> str:
    """将保单键、契约版本、配置/分箱/图/输入摘要以及漂移与基线依赖摘要绑定为唯一缓存键。

    ``drift_digest``/``cohort_digest`` 为规范通道名；``circuit_digest`` 与
    ``baseline_digest`` 是同义别名，统一归一到同一键载荷，保证不同调用方
    命名也能得到一致的缓存键。旧六通道调用不传可选通道时使用稳定空串，
    同一调用方重复请求仍可命中。
    """
    drift_channel = str(drift_digest or circuit_digest or "")
    cohort_channel = str(cohort_digest or baseline_digest or "")
    return canonical_sha256(
        {
            "policy_id": policy_id,
            "edition_id": edition_id,
            "config_digest": config_digest,
            "binning_digest": binning_digest,
            "dag_digest": dag_digest,
            "input_digest": input_digest,
            "drift_digest": drift_channel,
            "cohort_digest": cohort_channel,
        }
    )


def utc_now_iso(now: datetime | None = None) -> str:
    """输出带微秒与 Z 后缀的确定性 UTC ISO-8601 时间戳（可注入时钟）。"""
    moment = now if now is not None else datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def parse_utc_iso(timestamp: str) -> datetime:
    """解析秒/微秒精度、Z 后缀的 UTC ISO-8601 时间戳为 aware datetime。"""
    text = str(timestamp).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def cache_entry_expired(
    *,
    created_at: str,
    expires_at: str | None,
    ttl_seconds: float | None,
    now: datetime,
) -> bool:
    """判定缓存条目是否超过 TTL。

    两个时间信号任一表明超期即视为过期：写入时落账的 ``expires_at``，
    或由 ``created_at + ttl_seconds`` 回算的年龄（兼容直接回拨
    ``created_at`` 的运维/测试场景）。
    """
    if expires_at:
        try:
            if now >= parse_utc_iso(expires_at):
                return True
        except ValueError:
            pass
    if ttl_seconds is not None:
        try:
            age_seconds = (now - parse_utc_iso(created_at)).total_seconds()
            if age_seconds >= float(ttl_seconds):
                return True
        except ValueError:
            pass
    return False


class DigestKeyedFrameCache:
    """结合内存 LRU 与 SQLite WAL 持久化的多摘要依赖失效特征帧缓存。"""

    def __init__(
        self,
        store: FeatureWalStore,
        max_entries: int = 512,
        ttl_seconds: float | int | None = None,
        clock: Callable[[], datetime] | None = None,
        ttl: float | int | None = None,
    ) -> None:
        self.store = store
        self.max_entries = max(16, int(max_entries))
        effective_ttl = ttl_seconds if ttl_seconds is not None else ttl
        self.ttl_seconds = None if effective_ttl is None else float(effective_ttl)
        self._clock: Callable[[], datetime] = clock or (
            lambda: datetime.now(timezone.utc)
        )
        # 内存条目结构：{"frame": payload, "created_at": str, "expires_at": str|None}
        self._mem: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._stale_invalidations = 0
        self._expired_evictions = 0

    def _build_mem_entry(
        self,
        payload: dict[str, Any],
        *,
        now: datetime,
        created_at: str | None = None,
        expires_at: str | None = None,
    ) -> dict[str, Any]:
        if created_at is None:
            created_at = utc_now_iso(now)
        if expires_at is None and self.ttl_seconds is not None:
            expires_at = utc_now_iso(now + timedelta(seconds=self.ttl_seconds))
        return {
            "frame": payload,
            "created_at": created_at,
            "expires_at": expires_at,
        }

    def _put_mem(self, cache_key: str, entry: dict[str, Any]) -> None:
        self._mem[cache_key] = entry
        self._mem.move_to_end(cache_key)
        while len(self._mem) > self.max_entries:
            self._mem.popitem(last=False)

    def _find_stale_keys_for_policy(
        self,
        policy_id: str,
        edition_id: str,
        active_cache_key: str,
    ) -> list[str]:
        """查找同一保单、同一契约版本下的其他摘要键（跨版本复盘帧不在清理范围）。"""
        with self.store.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT cache_key FROM feature_frame_cache_meta
                WHERE policy_id = ? AND edition_id = ? AND cache_key != ?
                """,
                (policy_id, edition_id, active_cache_key),
            ).fetchall()
        return [str(r["cache_key"]) for r in rows]

    def _increment_hit_count(self, cache_key: str) -> None:
        with self.store.write_transaction() as conn:
            conn.execute(
                "UPDATE feature_frame_cache_meta SET hit_count = hit_count + 1 WHERE cache_key = ?",
                (cache_key,),
            )

    def get_or_build(
        self,
        *,
        policy_id: str,
        edition: SchemaEditionSnapshot,
        artifact: BinningArtifact,
        input_digest: str,
        builder: Callable[[], MaterializedFeatureFrame],
        dependency_graph: Mapping[str, Sequence[str]] | None = None,
        drift_digest: str | None = None,
        cohort_digest: str | None = None,
        circuit_digest: str | None = None,
        baseline_digest: str | None = None,
    ) -> CacheLookupResult:
        """检索摘要匹配且未超期的缓存帧；上游契约/分箱/漂移/基线变更或超期则重建。"""
        graph = dependency_graph if dependency_graph is not None else DEFAULT_FEATURE_DAG
        _, dag_digest = validate_and_toposort_feature_dag(graph)

        drift_channel = str(drift_digest or circuit_digest or "")
        cohort_channel = str(cohort_digest or baseline_digest or "")
        cache_key = build_frame_cache_key(
            policy_id=policy_id,
            edition_id=edition.edition_id,
            config_digest=edition.config_digest,
            binning_digest=artifact.binning_digest,
            dag_digest=dag_digest,
            input_digest=input_digest,
            drift_digest=drift_channel,
            cohort_digest=cohort_channel,
        )
        now = self._clock()
        expired_due_to_ttl = False

        # 1. 优先命中内存 LRU（TTL 过期条目不得命中）
        mem_entry = self._mem.get(cache_key)
        if mem_entry is not None:
            if not cache_entry_expired(
                created_at=str(mem_entry["created_at"]),
                expires_at=mem_entry.get("expires_at"),
                ttl_seconds=self.ttl_seconds,
                now=now,
            ):
                self._mem.move_to_end(cache_key)
                self._hits += 1
                self._increment_hit_count(cache_key)
                return CacheLookupResult(
                    cache_key=cache_key,
                    policy_id=policy_id,
                    edition_id=edition.edition_id,
                    config_digest=edition.config_digest,
                    binning_digest=artifact.binning_digest,
                    disposition=CacheDisposition.HIT,
                    invalidated_previous_keys=(),
                    frame_payload=dict(mem_entry["frame"]),
                    drift_digest=drift_channel,
                    cohort_digest=cohort_channel,
                    expires_at=mem_entry.get("expires_at"),
                )
            self._mem.pop(cache_key, None)
            expired_due_to_ttl = True

        # 2. 次级检索 SQLite WAL（跨进程/重启后仍校验完整摘要与 TTL）
        with self.store.read_connection() as conn:
            row = conn.execute(
                """
                SELECT frame_json, edition_id, config_digest, binning_digest,
                       drift_digest, cohort_digest, created_at, expires_at
                FROM feature_frame_cache_meta
                WHERE cache_key = ?
                """,
                (cache_key,),
            ).fetchone()

        row_digests_match = (
            row is not None
            and str(row["edition_id"]) == edition.edition_id
            and str(row["config_digest"]) == edition.config_digest
            and str(row["binning_digest"]) == artifact.binning_digest
            and str(row["drift_digest"] or "") == drift_channel
            and str(row["cohort_digest"] or "") == cohort_channel
        )
        row_expired = row is not None and cache_entry_expired(
            created_at=str(row["created_at"]),
            expires_at=row["expires_at"] if "expires_at" in row.keys() else None,
            ttl_seconds=self.ttl_seconds,
            now=now,
        )

        if row_digests_match and not row_expired:
            payload = json.loads(row["frame_json"])
            entry = self._build_mem_entry(
                payload,
                now=now,
                created_at=str(row["created_at"]),
                expires_at=row["expires_at"] if "expires_at" in row.keys() else None,
            )
            self._put_mem(cache_key, entry)
            self._hits += 1
            self._increment_hit_count(cache_key)
            return CacheLookupResult(
                cache_key=cache_key,
                policy_id=policy_id,
                edition_id=edition.edition_id,
                config_digest=edition.config_digest,
                binning_digest=artifact.binning_digest,
                disposition=CacheDisposition.HIT,
                invalidated_previous_keys=(),
                frame_payload=dict(payload),
                drift_digest=drift_channel,
                cohort_digest=cohort_channel,
                expires_at=entry["expires_at"],
            )

        if row_digests_match and row_expired:
            expired_due_to_ttl = True

        # 3. 缓存未命中：仅清理同一保单同一契约版本下的陈旧摘要条目，
        #    其他版本（ed_v1 复盘帧等）的缓存键必须保留。
        stale_keys = self._find_stale_keys_for_policy(
            policy_id, edition.edition_id, cache_key
        )
        frame = builder()
        payload = frame.to_dict()
        created_at = utc_now_iso(now)
        expires_at = (
            utc_now_iso(now + timedelta(seconds=self.ttl_seconds))
            if self.ttl_seconds is not None
            else None
        )

        with self.store.write_transaction() as conn:
            for sk in stale_keys:
                conn.execute(
                    "DELETE FROM feature_frame_cache_meta WHERE cache_key = ?",
                    (sk,),
                )
                self._mem.pop(sk, None)
            conn.execute(
                """
                INSERT OR REPLACE INTO feature_frame_cache_meta (
                    cache_key, policy_id, edition_id, config_digest, binning_digest,
                    drift_digest, cohort_digest, frame_json, created_at, expires_at, hit_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    cache_key,
                    policy_id,
                    edition.edition_id,
                    edition.config_digest,
                    artifact.binning_digest,
                    drift_channel,
                    cohort_channel,
                    json.dumps(payload, ensure_ascii=False, sort_keys=True),
                    created_at,
                    expires_at,
                ),
            )

        self._put_mem(
            cache_key,
            self._build_mem_entry(
                payload, now=now, created_at=created_at, expires_at=expires_at
            ),
        )
        if expired_due_to_ttl:
            self._expired_evictions += 1
        if stale_keys:
            self._stale_invalidations += len(stale_keys)
            disposition = CacheDisposition.INVALIDATED_REBUILT
        else:
            self._misses += 1
            disposition = CacheDisposition.MISS_BUILT

        return CacheLookupResult(
            cache_key=cache_key,
            policy_id=policy_id,
            edition_id=edition.edition_id,
            config_digest=edition.config_digest,
            binning_digest=artifact.binning_digest,
            disposition=disposition,
            invalidated_previous_keys=tuple(stale_keys),
            frame_payload=dict(payload),
            drift_digest=drift_channel,
            cohort_digest=cohort_channel,
            expires_at=expires_at,
        )

    def purge_stale_for_edition(
        self,
        edition_id: str,
        active_config_digest: str,
    ) -> int:
        """契约升级后按 edition_id 批量清退旧 config_digest 缓存条目。

        作用域严格限定单个契约版本，同一保单在其他 edition_id 下的复盘
        帧不会被误删。
        """
        with self.store.write_transaction() as conn:
            stale_rows = conn.execute(
                """
                SELECT cache_key FROM feature_frame_cache_meta
                WHERE edition_id = ? AND config_digest != ?
                """,
                (edition_id, active_config_digest),
            ).fetchall()
            keys = [str(r["cache_key"]) for r in stale_rows]
            if keys:
                conn.execute(
                    """
                    DELETE FROM feature_frame_cache_meta
                    WHERE edition_id = ? AND config_digest != ?
                    """,
                    (edition_id, active_config_digest),
                )
        for key in keys:
            self._mem.pop(key, None)
        self._stale_invalidations += len(keys)
        return len(keys)

    def purge_expired(self, now: datetime | None = None) -> int:
        """物理删除所有已超过 TTL 的持久化缓存条目并同步清理内存 LRU。"""
        moment = now or self._clock()
        cutoff = utc_now_iso(moment)
        with self.store.write_transaction() as conn:
            expired_rows = conn.execute(
                """
                SELECT cache_key FROM feature_frame_cache_meta
                WHERE expires_at IS NOT NULL AND expires_at <= ?
                """,
                (cutoff,),
            ).fetchall()
            keys = [str(r["cache_key"]) for r in expired_rows]
            if keys:
                conn.execute(
                    """
                    DELETE FROM feature_frame_cache_meta
                    WHERE expires_at IS NOT NULL AND expires_at <= ?
                    """,
                    (cutoff,),
                )
        for key in keys:
            self._mem.pop(key, None)
        self._expired_evictions += len(keys)
        return len(keys)

    def stats(self) -> CacheStatsSnapshot:
        with self.store.read_connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM feature_frame_cache_meta"
            ).fetchone()
            wal_entries = int(row["cnt"]) if row else 0
        return CacheStatsSnapshot(
            memory_entries=len(self._mem),
            wal_entries=wal_entries,
            hits=self._hits,
            misses=self._misses,
            stale_invalidations=self._stale_invalidations,
            max_entries=self.max_entries,
            expired_evictions=self._expired_evictions,
        )
