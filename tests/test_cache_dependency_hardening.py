"""缓存依赖硬化回归测试。

覆盖续保特征物化缓存改造的全部验收不变量：

1. 单保单命中不受同批无关保单影响；批次漂移结论变化时受影响帧仍失效重建；
2. 群体基线换版（内容/版本摘要变化）后不得返回旧值；
3. TTL 超期后内存与 WAL 旧缓存均不得命中；
4. 单个契约版本配置更新不得误删同一保单在其他版本的复盘帧；
5. 所有端到端断言均走现有 ``RenewalFeatureOrchestrator.materialize_envelopes``
   特征物化入口，直接缓存层测试仅用于精确控制时钟与版本键。
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest

from insure_rec_features.actuarial_schema_map import ActuarialSchemaMapService
from insure_rec_features.binning_compat_bridge import BinningCompatBridgeService
from insure_rec_features.cli import RenewalFeatureOrchestrator
from insure_rec_features.core.feature_wal_db import FeatureWalStore, load_policy_config
from insure_rec_features.underwrite_feat_cache import (
    CacheDisposition,
    UnderwriteFeatCacheService,
)
from insure_rec_features.underwrite_feat_cache.frame_cache import (
    DigestKeyedFrameCache,
    build_frame_cache_key,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POLICY_PATH = ROOT / "configs" / "actuarial_feature_policy.json"


def _drift_extra_envelopes() -> list[dict]:
    """构造 6 条高龄保单，把 vehicle_age_years 批次 PSI 推过熔断阈值。"""
    extras = []
    for idx in range(6):
        extras.append(
            {
                "policy_id": f"DRIFT-EXTRA-{idx:02d}",
                "wire_version": "v2",
                "event_ts": f"2026-06-15T08:1{idx}:00Z",
                "region_tier": "T1_METRO",
                "vehicle_class": "SUV_NEV",
                "coverage_plan": "FULL_COMPREHENSIVE",
                "raw_logit": 0.5,
                "payload": {
                    "vehicle": {
                        "vehicle_age_years": 14.0 + idx * 0.2,
                        "annual_km_wan": 1.0,
                    },
                    "risk": {"prior_claims_3y": 0, "ncd_factor": 0.8},
                    "policy": {"insured_amount_cny": 200000},
                },
                "history_events": [10.0],
            }
        )
    return extras


def _review_envelope_2025() -> dict:
    return {
        "policy_id": "P-REVIEW",
        "wire_version": "v1",
        "event_ts": "2025-06-15T08:00:00Z",
        "region_tier": "T1_METRO",
        "vehicle_class": "SUV_NEV",
        "coverage_plan": "FULL_COMPREHENSIVE",
        "raw_logit": 1.1,
        "payload": {
            "car_age_months": 24,
            "claim_cnt_36m": 0,
            "mileage_km": 15000,
            "ncd_coef": 0.78,
            "sum_insured": 265000,
        },
        "history_events": [14.0, 15.0],
    }


def _review_envelope_2026() -> dict:
    return {
        "policy_id": "P-REVIEW",
        "wire_version": "v2",
        "event_ts": "2026-06-15T08:00:00Z",
        "region_tier": "T1_METRO",
        "vehicle_class": "SUV_NEV",
        "coverage_plan": "FULL_COMPREHENSIVE",
        "raw_logit": 1.1,
        "payload": {
            "vehicle": {"vehicle_age_years": 2.0, "annual_km_wan": 1.5},
            "risk": {"prior_claims_3y": 0, "ncd_factor": 0.78},
            "policy": {"insured_amount_cny": 265000},
        },
        "history_events": [14.0, 15.0],
    }


class _FakeFrame:
    """缓存层测试用最小帧对象，仅需 ``to_dict`` 契约。"""

    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def to_dict(self) -> dict:
        return dict(self._payload)


class TestCacheKeyDependencyChannels(unittest.TestCase):
    """缓存键必须把漂移/基线作为独立依赖通道，且旧六通道调用保持稳定。"""

    def test_key_stable_without_optional_channels_and_sensitive_to_them(self) -> None:
        base = dict(
            policy_id="P1",
            edition_id="ed_v2_2026",
            config_digest="cfg",
            binning_digest="bin",
            dag_digest="dag",
            input_digest="in",
        )
        legacy_key = build_frame_cache_key(**base)
        self.assertEqual(legacy_key, build_frame_cache_key(**base))
        self.assertNotEqual(
            legacy_key,
            build_frame_cache_key(**base, drift_digest="drift-1"),
        )
        self.assertNotEqual(
            legacy_key,
            build_frame_cache_key(**base, cohort_digest="cohort-1"),
        )
        self.assertNotEqual(
            build_frame_cache_key(**base, drift_digest="d1"),
            build_frame_cache_key(**base, drift_digest="d2"),
        )
        self.assertNotEqual(
            build_frame_cache_key(**base, cohort_digest="c1"),
            build_frame_cache_key(**base, cohort_digest="c2"),
        )

    def test_alias_digest_names_normalize_to_same_key(self) -> None:
        base = dict(
            policy_id="P1",
            edition_id="ed_v2_2026",
            config_digest="cfg",
            binning_digest="bin",
            dag_digest="dag",
            input_digest="in",
        )
        canonical = build_frame_cache_key(
            **base, drift_digest="drift-x", cohort_digest="cohort-y"
        )
        aliased = build_frame_cache_key(
            **base, circuit_digest="drift-x", baseline_digest="cohort-y"
        )
        self.assertEqual(canonical, aliased)


class TestCacheTtlAndEditionScopedCleanup(unittest.TestCase):
    """直接缓存层：TTL 时钟注入、跨版本键保留与过期物理清理。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "cache_hardening.db"
        self.store = FeatureWalStore(self.db_path)
        self.policy = load_policy_config(DEFAULT_POLICY_PATH)
        self.schema_svc = ActuarialSchemaMapService(self.store)
        self.schema_svc.bootstrap_from_policy(self.policy)
        self.edition_v1 = self.schema_svc.get_edition("ed_v1_2025")
        self.edition_v2 = self.schema_svc.get_edition("ed_v2_2026")
        self.bridge = BinningCompatBridgeService()
        sample = json.loads(
            (ROOT / "sample_data" / "renewal_realtime_normal.json").read_text(encoding="utf-8")
        )
        self.artifact_v1 = self.bridge.fit_historical(
            self.edition_v1,
            sample["historical_training_folds"],
            sample["train_cutoff_utc"],
        )
        self.artifact_v2 = self.bridge.fit_historical(
            self.edition_v2,
            sample["historical_training_folds"],
            sample["train_cutoff_utc"],
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_ttl_expiry_forces_rebuild_and_purge_removes_rows(self) -> None:
        clock_state = {"now": datetime(2026, 1, 1, tzinfo=timezone.utc)}
        cache = DigestKeyedFrameCache(
            self.store,
            max_entries=16,
            ttl_seconds=10,
            clock=lambda: clock_state["now"],
        )
        calls = {"count": 0}

        def builder() -> _FakeFrame:
            calls["count"] += 1
            return _FakeFrame({"call": calls["count"]})

        first = cache.get_or_build(
            policy_id="P-TTL",
            edition=self.edition_v2,
            artifact=self.artifact_v2,
            input_digest="input-ttl",
            builder=builder,
        )
        self.assertEqual(first.disposition, CacheDisposition.MISS_BUILT)
        self.assertEqual(calls["count"], 1)
        self.assertIsNotNone(first.expires_at)

        second = cache.get_or_build(
            policy_id="P-TTL",
            edition=self.edition_v2,
            artifact=self.artifact_v2,
            input_digest="input-ttl",
            builder=builder,
        )
        self.assertEqual(second.disposition, CacheDisposition.HIT)
        self.assertEqual(calls["count"], 1)

        # 时钟越过 TTL：内存与 WAL 旧帧均不得命中，必须重建
        clock_state["now"] += timedelta(seconds=11)
        third = cache.get_or_build(
            policy_id="P-TTL",
            edition=self.edition_v2,
            artifact=self.artifact_v2,
            input_digest="input-ttl",
            builder=builder,
        )
        self.assertEqual(third.disposition, CacheDisposition.MISS_BUILT)
        self.assertEqual(third.frame_payload["call"], 2)
        self.assertEqual(calls["count"], 2)
        self.assertGreaterEqual(cache.stats().expired_evictions, 1)

        # purge_expired 物理删除当前时钟下已过期的行
        clock_state["now"] += timedelta(seconds=1000)
        purged = cache.purge_expired()
        self.assertGreaterEqual(purged, 1)
        with self.store.read_connection() as conn:
            remaining = conn.execute(
                "SELECT COUNT(*) AS cnt FROM feature_frame_cache_meta WHERE policy_id = 'P-TTL'"
            ).fetchone()["cnt"]
        self.assertEqual(int(remaining), 0)

    def test_backdated_created_at_also_forces_expiry(self) -> None:
        cache = DigestKeyedFrameCache(self.store, max_entries=16, ttl_seconds=1800)
        calls = {"count": 0}

        def builder() -> _FakeFrame:
            calls["count"] += 1
            return _FakeFrame({"call": calls["count"]})

        first = cache.get_or_build(
            policy_id="P-BACKDATE",
            edition=self.edition_v2,
            artifact=self.artifact_v2,
            input_digest="input-backdate",
            builder=builder,
        )
        self.assertEqual(first.disposition, CacheDisposition.MISS_BUILT)

        # 模拟运维回拨 created_at（expires_at 仍是写入时刻 + TTL）
        with self.store.write_transaction() as conn:
            conn.execute(
                "UPDATE feature_frame_cache_meta SET created_at = ? WHERE cache_key = ?",
                ("2020-01-01T00:00:00.000000Z", first.cache_key),
            )

        # 全新缓存实例无内存条目，必须按 created_at + ttl 判定超期并重建
        fresh_cache = DigestKeyedFrameCache(self.store, max_entries=16, ttl_seconds=1800)
        rebuilt = fresh_cache.get_or_build(
            policy_id="P-BACKDATE",
            edition=self.edition_v2,
            artifact=self.artifact_v2,
            input_digest="input-backdate",
            builder=builder,
        )
        self.assertEqual(rebuilt.disposition, CacheDisposition.MISS_BUILT)
        self.assertEqual(calls["count"], 2)

    def test_rebuild_same_edition_keeps_other_edition_review_frame(self) -> None:
        cache = UnderwriteFeatCacheService(self.store, max_entries=32)
        v1_builder_calls = {"count": 0}

        def v1_builder() -> _FakeFrame:
            v1_builder_calls["count"] += 1
            return _FakeFrame({"edition": "ed_v1_2025"})

        def v2_builder() -> _FakeFrame:
            return _FakeFrame({"edition": "ed_v2_2026"})

        r_v1 = cache.fetch_or_materialize(
            policy_id="P-REVIEW",
            edition=self.edition_v1,
            artifact=self.artifact_v1,
            input_digest="input-v1",
            builder=v1_builder,
        )
        r_v2 = cache.fetch_or_materialize(
            policy_id="P-REVIEW",
            edition=self.edition_v2,
            artifact=self.artifact_v2,
            input_digest="input-v2",
            builder=v2_builder,
        )
        self.assertEqual(r_v1.disposition, CacheDisposition.MISS_BUILT)
        self.assertEqual(r_v2.disposition, CacheDisposition.MISS_BUILT)

        # 同一保单在 ed_v2 下因输入变化换新键重建：只允许清理 ed_v2 旧键
        r_v2_rebuilt = cache.fetch_or_materialize(
            policy_id="P-REVIEW",
            edition=self.edition_v2,
            artifact=self.artifact_v2,
            input_digest="input-v2-changed",
            builder=v2_builder,
        )
        self.assertEqual(r_v2_rebuilt.disposition, CacheDisposition.INVALIDATED_REBUILT)
        self.assertIn(r_v2.cache_key, r_v2_rebuilt.invalidated_previous_keys)
        self.assertNotIn(r_v1.cache_key, r_v2_rebuilt.invalidated_previous_keys)

        with self.store.read_connection() as conn:
            keys = [
                str(row["cache_key"])
                for row in conn.execute(
                    "SELECT cache_key FROM feature_frame_cache_meta WHERE policy_id = ?",
                    ("P-REVIEW",),
                ).fetchall()
            ]
        self.assertIn(r_v1.cache_key, keys)
        self.assertIn(r_v2_rebuilt.cache_key, keys)
        self.assertNotIn(r_v2.cache_key, keys)

        # 全新缓存实例（模拟进程重启）仍可从 WAL 命中 ed_v1 复盘帧
        fresh_cache = UnderwriteFeatCacheService(self.store, max_entries=32)

        def should_not_run() -> _FakeFrame:
            v1_builder_calls["count"] += 1
            raise AssertionError("其他版本复盘帧缓存必须命中，不得重建")

        hit_v1 = fresh_cache.fetch_or_materialize(
            policy_id="P-REVIEW",
            edition=self.edition_v1,
            artifact=self.artifact_v1,
            input_digest="input-v1",
            builder=should_not_run,
        )
        self.assertEqual(hit_v1.disposition, CacheDisposition.HIT)
        self.assertEqual(hit_v1.frame_payload["edition"], "ed_v1_2025")
        self.assertEqual(v1_builder_calls["count"], 1)  # 仅首次构建执行过


class TestMaterializeEntryCacheHardening(unittest.TestCase):
    """通过现有特征物化入口验证端到端最终输出。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.db_path = self.tmp_dir / "materialize_hardening.db"
        sample = json.loads(
            (ROOT / "sample_data" / "renewal_realtime_normal.json").read_text(encoding="utf-8")
        )
        self.envelopes = sample["live_envelopes"]

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write_policy_variant(self, mutate) -> Path:
        policy = load_policy_config(DEFAULT_POLICY_PATH)
        mutate(policy)
        path = self.tmp_dir / "policy_variant.json"
        path.write_text(json.dumps(policy, ensure_ascii=False), encoding="utf-8")
        return path

    def test_unrelated_same_batch_policy_does_not_break_original_hits(self) -> None:
        orch = RenewalFeatureOrchestrator(
            db_path=self.db_path, policy_path=DEFAULT_POLICY_PATH
        )
        orch.materialize_envelopes(self.envelopes)
        second = orch.materialize_envelopes(self.envelopes)
        self.assertTrue(
            all(item["cache_disposition"] == "HIT" for item in second["materialized_frames"])
        )

        benign_extra = {
            "policy_id": "REN-2026-9999",
            "wire_version": "v2",
            "event_ts": "2026-06-15T08:09:00Z",
            "region_tier": "T1_METRO",
            "vehicle_class": "SUV_NEV",
            "coverage_plan": "FULL_COMPREHENSIVE",
            "raw_logit": 0.2,
            "payload": {
                "vehicle": {"vehicle_age_years": 1.0, "annual_km_wan": 1.2},
                "risk": {"prior_claims_3y": 0, "ncd_factor": 0.9},
                "policy": {"insured_amount_cny": 200000},
            },
            "history_events": [10.0, 11.0],
        }
        out = orch.materialize_envelopes(self.envelopes + [benign_extra])
        items = out["materialized_frames"]
        # 同批追加的无关保单不改变既有保单的有效漂移结论 -> 原四单全部 HIT
        self.assertEqual(
            [item["cache_disposition"] for item in items[:4]],
            ["HIT", "HIT", "HIT", "HIT"],
        )
        self.assertEqual(items[4]["policy_id"], "REN-2026-9999")
        self.assertEqual(items[4]["cache_disposition"], CacheDisposition.MISS_BUILT.value)

    def test_batch_feature_drift_change_invalidates_affected_frames(self) -> None:
        orch = RenewalFeatureOrchestrator(
            db_path=self.db_path, policy_path=DEFAULT_POLICY_PATH
        )
        orch.materialize_envelopes(self.envelopes)

        augmented = orch.materialize_envelopes(self.envelopes + _drift_extra_envelopes())
        originals = augmented["materialized_frames"][:4]
        # 新增保单把 vehicle_age_years 推过 psi_open：受影响的原保单必须重建，
        # 且新熔断特征进入兜底替换字段与重投影输出。
        self.assertTrue(
            all(
                item["cache_disposition"] == CacheDisposition.INVALIDATED_REBUILT.value
                for item in originals
            )
        )
        for item in originals:
            self.assertIn("vehicle_age_years", item["frame"]["fallback_fields"])
            self.assertEqual(item["frame"]["circuit_state"], "OPEN_FALLBACK")

        # 同一漂移批次再次物化必须全部稳定命中（含新增保单）
        repeat = orch.materialize_envelopes(self.envelopes + _drift_extra_envelopes())
        self.assertTrue(
            all(item["cache_disposition"] == "HIT" for item in repeat["materialized_frames"])
        )

    def test_cohort_baseline_version_change_reemits_new_values(self) -> None:
        def mutate(policy: dict) -> None:
            policy["cohort_baseline_version"] = "cb_test_2026_12"
            for profile in policy["cohort_baselines"]:
                profile["renewal_prior"] = 0.91

        variant_path = self._write_policy_variant(mutate)

        orch_old = RenewalFeatureOrchestrator(
            db_path=self.db_path, policy_path=DEFAULT_POLICY_PATH
        )
        first = orch_old.materialize_envelopes(self.envelopes)
        old_confs = {
            item["policy_id"]: item["frame"]["effective_renewal_confidence"]
            for item in first["materialized_frames"]
        }
        # 默认基线先验为 0.74/0.69/0.63/0.58，并非全部 0.91
        self.assertNotIn(0.91, set(old_confs.values()))

        orch_new = RenewalFeatureOrchestrator(db_path=self.db_path, policy_path=variant_path)
        self.assertNotEqual(orch_new.cohort_digest, orch_old.cohort_digest)

        changed = orch_new.materialize_envelopes(self.envelopes)
        for item in changed["materialized_frames"]:
            self.assertEqual(item["cache_disposition"], CacheDisposition.INVALIDATED_REBUILT.value)
            # 正常批次本身已触发批次熔断，置信度收紧到匹配群体基线先验
            self.assertEqual(item["frame"]["effective_renewal_confidence"], 0.91)
            self.assertEqual(item["frame"]["cohort_digest"], orch_new.cohort_digest)
            self.assertEqual(item["cohort_digest"], orch_new.cohort_digest)

        # 新基线版本下第二次请求全部 HIT，不会反复重算
        second = orch_new.materialize_envelopes(self.envelopes)
        self.assertTrue(
            all(item["cache_disposition"] == "HIT" for item in second["materialized_frames"])
        )
        for item in second["materialized_frames"]:
            self.assertEqual(item["frame"]["effective_renewal_confidence"], 0.91)

    def test_expired_cache_never_hits_under_zero_ttl_policy(self) -> None:
        variant_path = self._write_policy_variant(
            lambda policy: policy["cache_policy"].__setitem__("ttl_seconds", 0)
        )
        orch = RenewalFeatureOrchestrator(db_path=self.db_path, policy_path=variant_path)
        first = orch.materialize_envelopes(self.envelopes)
        self.assertTrue(
            all(item["cache_disposition"] == CacheDisposition.MISS_BUILT.value
                for item in first["materialized_frames"])
        )
        second = orch.materialize_envelopes(self.envelopes)
        # ttl=0：上一轮帧立即超期，任何旧缓存都不得命中
        self.assertTrue(
            all(item["cache_disposition"] == CacheDisposition.MISS_BUILT.value
                for item in second["materialized_frames"])
        )
        self.assertGreater(orch.feat_cache.get_stats().expired_evictions, 0)

    def test_single_edition_upgrade_preserves_other_edition_review_frames(self) -> None:
        orch = RenewalFeatureOrchestrator(
            db_path=self.db_path, policy_path=DEFAULT_POLICY_PATH
        )
        env_2025 = _review_envelope_2025()
        env_2026 = _review_envelope_2026()

        pass_2025 = orch.materialize_envelopes([env_2025])
        pass_2026 = orch.materialize_envelopes([env_2026])
        self.assertEqual(pass_2025["edition"]["edition_id"], "ed_v1_2025")
        self.assertEqual(pass_2026["edition"]["edition_id"], "ed_v2_2026")

        with orch.store.read_connection() as conn:
            edition_ids = [
                str(row["edition_id"])
                for row in conn.execute(
                    "SELECT edition_id FROM feature_frame_cache_meta WHERE policy_id = 'P-REVIEW'"
                ).fetchall()
            ]
        self.assertEqual(sorted(edition_ids), ["ed_v1_2025", "ed_v2_2026"])

        # 仅升级 ed_v2_2026 的配置：批量清退只应命中 ed_v2 的一条复盘缓存
        upgrade = orch.upgrade_schema_and_propagate(
            edition_id="ed_v2_2026",
            expected_lock_version=1,
            new_binning_edges={"vehicle_age_years": [0.0, 2.0, 5.0, 9.0, 15.0]},
        )
        self.assertEqual(upgrade["evicted_cache_entries"], 1)

        with orch.store.read_connection() as conn:
            edition_ids = [
                str(row["edition_id"])
                for row in conn.execute(
                    "SELECT edition_id FROM feature_frame_cache_meta WHERE policy_id = 'P-REVIEW'"
                ).fetchall()
            ]
        self.assertEqual(edition_ids, ["ed_v1_2025"])

        # 重放 2025 历史批次（ed_v1 复盘帧）必须仍 HIT 且最终输出逐字段一致
        replay_2025 = orch.materialize_envelopes([env_2025])
        replay_item = replay_2025["materialized_frames"][0]
        self.assertEqual(replay_item["cache_disposition"], CacheDisposition.HIT.value)
        self.assertEqual(
            replay_item["frame"],
            pass_2025["materialized_frames"][0]["frame"],
        )

        # ed_v1 血缘复盘台账记录同样完好可查
        review_records = orch.lineage_db.query_records(
            policy_id="P-REVIEW", edition_id="ed_v1_2025"
        )
        self.assertGreaterEqual(len(review_records), 1)

        # 升级后的 ed_v2 重放走新摘要重建，绑定新 config_digest
        replay_2026 = orch.materialize_envelopes([env_2026])
        replay_2026_item = replay_2026["materialized_frames"][0]
        self.assertEqual(
            replay_2026_item["cache_disposition"], CacheDisposition.MISS_BUILT.value
        )
        self.assertEqual(
            replay_2026["edition"]["config_digest"],
            upgrade["upgrade"]["new_digest"],
        )


if __name__ == "__main__":
    unittest.main()
