"""M6 特征帧缓存失效与重建控制公开服务门面。"""

from __future__ import annotations

from datetime import datetime
from typing import Callable, Mapping, Sequence

from insure_rec_features.actuarial_schema_map.contracts import SchemaEditionSnapshot
from insure_rec_features.binning_compat_bridge.contracts import BinningArtifact
from insure_rec_features.cohort_fallback_bank.contracts import MaterializedFeatureFrame
from insure_rec_features.core.feature_wal_db import FeatureWalStore
from insure_rec_features.underwrite_feat_cache.contracts import (
    CacheLookupResult,
    CacheStatsSnapshot,
)
from insure_rec_features.underwrite_feat_cache.frame_cache import (
    DigestKeyedFrameCache,
    validate_and_toposort_feature_dag,
)


class UnderwriteFeatCacheService:
    """管理基于契约+分箱+漂移+基线摘要的特征帧缓存、DAG 环校验与版本化失效清退。"""

    def __init__(
        self,
        store: FeatureWalStore,
        max_entries: int = 512,
        ttl_seconds: float | int | None = None,
        clock: Callable[[], datetime] | None = None,
        ttl: float | int | None = None,
    ) -> None:
        self._cache = DigestKeyedFrameCache(
            store=store,
            max_entries=max_entries,
            ttl_seconds=ttl_seconds,
            clock=clock,
            ttl=ttl,
        )

    def verify_feature_dag(
        self,
        dependency_graph: Mapping[str, Sequence[str]],
    ) -> tuple[tuple[str, ...], str]:
        return validate_and_toposort_feature_dag(dependency_graph)

    def fetch_or_materialize(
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
        return self._cache.get_or_build(
            policy_id=policy_id,
            edition=edition,
            artifact=artifact,
            input_digest=input_digest,
            builder=builder,
            dependency_graph=dependency_graph,
            drift_digest=drift_digest,
            cohort_digest=cohort_digest,
            circuit_digest=circuit_digest,
            baseline_digest=baseline_digest,
        )

    def invalidate_on_edition_upgrade(
        self,
        edition_id: str,
        active_config_digest: str,
    ) -> int:
        return self._cache.purge_stale_for_edition(edition_id, active_config_digest)

    def purge_expired(self, now: datetime | None = None) -> int:
        """清理全部超过 TTL 的缓存帧。"""
        return self._cache.purge_expired(now)

    def get_stats(self) -> CacheStatsSnapshot:
        return self._cache.stats()
