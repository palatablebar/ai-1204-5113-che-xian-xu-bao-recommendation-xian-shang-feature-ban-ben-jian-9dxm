"""M5 分层静态群体基线兜底引擎公开服务门面。"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from insure_rec_features.actuarial_schema_map.contracts import SchemaEditionSnapshot
from insure_rec_features.binning_compat_bridge.contracts import (
    AlignedFeatureFrame,
    BinningArtifact,
)
from insure_rec_features.cohort_fallback_bank.cohort_resolver import (
    HierarchicalCohortResolver,
)
from insure_rec_features.cohort_fallback_bank.contracts import (
    CohortBaselineProfile,
    FallbackLevel,
    MaterializedFeatureFrame,
)
from insure_rec_features.core.feature_wal_db import canonical_sha256
from insure_rec_features.drift_circuit_watch.contracts import FrameCircuitVerdict


class CohortFallbackBankService:
    """按车型、险种与地区层级管理静态群体基线并执行缺失/熔断兜底物化。"""

    def __init__(
        self,
        profiles: Sequence[CohortBaselineProfile],
        *,
        baseline_version: str = "",
    ) -> None:
        self._resolver = HierarchicalCohortResolver(profiles)
        self._baseline_version = str(baseline_version or "")

    @classmethod
    def from_policy(cls, policy_config: Mapping[str, Any]) -> "CohortFallbackBankService":
        raw_list = policy_config.get("cohort_baselines") or []
        profiles = [CohortBaselineProfile.from_dict(item) for item in raw_list]
        baseline_version = policy_config.get("cohort_baseline_version")
        if baseline_version is None:
            meta = policy_config.get("cohort_baseline_meta")
            if isinstance(meta, Mapping):
                baseline_version = meta.get("version")
        return cls(profiles, baseline_version=str(baseline_version or ""))

    @property
    def baseline_version(self) -> str:
        """群体基线库版本标识（配置未显式提供时为空串，内容摘要仍随条目变化）。"""
        return self._baseline_version

    @property
    def baseline_digest(self) -> str:
        """对基线版本标识与全部层级基线条目（值/先验/键）计算确定性摘要。

        群体基线换版（含条目数值或续保先验调整）后摘要必然变化，M6 缓存
        键据此换键，杜绝换版后仍返回旧基线物化帧。
        """
        canonical_payload = {
            "baseline_version": self._baseline_version,
            "profiles": [profile.to_dict() for profile in self._resolver.list_profiles()],
        }
        return canonical_sha256(canonical_payload)

    def lookup_cohort(
        self,
        region_tier: str,
        vehicle_class: str,
        coverage_plan: str,
    ) -> tuple[FallbackLevel, CohortBaselineProfile]:
        return self._resolver.resolve_profile(region_tier, vehicle_class, coverage_plan)

    def apply_fallback(
        self,
        frame: AlignedFeatureFrame,
        verdict: FrameCircuitVerdict,
        edition: SchemaEditionSnapshot,
        artifact: BinningArtifact,
        cohort_digest: str = "",
    ) -> MaterializedFeatureFrame:
        return self._resolver.materialize_frame(
            frame=frame,
            verdict=verdict,
            edition=edition,
            artifact=artifact,
            cohort_digest=cohort_digest,
        )

    def list_cohorts(self) -> list[CohortBaselineProfile]:
        return self._resolver.list_profiles()
