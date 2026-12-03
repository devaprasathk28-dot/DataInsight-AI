"""Phase 34: Governance Coverage Engine.

Audits presence of required lifecycle artifacts (P25 through P33) across all models,
identifying governance gaps transparently.
"""

from typing import Dict, List, Optional

from src.ml.model_fleet.fleet_enums import LayerCoverageStatus
from src.ml.model_fleet.fleet_schemas import (
    ModelAssetRecord,
    LifecycleCoverageMatrix,
    PortfolioGovernancePolicy,
)


class GovernanceCoverageEngine:
    """Evaluates lifecycle governance artifact coverage across portfolio models."""

    @staticmethod
    def audit_model_governance(
        model: ModelAssetRecord,
        policy: Optional[PortfolioGovernancePolicy] = None,
    ) -> LifecycleCoverageMatrix:
        """Audits artifact availability for all 9 continuous improvement layers."""
        pol = policy or PortfolioGovernancePolicy()

        cap = LayerCoverageStatus.AVAILABLE if model.algorithm_id else LayerCoverageStatus.UNKNOWN
        comp = LayerCoverageStatus.AVAILABLE if model.feature_schema_id else LayerCoverageStatus.UNKNOWN
        suit = LayerCoverageStatus.AVAILABLE if model.dataset_id else LayerCoverageStatus.UNKNOWN
        emp = LayerCoverageStatus.AVAILABLE if model.artifact_hash else LayerCoverageStatus.UNKNOWN
        syn = LayerCoverageStatus.AVAILABLE if model.algorithm_version else LayerCoverageStatus.UNKNOWN
        appr = LayerCoverageStatus.AVAILABLE if model.approval_reference else LayerCoverageStatus.MISSING
        mon = LayerCoverageStatus.AVAILABLE if model.monitoring_reference else LayerCoverageStatus.MISSING
        chg = LayerCoverageStatus.AVAILABLE if model.change_reference else LayerCoverageStatus.MISSING
        val = LayerCoverageStatus.AVAILABLE if model.validation_reference else LayerCoverageStatus.MISSING

        missing = []
        if pol.require_approval and appr == LayerCoverageStatus.MISSING:
            missing.append("P30_APPROVAL_LAYER")
        if pol.require_monitoring and mon == LayerCoverageStatus.MISSING:
            missing.append("P31_MONITORING_LAYER")
        if pol.require_validation and val == LayerCoverageStatus.MISSING:
            missing.append("P33_VALIDATION_LAYER")

        has_gaps = len(missing) > 0

        return LifecycleCoverageMatrix(
            model_id=model.model_id,
            capability_layer=cap,
            compatibility_layer=comp,
            suitability_layer=suit,
            empirical_evaluation_layer=emp,
            evidence_synthesis_layer=syn,
            approval_layer=appr,
            monitoring_layer=mon,
            change_governance_layer=chg,
            change_validation_layer=val,
            has_governance_gaps=has_gaps,
            missing_layers=missing,
        )
