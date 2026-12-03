"""
Phase 30: Deployment Blocker Engine.

Discovers, categorizes, and tracks hard deployment blockers across all readiness dimensions.
"""

from typing import Dict, Any, List, Optional
import uuid

from src.ml.model_selection.selection_enums import (
    BlockerCategory,
    RiskSeverity,
    ReadinessEvaluation,
)
from src.ml.model_selection.selection_schemas import (
    DeploymentBlocker,
    DeploymentReadinessCheck,
)


class BlockerEngine:
    """
    Identifies and aggregates hard deployment blockers.
    """

    @staticmethod
    def extract_blockers_from_checks(
        dimension_checks: List[DeploymentReadinessCheck],
    ) -> List[DeploymentBlocker]:
        """
        Extracts deployment blockers from dimension evaluations.
        """
        blockers: List[DeploymentBlocker] = []

        for chk in dimension_checks:
            if chk.evaluation in (ReadinessEvaluation.FAIL, ReadinessEvaluation.UNKNOWN):
                for b_str in chk.blockers:
                    cat = BlockerEngine._categorize_blocker(chk.dimension.value, b_str)
                    sev = RiskSeverity.CRITICAL if chk.evaluation == ReadinessEvaluation.FAIL else RiskSeverity.HIGH
                    blockers.append(
                        DeploymentBlocker(
                            blocker_id=str(uuid.uuid4()),
                            category=cat,
                            description=b_str,
                            severity=sev,
                            evidence_id=chk.evidence_id,
                            resolution_required=f"Resolve {chk.dimension.value} evaluation (currently {chk.evaluation.value})",
                            is_resolved=False,
                        )
                    )

        return blockers

    @staticmethod
    def _categorize_blocker(dim_name: str, desc: str) -> BlockerCategory:
        """Categorizes blocker string into canonical BlockerCategory."""
        d = dim_name.upper()
        if "ARTIFACT" in d or "MISSING_ARTIFACT" in desc:
            return BlockerCategory.MISSING_ARTIFACT
        if "SCHEMA" in d or "FEATURE" in d or "SCHEMA_MISMATCH" in desc:
            return BlockerCategory.SCHEMA_MISMATCH
        if "LATENCY" in d:
            return BlockerCategory.UNKNOWN_LATENCY
        if "MEMORY" in d:
            return BlockerCategory.UNKNOWN_MEMORY
        if "MONITORING" in d:
            return BlockerCategory.MISSING_MONITORING
        if "ROLLBACK" in d:
            return BlockerCategory.MISSING_ROLLBACK
        if "SECURITY" in d:
            return BlockerCategory.SECURITY_GAP
        if "VERSION" in d or "DATA" in d:
            return BlockerCategory.VERSION_MISMATCH
        if "APPROVAL" in d:
            return BlockerCategory.MISSING_APPROVAL
        if "CONFLICT" in desc:
            return BlockerCategory.UNRESOLVED_CONFLICT
        if "REPRODUCIBILITY" in d or "ENVIRONMENT" in d:
            return BlockerCategory.REPRODUCIBILITY_FAILURE
        return BlockerCategory.FAILED_REQUIRED_CRITERION
