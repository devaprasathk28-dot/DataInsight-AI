"""Phase 32: Baseline Compatibility Engine.

Evaluates whether historical monitoring baselines can be reused or must be invalidated.
"""

from typing import List, Optional
import uuid

from src.ml.model_change.change_enums import BaselineCompatibilityStatus
from src.ml.model_change.change_schemas import BaselineCompatibilityEvaluation


class BaselineCompatibilityEngine:
    """Classifies baseline compatibility for prospective models."""

    @staticmethod
    def evaluate_baseline_compatibility(
        is_target_modified: bool,
        is_feature_schema_modified: bool,
        is_population_shifted: bool,
        existing_baseline_ids: Optional[List[str]] = None,
    ) -> BaselineCompatibilityEvaluation:
        """Determines if historical monitoring baselines are compatible."""
        baseline_ids = existing_baseline_ids or []

        if is_target_modified:
            status = BaselineCompatibilityStatus.INCOMPATIBLE
            rationale = "Target definition modification invalidates historical metric baselines."
            recal = True
        elif is_feature_schema_modified or is_population_shifted:
            status = BaselineCompatibilityStatus.PARTIALLY_COMPATIBLE
            rationale = "Feature schema modifications require re-baselining altered feature dimensions."
            recal = True
        elif not baseline_ids:
            status = BaselineCompatibilityStatus.UNKNOWN
            rationale = "No existing monitoring baselines supplied for comparison."
            recal = True
        else:
            status = BaselineCompatibilityStatus.COMPATIBLE
            rationale = "Existing baselines remain structurally and semantically compatible."
            recal = False

        return BaselineCompatibilityEvaluation(
            evaluation_id=str(uuid.uuid4()),
            status=status,
            rationale=rationale,
            requires_baseline_recalibration=recal,
            affected_baseline_ids=baseline_ids,
        )
