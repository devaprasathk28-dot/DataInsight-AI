"""Phase 32: Feature Change Plan.

Defines candidate feature engineering modifications without mutating live pipelines.
"""

from typing import List, Optional
import uuid

from src.ml.model_change.change_enums import (
    FeatureChangeOperation,
    ChangeRiskLevel,
)
from src.ml.model_change.change_schemas import (
    FeatureChangePlan,
    FeatureChangeItem,
)


class FeatureChangePlanEngine:
    """Constructs candidate feature adjustment plans."""

    @staticmethod
    def create_feature_item(
        feature_name: str,
        operation: FeatureChangeOperation,
        reason: str,
        evidence_id: Optional[str] = None,
        expected_effect: str = "UNKNOWN",
        validation_requirement: str = "Verify non-negative permutation importance",
        risk_level: ChangeRiskLevel = ChangeRiskLevel.LOW,
    ) -> FeatureChangeItem:
        """Instantiates a single feature change proposal item."""
        return FeatureChangeItem(
            feature_name=feature_name,
            operation=operation,
            reason=reason,
            evidence_id=evidence_id,
            expected_effect=expected_effect,
            validation_requirement=validation_requirement,
            risk_level=risk_level,
        )

    @staticmethod
    def create_feature_plan(
        proposed_features: List[FeatureChangeItem],
        rationale: str,
    ) -> FeatureChangePlan:
        """Constructs an unexecuted feature change plan."""
        return FeatureChangePlan(
            plan_id=str(uuid.uuid4()),
            proposed_features=proposed_features,
            rationale=rationale,
            is_executed=False,
        )
