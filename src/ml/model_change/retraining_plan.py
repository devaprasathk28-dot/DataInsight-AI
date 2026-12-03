"""Phase 32: Retraining Plan.

Assembles data, feature, label, and experiment specifications into a unified
improvement plan while enforcing uncertainty and no-guarantee invariants.
"""

from typing import List, Optional
import uuid

from src.ml.model_change.change_enums import (
    ModelChangeType,
    ChangeScope,
)
from src.ml.model_change.change_schemas import (
    RetrainingPlan,
    DataChangePlan,
    FeatureChangePlan,
    LabelChangePlan,
    ExperimentSpecification,
)


class RetrainingPlanEngine:
    """Constructs comprehensive model improvement plans."""

    @staticmethod
    def create_retraining_plan(
        change_request_id: str,
        objective: str,
        current_model_reference: str,
        change_type: ModelChangeType = ModelChangeType.RETRAIN_MODEL,
        change_scope: ChangeScope = ChangeScope.MODEL_AND_DATA,
        data_plan: Optional[DataChangePlan] = None,
        feature_plan: Optional[FeatureChangePlan] = None,
        label_plan: Optional[LabelChangePlan] = None,
        experiment_spec: Optional[ExperimentSpecification] = None,
        approval_requirements: Optional[List[str]] = None,
    ) -> RetrainingPlan:
        """Assembles the improvement plan."""
        app_reqs = approval_requirements or [
            "Formal sign-off by ML Engineer and Domain Lead",
            "Pre-deployment review in Phase 30 selection engine",
        ]

        return RetrainingPlan(
            plan_id=str(uuid.uuid4()),
            change_request_id=change_request_id,
            objective=objective,
            change_type=change_type,
            change_scope=change_scope,
            current_model_reference=current_model_reference,
            data_plan=data_plan,
            feature_plan=feature_plan,
            label_plan=label_plan,
            experiment_spec=experiment_spec,
            expected_improvement_statement="Expected improvement is UNKNOWN pending empirical P28 evaluation.",
            approval_requirements=app_reqs,
        )
