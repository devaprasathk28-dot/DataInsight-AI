"""Phase 32: Change Risk Engine.

Evaluates multi-dimensional risk categories without collapsing into an opaque composite score.
"""

from typing import List, Optional
import uuid

from src.ml.model_change.change_enums import (
    ChangeRiskCategory,
    ChangeRiskLevel,
    ModelChangeType,
)
from src.ml.model_change.change_schemas import ChangeRiskEvaluation


class ChangeRiskEngine:
    """Evaluates discrete risks associated with model change proposals."""

    @staticmethod
    def evaluate_risks(
        change_type: ModelChangeType,
        is_target_modified: bool = False,
        is_feature_space_modified: bool = False,
        has_critical_incidents: bool = False,
        unresolved_uncertainty: Optional[str] = None,
    ) -> List[ChangeRiskEvaluation]:
        """Evaluates risk across standard categorical dimensions."""
        risks: List[ChangeRiskEvaluation] = []

        # 1. Performance & Model Risk
        if change_type in (ModelChangeType.CHANGE_ALGORITHM, ModelChangeType.CHANGE_MODEL_CLASS):
            risks.append(ChangeRiskEvaluation(
                risk_id=str(uuid.uuid4()),
                category=ChangeRiskCategory.MODEL_RISK,
                risk_level=ChangeRiskLevel.HIGH,
                description="Algorithmic class change may exhibit unexpected slice-level degradation or altered calibration curves.",
                mitigation_strategy="Mandate multi-metric Pareto comparison and comprehensive slice testing in Phase 28.",
                unresolved_uncertainty=unresolved_uncertainty or "UNKNOWN",
            ))
        elif change_type == ModelChangeType.RETRAIN_MODEL:
            risks.append(ChangeRiskEvaluation(
                risk_id=str(uuid.uuid4()),
                category=ChangeRiskCategory.PERFORMANCE_RISK,
                risk_level=ChangeRiskLevel.MEDIUM,
                description="Retraining on fresh data may alter decision boundaries or shift error distributions.",
                mitigation_strategy="Enforce validation against golden regression test suites and historical test splits.",
                unresolved_uncertainty="LOW",
            ))

        # 2. Label & Semantic Risk
        if is_target_modified:
            risks.append(ChangeRiskEvaluation(
                risk_id=str(uuid.uuid4()),
                category=ChangeRiskCategory.LABEL_RISK,
                risk_level=ChangeRiskLevel.CRITICAL,
                description="Target definition semantic modification invalidates historical metric comparators and baseline telemetry.",
                mitigation_strategy="Require formal re-baselining and separate shadow validation before deployment consideration.",
                unresolved_uncertainty="HIGH",
            ))

        # 3. Feature Risk
        if is_feature_space_modified:
            risks.append(ChangeRiskEvaluation(
                risk_id=str(uuid.uuid4()),
                category=ChangeRiskCategory.FEATURE_RISK,
                risk_level=ChangeRiskLevel.MEDIUM,
                description="Feature schema changes create potential pipeline compatibility and runtime inference serialization risks.",
                mitigation_strategy="Perform end-to-end schema validation and schema contract testing.",
                unresolved_uncertainty="LOW",
            ))

        # 4. Operational Risk
        if has_critical_incidents:
            risks.append(ChangeRiskEvaluation(
                risk_id=str(uuid.uuid4()),
                category=ChangeRiskCategory.OPERATIONAL_RISK,
                risk_level=ChangeRiskLevel.HIGH,
                description="Active or recurring incidents increase operational exposure during model transition.",
                mitigation_strategy="Maintain pre-configured atomic rollback capabilities to the last stable deployment.",
                unresolved_uncertainty="MEDIUM",
            ))

        if not risks:
            risks.append(ChangeRiskEvaluation(
                risk_id=str(uuid.uuid4()),
                category=ChangeRiskCategory.REPRODUCIBILITY_RISK,
                risk_level=ChangeRiskLevel.LOW,
                description="Standard governance reproducibility review required.",
                mitigation_strategy="Preserve immutable snapshot digests for all proposed artifacts.",
                unresolved_uncertainty="NONE",
            ))

        return risks
