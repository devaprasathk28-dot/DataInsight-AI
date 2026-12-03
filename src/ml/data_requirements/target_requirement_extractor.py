"""
Phase 20: Target Requirement Extractor.
Extracts target and goal semantics without fabricating label values or forcing
unsupervised / RL problems into standard supervised prediction targets.
"""

from typing import Tuple, Optional, Any
from src.ml.data_requirements.requirement_schema import (
    TargetRequirement, RLRequirement, RequirementEvidence, Requiredness, TargetCardinality
)


class TargetRequirementExtractor:
    """Transforms ProblemSpecification target data into structured TargetRequirement and RLRequirement."""

    @classmethod
    def extract_target_requirements(cls, spec_obj: Any) -> Tuple[TargetRequirement, Optional[RLRequirement]]:
        ml_paradigm = (getattr(spec_obj, "ml_paradigm", "") or "").upper()
        task_type = (getattr(spec_obj, "task_type", "") or "").upper()
        target_concept = getattr(spec_obj, "target_concept", None)
        target_status = getattr(spec_obj, "target_status", "TARGET_UNKNOWN")
        target_type = (getattr(spec_obj, "target_type", "") or "UNKNOWN").upper()
        horizon = getattr(spec_obj, "expected_prediction_horizon", None)

        # 1. Check Reinforcement Learning
        if ml_paradigm == "REINFORCEMENT_LEARNING" or task_type in [
            "CONTROL", "SEQUENTIAL_DECISION_MAKING", "POLICY_LEARNING", "OFFLINE_REINFORCEMENT_LEARNING", "ONLINE_REINFORCEMENT_LEARNING"
        ]:
            rl_req = RLRequirement(
                is_rl_task=True,
                state_description="Environment observation state vectors",
                action_description="Agent control action space",
                reward_description=target_concept or "Objective reward signal to maximize/minimize",
                transition_dynamics="Markov decision process state transitions (s, a, r, s')",
                episode_structure="EPISODIC",
                interaction_mode="OFFLINE_BATCH" if "OFFLINE" in task_type else "SIMULATION",
                evidence=[
                    RequirementEvidence(
                        source="problem_specification",
                        field="ml_paradigm",
                        span=ml_paradigm,
                        reasoning="Reinforcement learning task does not use supervised static targets"
                    )
                ]
            )
            target_req = TargetRequirement(
                target_required=Requiredness.NOT_REQUIRED.value,
                target_semantics="Not applicable: Environment reward signal replaces standard static supervised target",
                target_cardinality=TargetCardinality.NOT_APPLICABLE.value,
                evidence=[
                    RequirementEvidence(
                        source="problem_specification",
                        field="ml_paradigm",
                        span=ml_paradigm,
                        reasoning="Reinforcement learning uses reward/state transitions rather than supervised target"
                    )
                ]
            )
            return target_req, rl_req

        # 2. Check Unsupervised Learning
        if ml_paradigm == "UNSUPERVISED_LEARNING" or task_type in [
            "CLUSTERING", "DIMENSIONALITY_REDUCTION", "ANOMALY_DETECTION", "ASSOCIATION_ANALYSIS", "REPRESENTATION_LEARNING"
        ]:
            target_req = TargetRequirement(
                target_required=Requiredness.NOT_REQUIRED.value,
                target_semantics="Unsupervised paradigm operates on unlabeled intrinsic data structures",
                target_cardinality=TargetCardinality.NOT_APPLICABLE.value,
                target_availability="NOT_APPLICABLE",
                evidence=[
                    RequirementEvidence(
                        source="problem_specification",
                        field="ml_paradigm",
                        span=ml_paradigm,
                        reasoning="Unsupervised learning does not require target labels"
                    )
                ]
            )
            return target_req, None

        # 3. Supervised / Semi-supervised / Target-oriented tasks
        if not target_concept and target_status in ["TARGET_NOT_APPLICABLE", "TARGET_UNKNOWN"]:
            target_req = TargetRequirement(
                target_required=Requiredness.UNKNOWN.value,
                target_name=None,
                target_semantics="Target concept is not specified in the problem statement",
                target_cardinality=TargetCardinality.UNKNOWN.value,
                target_availability="UNKNOWN",
                prediction_horizon=horizon,
                evidence=[
                    RequirementEvidence(
                        source="problem_specification",
                        field="target_status",
                        span=target_status,
                        reasoning="Target concept is unknown or unspecified"
                    )
                ]
            )
            return target_req, None

        # Determine target cardinality
        cardinality = TargetCardinality.UNKNOWN.value
        if "BINARY" in target_type or "BINARY" in task_type:
            cardinality = TargetCardinality.BINARY.value
        elif "MULTICLASS" in target_type or "MULTICLASS" in task_type:
            cardinality = TargetCardinality.MULTICLASS.value
        elif "MULTILABEL" in target_type or "MULTILABEL" in task_type:
            cardinality = TargetCardinality.MULTILABEL.value
        elif "CONTINUOUS" in target_type or "REGRESSION" in task_type:
            cardinality = TargetCardinality.CONTINUOUS.value
        elif "TIME_SERIES" in target_type or "FORECASTING" in task_type:
            cardinality = TargetCardinality.CONTINUOUS.value

        target_req = TargetRequirement(
            target_required=Requiredness.REQUIRED.value,
            target_name=target_concept,
            target_type=target_type,
            target_semantics=f"Modeled outcome target: {target_concept}",
            target_data_type="CATEGORICAL" if cardinality in [TargetCardinality.BINARY.value, TargetCardinality.MULTICLASS.value] else "NUMERIC" if cardinality == TargetCardinality.CONTINUOUS.value else "UNKNOWN",
            target_cardinality=cardinality,
            expected_label_domain=[],  # Do NOT fabricate label values unless explicitly known
            target_availability="UNKNOWN",
            prediction_horizon=horizon,
            censoring_required=("SURVIVAL" in task_type),
            target_confidence=0.9 if target_status == "TARGET_EXPLICIT" else 0.75,
            evidence=[
                RequirementEvidence(
                    source="problem_specification",
                    field="target_concept",
                    span=target_concept or "",
                    reasoning=f"Target extracted from problem formulation: {target_concept}"
                )
            ]
        )
        return target_req, None
