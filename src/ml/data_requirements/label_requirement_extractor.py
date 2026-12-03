"""
Phase 20: Label Requirement Extractor.
Separates target semantics from ground-truth label availability requirements.
Handles supervised, unsupervised, and semi-supervised paradigms cleanly.
"""

from typing import Any
from src.ml.data_requirements.requirement_schema import (
    LabelRequirementSpec, RequirementEvidence, Requiredness
)


class LabelRequirementExtractor:
    """Extracts label availability and annotation requirements from ProblemSpecification."""

    @classmethod
    def extract_label_requirements(cls, spec_obj: Any) -> LabelRequirementSpec:
        ml_paradigm = (getattr(spec_obj, "ml_paradigm", "") or "").upper()
        task_type = (getattr(spec_obj, "task_type", "") or "").upper()
        p19_label_req = (getattr(spec_obj, "label_requirements", "") or "").upper()
        p19_label_avail = (getattr(spec_obj, "label_availability", "") or "").upper()

        # 1. Unsupervised Learning
        if ml_paradigm == "UNSUPERVISED_LEARNING" or task_type in [
            "CLUSTERING", "DIMENSIONALITY_REDUCTION", "ANOMALY_DETECTION", "ASSOCIATION_ANALYSIS", "REPRESENTATION_LEARNING"
        ]:
            return LabelRequirementSpec(
                labels_required=Requiredness.NOT_REQUIRED.value,
                label_type="NOT_APPLICABLE",
                label_source="NOT_APPLICABLE",
                label_availability="NOT_APPLICABLE",
                label_completeness="NOT_APPLICABLE",
                label_quality_expectation="NOT_APPLICABLE",
                annotation_required=False,
                confidence=1.0,
                evidence=[
                    RequirementEvidence(
                        source="problem_specification",
                        field="ml_paradigm",
                        span=ml_paradigm,
                        reasoning="Unsupervised learning does not require target labels"
                    )
                ]
            )

        # 2. Semi-Supervised Learning
        if ml_paradigm == "SEMI_SUPERVISED_LEARNING" or "SEMI_SUPERVISED" in task_type:
            return LabelRequirementSpec(
                labels_required=Requiredness.USEFUL.value,  # Partial labels required
                label_type="PARTIAL_GROUND_TRUTH_WITH_UNLABELED_POOL",
                label_source="PARTIALLY_LABELED_CORPUS",
                label_availability=p19_label_avail if p19_label_avail != "UNKNOWN" else "PARTIALLY_LABELED",
                label_completeness="PARTIAL",
                label_quality_expectation="HIGH_ON_LABELED_SUBSET",
                annotation_required=False,
                pseudo_label_possible=True,
                weak_label_possible=True,
                confidence=0.9,
                evidence=[
                    RequirementEvidence(
                        source="problem_specification",
                        field="ml_paradigm",
                        span=ml_paradigm,
                        reasoning="Semi-supervised learning requires small labeled subset with large unlabeled pool"
                    )
                ]
            )

        # 3. Reinforcement Learning
        if ml_paradigm == "REINFORCEMENT_LEARNING":
            return LabelRequirementSpec(
                labels_required=Requiredness.NOT_REQUIRED.value,
                label_type="REWARD_SIGNALS",
                label_source="ENVIRONMENT_TRANSITIONS",
                label_availability="GENERATED_BY_ENVIRONMENT",
                label_completeness="COMPLETE_TRAJECTORIES",
                label_quality_expectation="ACCURATE_REWARD_SPECIFICATION",
                annotation_required=False,
                confidence=0.95,
                evidence=[
                    RequirementEvidence(
                        source="problem_specification",
                        field="ml_paradigm",
                        span=ml_paradigm,
                        reasoning="Reinforcement learning relies on environment reward feedback"
                    )
                ]
            )

        # 4. Supervised Learning
        req_level = Requiredness.REQUIRED.value
        avail_str = p19_label_avail if p19_label_avail in ["LABELED_AVAILABLE", "PARTIALLY_LABELED", "UNLABELED"] else "UNKNOWN"
        annotation_needed = (avail_str in ["UNLABELED", "UNKNOWN"])

        return LabelRequirementSpec(
            labels_required=req_level,
            label_type="GROUND_TRUTH",
            label_source="HISTORICAL_OUTCOMES_OR_HUMAN_ANNOTATION",
            label_availability=avail_str,
            label_completeness="COMPLETE_FOR_SUPERVISED_TRAINING",
            label_quality_expectation="HIGH",
            annotation_required=annotation_needed,
            annotation_method="HUMAN_IN_THE_LOOP" if annotation_needed else None,
            confidence=0.85 if avail_str != "UNKNOWN" else 0.5,
            evidence=[
                RequirementEvidence(
                    source="problem_specification",
                    field="label_availability",
                    span=p19_label_avail,
                    reasoning=f"Label requirement derived from supervised task and availability status '{avail_str}'"
                )
            ]
        )
