"""
Phase 20: Task Requirement Extractor.
Extracts task family, learning paradigm requirements, and maps Phase 19 tasks
into data requirement expectations without forcing non-supervised tasks into supervised targets.
"""

from typing import Tuple, Dict, Any, List
from src.ml.data_requirements.requirement_schema import RequirementEvidence


class TaskRequirementExtractor:
    """Extracts task and learning paradigm requirements from a ProblemSpecification."""

    SUPERVISED_TASKS = {
        "BINARY_CLASSIFICATION": "CLASSIFICATION",
        "MULTICLASS_CLASSIFICATION": "CLASSIFICATION",
        "MULTILABEL_CLASSIFICATION": "CLASSIFICATION",
        "REGRESSION": "REGRESSION",
        "TIME_SERIES_FORECASTING": "TIME_SERIES",
        "RANKING": "RANKING",
        "SURVIVAL_ANALYSIS": "SURVIVAL",
        "SEQUENCE_PREDICTION": "SEQUENCE"
    }

    UNSUPERVISED_TASKS = {
        "CLUSTERING": "CLUSTERING",
        "DIMENSIONALITY_REDUCTION": "DIMENSIONALITY_REDUCTION",
        "ANOMALY_DETECTION": "ANOMALY_DETECTION",
        "ASSOCIATION_ANALYSIS": "ASSOCIATION_ANALYSIS",
        "REPRESENTATION_LEARNING": "REPRESENTATION_LEARNING"
    }

    SEMI_SUPERVISED_TASKS = {
        "SEMI_SUPERVISED_CLASSIFICATION": "SEMI_SUPERVISED_CLASSIFICATION",
        "SEMI_SUPERVISED_REGRESSION": "SEMI_SUPERVISED_REGRESSION",
        "LABEL_PROPAGATION": "GRAPH_SEMI_SUPERVISED",
        "PSEUDO_LABELING": "PSEUDO_LABELING"
    }

    RL_TASKS = {
        "CONTROL": "CONTROL",
        "SEQUENTIAL_DECISION_MAKING": "DECISION_MAKING",
        "POLICY_LEARNING": "POLICY_LEARNING",
        "OFFLINE_REINFORCEMENT_LEARNING": "OFFLINE_RL",
        "ONLINE_REINFORCEMENT_LEARNING": "ONLINE_RL"
    }

    SELF_SUPERVISED_TASKS = {
        "CONTRASTIVE_LEARNING": "CONTRASTIVE",
        "MASKED_PREDICTION": "MASKED_PREDICTION"
    }

    @classmethod
    def extract_task_family(cls, ml_paradigm: str, task_type: str) -> str:
        """Determines the overarching task family while respecting non-supervised paradigms."""
        tt_upper = (task_type or "").upper()
        p_upper = (ml_paradigm or "").upper()

        if tt_upper in cls.SUPERVISED_TASKS:
            return cls.SUPERVISED_TASKS[tt_upper]
        if tt_upper in cls.UNSUPERVISED_TASKS:
            return cls.UNSUPERVISED_TASKS[tt_upper]
        if tt_upper in cls.SEMI_SUPERVISED_TASKS:
            return cls.SEMI_SUPERVISED_TASKS[tt_upper]
        if tt_upper in cls.RL_TASKS:
            return cls.RL_TASKS[tt_upper]
        if tt_upper in cls.SELF_SUPERVISED_TASKS:
            return cls.SELF_SUPERVISED_TASKS[tt_upper]
        if p_upper == "REINFORCEMENT_LEARNING":
            return "REINFORCEMENT_LEARNING"
        if p_upper == "SELF_SUPERVISED_LEARNING":
            return "SELF_SUPERVISED_LEARNING"

        if p_upper == "SUPERVISED_LEARNING":
            return "SUPERVISED_GENERAL"
        if p_upper == "UNSUPERVISED_LEARNING":
            return "UNSUPERVISED_GENERAL"
        if p_upper == "SEMI_SUPERVISED_LEARNING":
            return "SEMI_SUPERVISED_GENERAL"

        return "UNKNOWN"

    @classmethod
    def build_task_evidence(cls, spec_obj: Any) -> List[RequirementEvidence]:
        """Builds audit evidence for task and paradigm requirements."""
        return [
            RequirementEvidence(
                source="problem_specification",
                field="ml_paradigm",
                span=str(getattr(spec_obj, "ml_paradigm", "")),
                reasoning=f"Inferred machine learning paradigm: {getattr(spec_obj, 'ml_paradigm', 'UNKNOWN')}"
            ),
            RequirementEvidence(
                source="problem_specification",
                field="task_type",
                span=str(getattr(spec_obj, "task_type", "")),
                reasoning=f"Inferred task type: {getattr(spec_obj, 'task_type', 'UNKNOWN')}"
            )
        ]
