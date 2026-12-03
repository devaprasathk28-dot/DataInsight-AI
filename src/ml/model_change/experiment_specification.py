"""Phase 32: Experiment Specification (P32 -> P28 Handoff Contract).

Constructs the formal experiment specification to be consumed by Phase 28
for empirical evaluation without executing the training or experiment in P32.
"""

from typing import Dict, List, Optional
import uuid

from src.ml.model_change.change_schemas import ExperimentSpecification


class ExperimentSpecificationEngine:
    """Constructs governed experiment specifications for Phase 28."""

    @staticmethod
    def create_experiment_specification(
        problem_statement: str,
        candidate_dataset_version: str,
        candidate_target_definition: str,
        candidate_features: List[str],
        candidate_algorithms: List[str],
        split_strategy: str = "STRATIFIED_K_FOLD",
        evaluation_metrics: Optional[List[str]] = None,
        resource_constraints: Optional[Dict[str, float]] = None,
        leakage_checks: Optional[List[str]] = None,
        success_criteria: Optional[List[str]] = None,
        failure_criteria: Optional[List[str]] = None,
        rollback_requirements: Optional[List[str]] = None,
    ) -> ExperimentSpecification:
        """Constructs a complete P28 experiment specification."""
        metrics = evaluation_metrics if evaluation_metrics is not None else ["macro_f1", "brier_score", "latency_p95_ms"]
        r_constraints = resource_constraints if resource_constraints is not None else {
            "max_training_time_sec": 600.0,
            "max_inference_latency_ms": 150.0,
            "max_memory_mb": 2048.0,
        }
        l_checks = leakage_checks if leakage_checks is not None else [
            "temporal_split_check",
            "group_overlap_check",
            "feature_target_correlation_spike_check",
        ]
        s_criteria = success_criteria if success_criteria is not None else [
            "Macro F1 improvement >= +0.02 over current production baseline",
            "Zero detected data leakage violations",
            "Inference latency P95 <= 150ms",
        ]
        f_criteria = failure_criteria if failure_criteria is not None else [
            "Macro F1 drop on slice evaluations",
            "Any data leakage detected",
            "Latency exceeds resource constraint",
        ]
        r_reqs = rollback_requirements if rollback_requirements is not None else [
            "Preserve previous model snapshot and weights for atomic rollback",
            "Maintain baseline monitoring telemetry window",
        ]

        return ExperimentSpecification(
            spec_id=str(uuid.uuid4()),
            problem_statement=problem_statement,
            candidate_dataset_version=candidate_dataset_version,
            candidate_target_definition=candidate_target_definition,
            candidate_features=candidate_features,
            candidate_algorithms=candidate_algorithms,
            split_strategy=split_strategy,
            evaluation_metrics=metrics,
            resource_constraints=r_constraints,
            leakage_checks=l_checks,
            success_criteria=s_criteria,
            failure_criteria=f_criteria,
            rollback_requirements=r_reqs,
            is_executed_by_p32=False,  # P32 plans, P28 executes
        )
