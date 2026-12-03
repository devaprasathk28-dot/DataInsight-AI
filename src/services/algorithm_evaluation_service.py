"""Phase 28 — Algorithm Evaluation Service.

Coordinates experiment creation, validation, execution, retrieval, comparison,
and snapshot verification for empirical algorithm evaluation.
"""

from typing import Any, Dict, List, Optional
import os
import uuid
import pandas as pd
import numpy as np

from src.ml.algorithm_evaluation.evaluation_enums import (
    ExperimentStatus,
    ExperimentEligibilityStatus,
    SplitStrategy,
    TaskType,
    StatisticalTestMethod,
)
from src.ml.algorithm_evaluation.evaluation_schemas import (
    ExperimentProtocol,
    ExperimentSplitConfig,
    ExperimentPreprocessingConfig,
    AlgorithmExperimentRecord,
    ExperimentSnapshot,
    ExperimentEvidence,
)
from src.ml.algorithm_evaluation.split_engine import SplitEngine, SplitFeasibilityError
from src.ml.algorithm_evaluation.metrics_engine import MetricsEngine
from src.ml.algorithm_evaluation.eligibility_engine import EligibilityEngine
from src.ml.algorithm_evaluation.experiment_runner import ExperimentRunner
from src.ml.algorithm_evaluation.comparison_engine import ComparisonEngine
from src.ml.algorithm_evaluation.experiment_store import ExperimentStore


class AlgorithmEvaluationService:
    """Service facade for empirical algorithm evaluation operations."""

    def __init__(self, db_path: str = "data/algorithm_experiments.db"):
        self.store = ExperimentStore(db_path=db_path)

    def get_metrics_catalog(self, task_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """Returns the metric catalog, optionally filtered by task type."""
        t_type = TaskType(task_type) if task_type else None
        metrics = MetricsEngine.list_metrics(task_type=t_type)
        return [m.to_dict() for m in metrics]

    def list_experiments(self) -> List[Dict[str, Any]]:
        """Lists all recorded experiments."""
        return self.store.list_experiments()

    def get_experiment(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves experiment details by ID."""
        return self.store.get_experiment(experiment_id)

    def get_protocol(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves protocol details for an experiment."""
        exp = self.store.get_experiment(experiment_id)
        if not exp:
            return None
        proto_id = exp.get("experiment_protocol_id")
        if proto_id:
            return self.store.get_protocol(proto_id)
        return None

    def get_metrics(self, experiment_id: str) -> Dict[str, Any]:
        """Retrieves metric measurements for an experiment."""
        return self.store.get_metrics(experiment_id)

    def get_folds(self, experiment_id: str) -> List[Dict[str, Any]]:
        """Retrieves fold observations for an experiment."""
        return self.store.get_folds(experiment_id)

    def get_runs(self, experiment_id: str) -> List[Dict[str, Any]]:
        """Retrieves run summaries for an experiment."""
        exp = self.store.get_experiment(experiment_id)
        if not exp:
            return []
        folds = self.store.get_folds(experiment_id)
        metrics = self.store.get_metrics(experiment_id)
        return [
            {
                "run_id": f"RUN-{experiment_id}-1",
                "repeat_index": 0,
                "fold_count": len(folds),
                "aggregated_metrics": metrics,
                "computational_measurements": exp.get("computational_measurements", {}),
            }
        ]

    def get_resources(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves hardware/runtime resource measurements."""
        return self.store.get_resources(experiment_id)

    def get_failures(self, experiment_id: str) -> List[Dict[str, Any]]:
        """Retrieves recorded failures for an experiment."""
        return self.store.get_failures(experiment_id)

    def get_evidence(self, experiment_id: str) -> List[Dict[str, Any]]:
        """Retrieves traceable evidence items for an experiment."""
        return self.store.get_evidence(experiment_id)

    def get_provenance(self, experiment_id: str) -> Dict[str, Any]:
        """Retrieves provenance and artifact lineage for an experiment."""
        exp = self.store.get_experiment(experiment_id)
        if not exp:
            return {}
        return {
            "experiment_id": experiment_id,
            "problem_id": exp.get("problem_id"),
            "dataset_id": exp.get("dataset_id"),
            "bundle_id": exp.get("bundle_id"),
            "algorithm_id": exp.get("algorithm_id"),
            "protocol_id": exp.get("experiment_protocol_id"),
            "snapshot_id": exp.get("snapshot_id"),
            "provenance_ids": exp.get("provenance_ids", []),
            "created_at": exp.get("created_at"),
            "completed_at": exp.get("completed_at"),
        }

    def get_snapshot(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves reproducibility snapshot for an experiment."""
        return self.store.get_snapshot(experiment_id)

    def create_experiment(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Plans and registers a new experiment."""
        exp_id = payload.get("experiment_id") or f"EXP-{uuid.uuid4().hex[:6].upper()}"
        problem_id = payload.get("problem_id", "PROB-001")
        dataset_id = payload.get("dataset_id", "DATA-001")
        bundle_id = payload.get("bundle_id")
        algorithm_id = payload.get("algorithm_id", "logistic_regression")
        task_type = TaskType(payload.get("task_type", "BINARY_CLASSIFICATION"))
        split_strat = SplitStrategy(payload.get("split_strategy", "K_FOLD"))
        fold_count = int(payload.get("fold_count", 5))
        random_seed = int(payload.get("random_seed", 42))
        target_metrics = payload.get("target_metrics") or (
            ["accuracy", "f1"] if "CLASSIFICATION" in task_type.value else ["mae", "rmse", "r2"]
        )

        protocol_id = f"PROTO-{uuid.uuid4().hex[:8].upper()}"
        split_cfg = ExperimentSplitConfig(
            split_strategy=split_strat,
            fold_count=fold_count,
            random_seed=random_seed,
            group_column=payload.get("group_column"),
            stratify_column=payload.get("stratify_column"),
            temporal_column=payload.get("temporal_column"),
        )
        prep_cfg = ExperimentPreprocessingConfig(
            missing_value_strategy=payload.get("missing_value_strategy", "MEDIAN_IMPUTE"),
            scaling_strategy=payload.get("scaling_strategy", "STANDARD_SCALE"),
            encoding_strategy=payload.get("encoding_strategy", "ONE_HOT_ENCODE"),
        )
        protocol = ExperimentProtocol(
            protocol_id=protocol_id,
            dataset_id=dataset_id,
            target_definition=payload.get("target_column", "target"),
            task_type=task_type,
            split_config=split_cfg,
            preprocessing_config=prep_cfg,
            target_metrics=target_metrics,
        )
        self.store.save_protocol(protocol)

        record = AlgorithmExperimentRecord(
            experiment_id=exp_id,
            problem_id=problem_id,
            dataset_id=dataset_id,
            bundle_id=bundle_id,
            algorithm_id=algorithm_id,
            algorithm_version=payload.get("algorithm_version", "1.0.0"),
            implementation_id=payload.get("implementation_id", "scikit-learn"),
            phase_26_analysis_id=payload.get("phase_26_analysis_id"),
            phase_27_decision_id=payload.get("phase_27_decision_id"),
            experiment_protocol_id=protocol_id,
            task_type=task_type,
            split_strategy=split_strat,
            fold_count=fold_count,
            random_seed=random_seed,
            experiment_status=ExperimentStatus.PLANNED,
        )
        self.store.save_experiment(record)
        return self.store.get_experiment(exp_id)

    def validate_experiment(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Validates experiment feasibility, eligibility, and leakage controls."""
        algorithm_id = payload.get("algorithm_id", "logistic_regression")
        task_type_str = payload.get("task_type", "BINARY_CLASSIFICATION")
        split_strat_str = payload.get("split_strategy", "K_FOLD")
        task_type = TaskType(task_type_str)
        split_strat = SplitStrategy(split_strat_str)

        # Check eligibility
        eligibility = EligibilityEngine.evaluate_eligibility(
            algorithm_id=algorithm_id,
            compatibility_status=payload.get("compatibility_status"),
            suitability_status=payload.get("suitability_status"),
            phase_26_record=payload.get("phase_26_record"),
            phase_27_record=payload.get("phase_27_record"),
        )

        validation_errors: List[str] = []
        validation_warnings: List[str] = list(eligibility.warnings)

        if eligibility.eligibility_status == ExperimentEligibilityStatus.BLOCKED:
            validation_errors.extend(eligibility.blocking_reasons)

        # Validate task/split compatibility
        if task_type == TaskType.REGRESSION and split_strat in [
            SplitStrategy.STRATIFIED_K_FOLD,
            SplitStrategy.REPEATED_STRATIFIED_K_FOLD,
            SplitStrategy.STRATIFIED_GROUP_K_FOLD,
        ]:
            validation_errors.append(
                f"Split strategy '{split_strat.value}' is invalid for REGRESSION task."
            )

        # Target metrics validation
        target_metrics = payload.get("target_metrics", ["accuracy"])
        for m in target_metrics:
            try:
                MetricsEngine.validate_metric_applicability(m, task_type)
            except Exception as exc:
                validation_errors.append(str(exc))

        is_valid = len(validation_errors) == 0

        return {
            "is_valid": is_valid,
            "eligibility_record": eligibility.to_dict(),
            "validation_errors": validation_errors,
            "validation_warnings": validation_warnings,
            "status": "VALID" if is_valid else "INVALID",
        }

    def run_experiment(
        self,
        payload: Dict[str, Any],
        df: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Executes an empirical algorithm evaluation experiment."""
        exp_id = payload.get("experiment_id") or f"EXP-{uuid.uuid4().hex[:6].upper()}"
        problem_id = payload.get("problem_id", "PROB-001")
        dataset_id = payload.get("dataset_id", "DATA-001")
        bundle_id = payload.get("bundle_id")
        algorithm_id = payload.get("algorithm_id", "logistic_regression")
        algorithm_version = payload.get("algorithm_version", "1.0.0")
        implementation_id = payload.get("implementation_id", "scikit-learn")
        task_type = TaskType(payload.get("task_type", "BINARY_CLASSIFICATION"))
        split_strat = SplitStrategy(payload.get("split_strategy", "K_FOLD"))
        fold_count = int(payload.get("fold_count", 5))
        random_seed = int(payload.get("random_seed", 42))
        target_col = payload.get("target_column", "target")

        # Check Phase 26 incompatibility blocking
        comp_status = payload.get("compatibility_status", "COMPATIBLE")
        if comp_status.upper() in ["INCOMPATIBLE", "BLOCKED", "FAIL"]:
            raise ValueError(
                f"Cannot run experiment: Algorithm '{algorithm_id}' is INCOMPATIBLE in Phase 26."
            )

        target_metrics = payload.get("target_metrics")
        if not target_metrics:
            if task_type in [TaskType.BINARY_CLASSIFICATION, TaskType.MULTICLASS_CLASSIFICATION]:
                target_metrics = ["accuracy", "f1", "precision", "recall"]
            elif task_type == TaskType.REGRESSION:
                target_metrics = ["mae", "rmse", "r2"]
            else:
                target_metrics = ["accuracy"]

        split_cfg = ExperimentSplitConfig(
            split_strategy=split_strat,
            fold_count=fold_count,
            random_seed=random_seed,
            group_column=payload.get("group_column"),
            stratify_column=payload.get("stratify_column"),
            temporal_column=payload.get("temporal_column"),
        )
        prep_cfg = ExperimentPreprocessingConfig(
            missing_value_strategy=payload.get("missing_value_strategy", "MEDIAN_IMPUTE"),
            scaling_strategy=payload.get("scaling_strategy", "STANDARD_SCALE"),
            encoding_strategy=payload.get("encoding_strategy", "ONE_HOT_ENCODE"),
        )
        protocol = ExperimentProtocol(
            protocol_id=payload.get("protocol_id", f"PROTO-{uuid.uuid4().hex[:8].upper()}"),
            dataset_id=dataset_id,
            target_definition=target_col,
            task_type=task_type,
            split_config=split_cfg,
            preprocessing_config=prep_cfg,
            target_metrics=target_metrics,
        )
        self.store.save_protocol(protocol)

        # Generate sample dataframe if not provided
        if df is None:
            rng = np.random.RandomState(random_seed)
            n_samples = 100
            if task_type == TaskType.REGRESSION:
                X1 = rng.randn(n_samples)
                X2 = rng.randn(n_samples)
                y = 2.0 * X1 + 0.5 * X2 + rng.randn(n_samples) * 0.1
                df = pd.DataFrame({"feat_1": X1, "feat_2": X2, target_col: y})
            else:
                X1 = rng.randn(n_samples)
                X2 = rng.randn(n_samples)
                y = (X1 + X2 > 0).astype(int)
                df = pd.DataFrame({"feat_1": X1, "feat_2": X2, target_col: y})

        record, snapshot, evidence = ExperimentRunner.execute_experiment(
            experiment_id=exp_id,
            problem_id=problem_id,
            df=df,
            protocol=protocol,
            algorithm_id=algorithm_id,
            algorithm_version=algorithm_version,
            implementation_id=implementation_id,
            phase_26_analysis_id=payload.get("phase_26_analysis_id"),
            phase_27_decision_id=payload.get("phase_27_decision_id"),
        )
        self.store.save_experiment(record, snapshot, evidence)
        return self.store.get_experiment(exp_id)

    def compare_experiments(
        self,
        experiment_id_a: str,
        experiment_id_b: str,
        metric_name: str,
        test_method: str = "PAIRED_T_TEST",
    ) -> Dict[str, Any]:
        """Performs paired statistical comparison between two experiments."""
        exp_a_data = self.store.get_experiment(experiment_id_a)
        exp_b_data = self.store.get_experiment(experiment_id_b)
        if not exp_a_data:
            raise KeyError(f"Experiment '{experiment_id_a}' not found.")
        if not exp_b_data:
            raise KeyError(f"Experiment '{experiment_id_b}' not found.")

        # Reconstruct minimal AlgorithmExperimentRecord
        exp_a = AlgorithmExperimentRecord(
            experiment_id=exp_a_data["experiment_id"],
            problem_id=exp_a_data["problem_id"],
            dataset_id=exp_a_data["dataset_id"],
            bundle_id=exp_a_data["bundle_id"],
            algorithm_id=exp_a_data["algorithm_id"],
            algorithm_version=exp_a_data["algorithm_version"],
            implementation_id=exp_a_data["implementation_id"],
            phase_26_analysis_id=exp_a_data["phase_26_analysis_id"],
            phase_27_decision_id=exp_a_data["phase_27_decision_id"],
            experiment_protocol_id=exp_a_data["experiment_protocol_id"],
            task_type=TaskType(exp_a_data["task_type"]),
            fold_results=exp_a_data["fold_results"],
        )
        exp_b = AlgorithmExperimentRecord(
            experiment_id=exp_b_data["experiment_id"],
            problem_id=exp_b_data["problem_id"],
            dataset_id=exp_b_data["dataset_id"],
            bundle_id=exp_b_data["bundle_id"],
            algorithm_id=exp_b_data["algorithm_id"],
            algorithm_version=exp_b_data["algorithm_version"],
            implementation_id=exp_b_data["implementation_id"],
            phase_26_analysis_id=exp_b_data["phase_26_analysis_id"],
            phase_27_decision_id=exp_b_data["phase_27_decision_id"],
            experiment_protocol_id=exp_b_data["experiment_protocol_id"],
            task_type=TaskType(exp_b_data["task_type"]),
            fold_results=exp_b_data["fold_results"],
        )

        test_enum = StatisticalTestMethod(test_method)
        comp_res = ComparisonEngine.compare_paired_experiments(
            exp_a=exp_a,
            exp_b=exp_b,
            metric_name=metric_name,
            test_method=test_enum,
        )
        self.store.save_comparison(comp_res)
        return comp_res.to_dict()
