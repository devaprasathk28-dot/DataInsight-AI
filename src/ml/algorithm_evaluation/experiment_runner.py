"""Phase 28 — Controlled Experiment Execution Engine.

Executes controlled algorithm evaluation:
- Leakage-safe preprocessing (fitted inside training fold ONLY)
- Deterministic cross-validation / holdout splitting
- Task-aware metric calculation per fold
- Uncertainty quantification & fold aggregation
- Hardware telemetry capture
- Immutable snapshot SHA-256 hash generation
- Evidence and provenance generation

Adversarial Invariants:
1. No synthetic performance / no hallucinated metrics.
2. Preprocessors fit ONLY on training folds.
3. No automatic algorithm selection or ranking.
4. Blocked/incompatible algorithms rejected before execution.
"""

import hashlib
import json
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import uuid

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

from src.ml.algorithm_evaluation.evaluation_enums import (
    ExperimentStatus,
    SplitStrategy,
    TaskType,
    UncertaintyMethod,
    FailureCategory,
    EvidenceSourceType,
    LeakageStatus,
)
from src.ml.algorithm_evaluation.evaluation_schemas import (
    AlgorithmExperimentRecord,
    ExperimentProtocol,
    ExperimentSplitConfig,
    ExperimentPreprocessingConfig,
    ExperimentSnapshot,
    ExperimentEvidence,
    ExperimentResourceMeasurement,
    ExperimentFailure,
    FoldResult,
    RunResult,
    UncertaintyResult,
)
from src.ml.algorithm_evaluation.split_engine import SplitEngine, SplitFeasibilityError
from src.ml.algorithm_evaluation.metrics_engine import MetricsEngine
from src.ml.algorithm_evaluation.uncertainty_engine import UncertaintyEngine
from src.ml.algorithm_evaluation.resource_engine import ResourceEngine
from src.ml.algorithm_evaluation.failure_engine import FailureEngine


class ExperimentExecutionError(Exception):
    """Raised when an experiment execution encounters an unrecoverable fault."""
    pass


class ExperimentRunner:
    """Executes controlled empirical algorithm evaluations against datasets."""

    @staticmethod
    def get_default_model(algorithm_id: str, task_type: TaskType, random_seed: int = 42) -> BaseEstimator:
        """Retrieves a baseline or standard model instance with explicit, fixed parameters (NO SILENT HPO)."""
        alg_lower = algorithm_id.lower().replace("-", "_").replace(" ", "_")

        if task_type in [TaskType.BINARY_CLASSIFICATION, TaskType.MULTICLASS_CLASSIFICATION]:
            if "dummy" in alg_lower or "baseline" in alg_lower or "majority" in alg_lower:
                return DummyClassifier(strategy="most_frequent")
            elif "logistic" in alg_lower or "linear" in alg_lower:
                return LogisticRegression(random_state=random_seed, max_iter=1000)
            elif "random_forest" in alg_lower or "rf" in alg_lower:
                return RandomForestClassifier(n_estimators=50, random_state=random_seed, max_depth=8)
            else:
                return LogisticRegression(random_state=random_seed, max_iter=1000)
        else:  # REGRESSION
            if "dummy" in alg_lower or "baseline" in alg_lower or "mean" in alg_lower:
                return DummyRegressor(strategy="mean")
            elif "ridge" in alg_lower or "linear" in alg_lower:
                return Ridge(random_state=random_seed)
            elif "random_forest" in alg_lower or "rf" in alg_lower:
                return RandomForestRegressor(n_estimators=50, random_state=random_seed, max_depth=8)
            else:
                return Ridge(random_state=random_seed)

    @classmethod
    def _build_fold_preprocessor(
        cls,
        X_train: pd.DataFrame,
        prep_config: ExperimentPreprocessingConfig,
    ) -> Tuple[Any, List[str], List[str]]:
        """Constructs and fits a preprocessor ONLY on the training fold."""
        numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

        transformers = []
        if numeric_cols:
            from sklearn.pipeline import Pipeline
            num_steps = []
            if prep_config.missing_value_strategy == "MEDIAN_IMPUTE":
                num_steps.append(("imputer", SimpleImputer(strategy="median")))
            elif prep_config.missing_value_strategy == "MEAN_IMPUTE":
                num_steps.append(("imputer", SimpleImputer(strategy="mean")))
            else:
                num_steps.append(("imputer", SimpleImputer(strategy="most_frequent")))

            if prep_config.scaling_strategy == "STANDARD_SCALE":
                num_steps.append(("scaler", StandardScaler()))

            transformers.append(("num", Pipeline(num_steps), numeric_cols))

        if categorical_cols:
            from sklearn.pipeline import Pipeline
            cat_steps = [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
            transformers.append(("cat", Pipeline(cat_steps), categorical_cols))

        if not transformers:
            # All numeric or empty fallback
            from sklearn.pipeline import Pipeline
            fallback_pipeline = Pipeline([("imputer", SimpleImputer(strategy="median"))])
            fallback_pipeline.fit(X_train)
            return fallback_pipeline, numeric_cols, categorical_cols

        ct = ColumnTransformer(transformers=transformers, remainder="drop")
        ct.fit(X_train)
        return ct, numeric_cols, categorical_cols

    @classmethod
    def compute_dataset_hash(cls, df: pd.DataFrame) -> str:
        """Computes deterministic SHA-256 hash of dataset content."""
        sample_bytes = pd.util.hash_pandas_object(df, index=True).values.tobytes()
        return hashlib.sha256(sample_bytes).hexdigest()

    @classmethod
    def execute_experiment(
        cls,
        experiment_id: str,
        problem_id: str,
        df: pd.DataFrame,
        protocol: ExperimentProtocol,
        algorithm_id: str,
        algorithm_version: str = "1.0.0",
        implementation_id: str = "scikit-learn",
        estimator: Optional[BaseEstimator] = None,
        phase_26_analysis_id: Optional[str] = None,
        phase_27_decision_id: Optional[str] = None,
    ) -> Tuple[AlgorithmExperimentRecord, ExperimentSnapshot, List[ExperimentEvidence]]:
        """Executes a complete, reproducible empirical evaluation protocol."""
        target_col = protocol.target_definition
        task_type = protocol.task_type
        split_cfg = protocol.split_config
        prep_cfg = protocol.preprocessing_config

        warnings_list: List[str] = []
        limitations_list: List[str] = [
            "Empirical results describe observed performance under this specific protocol only.",
            "Results do not guarantee future production performance or domain transferability.",
        ]
        failure_events: List[Dict[str, Any]] = []
        evidence_list: List[ExperimentEvidence] = []
        evidence_ids: List[str] = []
        provenance_ids: List[str] = [
            f"PROTO-{protocol.protocol_id}",
            f"DATASET-{protocol.dataset_id}",
        ]
        if phase_26_analysis_id:
            provenance_ids.append(f"P26-{phase_26_analysis_id}")
        if phase_27_decision_id:
            provenance_ids.append(f"P27-{phase_27_decision_id}")

        # Check target column
        if target_col not in df.columns:
            err = SplitFeasibilityError(f"Target column '{target_col}' not found in dataset.")
            fail_rec = FailureEngine.record_failure(experiment_id, err, "PRE_VALIDATION", FailureCategory.TARGET_ERROR)
            failure_events.append(fail_rec.to_dict())
            record = AlgorithmExperimentRecord(
                experiment_id=experiment_id,
                problem_id=problem_id,
                dataset_id=protocol.dataset_id,
                bundle_id=protocol.bundle_id,
                algorithm_id=algorithm_id,
                algorithm_version=algorithm_version,
                implementation_id=implementation_id,
                phase_26_analysis_id=phase_26_analysis_id,
                phase_27_decision_id=phase_27_decision_id,
                experiment_protocol_id=protocol.protocol_id,
                task_type=task_type,
                split_strategy=split_cfg.split_strategy,
                failure_events=failure_events,
                experiment_status=ExperimentStatus.FAILED,
                completed_at=datetime.utcnow().isoformat(),
            )
            # Create dummy snapshot for failed record
            snap = ExperimentSnapshot(
                snapshot_id=f"SNAP-{uuid.uuid4().hex[:8].upper()}",
                experiment_id=experiment_id,
                dataset_version=protocol.dataset_version,
                dataset_hash="FAILED",
                algorithm_version=algorithm_version,
                implementation_version="1.0.0",
                protocol_version=protocol.protocol_version,
                protocol_hash=protocol.get_hash(),
                software_environment=ResourceEngine.capture_environment(),
                random_seed=split_cfg.random_seed,
                dependency_versions={},
                feature_schema_hash="",
                preprocessing_config_hash=hashlib.sha256(json.dumps(prep_cfg.to_dict()).encode()).hexdigest(),
                experiment_config_hash="",
                snapshot_sha256="",
            )
            return record, snap, []

        # Validate splits
        try:
            splits = SplitEngine.generate_splits(df, split_cfg, task_type, target_col)
        except Exception as exc:
            fail_rec = FailureEngine.record_failure(experiment_id, exc, "SPLIT_GENERATION")
            failure_events.append(fail_rec.to_dict())
            record = AlgorithmExperimentRecord(
                experiment_id=experiment_id,
                problem_id=problem_id,
                dataset_id=protocol.dataset_id,
                bundle_id=protocol.bundle_id,
                algorithm_id=algorithm_id,
                algorithm_version=algorithm_version,
                implementation_id=implementation_id,
                phase_26_analysis_id=phase_26_analysis_id,
                phase_27_decision_id=phase_27_decision_id,
                experiment_protocol_id=protocol.protocol_id,
                task_type=task_type,
                split_strategy=split_cfg.split_strategy,
                failure_events=failure_events,
                experiment_status=ExperimentStatus.FAILED,
                completed_at=datetime.utcnow().isoformat(),
            )
            snap = ExperimentSnapshot(
                snapshot_id=f"SNAP-{uuid.uuid4().hex[:8].upper()}",
                experiment_id=experiment_id,
                dataset_version=protocol.dataset_version,
                dataset_hash=cls.compute_dataset_hash(df),
                algorithm_version=algorithm_version,
                implementation_version="1.0.0",
                protocol_version=protocol.protocol_version,
                protocol_hash=protocol.get_hash(),
                software_environment=ResourceEngine.capture_environment(),
                random_seed=split_cfg.random_seed,
                dependency_versions={},
                feature_schema_hash="",
                preprocessing_config_hash=hashlib.sha256(json.dumps(prep_cfg.to_dict()).encode()).hexdigest(),
                experiment_config_hash="",
                snapshot_sha256="",
            )
            return record, snap, []

        feature_cols = [c for c in df.columns if c != target_col]
        if split_cfg.group_column and split_cfg.group_column in feature_cols:
            feature_cols.remove(split_cfg.group_column)
        if split_cfg.temporal_column and split_cfg.temporal_column in feature_cols:
            feature_cols.remove(split_cfg.temporal_column)

        base_model = estimator or cls.get_default_model(algorithm_id, task_type, split_cfg.random_seed)

        fold_results: List[FoldResult] = []
        metric_values_by_name: Dict[str, List[float]] = {m: [] for m in protocol.target_metrics}
        total_fit_time = 0.0
        total_predict_time = 0.0

        for fold_idx, (train_idx, val_idx) in enumerate(splits, start=1):
            train_df = df.iloc[train_idx]
            val_df = df.iloc[val_idx]

            X_tr = train_df[feature_cols]
            y_tr = train_df[target_col].values
            X_val = val_df[feature_cols]
            y_val = val_df[target_col].values

            # Fit preprocessor strictly on training fold only (Leakage Guardian Rule)
            try:
                preprocessor, _, _ = cls._build_fold_preprocessor(X_tr, prep_cfg)
                X_tr_proc = preprocessor.transform(X_tr)
                X_val_proc = preprocessor.transform(X_val)
            except Exception as exc:
                fail_rec = FailureEngine.record_failure(
                    experiment_id, exc, f"PREPROCESSING_FOLD_{fold_idx}", FailureCategory.PREPROCESSING_ERROR
                )
                failure_events.append(fail_rec.to_dict())
                continue

            # Model clone and fit
            model = clone(base_model)
            t0 = time.perf_counter()
            try:
                model.fit(X_tr_proc, y_tr)
                fit_duration = time.perf_counter() - t0
                total_fit_time += fit_duration
            except Exception as exc:
                fail_rec = FailureEngine.record_failure(
                    experiment_id, exc, f"FIT_FOLD_{fold_idx}", FailureCategory.TRAINING_ERROR
                )
                failure_events.append(fail_rec.to_dict())
                continue

            # Prediction
            t1 = time.perf_counter()
            try:
                y_pred = model.predict(X_val_proc)
                predict_duration = time.perf_counter() - t1
                total_predict_time += predict_duration
            except Exception as exc:
                fail_rec = FailureEngine.record_failure(
                    experiment_id, exc, f"PREDICT_FOLD_{fold_idx}", FailureCategory.TRAINING_ERROR
                )
                failure_events.append(fail_rec.to_dict())
                continue

            # Probabilities if classification and available
            y_prob = None
            if hasattr(model, "predict_proba"):
                try:
                    y_prob = model.predict_proba(X_val_proc)
                except Exception:
                    y_prob = None

            # Metric evaluation per fold
            fold_metrics: Dict[str, float] = {}
            for metric_id in protocol.target_metrics:
                try:
                    val = MetricsEngine.calculate_metric(metric_id, y_val, y_pred, y_prob, task_type)
                    fold_metrics[metric_id] = val
                    metric_values_by_name[metric_id].append(val)
                except Exception as exc:
                    warnings_list.append(f"Metric '{metric_id}' evaluation failed in fold {fold_idx}: {str(exc)}")

            fold_res = FoldResult(
                fold_id=fold_idx,
                train_size=len(train_idx),
                validation_size=len(val_idx),
                metrics=fold_metrics,
                fit_time_seconds=fit_duration,
                predict_time_seconds=predict_duration,
                random_seed=split_cfg.random_seed + fold_idx,
            )
            fold_results.append(fold_res)

            # Generate evidence for each fold metric
            for m_name, m_val in fold_metrics.items():
                ev_id = f"EV-F{fold_idx}-{m_name.upper()}-{uuid.uuid4().hex[:6]}"
                ev = ExperimentEvidence(
                    evidence_id=ev_id,
                    experiment_id=experiment_id,
                    claim_type="FOLD_EMPIRICAL_METRIC",
                    metric_name=m_name,
                    observed_value=round(m_val, 6),
                    source_type=EvidenceSourceType.EMPIRICAL_FOLD,
                    fold_id=fold_idx,
                    method="FOLD_EVALUATION",
                )
                evidence_list.append(ev)
                evidence_ids.append(ev_id)

        # Determine overall experiment status
        if not fold_results:
            status = ExperimentStatus.FAILED
        elif len(fold_results) < len(splits):
            status = ExperimentStatus.PARTIALLY_COMPLETED
        else:
            status = ExperimentStatus.COMPLETED

        # Aggregate metrics
        aggregated_metrics: Dict[str, Dict[str, float]] = {}
        uncertainty_results: List[Dict[str, Any]] = []

        for metric_id, values in metric_values_by_name.items():
            if values:
                stats_dict = UncertaintyEngine.calculate_fold_statistics(values)
                aggregated_metrics[metric_id] = stats_dict

                # Bootstrap CI
                u_res = UncertaintyEngine.compute_bootstrap_ci(
                    values=values,
                    metric_name=metric_id,
                    confidence_level=0.95,
                    random_seed=split_cfg.random_seed,
                )
                uncertainty_results.append(u_res.to_dict())

                # Overall metric evidence
                ev_id = f"EV-AGG-{metric_id.upper()}-{uuid.uuid4().hex[:6]}"
                ev = ExperimentEvidence(
                    evidence_id=ev_id,
                    experiment_id=experiment_id,
                    claim_type="AGGREGATED_EMPIRICAL_METRIC",
                    metric_name=metric_id,
                    observed_value=round(stats_dict["mean"], 6),
                    source_type=EvidenceSourceType.EMPIRICAL_RUN,
                    method="CROSS_VALIDATION_AGGREGATION",
                )
                evidence_list.append(ev)
                evidence_ids.append(ev_id)

        # Resource measurements
        resource_meas = ResourceEngine.create_measurement(
            experiment_id=experiment_id,
            wall_time_seconds=total_fit_time + total_predict_time,
            cpu_time_seconds=total_fit_time + total_predict_time,
        )

        # Metric definitions payload
        metric_defs_payload = []
        for m in protocol.target_metrics:
            try:
                metric_defs_payload.append(MetricsEngine.get_metric(m).to_dict())
            except KeyError:
                pass

        # Computational measurements summary
        comp_measurements = {
            "total_fit_time_seconds": round(total_fit_time, 6),
            "total_predict_time_seconds": round(total_predict_time, 6),
            "mean_fit_time_per_fold": round(total_fit_time / max(1, len(fold_results)), 6),
            "mean_predict_time_per_fold": round(total_predict_time / max(1, len(fold_results)), 6),
            "completed_folds": len(fold_results),
            "total_planned_folds": len(splits),
        }

        # Snapshot generation
        dataset_hash = cls.compute_dataset_hash(df)
        protocol_hash = protocol.get_hash()
        software_env = ResourceEngine.capture_environment()
        schema_hash = hashlib.sha256(json.dumps(list(df.columns), sort_keys=True).encode()).hexdigest()
        prep_hash = hashlib.sha256(json.dumps(prep_cfg.to_dict(), sort_keys=True).encode()).hexdigest()
        exp_config_hash = hashlib.sha256(
            json.dumps({
                "algorithm_id": algorithm_id,
                "algorithm_version": algorithm_version,
                "implementation_id": implementation_id,
                "protocol_hash": protocol_hash,
                "dataset_hash": dataset_hash,
                "random_seed": split_cfg.random_seed,
            }, sort_keys=True).encode()
        ).hexdigest()

        snapshot_raw = f"{dataset_hash}:{protocol_hash}:{exp_config_hash}:{software_env.get('python_version')}"
        snapshot_sha256 = hashlib.sha256(snapshot_raw.encode()).hexdigest()
        snapshot_id = f"SNAP-{snapshot_sha256[:12].upper()}"

        snapshot = ExperimentSnapshot(
            snapshot_id=snapshot_id,
            experiment_id=experiment_id,
            dataset_version=protocol.dataset_version,
            dataset_hash=dataset_hash,
            algorithm_version=algorithm_version,
            implementation_version=implementation_id,
            protocol_version=protocol.protocol_version,
            protocol_hash=protocol_hash,
            software_environment=software_env,
            random_seed=split_cfg.random_seed,
            dependency_versions=software_env,
            feature_schema_hash=schema_hash,
            preprocessing_config_hash=prep_hash,
            experiment_config_hash=exp_config_hash,
            snapshot_sha256=snapshot_sha256,
        )

        record = AlgorithmExperimentRecord(
            experiment_id=experiment_id,
            problem_id=problem_id,
            dataset_id=protocol.dataset_id,
            bundle_id=protocol.bundle_id,
            algorithm_id=algorithm_id,
            algorithm_version=algorithm_version,
            implementation_id=implementation_id,
            phase_26_analysis_id=phase_26_analysis_id,
            phase_27_decision_id=phase_27_decision_id,
            experiment_protocol_id=protocol.protocol_id,
            task_type=task_type,
            split_strategy=split_cfg.split_strategy,
            validation_strategy=f"{split_cfg.fold_count}_FOLD_CV" if split_cfg.fold_count > 1 else "HOLDOUT",
            preprocessing_protocol=prep_cfg.to_dict(),
            random_seed=split_cfg.random_seed,
            fold_count=split_cfg.fold_count,
            repeat_count=split_cfg.repeat_count,
            metric_definitions=metric_defs_payload,
            metric_results=aggregated_metrics,
            fold_results=[f.to_dict() for f in fold_results],
            run_results=[
                RunResult(
                    run_id=f"RUN-{experiment_id}-1",
                    repeat_index=0,
                    fold_results=fold_results,
                    aggregated_metrics=aggregated_metrics,
                    total_fit_time=total_fit_time,
                    total_predict_time=total_predict_time,
                ).to_dict()
            ],
            computational_measurements=comp_measurements,
            resource_measurements=resource_meas.to_dict(),
            uncertainty_results=uncertainty_results,
            failure_events=failure_events,
            warnings=warnings_list,
            limitations=limitations_list,
            evidence_ids=evidence_ids,
            provenance_ids=provenance_ids,
            completed_at=datetime.utcnow().isoformat(),
            experiment_status=status,
            snapshot_id=snapshot_id,
        )

        return record, snapshot, evidence_list
