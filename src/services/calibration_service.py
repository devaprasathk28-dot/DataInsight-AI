"""
Phase 17: Model Calibration Service & Registry.
Manages Model Calibration & Decision Reliability benchmarks, SQLite persistence in data/registry.db,
provenance lineage tracking, and retrieval APIs.
"""

import sqlite3
import json
import os
from datetime import datetime
from typing import Optional, Dict, List, Any
import numpy as np
import pandas as pd

from src.core.paths import REGISTRY_DB_FILE, get_registry_db_path
from src.services.dataset_version_service import DatasetVersionRegistry
from src.ml.calibration.calibration_runner import CalibrationRunner
from src.ml.calibration.calibration_schema import CalibrationStatus, DEFAULT_CALIBRATION_BINS
from src.ml.benchmarking.benchmark_schema import (
    TASK_REGRESSION, TASK_BINARY, TASK_MULTICLASS, TASK_MULTILABEL
)
from src.ml.benchmarking.model_candidate_registry import ModelCandidateRegistry
from src.services.model_benchmark_service import ModelBenchmarkRegistry
from src.ml.experiments.experiment_registry import ExperimentRegistry
from src.ml.leakage.leakage_detector import DataLeakageDetector


class ModelCalibrationRegistry:
    """Manages persistence and retrieval of Model Calibration reports in SQLite data/registry.db."""

    @classmethod
    def get_db_connection(cls, db_path: Optional[Any] = None) -> sqlite3.Connection:
        path = str(db_path or get_registry_db_path())
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        return conn

    @classmethod
    def init_db(cls, db_path: Optional[Any] = None) -> None:
        """Idempotently initializes model_calibration_reports, calibration_bins, and calibration_threshold_results."""
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS model_calibration_reports (
                        calibration_report_id TEXT PRIMARY KEY,
                        benchmark_id TEXT,
                        reference_version_id TEXT NOT NULL,
                        evaluation_version_id TEXT,
                        model_name TEXT NOT NULL,
                        task_type TEXT NOT NULL,
                        target TEXT,
                        primary_calibration_metric TEXT NOT NULL,
                        brier_score REAL,
                        log_loss REAL,
                        ece REAL,
                        mce REAL,
                        calibration_status TEXT NOT NULL,
                        sample_size INTEGER NOT NULL,
                        created_at TEXT NOT NULL,
                        report_data TEXT NOT NULL
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_mcr_report ON model_calibration_reports(calibration_report_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_mcr_ref ON model_calibration_reports(reference_version_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_mcr_model ON model_calibration_reports(model_name)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_mcr_created ON model_calibration_reports(created_at)")

                conn.execute("""
                    CREATE TABLE IF NOT EXISTS calibration_bins (
                        bin_id TEXT PRIMARY KEY,
                        calibration_report_id TEXT NOT NULL,
                        bin_index INTEGER NOT NULL,
                        bin_lower REAL NOT NULL,
                        bin_upper REAL NOT NULL,
                        mean_confidence REAL,
                        observed_frequency REAL,
                        calibration_gap REAL,
                        sample_count INTEGER NOT NULL,
                        FOREIGN KEY (calibration_report_id) REFERENCES model_calibration_reports(calibration_report_id)
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_cb_report ON calibration_bins(calibration_report_id)")

                conn.execute("""
                    CREATE TABLE IF NOT EXISTS calibration_threshold_results (
                        threshold_id TEXT PRIMARY KEY,
                        calibration_report_id TEXT NOT NULL,
                        threshold REAL NOT NULL,
                        precision REAL,
                        recall REAL,
                        f1 REAL,
                        specificity REAL,
                        accuracy REAL,
                        sample_count INTEGER,
                        FOREIGN KEY (calibration_report_id) REFERENCES model_calibration_reports(calibration_report_id)
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_ctr_report ON calibration_threshold_results(calibration_report_id)")
        finally:
            conn.close()

    @classmethod
    def _generate_report_id(cls, db_path: Optional[Any] = None) -> str:
        """Generates sequential CR-XXXX identifier."""
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                cursor = conn.cursor()
                cursor.execute("SELECT calibration_report_id FROM model_calibration_reports ORDER BY calibration_report_id DESC LIMIT 1")
                row = cursor.fetchone()
                if not row:
                    return "CR-0001"
                last_id = row["calibration_report_id"]
                try:
                    num = int(last_id.split("-")[1])
                    return f"CR-{num + 1:04d}"
                except Exception:
                    return f"CR-{datetime.utcnow().strftime('%Y%m%d%H%M%S')}"
        finally:
            conn.close()

    @classmethod
    def _safe_json_dumps(cls, data: Any) -> str:
        """JSON serializer that safely converts numpy scalars, booleans, and arrays."""
        def default_converter(o: Any) -> Any:
            if isinstance(o, (np.bool_, bool)):
                return bool(o)
            if isinstance(o, (np.integer, int)):
                return int(o)
            if isinstance(o, (np.floating, float)):
                return float(o)
            if isinstance(o, np.ndarray):
                return o.tolist()
            return str(o)
        return json.dumps(data, default=default_converter)

    @classmethod
    def save_report(cls, report: Dict[str, Any], db_path: Optional[Any] = None) -> str:
        """Persists a complete calibration report and its constituent bins and threshold records."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)

        report_id = report.get("calibration_report_id") or cls._generate_report_id(db_path)
        report["calibration_report_id"] = report_id
        created_at = report.get("created_at") or datetime.now().isoformat()
        report["created_at"] = created_at

        try:
            with conn:
                conn.execute("""
                    INSERT INTO model_calibration_reports (
                        calibration_report_id, benchmark_id, reference_version_id, evaluation_version_id,
                        model_name, task_type, target, primary_calibration_metric,
                        brier_score, log_loss, ece, mce, calibration_status, sample_size,
                        created_at, report_data
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    report_id,
                    report.get("benchmark_id"),
                    report["reference_version_id"],
                    report.get("evaluation_version_id"),
                    report["model_name"],
                    report["task_type"],
                    report.get("target"),
                    report.get("primary_calibration_metric", "ECE"),
                    report.get("brier_score"),
                    report.get("log_loss"),
                    report.get("ece"),
                    report.get("mce"),
                    report.get("calibration_status", CalibrationStatus.WELL_CALIBRATED.value),
                    report.get("sample_size", 0),
                    created_at,
                    cls._safe_json_dumps(report)
                ))

                # Persist bins
                bins = report.get("bins", [])
                for b in bins:
                    bin_id = f"{report_id}_BIN_{b.get('bin_index', 0)}"
                    conn.execute("""
                        INSERT INTO calibration_bins (
                            bin_id, calibration_report_id, bin_index, bin_lower, bin_upper,
                            mean_confidence, observed_frequency, calibration_gap, sample_count
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        bin_id,
                        report_id,
                        b.get("bin_index", 0),
                        b.get("bin_lower", 0.0),
                        b.get("bin_upper", 0.0),
                        b.get("mean_confidence"),
                        b.get("observed_frequency"),
                        b.get("calibration_gap"),
                        b.get("sample_count", 0)
                    ))

                # Persist threshold results
                thresh_sweep = report.get("threshold_curve", {}).get("threshold_sweep", [])
                for t_item in thresh_sweep:
                    t_val = t_item.get("threshold", 0.5)
                    thresh_id = f"{report_id}_T_{int(t_val * 100)}"
                    conn.execute("""
                        INSERT INTO calibration_threshold_results (
                            threshold_id, calibration_report_id, threshold,
                            precision, recall, f1, specificity, accuracy, sample_count
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        thresh_id,
                        report_id,
                        t_val,
                        t_item.get("precision"),
                        t_item.get("recall"),
                        t_item.get("f1"),
                        t_item.get("specificity"),
                        t_item.get("accuracy"),
                        report.get("sample_size", 0)
                    ))
        finally:
            conn.close()

        DatasetVersionRegistry.add_lineage_link(
            source_type="dataset_version",
            source_id=report["reference_version_id"],
            relationship="CALIBRATED_ON",
            target_type="model_calibration",
            target_id=report_id,
            db_path=db_path
        )
        if report.get("evaluation_version_id"):
            DatasetVersionRegistry.add_lineage_link(
                source_type="dataset_version",
                source_id=report["evaluation_version_id"],
                relationship="CALIBRATION_EVALUATED_ON",
                target_type="model_calibration",
                target_id=report_id,
                db_path=db_path
            )

        return report_id

    @classmethod
    def get_report(cls, report_id: str, db_path: Optional[Any] = None) -> Optional[Dict[str, Any]]:
        """Retrieves complete calibration report by ID."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                cursor = conn.cursor()
                cursor.execute("SELECT report_data FROM model_calibration_reports WHERE calibration_report_id = ?", (report_id,))
                row = cursor.fetchone()
                if not row:
                    return None
                return json.loads(row["report_data"])
        finally:
            conn.close()

    @classmethod
    def list_reports(
        cls,
        reference_version_id: Optional[str] = None,
        model_name: Optional[str] = None,
        task_type: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
        db_path: Optional[Any] = None
    ) -> List[Dict[str, Any]]:
        """Lists calibration reports with optional query filters."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        query = "SELECT calibration_report_id, benchmark_id, reference_version_id, evaluation_version_id, model_name, task_type, target, primary_calibration_metric, brier_score, log_loss, ece, mce, calibration_status, sample_size, created_at FROM model_calibration_reports WHERE 1=1"
        params: List[Any] = []

        if reference_version_id:
            query += " AND reference_version_id = ?"
            params.append(reference_version_id)
        if model_name:
            query += " AND model_name = ?"
            params.append(model_name)
        if task_type:
            query += " AND task_type = ?"
            params.append(task_type)
        if status:
            query += " AND calibration_status = ?"
            params.append(status)

        query += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        try:
            with conn:
                cursor = conn.cursor()
                cursor.execute(query, tuple(params))
                rows = cursor.fetchall()
                return [dict(r) for r in rows]
        finally:
            conn.close()

    @classmethod
    def get_bins(cls, report_id: str, db_path: Optional[Any] = None) -> List[Dict[str, Any]]:
        """Retrieves raw probability bin records for a calibration report."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT bin_id, calibration_report_id, bin_index, bin_lower, bin_upper,
                           mean_confidence, observed_frequency, calibration_gap, sample_count
                    FROM calibration_bins
                    WHERE calibration_report_id = ?
                    ORDER BY bin_index ASC
                """, (report_id,))
                return [dict(r) for r in cursor.fetchall()]
        finally:
            conn.close()

    @classmethod
    def get_thresholds(cls, report_id: str, db_path: Optional[Any] = None) -> List[Dict[str, Any]]:
        """Retrieves threshold performance records for a calibration report."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT threshold_id, calibration_report_id, threshold,
                           precision, recall, f1, specificity, accuracy, sample_count
                    FROM calibration_threshold_results
                    WHERE calibration_report_id = ?
                    ORDER BY threshold ASC
                """, (report_id,))
                return [dict(r) for r in cursor.fetchall()]
        finally:
            conn.close()


class ModelCalibrationService:
    """Service layer coordinating calibration execution, dataset version lookup, and persistence."""

    @classmethod
    def load_version_dataframe(cls, version_id: str, db_path: Optional[Any] = None) -> Optional[pd.DataFrame]:
        """Resolves and loads the DataFrame for a registered dataset version ID."""
        rec = DatasetVersionRegistry.get_version(version_id, db_path=db_path)
        if not rec:
            return None
        source_fn = rec.get("source_filename")
        candidates = [
            source_fn,
            os.path.join("data", os.path.basename(source_fn or "")),
            os.path.join("data", f"{version_id}.csv"),
            os.path.join("data", "synthetic_dataset.csv") if version_id == "DS-0001" else None
        ]
        for c in candidates:
            if c and os.path.exists(c):
                try:
                    return pd.read_csv(c)
                except Exception:
                    pass
        return None

    @classmethod
    def run_and_save_calibration(
        cls,
        reference_version_id: str,
        model_name: str,
        task_type: str,
        target_col: Optional[str] = None,
        multilabel_cols: Optional[List[str]] = None,
        benchmark_id: Optional[str] = None,
        experiment_id: Optional[str] = None,
        evaluation_version_id: Optional[str] = None,
        df_ref: Optional[pd.DataFrame] = None,
        df_eval: Optional[pd.DataFrame] = None,
        cv_folds: int = 5,
        random_seed: int = 42,
        n_bins: int = DEFAULT_CALIBRATION_BINS,
        run_method_comparison: bool = True,
        run_robustness_calibration: bool = False,
        robustness_scenario: str = "gaussian_noise",
        robustness_intensity: float = 0.25,
        db_path: Optional[Any] = None
    ) -> Dict[str, Any]:
        """
        Loads dataset version files, runs calibration benchmark, persists results, and returns report.
        """
        valid_tasks = {TASK_REGRESSION, TASK_BINARY, TASK_MULTICLASS, TASK_MULTILABEL}
        if task_type not in valid_tasks:
            raise ValueError(f"Unsupported task_type '{task_type}'.")
        if not 2 <= cv_folds <= 20:
            raise ValueError("cv_folds must be between 2 and 20.")
        if not 1 <= n_bins <= 100:
            raise ValueError("n_bins must be between 1 and 100.")
        if not 0.0 <= robustness_intensity <= 1.0:
            raise ValueError("robustness_intensity must be between 0 and 1.")

        reference_version = DatasetVersionRegistry.get_version(reference_version_id, db_path=db_path)
        if not reference_version:
            raise ValueError(f"Reference dataset version '{reference_version_id}' was not found.")
        model_metadata = ModelCandidateRegistry.get_model_metadata(task_type, model_name)
        if not model_metadata:
            raise ValueError(f"Model '{model_name}' is not registered for task '{task_type}'.")
        if target_col and task_type != TASK_MULTILABEL and df_ref is not None and target_col not in df_ref.columns:
            raise ValueError(f"Target column '{target_col}' was not found in the reference dataset.")
        if task_type == TASK_MULTILABEL and multilabel_cols and df_ref is not None:
            missing_labels = [column for column in multilabel_cols if column not in df_ref.columns]
            if missing_labels:
                raise ValueError(f"Multilabel target columns were not found: {missing_labels}")

        benchmark = None
        experiment = None
        if benchmark_id:
            benchmark = ModelBenchmarkRegistry.get_benchmark(benchmark_id, db_path=db_path)
            if not benchmark:
                raise ValueError(f"Model benchmark '{benchmark_id}' was not found.")
            if benchmark.get("task_type") != task_type:
                raise ValueError("Calibration task_type does not match the referenced benchmark.")
            if benchmark.get("reference_version_id") != reference_version_id:
                raise ValueError("Calibration reference version does not match the referenced benchmark.")
            if not any(
                candidate.get("model_name") == model_name
                for candidate in benchmark.get("candidate_models", [])
            ):
                raise ValueError(f"Model '{model_name}' was not evaluated in benchmark '{benchmark_id}'.")
        if experiment_id:
            experiment = ExperimentRegistry.get_experiment(experiment_id)
            if not experiment:
                raise ValueError(f"ML experiment '{experiment_id}' was not found.")

        # 1. Resolve Reference Dataset
        if df_ref is None or df_ref.empty:
            df_ref = cls.load_version_dataframe(reference_version_id, db_path=db_path)
            if df_ref is None:
                raise FileNotFoundError(f"Could not locate dataset CSV file for '{reference_version_id}'.")

        if target_col and task_type != TASK_MULTILABEL and target_col not in df_ref.columns:
            raise ValueError(f"Target column '{target_col}' was not found in the reference dataset.")
        if task_type == TASK_MULTILABEL and multilabel_cols:
            missing_labels = [column for column in multilabel_cols if column not in df_ref.columns]
            if missing_labels:
                raise ValueError(f"Multilabel target columns were not found: {missing_labels}")

        # 2. Resolve Evaluation Dataset (if provided)
        if (df_eval is None or df_eval.empty) and evaluation_version_id:
            df_eval = cls.load_version_dataframe(evaluation_version_id, db_path=db_path)
            if df_eval is None:
                raise FileNotFoundError(f"Could not locate dataset CSV file for '{evaluation_version_id}'.")

        # 3. Execute Calibration Benchmark
        report = CalibrationRunner.run_calibration(
            df_ref=df_ref,
            model_name=model_name,
            task_type=task_type,
            target_col=target_col,
            multilabel_cols=multilabel_cols,
            cv_folds=cv_folds,
            random_seed=random_seed,
            n_bins=n_bins,
            run_method_comparison=run_method_comparison,
            df_eval=df_eval,
            run_robustness_calibration=run_robustness_calibration,
            robustness_scenario=robustness_scenario,
            robustness_intensity=robustness_intensity
        )

        benchmark_candidate = next((
            candidate for candidate in (benchmark or {}).get("candidate_models", [])
            if candidate.get("model_name") == model_name
        ), None)
        report["benchmark_context"] = {
            "available": benchmark_candidate is not None,
            "benchmark_id": benchmark_id,
            "primary_metric": (benchmark or {}).get("primary_metric"),
            "primary_metric_mean": (benchmark_candidate or {}).get("primary_metric_mean"),
            "cv_stability_status": (benchmark_candidate or {}).get("cv_stability_status"),
            "robustness_score": (benchmark_candidate or {}).get("robustness_score"),
            "evidence_quality": (benchmark_candidate or {}).get("evidence_quality")
        }
        report["experiment_context"] = {
            "available": experiment is not None,
            "experiment_id": experiment_id,
            "title": (experiment or {}).get("title"),
            "task_type": (experiment or {}).get("task_type"),
            "target_column": (experiment or {}).get("target_column"),
            "champion_model": (experiment or {}).get("champion_model"),
            "primary_metric": (experiment or {}).get("primary_metric"),
            "champion_score": (experiment or {}).get("champion_score")
        }

        leakage_targets = multilabel_cols if task_type == TASK_MULTILABEL else [
            target_col or ("readiness_tier" if "readiness_tier" in df_ref.columns else df_ref.columns[-1])
        ]
        leakage_scans = {}
        for leakage_target in leakage_targets or []:
            try:
                leakage_scans[leakage_target] = DataLeakageDetector.scan_dataset(
                    df_ref,
                    target_col=leakage_target,
                    policy="warn"
                )
            except Exception as error:
                leakage_scans[leakage_target] = {
                    "available": False,
                    "error": str(error)
                }
        report["leakage_context"] = {
            "available": bool(leakage_scans) and all(
                result.get("available", True) for result in leakage_scans.values()
            ),
            "target_scans": leakage_scans
        }

        if evaluation_version_id:
            from src.services.drift_service import DriftRegistry
            from src.services.performance_monitoring_service import PerformanceRegistry

            matching_drift = next((item for item in DriftRegistry.list_reports(limit=500, db_path=db_path)
                                   if item.get("reference_version_id") == reference_version_id
                                   and item.get("current_version_id") == evaluation_version_id), None)
            matching_performance = next((item for item in PerformanceRegistry.list_reports(
                reference_version_id=reference_version_id,
                current_version_id=evaluation_version_id,
                limit=200,
                db_path=db_path
            ) if item.get("model_name") == model_name), None)
            report["drift_comparison"] = {
                "available": matching_drift is not None,
                "drift_score": matching_drift.get("drift_score") if matching_drift else None,
                "severity": matching_drift.get("severity") if matching_drift else None,
                "calibration_error_change": report.get("version_comparison", {}).get("delta_ece"),
                "interpretation": (
                    "Distributional drift and observed calibration error are reported separately; this comparison does not establish causation."
                    if matching_drift else "No existing drift report was found for this version pair."
                )
            }
            report["performance_comparison"] = {
                "available": matching_performance is not None,
                "reference_performance": matching_performance.get("reference_metric") if matching_performance else None,
                "current_performance": matching_performance.get("current_metric") if matching_performance else None,
                "performance_change": matching_performance.get("metric_delta") if matching_performance else None,
                "primary_metric": matching_performance.get("primary_metric") if matching_performance else None,
                "performance_status": matching_performance.get("performance_status") if matching_performance else None
            }

        if not report.get("success"):
            raise RuntimeError(report.get("error", "Calibration execution failed."))

        # 4. Attach metadata and save
        report["reference_version_id"] = reference_version_id
        report["evaluation_version_id"] = evaluation_version_id
        report["benchmark_id"] = benchmark_id

        report_id = ModelCalibrationRegistry.save_report(report, db_path=db_path)
        report["calibration_report_id"] = report_id

        return report
