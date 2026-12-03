"""
Phase 18: Selective Prediction Service & Registry.
Manages Prediction Risk, Selective Prediction & Abstention Intelligence benchmarks,
SQLite persistence in data/registry.db, provenance lineage tracking, and retrieval APIs.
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
from src.services.model_benchmark_service import ModelBenchmarkRegistry
from src.services.calibration_service import ModelCalibrationRegistry
from src.services.drift_service import DriftRegistry
from src.services.performance_monitoring_service import PerformanceRegistry
from src.services.robustness_service import RobustnessRegistry
from src.ml.selective_prediction.selective_runner import SelectiveRunner
from src.ml.selective_prediction.selective_schema import (
    SelectiveStatus, DEFAULT_COVERAGE_GRID, DEFAULT_CONFIDENCE_THRESHOLDS
)
from src.ml.benchmarking.benchmark_schema import (
    TASK_REGRESSION, TASK_BINARY, TASK_MULTICLASS, TASK_MULTILABEL
)
from src.ml.benchmarking.model_candidate_registry import ModelCandidateRegistry


class SelectivePredictionRegistry:
    """Manages SQLite persistence and retrieval of Selective Prediction reports in data/registry.db."""

    @classmethod
    def get_db_connection(cls, db_path: Optional[Any] = None) -> sqlite3.Connection:
        path = str(db_path or get_registry_db_path())
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        return conn

    @classmethod
    def init_db(cls, db_path: Optional[Any] = None) -> None:
        """Idempotently initializes all Phase 18 SQLite tables."""
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS selective_prediction_reports (
                        report_id TEXT PRIMARY KEY,
                        benchmark_id TEXT,
                        calibration_report_id TEXT,
                        reference_version_id TEXT NOT NULL,
                        evaluation_version_id TEXT,
                        model_name TEXT NOT NULL,
                        task_type TEXT NOT NULL,
                        target TEXT,
                        sample_size INTEGER NOT NULL,
                        aurc REAL,
                        normalized_aurc REAL,
                        full_coverage_risk REAL,
                        status TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        report_data TEXT NOT NULL
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_spr_report ON selective_prediction_reports(report_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_spr_ref ON selective_prediction_reports(reference_version_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_spr_model ON selective_prediction_reports(model_name)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_spr_created ON selective_prediction_reports(created_at)")

                conn.execute("""
                    CREATE TABLE IF NOT EXISTS selective_risk_coverage (
                        point_id TEXT PRIMARY KEY,
                        report_id TEXT NOT NULL,
                        coverage REAL NOT NULL,
                        accepted_count INTEGER NOT NULL,
                        rejected_count INTEGER NOT NULL,
                        abstention_rate REAL NOT NULL,
                        selective_risk REAL NOT NULL,
                        accuracy REAL,
                        precision REAL,
                        recall REAL,
                        f1 REAL,
                        FOREIGN KEY (report_id) REFERENCES selective_prediction_reports(report_id)
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_src_report ON selective_risk_coverage(report_id)")

                conn.execute("""
                    CREATE TABLE IF NOT EXISTS selective_threshold_results (
                        threshold_id TEXT PRIMARY KEY,
                        report_id TEXT NOT NULL,
                        confidence_threshold REAL NOT NULL,
                        coverage REAL,
                        abstention_rate REAL,
                        selective_risk REAL,
                        accuracy REAL,
                        precision REAL,
                        recall REAL,
                        f1 REAL,
                        accepted_count INTEGER,
                        support_status TEXT,
                        FOREIGN KEY (report_id) REFERENCES selective_prediction_reports(report_id)
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_str_report ON selective_threshold_results(report_id)")

                conn.execute("""
                    CREATE TABLE IF NOT EXISTS selective_class_results (
                        class_id TEXT PRIMARY KEY,
                        report_id TEXT NOT NULL,
                        class_name TEXT NOT NULL,
                        support INTEGER,
                        coverage REAL,
                        selective_risk REAL,
                        precision REAL,
                        recall REAL,
                        f1 REAL,
                        mean_confidence REAL,
                        risk_flag TEXT,
                        FOREIGN KEY (report_id) REFERENCES selective_prediction_reports(report_id)
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_scr_report ON selective_class_results(report_id)")

                conn.execute("""
                    CREATE TABLE IF NOT EXISTS selective_review_flags (
                        flag_id TEXT PRIMARY KEY,
                        report_id TEXT NOT NULL,
                        observation_id TEXT NOT NULL,
                        prediction TEXT NOT NULL,
                        confidence REAL NOT NULL,
                        risk_reason TEXT NOT NULL,
                        priority INTEGER,
                        recommended_review_reason TEXT,
                        FOREIGN KEY (report_id) REFERENCES selective_prediction_reports(report_id)
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_srf_report ON selective_review_flags(report_id)")
        finally:
            conn.close()

    @classmethod
    def _generate_report_id(cls, db_path: Optional[Any] = None) -> str:
        """Generates sequential SR-XXXX identifier."""
        conn = cls.get_db_connection(db_path)
        with conn:
            cursor = conn.cursor()
            cursor.execute("SELECT report_id FROM selective_prediction_reports ORDER BY report_id DESC LIMIT 1")
            row = cursor.fetchone()
            if not row:
                return "SR-0001"
            last_id = row["report_id"]
            try:
                num = int(last_id.split("-")[1])
                return f"SR-{num + 1:04d}"
            except Exception:
                return f"SR-{datetime.utcnow().strftime('%Y%m%d%H%M%S')}"

    @classmethod
    def _safe_json_dumps(cls, data: Any) -> str:
        """JSON serializer safely converting numpy scalars, booleans, and arrays."""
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
        """Persists a complete selective prediction report and associated tables."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)

        report_id = report.get("report_id") or cls._generate_report_id(db_path)
        report["report_id"] = report_id
        created_at = report.get("created_at") or datetime.now().isoformat()
        report["created_at"] = created_at

        try:
            with conn:
                conn.execute("""
                    INSERT INTO selective_prediction_reports (
                        report_id, benchmark_id, calibration_report_id, reference_version_id,
                        evaluation_version_id, model_name, task_type, target, sample_size,
                        aurc, normalized_aurc, full_coverage_risk, status, created_at, report_data
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    report_id,
                    report.get("benchmark_id"),
                    report.get("calibration_report_id"),
                    report["reference_version_id"],
                    report.get("evaluation_version_id"),
                    report["model_name"],
                    report["task_type"],
                    report.get("target"),
                    report.get("sample_size", 0),
                    report.get("aurc"),
                    report.get("normalized_aurc"),
                    report.get("full_coverage_risk"),
                    report.get("status", SelectiveStatus.READY.value),
                    created_at,
                    cls._safe_json_dumps(report)
                ))

                # 1. Persist risk coverage curve points
                rc_curve = report.get("risk_coverage_curve", [])
                for pt in rc_curve:
                    cov_val = pt.get("coverage", 0.0)
                    point_id = f"{report_id}_RC_{int(round(cov_val * 100))}"
                    conn.execute("""
                        INSERT INTO selective_risk_coverage (
                            point_id, report_id, coverage, accepted_count, rejected_count,
                            abstention_rate, selective_risk, accuracy, precision, recall, f1
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        point_id,
                        report_id,
                        cov_val,
                        pt.get("accepted_count", 0),
                        pt.get("rejected_count", 0),
                        pt.get("abstention_rate", 0.0),
                        pt.get("selective_risk", 0.0),
                        pt.get("accuracy"),
                        pt.get("precision"),
                        pt.get("recall"),
                        pt.get("f1")
                    ))

                # 2. Persist threshold results
                thresh_list = report.get("threshold_sweep", [])
                for t_item in thresh_list:
                    tau = t_item.get("confidence_threshold", 0.50)
                    thresh_id = f"{report_id}_T_{int(round(tau * 100))}"
                    conn.execute("""
                        INSERT INTO selective_threshold_results (
                            threshold_id, report_id, confidence_threshold, coverage,
                            abstention_rate, selective_risk, accuracy, precision, recall, f1,
                            accepted_count, support_status
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        thresh_id,
                        report_id,
                        tau,
                        t_item.get("coverage"),
                        t_item.get("abstention_rate"),
                        t_item.get("selective_risk"),
                        t_item.get("accuracy"),
                        t_item.get("precision"),
                        t_item.get("recall"),
                        t_item.get("f1"),
                        t_item.get("accepted_count", 0),
                        t_item.get("support_status", "READY")
                    ))

                # 3. Persist class selective results
                class_metrics = report.get("class_selective_metrics", [])
                for c_item in class_metrics:
                    c_name = c_item.get("class_name", "unknown")
                    c_idx = c_item.get("class_index", 0)
                    class_id = f"{report_id}_CLS_{c_idx}"
                    conn.execute("""
                        INSERT INTO selective_class_results (
                            class_id, report_id, class_name, support, coverage,
                            selective_risk, precision, recall, f1, mean_confidence, risk_flag
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        class_id,
                        report_id,
                        c_name,
                        c_item.get("support"),
                        c_item.get("coverage"),
                        c_item.get("selective_risk"),
                        c_item.get("precision"),
                        c_item.get("recall"),
                        c_item.get("f1"),
                        c_item.get("mean_confidence"),
                        c_item.get("risk_flag")
                    ))

                # 4. Persist review queue flags (top 50)
                review_queue = report.get("review_queue", [])
                for q_idx, r_item in enumerate(review_queue):
                    flag_id = f"{report_id}_REV_{q_idx + 1}"
                    conn.execute("""
                        INSERT INTO selective_review_flags (
                            flag_id, report_id, observation_id, prediction, confidence,
                            risk_reason, priority, recommended_review_reason
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        flag_id,
                        report_id,
                        r_item.get("observation_id", f"OBS-{q_idx+1}"),
                        str(r_item.get("prediction", "")),
                        r_item.get("confidence", 0.0),
                        r_item.get("risk_reason", ""),
                        r_item.get("priority", 0),
                        r_item.get("recommended_review_reason", "")
                    ))
        finally:
            conn.close()

        # Provenance Lineage tracking
        DatasetVersionRegistry.add_lineage_link(
            source_type="dataset_version",
            source_id=report["reference_version_id"],
            relationship="SELECTIVE_EVALUATED_ON",
            target_type="selective_prediction",
            target_id=report_id,
            db_path=db_path
        )
        if report.get("evaluation_version_id"):
            DatasetVersionRegistry.add_lineage_link(
                source_type="dataset_version",
                source_id=report["evaluation_version_id"],
                relationship="SELECTIVE_CROSS_VERSION_EVALUATED_ON",
                target_type="selective_prediction",
                target_id=report_id,
                db_path=db_path
            )
        if report.get("calibration_report_id"):
            DatasetVersionRegistry.add_lineage_link(
                source_type="model_calibration",
                source_id=report["calibration_report_id"],
                relationship="SELECTIVE_CALIBRATION_BASED_ON",
                target_type="selective_prediction",
                target_id=report_id,
                db_path=db_path
            )
        if report.get("benchmark_id"):
            DatasetVersionRegistry.add_lineage_link(
                source_type="model_benchmark",
                source_id=report["benchmark_id"],
                relationship="SELECTIVE_BENCHMARK_BASED_ON",
                target_type="selective_prediction",
                target_id=report_id,
                db_path=db_path
            )

        return report_id

    @classmethod
    def get_report(cls, report_id: str, db_path: Optional[Any] = None) -> Optional[Dict[str, Any]]:
        """Retrieves complete selective prediction report by ID."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                cursor = conn.cursor()
                cursor.execute("SELECT report_data FROM selective_prediction_reports WHERE report_id = ?", (report_id,))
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
        db_path: Optional[Any] = None
    ) -> List[Dict[str, Any]]:
        """Lists historical selective prediction reports with optional filtering."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        query = """
            SELECT report_id, benchmark_id, calibration_report_id, reference_version_id,
                   evaluation_version_id, model_name, task_type, target, sample_size,
                   aurc, normalized_aurc, full_coverage_risk, status, created_at
            FROM selective_prediction_reports
            WHERE 1=1
        """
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
            query += " AND status = ?"
            params.append(status)

        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)

        try:
            with conn:
                cursor = conn.cursor()
                cursor.execute(query, tuple(params))
                return [dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()

    @classmethod
    def get_risk_coverage(cls, report_id: str, db_path: Optional[Any] = None) -> List[Dict[str, Any]]:
        """Retrieves risk-coverage curve points for a report."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT coverage, accepted_count, rejected_count, abstention_rate,
                           selective_risk, accuracy, precision, recall, f1
                    FROM selective_risk_coverage
                    WHERE report_id = ?
                    ORDER BY coverage ASC
                """, (report_id,))
                return [dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()

    @classmethod
    def get_thresholds(cls, report_id: str, db_path: Optional[Any] = None) -> List[Dict[str, Any]]:
        """Retrieves threshold sweep results for a report."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT confidence_threshold, coverage, abstention_rate, selective_risk,
                           accuracy, precision, recall, f1, accepted_count, support_status
                    FROM selective_threshold_results
                    WHERE report_id = ?
                    ORDER BY confidence_threshold ASC
                """, (report_id,))
                return [dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()

    @classmethod
    def get_class_results(cls, report_id: str, db_path: Optional[Any] = None) -> List[Dict[str, Any]]:
        """Retrieves class-specific selective results for a report."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT class_name, support, coverage, selective_risk,
                           precision, recall, f1, mean_confidence, risk_flag
                    FROM selective_class_results
                    WHERE report_id = ?
                """, (report_id,))
                return [dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()

    @classmethod
    def get_review_flags(cls, report_id: str, db_path: Optional[Any] = None) -> List[Dict[str, Any]]:
        """Retrieves human review queue entries for a report."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT observation_id, prediction, confidence, risk_reason,
                           priority, recommended_review_reason
                    FROM selective_review_flags
                    WHERE report_id = ?
                    ORDER BY priority DESC, confidence ASC
                """, (report_id,))
                return [dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()


class SelectivePredictionService:
    """Service layer coordinating selective prediction benchmarks, cross-phase linkages, and persistence."""

    @classmethod
    def load_version_dataframe(cls, version_id: str, db_path: Optional[Any] = None) -> Optional[pd.DataFrame]:
        """Resolves dataset version and loads its CSV data."""
        version = DatasetVersionRegistry.get_version(version_id, db_path=db_path)
        if not version:
            return None
        file_path = version.get("storage_path") or version.get("file_path")
        if file_path and os.path.exists(file_path):
            return pd.read_csv(file_path)
        data_dir_file = os.path.join("data", f"{version_id}.csv")
        if os.path.exists(data_dir_file):
            return pd.read_csv(data_dir_file)
        return None

    @classmethod
    def run_and_save_selective_evaluation(
        cls,
        reference_version_id: str,
        model_name: str,
        task_type: str,
        target_col: Optional[str] = None,
        multilabel_cols: Optional[List[str]] = None,
        benchmark_id: Optional[str] = None,
        calibration_report_id: Optional[str] = None,
        evaluation_version_id: Optional[str] = None,
        df_ref: Optional[pd.DataFrame] = None,
        df_eval: Optional[pd.DataFrame] = None,
        cv_folds: int = 5,
        random_seed: int = 42,
        run_method_comparison: bool = False,
        run_robustness: bool = False,
        robustness_scenario: str = "gaussian_noise",
        robustness_intensity: float = 0.25,
        db_path: Optional[Any] = None
    ) -> Dict[str, Any]:
        """
        Coordinates full selective prediction pipeline:
        Resolves datasets, attaches Phase 12-17 context, runs evaluation, and persists report.
        """
        valid_tasks = {TASK_REGRESSION, TASK_BINARY, TASK_MULTICLASS, TASK_MULTILABEL}
        if task_type not in valid_tasks:
            raise ValueError(f"Unsupported task_type '{task_type}'.")
        if not 2 <= cv_folds <= 20:
            raise ValueError("cv_folds must be between 2 and 20.")

        # Resolve reference dataset
        if df_ref is None or df_ref.empty:
            df_ref = cls.load_version_dataframe(reference_version_id, db_path=db_path)
            if df_ref is None:
                raise FileNotFoundError(f"Could not locate dataset CSV file for '{reference_version_id}'.")

        # Resolve evaluation dataset if specified
        if (df_eval is None or df_eval.empty) and evaluation_version_id:
            df_eval = cls.load_version_dataframe(evaluation_version_id, db_path=db_path)
            if df_eval is None:
                raise FileNotFoundError(f"Could not locate evaluation dataset CSV file for '{evaluation_version_id}'.")

        # Cross-reference Phase 17 Calibration if provided
        calibration_context = None
        if calibration_report_id:
            cal_rep = ModelCalibrationRegistry.get_report(calibration_report_id, db_path=db_path)
            if cal_rep:
                calibration_context = {
                    "calibration_report_id": calibration_report_id,
                    "ece": cal_rep.get("ece"),
                    "brier_score": cal_rep.get("brier_score"),
                    "calibration_status": cal_rep.get("calibration_status")
                }

        # Cross-reference Phase 16 Benchmark if provided
        benchmark_context = None
        if benchmark_id:
            bm = ModelBenchmarkRegistry.get_benchmark(benchmark_id, db_path=db_path)
            if bm:
                cand = next((c for c in bm.get("candidate_models", []) if c.get("model_name") == model_name), None)
                if cand:
                    benchmark_context = {
                        "benchmark_id": benchmark_id,
                        "primary_score": cand.get("primary_score"),
                        "cv_stability_score": cand.get("cv_stability_score"),
                        "robustness_score": cand.get("robustness_score")
                    }

        # Cross-reference Phase 13 Drift if comparing versions
        drift_context = None
        if evaluation_version_id:
            try:
                drift_list = DriftRegistry.list_reports(
                    reference_version_id=reference_version_id,
                    current_version_id=evaluation_version_id,
                    limit=1,
                    db_path=db_path
                )
                if drift_list:
                    d_rep = DriftRegistry.get_report(drift_list[0]["report_id"], db_path=db_path)
                    if d_rep:
                        drift_context = {
                            "drift_report_id": drift_list[0]["report_id"],
                            "overall_drift_score": d_rep.get("overall_drift_score"),
                            "drift_level": d_rep.get("drift_level")
                        }
            except Exception:
                drift_context = None

        # Execute Selective Runner
        report = SelectiveRunner.run_selective_evaluation(
            df_ref=df_ref,
            model_name=model_name,
            task_type=task_type,
            target_col=target_col,
            multilabel_cols=multilabel_cols,
            cv_folds=cv_folds,
            random_seed=random_seed,
            df_eval=df_eval,
            run_method_comparison=run_method_comparison,
            run_robustness=run_robustness,
            robustness_scenario=robustness_scenario,
            robustness_intensity=robustness_intensity
        )

        # Attach linkage references
        report["reference_version_id"] = reference_version_id
        report["evaluation_version_id"] = evaluation_version_id
        report["benchmark_id"] = benchmark_id
        report["calibration_report_id"] = calibration_report_id
        report["calibration_context"] = calibration_context
        report["benchmark_context"] = benchmark_context
        report["drift_context"] = drift_context

        # Persist report if execution was completed
        if report.get("success", False) or report.get("status") in [
            SelectiveStatus.READY.value,
            SelectiveStatus.INSUFFICIENT_EVIDENCE.value,
            SelectiveStatus.PROBABILITY_UNAVAILABLE.value,
            SelectiveStatus.SELECTIVE_PREDICTION_NOT_APPLICABLE.value
        ]:
            report_id = SelectivePredictionRegistry.save_report(report, db_path=db_path)
            report["report_id"] = report_id

        return report
