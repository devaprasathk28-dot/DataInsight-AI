"""
Phase 14: Performance Monitoring Service & Registry.
Manages empirical model performance comparison, SQLite persistence in data/registry.db,
and provenance lineage tracking.
"""

import sqlite3
import json
import os
from datetime import datetime
from typing import Optional, Dict, List, Any
import pandas as pd

from src.core.paths import REGISTRY_DB_FILE, get_registry_db_path
from src.services.dataset_version_service import DatasetVersionRegistry
from src.services.drift_service import DriftService, DriftRegistry
from src.ml.experiments.experiment_registry import ExperimentRegistry
from src.ml.monitoring.monitoring_schema import (
    PerformanceStatus, ImpactLevel, PRIMARY_METRICS_BY_TASK,
    MANDATORY_MONITORING_LIMITATIONS
)
from src.ml.monitoring.monitoring_evaluator import MonitoringEvaluator
from src.ml.monitoring.monitoring_bootstrap import MonitoringBootstrap
from src.ml.monitoring.impact_analyzer import ImpactAnalyzer
from src.ml.monitoring.model_evaluator_bridge import ModelEvaluatorBridge


class PerformanceRegistry:
    """Manages persistence and retrieval of Performance Monitoring Reports in SQLite data/registry.db."""

    @classmethod
    def get_db_connection(cls, db_path: Optional[Any] = None) -> sqlite3.Connection:
        path = str(db_path or get_registry_db_path())
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        return conn

    @classmethod
    def init_db(cls, db_path: Optional[Any] = None) -> None:
        """Idempotently initializes the performance_reports table and indexes."""
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS performance_reports (
                        report_id TEXT PRIMARY KEY,
                        reference_version_id TEXT NOT NULL,
                        current_version_id TEXT NOT NULL,
                        experiment_id TEXT,
                        drift_report_id TEXT,
                        model_name TEXT NOT NULL,
                        task_type TEXT NOT NULL,
                        primary_metric TEXT NOT NULL,
                        reference_metric REAL NOT NULL,
                        current_metric REAL NOT NULL,
                        metric_delta REAL NOT NULL,
                        relative_delta_pct REAL NOT NULL,
                        performance_status TEXT NOT NULL,
                        impact_score REAL NOT NULL,
                        impact_level TEXT NOT NULL,
                        robustness_indicator REAL,
                        drift_score REAL,
                        drift_severity TEXT,
                        created_at TEXT NOT NULL,
                        report_data TEXT NOT NULL,
                        FOREIGN KEY (reference_version_id) REFERENCES dataset_versions(version_id),
                        FOREIGN KEY (current_version_id) REFERENCES dataset_versions(version_id)
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_pm_report ON performance_reports(report_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_pm_ref ON performance_reports(reference_version_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_pm_cur ON performance_reports(current_version_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_pm_exp ON performance_reports(experiment_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_pm_created ON performance_reports(created_at)")
        finally:
            conn.close()

    @classmethod
    def _generate_next_report_id(cls, conn: sqlite3.Connection) -> str:
        """Generates sequential report ID (e.g. PM-0001)."""
        cursor = conn.cursor()
        cursor.execute("SELECT report_id FROM performance_reports ORDER BY rowid DESC LIMIT 100")
        rows = cursor.fetchall()
        max_id = 0
        for row in rows:
            r_id = row["report_id"]
            if r_id and r_id.startswith("PM-"):
                try:
                    num = int(r_id.split("-")[1])
                    if num > max_id:
                        max_id = num
                except (ValueError, IndexError):
                    pass
        return f"PM-{max_id + 1:04d}"

    @classmethod
    def save_report(cls, report_data: Dict[str, Any], db_path: Optional[Any] = None) -> Dict[str, Any]:
        """Persists a complete PerformanceMonitoringReport into SQLite and links provenance lineage."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)

        with conn:
            report_id = report_data.get("report_id")
            if not report_id or report_id == "PM-0000":
                report_id = cls._generate_next_report_id(conn)
            created_at = report_data.get("created_at") or datetime.now().isoformat()
            report_data["report_id"] = report_id
            report_data["created_at"] = created_at

            conn.execute("""
                INSERT INTO performance_reports (
                    report_id, reference_version_id, current_version_id, experiment_id,
                    drift_report_id, model_name, task_type, primary_metric,
                    reference_metric, current_metric, metric_delta, relative_delta_pct,
                    performance_status, impact_score, impact_level, robustness_indicator,
                    drift_score, drift_severity, created_at, report_data
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                report_id,
                report_data.get("reference_version_id", "REF"),
                report_data.get("current_version_id", "CUR"),
                report_data.get("experiment_id"),
                report_data.get("drift_report_id"),
                str(report_data.get("model_name", "Unknown")),
                str(report_data.get("task_type", "unknown")),
                str(report_data.get("primary_metric", "Unknown")),
                float(report_data.get("reference_metric", 0.0)),
                float(report_data.get("current_metric", 0.0)),
                float(report_data.get("metric_delta", 0.0)),
                float(report_data.get("relative_delta_pct", 0.0)),
                str(report_data.get("performance_status", "STABLE")),
                float(report_data.get("impact_score", 0.0)),
                str(report_data.get("impact_level", "NO_EVIDENCE")),
                float(report_data.get("robustness_indicator", 50.0)),
                float(report_data.get("drift_score", 0.0)),
                str(report_data.get("drift_severity", "LOW")),
                created_at,
                json.dumps(report_data)
            ))

            # Record provenance lineage links
            ref_id = report_data.get("reference_version_id")
            cur_id = report_data.get("current_version_id")
            exp_id = report_data.get("experiment_id")

            if ref_id and ref_id.startswith("DS-"):
                conn.execute("""
                    INSERT INTO lineage_links (source_type, source_id, relationship, target_type, target_id, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, ("dataset_version", ref_id, "EVALUATED_PERFORMANCE", "performance_report", report_id, created_at))

            if cur_id and cur_id.startswith("DS-") and cur_id != ref_id:
                conn.execute("""
                    INSERT INTO lineage_links (source_type, source_id, relationship, target_type, target_id, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, ("dataset_version", cur_id, "EVALUATED_PERFORMANCE", "performance_report", report_id, created_at))

            if exp_id and exp_id.startswith("EXP-"):
                conn.execute("""
                    INSERT INTO lineage_links (source_type, source_id, relationship, target_type, target_id, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, ("experiment", exp_id, "MONITORED_IN_PERFORMANCE", "performance_report", report_id, created_at))

        conn.close()
        return cls.get_report(report_id, db_path=db_path)

    @classmethod
    def get_report(cls, report_id: str, db_path: Optional[Any] = None) -> Optional[Dict[str, Any]]:
        """Retrieves and deserializes a single performance monitoring report by its report_id."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM performance_reports WHERE report_id = ?", (report_id,))
            row = cursor.fetchone()
            if not row:
                return None
            report = json.loads(row["report_data"])
            return report
        finally:
            conn.close()

    @classmethod
    def list_reports(
        cls,
        reference_version_id: Optional[str] = None,
        current_version_id: Optional[str] = None,
        experiment_id: Optional[str] = None,
        impact_level: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
        db_path: Optional[Any] = None
    ) -> List[Dict[str, Any]]:
        """Lists registered performance monitoring reports with optional filtering."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            cursor = conn.cursor()

            query = """
                SELECT report_id, reference_version_id, current_version_id, experiment_id,
                       drift_report_id, model_name, task_type, primary_metric,
                       reference_metric, current_metric, metric_delta, relative_delta_pct,
                       performance_status, impact_score, impact_level, robustness_indicator,
                       drift_score, drift_severity, created_at
                FROM performance_reports
                WHERE 1=1
            """
            params: List[Any] = []
            if reference_version_id:
                query += " AND reference_version_id = ?"
                params.append(reference_version_id)
            if current_version_id:
                query += " AND current_version_id = ?"
                params.append(current_version_id)
            if experiment_id:
                query += " AND experiment_id = ?"
                params.append(experiment_id)
            if impact_level:
                query += " AND impact_level = ?"
                params.append(impact_level)

            query += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
            params.extend([limit, offset])

            cursor.execute(query, tuple(params))
            rows = cursor.fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()


class PerformanceMonitoringService:
    """High-level service orchestrating model performance shift evaluation across dataset versions."""

    @classmethod
    def run_performance_monitoring(
        cls,
        df_ref: pd.DataFrame,
        df_cur: pd.DataFrame,
        reference_version_id: str = "REF",
        current_version_id: str = "CUR",
        experiment_id: Optional[str] = None,
        model_name: Optional[str] = None,
        target_column: Optional[str] = None,
        task_type: Optional[str] = None,
        n_bootstrap: int = 1000,
        confidence_level: float = 0.95,
        random_seed: int = 42,
        persist: bool = True,
        db_path: Optional[Any] = None
    ) -> Dict[str, Any]:
        """
        Runs empirical model performance comparison on Reference vs Current DataFrames.
        Joins with Phase 13 Drift Analysis to generate an Impact Assessment.
        """
        # 1. Resolve Experiment / Model configuration
        exp_record = None
        if experiment_id:
            exp_record = ExperimentRegistry.get_experiment(experiment_id)

        target = target_column
        task = task_type
        m_name = model_name

        if exp_record:
            target = target or exp_record.get("target_column")
            task = task or exp_record.get("task_type")
            m_name = m_name or exp_record.get("champion_model")

        # Fallbacks if unspecified
        if not task:
            # Auto-detect or default to binary
            task = "binary" if "target" in df_ref.columns else "regression"
        if not target:
            target = df_ref.columns[-1]
        if not m_name:
            m_name = "Random Forest"

        primary_metric = PRIMARY_METRICS_BY_TASK.get(task, "Score")

        # 2. Compatibility Verification
        is_compat, reason = ModelEvaluatorBridge.validate_compatibility(
            task_type_ref=task,
            task_type_cur=task,
            target_col=target,
            df_ref=df_ref,
            df_cur=df_cur
        )

        if not is_compat:
            incompat_report = {
                "report_id": "INCOMPATIBLE_COMPARISON",
                "status": "INCOMPATIBLE_COMPARISON",
                "error_reason": reason,
                "reference_version_id": reference_version_id,
                "current_version_id": current_version_id,
                "experiment_id": experiment_id,
                "model_name": m_name,
                "task_type": task,
                "target_column": target,
                "recommendations": [{
                    "priority": "P1",
                    "category": "COMPATIBILITY",
                    "recommendation": f"Resolve dataset schema/target incompatibility before monitoring: {reason}"
                }],
                "statistical_limitations": MANDATORY_MONITORING_LIMITATIONS
            }
            return incompat_report

        # 3. Retrieve or compute Phase 13 Drift Analysis
        drift_report = None
        # Check if there is an existing drift report in SQLite
        if reference_version_id and current_version_id:
            drift_reports = DriftRegistry.list_reports(limit=10, db_path=db_path)
            for dr in drift_reports:
                if dr.get("reference_version_id") == reference_version_id and dr.get("current_version_id") == current_version_id:
                    drift_report = DriftRegistry.get_report(dr["report_id"], db_path=db_path)
                    break

        if not drift_report:
            # Compute on the fly
            drift_report = DriftService.run_drift_analysis(
                df_ref=df_ref,
                df_cur=df_cur,
                reference_version_id=reference_version_id,
                current_version_id=current_version_id,
                target_column=target,
                persist=persist,
                db_path=db_path
            )

        drift_score = float(drift_report.get("drift_score", 0.0))
        drift_severity = str(drift_report.get("severity", "LOW"))
        drift_report_id = drift_report.get("report_id")
        target_drift_detected = bool(drift_report.get("target_drift", {}).get("drift_detected", False))
        top_drifted = drift_report.get("top_drifted_features", [])

        # 4. Execute Model Evaluation on Reference Test Split and Current Data
        eval_result = ModelEvaluatorBridge.evaluate_model_shift(
            df_ref=df_ref,
            df_cur=df_cur,
            task_type=task,
            target_col=target,
            model_name=m_name,
            random_seed=random_seed
        )

        metrics_ref = eval_result["metrics_reference"]
        metrics_cur = eval_result["metrics_current"]
        primary_metric = eval_result["primary_metric"]
        feature_importances = eval_result["feature_importances"]

        ref_metric_val = float(metrics_ref.get(primary_metric, 0.0))
        cur_metric_val = float(metrics_cur.get(primary_metric, 0.0))

        # 5. Compare Metrics with Directionality
        comparison_res = MonitoringEvaluator.compare_metrics(
            metrics_ref=metrics_ref,
            metrics_cur=metrics_cur,
            primary_metric_key=primary_metric
        )
        perf_status = comparison_res["overall_status"]
        metric_comparisons = comparison_res["metric_comparisons"]

        # Extract primary metric delta
        prim_delta = 0.0
        prim_rel_pct = 0.0
        for mc in metric_comparisons:
            if mc["is_primary"]:
                prim_delta = mc["delta"]
                prim_rel_pct = mc["relative_delta_pct"]
                break

        # 6. Estimate Uncertainty via Bootstrap for Primary Metric
        uncertainty = MonitoringBootstrap.estimate_uncertainty(
            task_type=task,
            metric_name=primary_metric,
            y_ref_true=eval_result["y_ref_true"],
            y_ref_pred=eval_result["y_ref_pred"],
            y_cur_true=eval_result["y_cur_true"],
            y_cur_pred=eval_result["y_cur_pred"],
            n_bootstrap=n_bootstrap,
            confidence_level=confidence_level,
            random_seed=random_seed
        )

        # Attach confidence interval into the primary metric comparison item
        for mc in metric_comparisons:
            if mc["is_primary"]:
                mc["confidence_interval"] = uncertainty.get("confidence_interval")
                mc["is_significant"] = uncertainty.get("is_significant", False)

        # 7. Synthesize Empirical Impact Assessment
        impact = ImpactAnalyzer.compute_impact(
            task_type=task,
            primary_metric=primary_metric,
            reference_metric=ref_metric_val,
            current_metric=cur_metric_val,
            metric_delta=prim_delta,
            relative_delta_pct=prim_rel_pct,
            performance_status=perf_status,
            drift_score=drift_score,
            drift_severity=drift_severity,
            target_drift_detected=target_drift_detected,
            top_drifted_features=top_drifted,
            model_feature_importances=feature_importances,
            uncertainty_info=uncertainty,
            sample_count_cur=len(df_cur)
        )

        # 8. Assemble Full Report
        report: Dict[str, Any] = {
            "report_id": "PM-0000",
            "reference_version_id": reference_version_id,
            "current_version_id": current_version_id,
            "experiment_id": experiment_id,
            "drift_report_id": drift_report_id,
            "model_name": m_name,
            "task_type": task,
            "target_column": target,
            "primary_metric": primary_metric,
            "reference_metric": ref_metric_val,
            "current_metric": cur_metric_val,
            "metric_delta": prim_delta,
            "relative_delta_pct": prim_rel_pct,
            "performance_status": perf_status,
            "impact_score": impact["impact_score"],
            "impact_level": impact["impact_level"],
            "robustness_indicator": impact["empirical_robustness_indicator"],
            "drift_score": drift_score,
            "drift_severity": drift_severity,
            "summary": impact["summary"],
            "metrics_reference": metrics_ref,
            "metrics_current": metrics_cur,
            "metric_comparisons": metric_comparisons,
            "class_comparisons": comparison_res.get("class_comparisons", {}),
            "label_comparisons": comparison_res.get("label_comparisons", {}),
            "uncertainty": uncertainty,
            "component_scores": impact["component_scores"],
            "feature_overlap": impact["feature_overlap"],
            "recommendations": impact["recommendations"],
            "statistical_limitations": MANDATORY_MONITORING_LIMITATIONS,
            "sample_counts": eval_result["sample_counts"],
            "created_at": datetime.now().isoformat()
        }

        # 9. Persist to Registry if requested
        if persist:
            saved = PerformanceRegistry.save_report(report, db_path=db_path)
            return saved

        return report
