"""
Phase 13: Drift Service & Registry.
Manages drift analysis execution, persistence in SQLite data/registry.db,
and lineage tracking.
"""

import sqlite3
import json
from datetime import datetime
from typing import Optional, Dict, List, Any
import pandas as pd

from src.core.paths import REGISTRY_DB_FILE, get_registry_db_path
from src.services.dataset_version_service import DatasetVersionRegistry
from src.ml.drift.drift_detector import DriftDetector
from src.ml.drift.drift_aggregator import DriftAggregator


class DriftRegistry:
    """Manages persistence and retrieval of Drift Reports in SQLite data/registry.db."""

    @classmethod
    def get_db_connection(cls, db_path: Optional[Any] = None) -> sqlite3.Connection:
        path = str(db_path or get_registry_db_path())
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        return conn

    @classmethod
    def init_db(cls, db_path: Optional[Any] = None) -> None:
        """Idempotently initializes the drift_reports table and indexes."""
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS drift_reports (
                        report_id TEXT PRIMARY KEY,
                        reference_version_id TEXT NOT NULL,
                        current_version_id TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        drift_score REAL NOT NULL,
                        severity TEXT NOT NULL,
                        alert_level TEXT NOT NULL,
                        summary TEXT,
                        schema_drift_json TEXT,
                        feature_results_json TEXT,
                        target_drift_json TEXT,
                        quality_change_json TEXT,
                        risk_change_json TEXT,
                        recommendations_json TEXT,
                        metadata_json TEXT
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_dr_report ON drift_reports(report_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_dr_ref ON drift_reports(reference_version_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_dr_cur ON drift_reports(current_version_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_dr_created ON drift_reports(created_at)")
        finally:
            conn.close()

    @classmethod
    def _generate_next_report_id(cls, conn: sqlite3.Connection) -> str:
        """Generates the next sequential human-readable drift report ID (e.g. DRIFT-0001)."""
        cursor = conn.cursor()
        cursor.execute("SELECT report_id FROM drift_reports ORDER BY rowid DESC LIMIT 100")
        rows = cursor.fetchall()
        max_id = 0
        for row in rows:
            r_id = row["report_id"]
            if r_id and r_id.startswith("DRIFT-"):
                try:
                    num = int(r_id.split("-")[1])
                    if num > max_id:
                        max_id = num
                except (ValueError, IndexError):
                    pass
        return f"DRIFT-{max_id + 1:04d}"

    @classmethod
    def save_report(cls, report_data: Dict[str, Any], db_path: Optional[Any] = None) -> Dict[str, Any]:
        """Persists a complete DriftReport into SQLite and links provenance lineage."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)

        with conn:
            report_id = report_data.get("report_id") or cls._generate_next_report_id(conn)
            created_at = report_data.get("created_at") or datetime.now().isoformat()

            metadata = dict(report_data.get("metadata", {}))
            for k in ["component_scores", "statistics", "top_drifted_features", "weights_used", "statistical_limitations"]:
                if k in report_data:
                    metadata[k] = report_data[k]

            conn.execute("""
                INSERT INTO drift_reports (
                    report_id, reference_version_id, current_version_id, created_at,
                    drift_score, severity, alert_level, summary,
                    schema_drift_json, feature_results_json, target_drift_json,
                    quality_change_json, risk_change_json, recommendations_json, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                report_id,
                report_data.get("reference_version_id", "REF"),
                report_data.get("current_version_id", "CUR"),
                created_at,
                float(report_data.get("drift_score", 0.0)),
                str(report_data.get("severity", "LOW")),
                str(report_data.get("alert_level", "NO_ALERT")),
                str(report_data.get("summary", "")),
                json.dumps(report_data.get("schema_drift", {})),
                json.dumps(report_data.get("feature_results", [])),
                json.dumps(report_data.get("target_drift", {})),
                json.dumps(report_data.get("quality_change", {})),
                json.dumps(report_data.get("risk_change", {})),
                json.dumps(report_data.get("recommendations", [])),
                json.dumps(metadata)
            ))

            # Record provenance lineage links for both reference and current
            ref_id = report_data.get("reference_version_id")
            cur_id = report_data.get("current_version_id")
            if ref_id and ref_id.startswith("DS-"):
                conn.execute("""
                    INSERT INTO lineage_links (source_type, source_id, relationship, target_type, target_id, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, ("dataset_version", ref_id, "ANALYZED_DRIFT", "drift_report", report_id, created_at))

            if cur_id and cur_id.startswith("DS-") and cur_id != ref_id:
                conn.execute("""
                    INSERT INTO lineage_links (source_type, source_id, relationship, target_type, target_id, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, ("dataset_version", cur_id, "ANALYZED_DRIFT", "drift_report", report_id, created_at))

        conn.close()
        return cls.get_report(report_id, db_path=db_path)

    @classmethod
    def get_report(cls, report_id: str, db_path: Optional[Any] = None) -> Optional[Dict[str, Any]]:
        """Retrieves and deserializes a single drift report by its report_id."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM drift_reports WHERE report_id = ?", (report_id,))
            row = cursor.fetchone()
            return cls._row_to_dict(row) if row else None
        finally:
            conn.close()

    @classmethod
    def list_reports(cls, limit: int = 100, offset: int = 0, db_path: Optional[Any] = None) -> List[Dict[str, Any]]:
        """Lists registered drift reports sorted by creation timestamp descending."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT report_id, reference_version_id, current_version_id, created_at,
                       drift_score, severity, alert_level, summary
                FROM drift_reports
                ORDER BY created_at DESC LIMIT ? OFFSET ?
            """, (limit, offset))
            rows = cursor.fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    @classmethod
    def _row_to_dict(cls, row: sqlite3.Row) -> Dict[str, Any]:
        """Deserializes JSON columns from an SQLite row into a clean dictionary."""
        d = dict(row)
        d["schema_drift"] = json.loads(d.get("schema_drift_json") or "{}")
        d["feature_results"] = json.loads(d.get("feature_results_json") or "[]")
        d["target_drift"] = json.loads(d.get("target_drift_json") or "{}")
        d["quality_change"] = json.loads(d.get("quality_change_json") or "{}")
        d["risk_change"] = json.loads(d.get("risk_change_json") or "{}")
        d["recommendations"] = json.loads(d.get("recommendations_json") or "[]")
        d["metadata"] = json.loads(d.get("metadata_json") or "{}")

        # Promote nested fields to top-level if present in metadata
        meta = d["metadata"]
        for k in ["component_scores", "statistics", "top_drifted_features", "weights_used", "statistical_limitations"]:
            if k in meta:
                d[k] = meta[k]

        for k in ["schema_drift_json", "feature_results_json", "target_drift_json",
                  "quality_change_json", "risk_change_json", "recommendations_json", "metadata_json"]:
            d.pop(k, None)
        return d


class DriftService:
    """High-level service orchestrating drift detection, snapshot comparison, and report logging."""

    @classmethod
    def run_drift_analysis(
        cls,
        df_ref: pd.DataFrame,
        df_cur: pd.DataFrame,
        reference_version_id: str = "REF",
        current_version_id: str = "CUR",
        target_column: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        db_path: Optional[Any] = None,
        persist: bool = True
    ) -> Dict[str, Any]:
        """
        Executes drift detection between two DataFrames, merges profile/risk deltas if versions exist,
        aggregates score and severity, and optionally saves the report in SQLite.
        """
        # Retrieve Phase 12 snapshots if available
        ref_snapshot = None
        cur_snapshot = None
        if reference_version_id and reference_version_id.startswith("DS-"):
            ref_snapshot = DatasetVersionRegistry.get_version(reference_version_id, db_path=db_path)
        if current_version_id and current_version_id.startswith("DS-"):
            cur_snapshot = DatasetVersionRegistry.get_version(current_version_id, db_path=db_path)

        # Execute multi-vector drift detection
        raw_detection = DriftDetector.detect_drift(
            df_ref=df_ref,
            df_cur=df_cur,
            reference_version_id=reference_version_id,
            current_version_id=current_version_id,
            target_column=target_column,
            config=config
        )

        # Aggregate composite score, severity, recommendations, limitations
        aggregated = DriftAggregator.aggregate(
            detection_result=raw_detection,
            ref_snapshot=ref_snapshot,
            cur_snapshot=cur_snapshot
        )

        # Assemble full report
        report_payload = {
            "reference_version_id": reference_version_id,
            "current_version_id": current_version_id,
            "created_at": datetime.now().isoformat(),
            "drift_score": aggregated["drift_score"],
            "severity": aggregated["severity"],
            "alert_level": aggregated["alert_level"],
            "summary": aggregated["summary"],
            "reference_shape": raw_detection["reference_shape"],
            "current_shape": raw_detection["current_shape"],
            "schema_drift": raw_detection["schema_drift"],
            "feature_results": raw_detection["feature_results"],
            "correlation_drift": raw_detection["correlation_drift"],
            "missingness_drift": raw_detection["missingness_drift"],
            "cardinality_drift": raw_detection["cardinality_drift"],
            "target_drift": raw_detection["target_drift"],
            "quality_change": aggregated["quality_change"],
            "risk_change": aggregated["risk_change"],
            "recommendations": aggregated["recommendations"],
            "weights_used": aggregated["weights_used"],
            "component_scores": aggregated["component_scores"],
            "statistics": aggregated["statistics"],
            "top_drifted_features": aggregated["top_drifted_features"],
            "statistical_limitations": aggregated["statistical_limitations"],
            "metadata": {
                "engine": "DataInsight AI Drift & Monitoring Engine",
                "version": "13.0",
                "multiple_testing_correction": "Benjamini-Hochberg FDR",
                "target_column": target_column
            }
        }

        if persist:
            saved = DriftRegistry.save_report(report_payload, db_path=db_path)
            report_payload["report_id"] = saved["report_id"]

        return report_payload
