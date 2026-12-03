"""Model Lifecycle Relational SQLite Persistence Store.

Manages relational tables, indexes, and transactions for model lifecycles,
monitoring policies, baselines, telemetry results, alerts, incidents,
signals, interventions, snapshots, and audit logs.
"""

import json
import sqlite3
from typing import Any, Dict, List, Optional

from src.ml.model_lifecycle.lifecycle_enums import (
    LifecycleStatus,
    ModelHealthStatus,
    AlertStatus,
    IncidentStatus,
    RetrainingSignal,
    RollbackSignal,
)
from src.ml.model_lifecycle.lifecycle_schemas import (
    ModelLifecycleRecord,
    MonitoringPolicy,
    MonitoringBaseline,
    DataDriftResult,
    DataQualityMonitoringResult,
    OperationalMonitoringResult,
    MonitoringAlert,
    ModelIncident,
    InterventionRecord,
    RetrainingSignalRecord,
    RollbackSignalRecord,
    LifecycleMonitoringSnapshot,
)


class ModelLifecycleStore:
    """Relational SQLite storage engine for Phase 31 model lifecycles."""

    def __init__(self, db_path: str = "model_lifecycle.db"):
        self.db_path = db_path
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA foreign_keys = ON")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        """Initializes relational schema with foreign keys and indexes."""
        with self._get_conn() as conn:
            conn.executescript("""
            CREATE TABLE IF NOT EXISTS monitoring_policies (
                policy_id TEXT PRIMARY KEY,
                version TEXT NOT NULL,
                name TEXT NOT NULL,
                policy_data TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS monitoring_baselines (
                baseline_id TEXT PRIMARY KEY,
                version TEXT NOT NULL,
                model_version TEXT NOT NULL,
                dataset_version TEXT NOT NULL,
                source_type TEXT NOT NULL,
                baseline_data TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS model_lifecycles (
                lifecycle_id TEXT PRIMARY KEY,
                selection_id TEXT NOT NULL,
                approval_id TEXT NOT NULL,
                model_id TEXT NOT NULL,
                algorithm_id TEXT NOT NULL,
                algorithm_version TEXT NOT NULL,
                implementation_id TEXT NOT NULL,
                deployment_id TEXT NOT NULL,
                deployment_version TEXT NOT NULL,
                environment_id TEXT NOT NULL,
                lifecycle_status TEXT NOT NULL,
                health_status TEXT NOT NULL,
                monitoring_policy_id TEXT NOT NULL,
                baseline_snapshot_id TEXT,
                raw_data TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS monitoring_alerts (
                alert_id TEXT PRIMARY KEY,
                fingerprint TEXT NOT NULL,
                lifecycle_id TEXT NOT NULL,
                title TEXT NOT NULL,
                severity TEXT NOT NULL,
                status TEXT NOT NULL,
                dimension TEXT NOT NULL,
                occurrence_count INTEGER NOT NULL,
                raw_data TEXT NOT NULL,
                first_seen TEXT NOT NULL,
                last_seen TEXT NOT NULL,
                FOREIGN KEY (lifecycle_id) REFERENCES model_lifecycles(lifecycle_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS model_incidents (
                incident_id TEXT PRIMARY KEY,
                lifecycle_id TEXT NOT NULL,
                deployment_id TEXT NOT NULL,
                model_version TEXT NOT NULL,
                title TEXT NOT NULL,
                severity TEXT NOT NULL,
                status TEXT NOT NULL,
                root_cause_status TEXT NOT NULL,
                raw_data TEXT NOT NULL,
                created_at TEXT NOT NULL,
                resolved_at TEXT,
                FOREIGN KEY (lifecycle_id) REFERENCES model_lifecycles(lifecycle_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS lifecycle_snapshots (
                snapshot_id TEXT PRIMARY KEY,
                lifecycle_id TEXT NOT NULL,
                snapshot_hash TEXT NOT NULL,
                raw_data TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (lifecycle_id) REFERENCES model_lifecycles(lifecycle_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS lifecycle_audit_log (
                audit_id TEXT PRIMARY KEY,
                lifecycle_id TEXT NOT NULL,
                action TEXT NOT NULL,
                actor TEXT NOT NULL,
                reason TEXT,
                timestamp TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_lifecycle_selection ON model_lifecycles(selection_id);
            CREATE INDEX IF NOT EXISTS idx_alerts_lifecycle ON monitoring_alerts(lifecycle_id);
            CREATE INDEX IF NOT EXISTS idx_incidents_lifecycle ON model_incidents(lifecycle_id);
            """)

    # -----------------------------------------------------------------------
    # Policy CRUD
    # -----------------------------------------------------------------------

    def save_policy(self, policy: MonitoringPolicy) -> None:
        """Saves a monitoring policy."""
        data_json = policy.model_dump_json()
        with self._get_conn() as conn:
            conn.execute(
                """
                INSERT INTO monitoring_policies (policy_id, version, name, policy_data, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(policy_id) DO UPDATE SET
                    version=excluded.version,
                    name=excluded.name,
                    policy_data=excluded.policy_data
                """,
                (policy.policy_id, policy.version, policy.name, data_json, policy.created_at)
            )

    def get_policy(self, policy_id: str) -> Optional[MonitoringPolicy]:
        """Retrieves a monitoring policy by ID."""
        with self._get_conn() as conn:
            row = conn.execute("SELECT policy_data FROM monitoring_policies WHERE policy_id = ?", (policy_id,)).fetchone()
            if row:
                return MonitoringPolicy.model_validate_json(row["policy_data"])
        return None

    # -----------------------------------------------------------------------
    # Baseline CRUD
    # -----------------------------------------------------------------------

    def save_baseline(self, baseline: MonitoringBaseline) -> None:
        """Saves a monitoring baseline."""
        data_json = baseline.model_dump_json()
        with self._get_conn() as conn:
            conn.execute(
                """
                INSERT INTO monitoring_baselines (baseline_id, version, model_version, dataset_version, source_type, baseline_data, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(baseline_id) DO UPDATE SET
                    version=excluded.version,
                    baseline_data=excluded.baseline_data
                """,
                (baseline.baseline_id, baseline.version, baseline.model_version, baseline.dataset_version, baseline.source_type.value, data_json, baseline.created_at)
            )

    def get_baseline(self, baseline_id: str) -> Optional[MonitoringBaseline]:
        """Retrieves a baseline by ID."""
        with self._get_conn() as conn:
            row = conn.execute("SELECT baseline_data FROM monitoring_baselines WHERE baseline_id = ?", (baseline_id,)).fetchone()
            if row:
                return MonitoringBaseline.model_validate_json(row["baseline_data"])
        return None

    # -----------------------------------------------------------------------
    # Lifecycle Record CRUD
    # -----------------------------------------------------------------------

    def save_lifecycle_record(self, record: ModelLifecycleRecord) -> None:
        """Saves a model lifecycle record and related items."""
        data_json = record.model_dump_json()
        with self._get_conn() as conn:
            conn.execute(
                """
                INSERT INTO model_lifecycles (
                    lifecycle_id, selection_id, approval_id, model_id, algorithm_id, algorithm_version,
                    implementation_id, deployment_id, deployment_version, environment_id,
                    lifecycle_status, health_status, monitoring_policy_id, baseline_snapshot_id,
                    raw_data, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(lifecycle_id) DO UPDATE SET
                    lifecycle_status=excluded.lifecycle_status,
                    health_status=excluded.health_status,
                    monitoring_policy_id=excluded.monitoring_policy_id,
                    baseline_snapshot_id=excluded.baseline_snapshot_id,
                    raw_data=excluded.raw_data,
                    updated_at=excluded.updated_at
                """,
                (
                    record.lifecycle_id, record.selection_id, record.approval_id, record.model_id,
                    record.algorithm_id, record.algorithm_version, record.implementation_id,
                    record.deployment_id, record.deployment_version, record.environment_id,
                    record.lifecycle_status.value, record.health_status.value, record.monitoring_policy_id,
                    record.baseline_snapshot_id, data_json, record.created_at, record.updated_at
                )
            )

    def get_lifecycle_record(self, lifecycle_id: str) -> Optional[ModelLifecycleRecord]:
        """Retrieves lifecycle record by ID."""
        with self._get_conn() as conn:
            row = conn.execute("SELECT raw_data FROM model_lifecycles WHERE lifecycle_id = ?", (lifecycle_id,)).fetchone()
            if row:
                return ModelLifecycleRecord.model_validate_json(row["raw_data"])
        return None

    def list_lifecycles(self) -> List[ModelLifecycleRecord]:
        """Lists all registered model lifecycles."""
        with self._get_conn() as conn:
            rows = conn.execute("SELECT raw_data FROM model_lifecycles ORDER BY created_at DESC").fetchall()
            return [ModelLifecycleRecord.model_validate_json(r["raw_data"]) for r in rows]

    # -----------------------------------------------------------------------
    # Alerts & Incidents CRUD
    # -----------------------------------------------------------------------

    def save_alert(self, alert: MonitoringAlert) -> None:
        """Saves or updates an alert."""
        data_json = alert.model_dump_json()
        with self._get_conn() as conn:
            conn.execute(
                """
                INSERT INTO monitoring_alerts (
                    alert_id, fingerprint, lifecycle_id, title, severity, status, dimension,
                    occurrence_count, raw_data, first_seen, last_seen
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(alert_id) DO UPDATE SET
                    status=excluded.status,
                    occurrence_count=excluded.occurrence_count,
                    raw_data=excluded.raw_data,
                    last_seen=excluded.last_seen
                """,
                (
                    alert.alert_id, alert.fingerprint, alert.lifecycle_id, alert.title,
                    alert.severity.value, alert.status.value, alert.dimension,
                    alert.occurrence_count, data_json, alert.first_seen, alert.last_seen
                )
            )

    def get_alerts_for_lifecycle(self, lifecycle_id: str) -> List[MonitoringAlert]:
        """Retrieves all alerts associated with a lifecycle record."""
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT raw_data FROM monitoring_alerts WHERE lifecycle_id = ? ORDER BY last_seen DESC",
                (lifecycle_id,)
            ).fetchall()
            return [MonitoringAlert.model_validate_json(r["raw_data"]) for r in rows]

    def save_incident(self, incident: ModelIncident) -> None:
        """Saves or updates an incident."""
        data_json = incident.model_dump_json()
        with self._get_conn() as conn:
            conn.execute(
                """
                INSERT INTO model_incidents (
                    incident_id, lifecycle_id, deployment_id, model_version, title,
                    severity, status, root_cause_status, raw_data, created_at, resolved_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(incident_id) DO UPDATE SET
                    status=excluded.status,
                    root_cause_status=excluded.root_cause_status,
                    raw_data=excluded.raw_data,
                    resolved_at=excluded.resolved_at
                """,
                (
                    incident.incident_id, incident.lifecycle_id, incident.deployment_id,
                    incident.model_version, incident.title, incident.severity.value,
                    incident.status.value, incident.root_cause_status.value, data_json,
                    incident.created_at, incident.resolved_at
                )
            )

    def get_incidents_for_lifecycle(self, lifecycle_id: str) -> List[ModelIncident]:
        """Retrieves all incidents for a lifecycle."""
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT raw_data FROM model_incidents WHERE lifecycle_id = ? ORDER BY created_at DESC",
                (lifecycle_id,)
            ).fetchall()
            return [ModelIncident.model_validate_json(r["raw_data"]) for r in rows]

    # -----------------------------------------------------------------------
    # Snapshots & Audit
    # -----------------------------------------------------------------------

    def save_snapshot(self, snapshot: LifecycleMonitoringSnapshot) -> None:
        """Persists an immutable snapshot."""
        data_json = snapshot.model_dump_json()
        with self._get_conn() as conn:
            conn.execute(
                """
                INSERT INTO lifecycle_snapshots (snapshot_id, lifecycle_id, snapshot_hash, raw_data, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(snapshot_id) DO NOTHING
                """,
                (snapshot.snapshot_id, snapshot.lifecycle_id, snapshot.snapshot_hash, data_json, snapshot.created_at)
            )

    def get_snapshot(self, snapshot_id: str) -> Optional[LifecycleMonitoringSnapshot]:
        """Retrieves a snapshot by ID."""
        with self._get_conn() as conn:
            row = conn.execute("SELECT raw_data FROM lifecycle_snapshots WHERE snapshot_id = ?", (snapshot_id,)).fetchone()
            if row:
                return LifecycleMonitoringSnapshot.model_validate_json(row["raw_data"])
        return None

    def append_audit_entry(self, audit_id: str, lifecycle_id: str, action: str, actor: str, reason: str = "") -> None:
        """Appends an immutable audit log entry."""
        import datetime
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with self._get_conn() as conn:
            conn.execute(
                """
                INSERT INTO lifecycle_audit_log (audit_id, lifecycle_id, action, actor, reason, timestamp)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (audit_id, lifecycle_id, action, actor, reason, now)
            )

    def get_audit_records(self, lifecycle_id: str) -> List[Dict[str, Any]]:
        """Retrieves all audit entries for a lifecycle."""
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM lifecycle_audit_log WHERE lifecycle_id = ? ORDER BY timestamp DESC",
                (lifecycle_id,)
            ).fetchall()
            return [dict(r) for r in rows]
