"""
Phase 30: Model Selection SQLite Persistence Store.

Provides ACID-compliant relational persistence for all Phase 30 selection, approval,
readiness, contract, risk, audit, and snapshot records.
"""

from typing import Dict, Any, List, Optional
import sqlite3
import json
import os

from src.ml.model_selection.selection_enums import (
    SelectionStatus,
    ApprovalStatus,
    DeploymentReadinessStatus,
)
from src.ml.model_selection.selection_schemas import (
    ModelSelectionRecord,
    SelectionPolicy,
    SelectionEvaluation,
    HumanSelectionDecision,
    ApprovalHistoryRecord,
    ApprovalCondition,
    DeploymentReadinessResult,
    DeploymentBlocker,
    DeploymentRiskRecord,
    FeatureContract,
    PreprocessingContract,
    EnvironmentManifest,
    MonitoringContract,
    RollbackContract,
    ModelDecisionCard,
    SelectionAuditRecord,
    ModelSelectionSnapshot,
)

DEFAULT_DB_PATH = "data/model_selection.db"


class ModelSelectionStore:
    """
    SQLite persistence store for Phase 30 records.
    """

    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self._init_tables()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_tables(self):
        """Creates all canonical Phase 30 relational tables."""
        with self._get_connection() as conn:
            # 1. Model Selections Master
            conn.execute("""
                CREATE TABLE IF NOT EXISTS model_selections (
                    selection_id TEXT PRIMARY KEY,
                    decision_analysis_id TEXT NOT NULL,
                    problem_id TEXT NOT NULL,
                    dataset_id TEXT NOT NULL,
                    dataset_version TEXT NOT NULL,
                    algorithm_id TEXT,
                    algorithm_version TEXT,
                    implementation_id TEXT,
                    selection_policy_id TEXT NOT NULL,
                    selection_status TEXT NOT NULL,
                    deployment_readiness_status TEXT NOT NULL,
                    approval_status TEXT NOT NULL,
                    snapshot_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)

            # 2. Selection Candidates
            conn.execute("""
                CREATE TABLE IF NOT EXISTS selection_candidates (
                    candidate_id TEXT PRIMARY KEY,
                    selection_id TEXT NOT NULL,
                    algorithm_id TEXT NOT NULL,
                    algorithm_name TEXT,
                    implementation_id TEXT,
                    metrics_json TEXT,
                    resources_json TEXT,
                    pareto_optimal INTEGER DEFAULT 0,
                    FOREIGN KEY (selection_id) REFERENCES model_selections(selection_id) ON DELETE CASCADE
                )
            """)

            # 3. Selection Policies
            conn.execute("""
                CREATE TABLE IF NOT EXISTS selection_policies (
                    policy_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    version TEXT NOT NULL,
                    description TEXT,
                    required_criteria_json TEXT,
                    preferred_criteria_json TEXT,
                    constraints_json TEXT,
                    tie_policy TEXT NOT NULL,
                    unknown_policy TEXT NOT NULL,
                    conflict_policy TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    immutable INTEGER DEFAULT 1
                )
            """)

            # 4. Selection Evaluations
            conn.execute("""
                CREATE TABLE IF NOT EXISTS selection_evaluations (
                    evaluation_id TEXT PRIMARY KEY,
                    selection_id TEXT NOT NULL,
                    policy_id TEXT NOT NULL,
                    policy_version TEXT NOT NULL,
                    evaluated_candidates_json TEXT,
                    tie_detected INTEGER DEFAULT 0,
                    tie_candidates_json TEXT,
                    tie_outcome TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (selection_id) REFERENCES model_selections(selection_id) ON DELETE CASCADE
                )
            """)

            # 5. Human Selection Decisions
            conn.execute("""
                CREATE TABLE IF NOT EXISTS human_selection_decisions (
                    decision_id TEXT PRIMARY KEY,
                    selection_id TEXT NOT NULL UNIQUE,
                    selected_algorithm_id TEXT NOT NULL,
                    selected_implementation_id TEXT,
                    decision_maker TEXT NOT NULL,
                    decision_timestamp TEXT NOT NULL,
                    selection_reason TEXT NOT NULL,
                    selection_basis_json TEXT,
                    acknowledged_risks_json TEXT,
                    acknowledged_unknowns_json TEXT,
                    policy_version TEXT,
                    evidence_snapshot_id TEXT,
                    FOREIGN KEY (selection_id) REFERENCES model_selections(selection_id) ON DELETE CASCADE
                )
            """)

            # 6. Selection History
            conn.execute("""
                CREATE TABLE IF NOT EXISTS selection_history (
                    history_id TEXT PRIMARY KEY,
                    selection_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    previous_status TEXT,
                    new_status TEXT NOT NULL,
                    selected_algorithm_id TEXT,
                    actor TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    state_hash TEXT,
                    FOREIGN KEY (selection_id) REFERENCES model_selections(selection_id) ON DELETE CASCADE
                )
            """)

            # 7. Approval History & Requests
            conn.execute("""
                CREATE TABLE IF NOT EXISTS approval_history (
                    record_id TEXT PRIMARY KEY,
                    selection_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    reviewer TEXT NOT NULL,
                    status TEXT NOT NULL,
                    comment TEXT NOT NULL,
                    conditions_json TEXT,
                    timestamp TEXT NOT NULL,
                    evidence_snapshot_id TEXT,
                    FOREIGN KEY (selection_id) REFERENCES model_selections(selection_id) ON DELETE CASCADE
                )
            """)

            # 8. Deployment Readiness
            conn.execute("""
                CREATE TABLE IF NOT EXISTS deployment_readiness (
                    readiness_id TEXT PRIMARY KEY,
                    selection_id TEXT NOT NULL,
                    overall_status TEXT NOT NULL,
                    dimension_checks_json TEXT,
                    evaluated_at TEXT NOT NULL,
                    FOREIGN KEY (selection_id) REFERENCES model_selections(selection_id) ON DELETE CASCADE
                )
            """)

            # 9. Deployment Blockers
            conn.execute("""
                CREATE TABLE IF NOT EXISTS deployment_blockers (
                    blocker_id TEXT PRIMARY KEY,
                    selection_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    description TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    evidence_id TEXT,
                    resolution_required TEXT,
                    is_resolved INTEGER DEFAULT 0,
                    FOREIGN KEY (selection_id) REFERENCES model_selections(selection_id) ON DELETE CASCADE
                )
            """)

            # 10. Deployment Risks
            conn.execute("""
                CREATE TABLE IF NOT EXISTS deployment_risks (
                    risk_id TEXT PRIMARY KEY,
                    selection_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    description TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    likelihood TEXT NOT NULL,
                    evidence TEXT,
                    mitigation TEXT,
                    owner TEXT,
                    status TEXT NOT NULL,
                    FOREIGN KEY (selection_id) REFERENCES model_selections(selection_id) ON DELETE CASCADE
                )
            """)

            # 11. Feature Contracts
            conn.execute("""
                CREATE TABLE IF NOT EXISTS feature_contracts (
                    contract_id TEXT PRIMARY KEY,
                    selection_id TEXT NOT NULL,
                    dataset_id TEXT NOT NULL,
                    dataset_version TEXT NOT NULL,
                    features_json TEXT NOT NULL,
                    target_column TEXT,
                    target_datatype TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (selection_id) REFERENCES model_selections(selection_id) ON DELETE CASCADE
                )
            """)

            # 12. Preprocessing Contracts
            conn.execute("""
                CREATE TABLE IF NOT EXISTS preprocessing_contracts (
                    contract_id TEXT PRIMARY KEY,
                    selection_id TEXT NOT NULL,
                    pipeline_version TEXT NOT NULL,
                    steps_json TEXT NOT NULL,
                    fitted_artifact_hash TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (selection_id) REFERENCES model_selections(selection_id) ON DELETE CASCADE
                )
            """)

            # 13. Environment Manifests
            conn.execute("""
                CREATE TABLE IF NOT EXISTS environment_manifests (
                    manifest_id TEXT PRIMARY KEY,
                    selection_id TEXT NOT NULL,
                    python_version TEXT NOT NULL,
                    os_name TEXT NOT NULL,
                    cpu_architecture TEXT NOT NULL,
                    gpu_available INTEGER DEFAULT 0,
                    cuda_version TEXT,
                    frameworks_json TEXT,
                    environment_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (selection_id) REFERENCES model_selections(selection_id) ON DELETE CASCADE
                )
            """)

            # 14. Monitoring & Rollback Contracts
            conn.execute("""
                CREATE TABLE IF NOT EXISTS monitoring_contracts (
                    contract_id TEXT PRIMARY KEY,
                    selection_id TEXT NOT NULL,
                    monitoring_frequency TEXT NOT NULL,
                    alert_thresholds_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    FOREIGN KEY (selection_id) REFERENCES model_selections(selection_id) ON DELETE CASCADE
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS rollback_contracts (
                    contract_id TEXT PRIMARY KEY,
                    selection_id TEXT NOT NULL,
                    rollback_procedure TEXT NOT NULL,
                    triggers_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    FOREIGN KEY (selection_id) REFERENCES model_selections(selection_id) ON DELETE CASCADE
                )
            """)

            # 15. Model Decision Cards
            conn.execute("""
                CREATE TABLE IF NOT EXISTS model_decision_cards (
                    card_id TEXT PRIMARY KEY,
                    selection_id TEXT NOT NULL,
                    card_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (selection_id) REFERENCES model_selections(selection_id) ON DELETE CASCADE
                )
            """)

            # 16. Evidence & Provenance Links
            conn.execute("""
                CREATE TABLE IF NOT EXISTS selection_evidence_links (
                    link_id TEXT PRIMARY KEY,
                    selection_id TEXT NOT NULL,
                    evidence_uri TEXT NOT NULL,
                    FOREIGN KEY (selection_id) REFERENCES model_selections(selection_id) ON DELETE CASCADE
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS selection_provenance_links (
                    link_id TEXT PRIMARY KEY,
                    selection_id TEXT NOT NULL,
                    provenance_json TEXT NOT NULL,
                    FOREIGN KEY (selection_id) REFERENCES model_selections(selection_id) ON DELETE CASCADE
                )
            """)

            # 17. Selection Snapshots
            conn.execute("""
                CREATE TABLE IF NOT EXISTS selection_snapshots (
                    snapshot_id TEXT PRIMARY KEY,
                    selection_id TEXT NOT NULL,
                    decision_analysis_id TEXT NOT NULL,
                    snapshot_hash TEXT NOT NULL,
                    snapshot_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (selection_id) REFERENCES model_selections(selection_id) ON DELETE CASCADE
                )
            """)

            # 18. Append-Only Audit Log
            conn.execute("""
                CREATE TABLE IF NOT EXISTS selection_audit_log (
                    audit_id TEXT PRIMARY KEY,
                    entity_type TEXT NOT NULL,
                    entity_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    before_hash TEXT,
                    after_hash TEXT,
                    reason TEXT
                )
            """)

            # Indexes for high performance
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ms_da_id ON model_selections(decision_analysis_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ms_status ON model_selections(selection_status)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ms_appr_status ON model_selections(approval_status)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_audit_entity ON selection_audit_log(entity_type, entity_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_snap_ms ON selection_snapshots(selection_id)")

    def save_selection_record(self, record: ModelSelectionRecord):
        """Persists or updates a ModelSelectionRecord without deleting child foreign keys."""
        with self._get_connection() as conn:
            conn.execute("""
                INSERT INTO model_selections (
                    selection_id, decision_analysis_id, problem_id, dataset_id, dataset_version,
                    algorithm_id, algorithm_version, implementation_id, selection_policy_id,
                    selection_status, deployment_readiness_status, approval_status, snapshot_id,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(selection_id) DO UPDATE SET
                    decision_analysis_id = excluded.decision_analysis_id,
                    problem_id = excluded.problem_id,
                    dataset_id = excluded.dataset_id,
                    dataset_version = excluded.dataset_version,
                    algorithm_id = excluded.algorithm_id,
                    algorithm_version = excluded.algorithm_version,
                    implementation_id = excluded.implementation_id,
                    selection_policy_id = excluded.selection_policy_id,
                    selection_status = excluded.selection_status,
                    deployment_readiness_status = excluded.deployment_readiness_status,
                    approval_status = excluded.approval_status,
                    snapshot_id = excluded.snapshot_id,
                    updated_at = excluded.updated_at
            """, (
                record.selection_id,
                record.decision_analysis_id,
                record.problem_id,
                record.dataset_id,
                record.dataset_version,
                record.algorithm_id,
                record.algorithm_version,
                record.implementation_id,
                record.selection_policy_id,
                record.selection_status.value,
                record.deployment_readiness_status.value,
                record.approval_status.value,
                record.snapshot_id,
                record.created_at,
                record.updated_at,
            ))

    def get_selection_record(self, selection_id: str) -> Optional[ModelSelectionRecord]:
        """Retrieves a ModelSelectionRecord by ID."""
        with self._get_connection() as conn:
            row = conn.execute("SELECT * FROM model_selections WHERE selection_id = ?", (selection_id,)).fetchone()
            if not row:
                return None

            # Retrieve candidates
            cands = []
            cand_rows = conn.execute("SELECT * FROM selection_candidates WHERE selection_id = ?", (selection_id,)).fetchall()
            for cr in cand_rows:
                cands.append({
                    "algorithm_id": cr["algorithm_id"],
                    "algorithm_name": cr["algorithm_name"],
                    "implementation_id": cr["implementation_id"],
                    "metrics": json.loads(cr["metrics_json"] or "{}"),
                    "resources": json.loads(cr["resources_json"] or "{}"),
                    "pareto_optimal": bool(cr["pareto_optimal"]),
                })

            # Retrieve human decision
            hd_row = conn.execute("SELECT * FROM human_selection_decisions WHERE selection_id = ?", (selection_id,)).fetchone()
            human_dec = None
            if hd_row:
                human_dec = HumanSelectionDecision(
                    selection_id=hd_row["selection_id"],
                    selected_algorithm_id=hd_row["selected_algorithm_id"],
                    selected_implementation_id=hd_row["selected_implementation_id"] or "default",
                    decision_maker=hd_row["decision_maker"],
                    decision_timestamp=hd_row["decision_timestamp"],
                    selection_reason=hd_row["selection_reason"],
                    selection_basis=json.loads(hd_row["selection_basis_json"] or "[]"),
                    acknowledged_risks=json.loads(hd_row["acknowledged_risks_json"] or "[]"),
                    acknowledged_unknowns=json.loads(hd_row["acknowledged_unknowns_json"] or "[]"),
                    policy_version=hd_row["policy_version"] or "1.0.0",
                    evidence_snapshot_id=hd_row["evidence_snapshot_id"] or "",
                )

            # Retrieve approval history
            appr_rows = conn.execute("SELECT * FROM approval_history WHERE selection_id = ? ORDER BY timestamp ASC", (selection_id,)).fetchall()
            appr_hist = []
            for ar in appr_rows:
                cond_list = [ApprovalCondition(**c) for c in json.loads(ar["conditions_json"] or "[]")]
                appr_hist.append(ApprovalHistoryRecord(
                    record_id=ar["record_id"],
                    selection_id=ar["selection_id"],
                    action=ar["action"],
                    reviewer=ar["reviewer"],
                    status=ApprovalStatus(ar["status"]),
                    comment=ar["comment"],
                    conditions=cond_list,
                    timestamp=ar["timestamp"],
                    evidence_snapshot_id=ar["evidence_snapshot_id"] or "",
                ))

            # Retrieve blockers
            blk_rows = conn.execute("SELECT * FROM deployment_blockers WHERE selection_id = ?", (selection_id,)).fetchall()
            blockers = [
                DeploymentBlocker(
                    blocker_id=br["blocker_id"],
                    category=br["category"],
                    description=br["description"],
                    severity=br["severity"],
                    evidence_id=br["evidence_id"],
                    resolution_required=br["resolution_required"],
                    is_resolved=bool(br["is_resolved"]),
                )
                for br in blk_rows
            ]

            # Retrieve risks
            risk_rows = conn.execute("SELECT * FROM deployment_risks WHERE selection_id = ?", (selection_id,)).fetchall()
            risks = [
                DeploymentRiskRecord(
                    risk_id=rr["risk_id"],
                    category=rr["category"],
                    description=rr["description"],
                    severity=rr["severity"],
                    likelihood=rr["likelihood"],
                    evidence=rr["evidence"] or "",
                    mitigation=rr["mitigation"] or "",
                    owner=rr["owner"] or "",
                    status=rr["status"],
                )
                for rr in risk_rows
            ]

            # Retrieve evidence links
            ev_rows = conn.execute("SELECT evidence_uri FROM selection_evidence_links WHERE selection_id = ?", (selection_id,)).fetchall()
            ev_links = [er["evidence_uri"] for er in ev_rows]

            return ModelSelectionRecord(
                selection_id=row["selection_id"],
                decision_analysis_id=row["decision_analysis_id"],
                problem_id=row["problem_id"],
                dataset_id=row["dataset_id"],
                dataset_version=row["dataset_version"],
                algorithm_id=row["algorithm_id"],
                algorithm_version=row["algorithm_version"],
                implementation_id=row["implementation_id"],
                candidate_alternatives=cands,
                selection_policy_id=row["selection_policy_id"],
                selection_status=SelectionStatus(row["selection_status"]),
                deployment_readiness_status=DeploymentReadinessStatus(row["deployment_readiness_status"]),
                approval_status=ApprovalStatus(row["approval_status"]),
                approval_history=appr_hist,
                human_decision=human_dec,
                deployment_blockers=blockers,
                risk_evaluations=risks,
                evidence_links=ev_links,
                snapshot_id=row["snapshot_id"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )

    def list_selections(self, dataset_id: Optional[str] = None) -> List[ModelSelectionRecord]:
        """Lists all model selection records."""
        with self._get_connection() as conn:
            if dataset_id:
                rows = conn.execute("SELECT selection_id FROM model_selections WHERE dataset_id = ? ORDER BY created_at DESC", (dataset_id,)).fetchall()
            else:
                rows = conn.execute("SELECT selection_id FROM model_selections ORDER BY created_at DESC").fetchall()
        
        results = []
        for r in rows:
            rec = self.get_selection_record(r["selection_id"])
            if rec:
                results.append(rec)
        return results

    def save_policy(self, policy: SelectionPolicy):
        """Saves a selection policy."""
        with self._get_connection() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO selection_policies (
                    policy_id, name, version, description, required_criteria_json,
                    preferred_criteria_json, constraints_json, tie_policy,
                    unknown_policy, conflict_policy, created_at, immutable
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                policy.policy_id,
                policy.name,
                policy.version,
                policy.description,
                json.dumps([c.model_dump() for c in policy.required_criteria]),
                json.dumps([c.model_dump() for c in policy.preferred_criteria]),
                json.dumps([c.model_dump() for c in policy.metric_constraints + policy.resource_constraints + policy.operational_constraints]),
                policy.tie_policy.value,
                policy.unknown_policy.value,
                policy.conflict_policy.value,
                policy.created_at,
                1 if policy.immutable else 0,
            ))

    def get_policy(self, policy_id: str) -> Optional[SelectionPolicy]:
        """Retrieves a selection policy."""
        with self._get_connection() as conn:
            row = conn.execute("SELECT * FROM selection_policies WHERE policy_id = ?", (policy_id,)).fetchone()
            if not row:
                return None
            req_crit = json.loads(row["required_criteria_json"] or "[]")
            pref_crit = json.loads(row["preferred_criteria_json"] or "[]")
            return SelectionPolicy(
                policy_id=row["policy_id"],
                name=row["name"],
                version=row["version"],
                description=row["description"] or "",
                required_criteria=req_crit,
                preferred_criteria=pref_crit,
                tie_policy=row["tie_policy"],
                unknown_policy=row["unknown_policy"],
                conflict_policy=row["conflict_policy"],
                created_at=row["created_at"],
                immutable=bool(row["immutable"]),
            )

    def save_human_decision(self, decision: HumanSelectionDecision):
        """Saves a human selection decision."""
        with self._get_connection() as conn:
            conn.execute("""
                INSERT INTO human_selection_decisions (
                    decision_id, selection_id, selected_algorithm_id, selected_implementation_id,
                    decision_maker, decision_timestamp, selection_reason, selection_basis_json,
                    acknowledged_risks_json, acknowledged_unknowns_json, policy_version,
                    evidence_snapshot_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(selection_id) DO UPDATE SET
                    selected_algorithm_id = excluded.selected_algorithm_id,
                    selected_implementation_id = excluded.selected_implementation_id,
                    decision_maker = excluded.decision_maker,
                    decision_timestamp = excluded.decision_timestamp,
                    selection_reason = excluded.selection_reason,
                    selection_basis_json = excluded.selection_basis_json,
                    acknowledged_risks_json = excluded.acknowledged_risks_json,
                    acknowledged_unknowns_json = excluded.acknowledged_unknowns_json,
                    policy_version = excluded.policy_version,
                    evidence_snapshot_id = excluded.evidence_snapshot_id
            """, (
                str(decision.selection_id),
                decision.selection_id,
                decision.selected_algorithm_id,
                decision.selected_implementation_id,
                decision.decision_maker,
                decision.decision_timestamp,
                decision.selection_reason,
                json.dumps(decision.selection_basis),
                json.dumps(decision.acknowledged_risks),
                json.dumps(decision.acknowledged_unknowns),
                decision.policy_version,
                decision.evidence_snapshot_id,
            ))

    def save_approval_record(self, record: ApprovalHistoryRecord):
        """Saves an approval history record."""
        with self._get_connection() as conn:
            conn.execute("""
                INSERT INTO approval_history (
                    record_id, selection_id, action, reviewer, status,
                    comment, conditions_json, timestamp, evidence_snapshot_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                record.record_id,
                record.selection_id,
                record.action,
                record.reviewer,
                record.status.value,
                record.comment,
                json.dumps([c.model_dump() for c in record.conditions]),
                record.timestamp,
                record.evidence_snapshot_id,
            ))

    def save_audit_entry(self, entry: SelectionAuditRecord):
        """Appends an entry to the immutable audit log."""
        with self._get_connection() as conn:
            conn.execute("""
                INSERT INTO selection_audit_log (
                    audit_id, entity_type, entity_id, action, actor, timestamp,
                    before_hash, after_hash, reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                entry.audit_id,
                entry.entity_type,
                entry.entity_id,
                entry.action,
                entry.actor,
                entry.timestamp,
                entry.before_hash,
                entry.after_hash,
                entry.reason,
            ))

    def list_audit_entries(self, entity_id: Optional[str] = None) -> List[SelectionAuditRecord]:
        """Lists audit log entries."""
        with self._get_connection() as conn:
            if entity_id:
                rows = conn.execute("SELECT * FROM selection_audit_log WHERE entity_id = ? ORDER BY timestamp ASC", (entity_id,)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM selection_audit_log ORDER BY timestamp ASC").fetchall()
            return [
                SelectionAuditRecord(
                    audit_id=r["audit_id"],
                    entity_type=r["entity_type"],
                    entity_id=r["entity_id"],
                    action=r["action"],
                    actor=r["actor"],
                    timestamp=r["timestamp"],
                    before_hash=r["before_hash"] or "",
                    after_hash=r["after_hash"] or "",
                    reason=r["reason"] or "",
                )
                for r in rows
            ]

    def save_snapshot(self, snapshot: ModelSelectionSnapshot):
        """Saves a model selection snapshot."""
        with self._get_connection() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO selection_snapshots (
                    snapshot_id, selection_id, decision_analysis_id,
                    snapshot_hash, snapshot_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
            """, (
                snapshot.snapshot_id,
                snapshot.selection_id,
                snapshot.decision_analysis_id,
                snapshot.snapshot_hash,
                json.dumps(snapshot.model_dump(), default=str),
                snapshot.created_at,
            ))

    def get_snapshot(self, snapshot_id: str) -> Optional[ModelSelectionSnapshot]:
        """Retrieves a model selection snapshot."""
        with self._get_connection() as conn:
            row = conn.execute("SELECT snapshot_json FROM selection_snapshots WHERE snapshot_id = ?", (snapshot_id,)).fetchone()
            if not row:
                return None
            data = json.loads(row["snapshot_json"])
            return ModelSelectionSnapshot(**data)
