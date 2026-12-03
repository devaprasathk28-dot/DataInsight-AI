"""
Phase 26: Problem–Dataset–Algorithm Intelligence SQLite Persistence Store.
Stores analyses, granular evaluations, conflicts, evidence links, and immutable snapshots.
Strictly decoupled from algorithm ranking, scoring, or recommendation.
"""

import sqlite3
import json
import os
from typing import List, Optional, Dict, Any

from src.ml.problem_dataset_algorithm.pda_schemas import (
    ProblemDatasetAlgorithmAnalysisRecord,
    ProblemDatasetAlgorithmRequirementEvaluation,
    PDAFeatureEvaluation,
    PDATargetEvaluation,
    PDACapabilityEvaluation,
    PDAConflictRecord,
    PDAUnresolvedQuestion,
    PDAAnalysisSnapshot,
)
from src.ml.problem_dataset_algorithm.pda_enums import PDACompatibilityStatus

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "pda.db")


class ProblemDatasetAlgorithmStore:
    """SQLite persistence layer for Phase 26 compatibility analysis records and snapshots."""

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_db(self):
        with self._get_connection() as conn:
            conn.executescript("""
            CREATE TABLE IF NOT EXISTS problem_dataset_algorithm_analyses (
                analysis_id TEXT PRIMARY KEY,
                record_version TEXT NOT NULL,
                problem_id TEXT NOT NULL,
                requirement_id TEXT NOT NULL,
                dataset_id TEXT NOT NULL,
                verification_id TEXT NOT NULL,
                match_id TEXT NOT NULL,
                bundle_id TEXT,
                algorithm_id TEXT NOT NULL,
                implementation_id TEXT,
                algorithm_registry_snapshot_id TEXT NOT NULL,
                overall_status TEXT NOT NULL,
                evidence_state TEXT NOT NULL,
                conditions_and_prerequisites TEXT,
                limitations_and_caveats TEXT,
                all_evidence_ids TEXT,
                all_provenance_ids TEXT,
                explanation_summary TEXT NOT NULL,
                raw_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_pda_problem ON problem_dataset_algorithm_analyses(problem_id);
            CREATE INDEX IF NOT EXISTS idx_pda_dataset ON problem_dataset_algorithm_analyses(dataset_id);
            CREATE INDEX IF NOT EXISTS idx_pda_algorithm ON problem_dataset_algorithm_analyses(algorithm_id);
            CREATE INDEX IF NOT EXISTS idx_pda_status ON problem_dataset_algorithm_analyses(overall_status);
            CREATE INDEX IF NOT EXISTS idx_pda_created ON problem_dataset_algorithm_analyses(created_at);

            CREATE TABLE IF NOT EXISTS pda_requirement_evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                evaluation_id TEXT NOT NULL,
                analysis_id TEXT NOT NULL,
                requirement_type TEXT NOT NULL,
                problem_value TEXT,
                dataset_value TEXT,
                algorithm_value TEXT,
                compatibility_state TEXT NOT NULL,
                blocking INTEGER NOT NULL,
                evidence_ids TEXT,
                provenance_ids TEXT,
                explanation TEXT NOT NULL,
                unresolved_questions TEXT,
                prerequisites TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (analysis_id) REFERENCES problem_dataset_algorithm_analyses(analysis_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_req_eval_analysis ON pda_requirement_evaluations(analysis_id);

            CREATE TABLE IF NOT EXISTS pda_feature_evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analysis_id TEXT NOT NULL,
                feature_name TEXT NOT NULL,
                problem_feature_type TEXT NOT NULL,
                dataset_feature_type TEXT NOT NULL,
                algorithm_feature_support TEXT NOT NULL,
                feature_match_type TEXT NOT NULL,
                compatibility_state TEXT NOT NULL,
                is_identifier_risk INTEGER NOT NULL,
                evidence_ids TEXT,
                explanation TEXT NOT NULL,
                FOREIGN KEY (analysis_id) REFERENCES problem_dataset_algorithm_analyses(analysis_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS pda_target_evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analysis_id TEXT NOT NULL,
                target_name TEXT,
                problem_target_type TEXT NOT NULL,
                dataset_target_type TEXT NOT NULL,
                algorithm_target_requirement TEXT NOT NULL,
                target_present INTEGER NOT NULL,
                compatibility_state TEXT NOT NULL,
                evidence_ids TEXT,
                explanation TEXT NOT NULL,
                FOREIGN KEY (analysis_id) REFERENCES problem_dataset_algorithm_analyses(analysis_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS pda_capability_evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analysis_id TEXT NOT NULL,
                dimension TEXT NOT NULL,
                required_capability TEXT NOT NULL,
                observed_dataset_property TEXT NOT NULL,
                algorithm_capability_state TEXT NOT NULL,
                compatibility_state TEXT NOT NULL,
                evidence_ids TEXT,
                explanation TEXT NOT NULL,
                FOREIGN KEY (analysis_id) REFERENCES problem_dataset_algorithm_analyses(analysis_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS pda_conflicts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conflict_id TEXT NOT NULL,
                analysis_id TEXT NOT NULL,
                property_name TEXT NOT NULL,
                conflicting_sources TEXT NOT NULL,
                conflicting_values TEXT NOT NULL,
                severity TEXT NOT NULL,
                resolution_status TEXT NOT NULL,
                resolution_notes TEXT,
                evidence_ids TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (analysis_id) REFERENCES problem_dataset_algorithm_analyses(analysis_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS pda_unresolved_questions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question_id TEXT NOT NULL,
                analysis_id TEXT NOT NULL,
                domain TEXT NOT NULL,
                question TEXT NOT NULL,
                potential_impact TEXT NOT NULL,
                FOREIGN KEY (analysis_id) REFERENCES problem_dataset_algorithm_analyses(analysis_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS pda_analysis_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                snapshot_id TEXT NOT NULL,
                analysis_id TEXT NOT NULL,
                problem_specification_version TEXT NOT NULL,
                dataset_requirement_version TEXT NOT NULL,
                dataset_verification_version TEXT NOT NULL,
                dataset_match_version TEXT NOT NULL,
                bundle_version TEXT,
                algorithm_registry_snapshot_id TEXT NOT NULL,
                implementation_version TEXT,
                overall_status TEXT NOT NULL,
                frozen_summary TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (analysis_id) REFERENCES problem_dataset_algorithm_analyses(analysis_id) ON DELETE CASCADE
            );
            """)

    def save_analysis(self, record: ProblemDatasetAlgorithmAnalysisRecord) -> None:
        raw_json = record.model_dump_json()
        with self._get_connection() as conn:
            conn.execute("""
            INSERT OR REPLACE INTO problem_dataset_algorithm_analyses (
                analysis_id, record_version, problem_id, requirement_id,
                dataset_id, verification_id, match_id, bundle_id,
                algorithm_id, implementation_id, algorithm_registry_snapshot_id,
                overall_status, evidence_state, conditions_and_prerequisites,
                limitations_and_caveats, all_evidence_ids, all_provenance_ids,
                explanation_summary, raw_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                record.analysis_id,
                record.record_version,
                record.problem_id,
                record.requirement_id,
                record.dataset_id,
                record.verification_id,
                record.match_id,
                record.bundle_id,
                record.algorithm_id,
                record.implementation_id,
                record.algorithm_registry_snapshot_id,
                record.overall_status.value if hasattr(record.overall_status, "value") else str(record.overall_status),
                record.evidence_state,
                json.dumps(record.conditions_and_prerequisites),
                json.dumps(record.limitations_and_caveats),
                json.dumps(record.all_evidence_ids),
                json.dumps(record.all_provenance_ids),
                record.explanation_summary,
                raw_json,
                record.created_at,
                record.updated_at,
            ))

            # Delete old child records for this analysis
            conn.execute("DELETE FROM pda_requirement_evaluations WHERE analysis_id = ?", (record.analysis_id,))
            conn.execute("DELETE FROM pda_feature_evaluations WHERE analysis_id = ?", (record.analysis_id,))
            conn.execute("DELETE FROM pda_target_evaluations WHERE analysis_id = ?", (record.analysis_id,))
            conn.execute("DELETE FROM pda_capability_evaluations WHERE analysis_id = ?", (record.analysis_id,))
            conn.execute("DELETE FROM pda_conflicts WHERE analysis_id = ?", (record.analysis_id,))
            conn.execute("DELETE FROM pda_unresolved_questions WHERE analysis_id = ?", (record.analysis_id,))
            conn.execute("DELETE FROM pda_analysis_snapshots WHERE analysis_id = ?", (record.analysis_id,))

            # Insert requirement evaluations
            for re in record.requirement_evaluations:
                conn.execute("""
                INSERT INTO pda_requirement_evaluations (
                    evaluation_id, analysis_id, requirement_type,
                    problem_value, dataset_value, algorithm_value,
                    compatibility_state, blocking, evidence_ids, provenance_ids,
                    explanation, unresolved_questions, prerequisites, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    re.evaluation_id,
                    record.analysis_id,
                    re.requirement_type.value if hasattr(re.requirement_type, "value") else str(re.requirement_type),
                    json.dumps(re.problem_value),
                    json.dumps(re.dataset_value),
                    json.dumps(re.algorithm_value),
                    re.compatibility_state.value if hasattr(re.compatibility_state, "value") else str(re.compatibility_state),
                    1 if re.blocking else 0,
                    json.dumps(re.evidence_ids),
                    json.dumps(re.provenance_ids),
                    re.explanation,
                    json.dumps(re.unresolved_questions),
                    json.dumps(re.prerequisites),
                    re.created_at,
                ))

            # Insert feature evaluations
            for fe in record.feature_evaluations:
                conn.execute("""
                INSERT INTO pda_feature_evaluations (
                    analysis_id, feature_name, problem_feature_type, dataset_feature_type,
                    algorithm_feature_support, feature_match_type, compatibility_state,
                    is_identifier_risk, evidence_ids, explanation
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    record.analysis_id,
                    fe.feature_name,
                    fe.problem_feature_type,
                    fe.dataset_feature_type,
                    fe.algorithm_feature_support,
                    fe.feature_match_type,
                    fe.compatibility_state.value if hasattr(fe.compatibility_state, "value") else str(fe.compatibility_state),
                    1 if fe.is_identifier_risk else 0,
                    json.dumps(fe.evidence_ids),
                    fe.explanation,
                ))

            # Insert target evaluations
            for te in record.target_evaluations:
                conn.execute("""
                INSERT INTO pda_target_evaluations (
                    analysis_id, target_name, problem_target_type, dataset_target_type,
                    algorithm_target_requirement, target_present, compatibility_state,
                    evidence_ids, explanation
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    record.analysis_id,
                    te.target_name,
                    te.problem_target_type,
                    te.dataset_target_type,
                    te.algorithm_target_requirement,
                    1 if te.target_present else 0,
                    te.compatibility_state.value if hasattr(te.compatibility_state, "value") else str(te.compatibility_state),
                    json.dumps(te.evidence_ids),
                    te.explanation,
                ))

            # Insert capability evaluations
            for ce in record.capability_evaluations:
                conn.execute("""
                INSERT INTO pda_capability_evaluations (
                    analysis_id, dimension, required_capability, observed_dataset_property,
                    algorithm_capability_state, compatibility_state, evidence_ids, explanation
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    record.analysis_id,
                    ce.dimension,
                    ce.required_capability,
                    ce.observed_dataset_property,
                    ce.algorithm_capability_state,
                    ce.compatibility_state.value if hasattr(ce.compatibility_state, "value") else str(ce.compatibility_state),
                    json.dumps(ce.evidence_ids),
                    ce.explanation,
                ))

            # Insert conflicts
            for c in record.conflicts:
                conn.execute("""
                INSERT INTO pda_conflicts (
                    conflict_id, analysis_id, property_name, conflicting_sources,
                    conflicting_values, severity, resolution_status, resolution_notes,
                    evidence_ids, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    c.conflict_id,
                    record.analysis_id,
                    c.property_name,
                    json.dumps(c.conflicting_sources),
                    json.dumps(c.conflicting_values),
                    c.severity.value if hasattr(c.severity, "value") else str(c.severity),
                    c.resolution_status.value if hasattr(c.resolution_status, "value") else str(c.resolution_status),
                    c.resolution_notes,
                    json.dumps(c.evidence_ids),
                    c.created_at,
                ))

            # Insert unresolved questions
            for q in record.unresolved_questions:
                conn.execute("""
                INSERT INTO pda_unresolved_questions (
                    question_id, analysis_id, domain, question, potential_impact
                ) VALUES (?, ?, ?, ?, ?)
                """, (
                    q.question_id,
                    record.analysis_id,
                    q.domain,
                    q.question,
                    q.potential_impact,
                ))

            # Insert snapshot
            if record.snapshot:
                snap = record.snapshot
                conn.execute("""
                INSERT INTO pda_analysis_snapshots (
                    snapshot_id, analysis_id, problem_specification_version,
                    dataset_requirement_version, dataset_verification_version,
                    dataset_match_version, bundle_version,
                    algorithm_registry_snapshot_id, implementation_version,
                    overall_status, frozen_summary, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    snap.snapshot_id,
                    record.analysis_id,
                    snap.problem_specification_version,
                    snap.dataset_requirement_version,
                    snap.dataset_verification_version,
                    snap.dataset_match_version,
                    snap.bundle_version,
                    snap.algorithm_registry_snapshot_id,
                    snap.implementation_version,
                    snap.overall_status.value if hasattr(snap.overall_status, "value") else str(snap.overall_status),
                    json.dumps(snap.frozen_summary),
                    snap.created_at,
                ))

    def get_analysis(self, analysis_id: str) -> Optional[ProblemDatasetAlgorithmAnalysisRecord]:
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT raw_json FROM problem_dataset_algorithm_analyses WHERE analysis_id = ?",
                (analysis_id,)
            ).fetchone()
            if not row:
                return None
            return ProblemDatasetAlgorithmAnalysisRecord.model_validate_json(row["raw_json"])

    def list_analyses(
        self,
        problem_id: Optional[str] = None,
        dataset_id: Optional[str] = None,
        algorithm_id: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 100,
    ) -> List[ProblemDatasetAlgorithmAnalysisRecord]:
        query = "SELECT raw_json FROM problem_dataset_algorithm_analyses WHERE 1=1"
        params: List[Any] = []

        if problem_id:
            query += " AND problem_id = ?"
            params.append(problem_id)
        if dataset_id:
            query += " AND dataset_id = ?"
            params.append(dataset_id)
        if algorithm_id:
            query += " AND algorithm_id = ?"
            params.append(algorithm_id)
        if status and status != "ALL":
            query += " AND overall_status = ?"
            params.append(status)

        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)

        with self._get_connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [ProblemDatasetAlgorithmAnalysisRecord.model_validate_json(r["raw_json"]) for r in rows]

    def search_analyses(
        self,
        query_str: str,
        limit: int = 50,
    ) -> List[ProblemDatasetAlgorithmAnalysisRecord]:
        """Neutral keyword search across analysis records. Strictly unranked."""
        q = f"%{query_str.lower()}%"
        sql = """
        SELECT raw_json FROM problem_dataset_algorithm_analyses
        WHERE LOWER(analysis_id) LIKE ?
           OR LOWER(problem_id) LIKE ?
           OR LOWER(dataset_id) LIKE ?
           OR LOWER(algorithm_id) LIKE ?
           OR LOWER(overall_status) LIKE ?
           OR LOWER(explanation_summary) LIKE ?
        ORDER BY created_at DESC
        LIMIT ?
        """
        with self._get_connection() as conn:
            rows = conn.execute(sql, (q, q, q, q, q, q, limit)).fetchall()
            return [ProblemDatasetAlgorithmAnalysisRecord.model_validate_json(r["raw_json"]) for r in rows]

    def get_snapshot(self, snapshot_id_or_analysis_id: str) -> Optional[PDAAnalysisSnapshot]:
        with self._get_connection() as conn:
            row = conn.execute("""
            SELECT * FROM pda_analysis_snapshots
            WHERE snapshot_id = ? OR analysis_id = ?
            """, (snapshot_id_or_analysis_id, snapshot_id_or_analysis_id)).fetchone()
            if not row:
                return None
            return PDAAnalysisSnapshot(
                snapshot_id=row["snapshot_id"],
                analysis_id=row["analysis_id"],
                problem_specification_version=row["problem_specification_version"],
                dataset_requirement_version=row["dataset_requirement_version"],
                dataset_verification_version=row["dataset_verification_version"],
                dataset_match_version=row["dataset_match_version"],
                bundle_version=row["bundle_version"],
                algorithm_registry_snapshot_id=row["algorithm_registry_snapshot_id"],
                implementation_version=row["implementation_version"],
                overall_status=PDACompatibilityStatus(row["overall_status"]),
                frozen_summary=json.loads(row["frozen_summary"]) if row["frozen_summary"] else {},
                created_at=row["created_at"],
            )
