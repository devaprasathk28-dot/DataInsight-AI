"""
Phase 23: Dataset Matching Service & SQLite Persistence Registry.
Manages transparent problem–dataset compatibility evaluation, auditable persistence
in data/registry.db, and preserves full lineage:
Problem (PROB-XXXX) -> DRS (DRS-XXXX) -> Candidate (CAND-XXXX) -> Verification (VER-XXXX) -> Match (MAT-XXXX).
"""

import sqlite3
import json
import uuid
from datetime import datetime, timezone
from typing import Optional, Dict, List, Any

import src.core.paths as core_paths
from src.ml.problem_intelligence.problem_schema import ProblemSpecification
from src.services.problem_intelligence_service import ProblemIntelligenceRegistry
from src.ml.data_requirements.requirement_schema import DatasetRequirementSpecification
from src.services.data_requirement_service import DataRequirementRegistry
from src.ml.dataset_discovery.discovery_schema import DatasetDiscoveryCandidate
from src.services.dataset_discovery_service import DiscoveryRegistry
from src.ml.dataset_verification.verification_schema import DatasetVerificationRecord
from src.services.dataset_verification_service import DatasetVerificationRegistry

REGISTRY_DB_FILE = core_paths.get_registry_db_path()

from src.ml.dataset_matching.matching_schema import (
    DatasetMatchRecord,
    RequirementEvaluation,
    CoverageMetrics,
    MatchStatus,
    EvaluationStatus,
    DatasetMatchRequest,
    BatchMatchRequest,
)
from src.ml.dataset_matching.matching_engine import DatasetMatchingEngine


class DatasetMatchingRegistry:
    """Manages SQLite storage for Phase 23 Dataset Matches, Requirement Evaluations, and Auditable Snapshots."""

    @classmethod
    def get_db_connection(cls, db_path: Optional[Any] = None) -> sqlite3.Connection:
        path = str(db_path or core_paths.get_registry_db_path())
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        return conn

    @classmethod
    def init_db(cls, db_path: Optional[Any] = None) -> None:
        """Idempotently creates tables and indexes for dataset matching."""
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                # 1. Dataset Matches
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS dataset_matches (
                        match_id TEXT PRIMARY KEY,
                        problem_id TEXT NOT NULL,
                        requirement_id TEXT NOT NULL,
                        candidate_id TEXT NOT NULL,
                        verification_id TEXT NOT NULL,
                        match_status TEXT NOT NULL,
                        version_index INTEGER NOT NULL DEFAULT 1,
                        generated_at TEXT NOT NULL,
                        match_schema_version TEXT NOT NULL,
                        match_record_json TEXT NOT NULL
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_mat_prob ON dataset_matches(problem_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_mat_req ON dataset_matches(requirement_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_mat_cand ON dataset_matches(candidate_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_mat_ver ON dataset_matches(verification_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_mat_status ON dataset_matches(match_status)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_mat_time ON dataset_matches(generated_at)")

                # 2. Requirement Evaluations
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS requirement_evaluations (
                        evaluation_id TEXT NOT NULL,
                        match_id TEXT NOT NULL,
                        requirement_key TEXT NOT NULL,
                        requirement_category TEXT NOT NULL,
                        evaluation_status TEXT NOT NULL,
                        is_blocking INTEGER NOT NULL,
                        confidence REAL NOT NULL,
                        rationale TEXT NOT NULL,
                        evaluation_json TEXT NOT NULL,
                        PRIMARY KEY (match_id, evaluation_id),
                        FOREIGN KEY (match_id) REFERENCES dataset_matches(match_id)
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_re_mat ON requirement_evaluations(match_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_re_key ON requirement_evaluations(requirement_key)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_re_status ON requirement_evaluations(evaluation_status)")

                # 3. Match Evidence Links
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS match_evidence_links (
                        link_id TEXT PRIMARY KEY,
                        match_id TEXT NOT NULL,
                        evaluation_id TEXT NOT NULL,
                        evidence_id TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        FOREIGN KEY (match_id) REFERENCES dataset_matches(match_id)
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_mel_mat ON match_evidence_links(match_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_mel_eval ON match_evidence_links(evaluation_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_mel_evid ON match_evidence_links(evidence_id)")

                # 4. Match Conflicts
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS match_conflicts (
                        conflict_link_id TEXT PRIMARY KEY,
                        match_id TEXT NOT NULL,
                        conflict_id TEXT NOT NULL,
                        requirement_key TEXT NOT NULL,
                        details TEXT NOT NULL,
                        FOREIGN KEY (match_id) REFERENCES dataset_matches(match_id)
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_mc_mat ON match_conflicts(match_id)")

                # 5. Match Explanations
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS match_explanations (
                        match_id TEXT PRIMARY KEY,
                        explanation_json TEXT NOT NULL,
                        generated_at TEXT NOT NULL,
                        FOREIGN KEY (match_id) REFERENCES dataset_matches(match_id)
                    )
                """)
        finally:
            conn.close()

    @classmethod
    def save_match(cls, match: DatasetMatchRecord, db_path: Optional[Any] = None) -> None:
        """Persists a full DatasetMatchRecord and associated relational indexes into SQLite."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        match_json = match.model_dump_json()

        try:
            with conn:
                conn.execute("""
                    INSERT INTO dataset_matches (
                        match_id, problem_id, requirement_id, candidate_id, verification_id,
                        match_status, version_index, generated_at, match_schema_version, match_record_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(match_id) DO UPDATE SET
                        match_status = excluded.match_status,
                        version_index = excluded.version_index,
                        generated_at = excluded.generated_at,
                        match_schema_version = excluded.match_schema_version,
                        match_record_json = excluded.match_record_json
                """, (
                    match.match_id,
                    match.problem_id,
                    match.requirement_id,
                    match.candidate_id,
                    match.verification_id,
                    match.match_status.value if hasattr(match.match_status, "value") else str(match.match_status),
                    match.version_index,
                    match.generated_at,
                    match.match_schema_version,
                    match_json
                ))

                # Clear and re-populate relational child rows for this match_id
                conn.execute("DELETE FROM requirement_evaluations WHERE match_id = ?", (match.match_id,))
                conn.execute("DELETE FROM match_evidence_links WHERE match_id = ?", (match.match_id,))
                conn.execute("DELETE FROM match_conflicts WHERE match_id = ?", (match.match_id,))
                conn.execute("DELETE FROM match_explanations WHERE match_id = ?", (match.match_id,))

                for ev in match.requirement_evaluations:
                    conn.execute("""
                        INSERT OR REPLACE INTO requirement_evaluations (
                            evaluation_id, match_id, requirement_key, requirement_category,
                            evaluation_status, is_blocking, confidence, rationale, evaluation_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        ev.evaluation_id,
                        match.match_id,
                        ev.requirement_key,
                        ev.requirement_category.value if hasattr(ev.requirement_category, "value") else str(ev.requirement_category),
                        ev.evaluation_status.value if hasattr(ev.evaluation_status, "value") else str(ev.evaluation_status),
                        1 if ev.is_blocking else 0,
                        ev.confidence,
                        ev.rationale,
                        ev.model_dump_json()
                    ))

                    for eid in ev.evidence_ids:
                        link_id = f"MEL-{uuid.uuid4().hex[:8].upper()}"
                        conn.execute("""
                            INSERT INTO match_evidence_links (
                                link_id, match_id, evaluation_id, evidence_id, created_at
                            ) VALUES (?, ?, ?, ?, ?)
                        """, (link_id, match.match_id, ev.evaluation_id, eid, match.generated_at))

                for conf in match.conflicts_affecting_match:
                    c_link_id = f"MCL-{uuid.uuid4().hex[:8].upper()}"
                    cid = conf.conflict_id if hasattr(conf, "conflict_id") else conf.get("conflict_id", "UNKNOWN")
                    fld = getattr(conf, "field_name", getattr(conf, "field", "")) if not isinstance(conf, dict) else conf.get("field_name", conf.get("field", ""))
                    c_json = conf.model_dump_json() if hasattr(conf, "model_dump_json") else json.dumps(conf)
                    conn.execute("""
                        INSERT INTO match_conflicts (
                            conflict_link_id, match_id, conflict_id, requirement_key, details
                        ) VALUES (?, ?, ?, ?, ?)
                    """, (c_link_id, match.match_id, cid, fld, c_json))

                conn.execute("""
                    INSERT INTO match_explanations (match_id, explanation_json, generated_at)
                    VALUES (?, ?, ?)
                """, (match.match_id, json.dumps(match.explanation), match.generated_at))
        finally:
            conn.close()

    @classmethod
    def get_match(cls, match_id: str, db_path: Optional[Any] = None) -> Optional[DatasetMatchRecord]:
        """Retrieves a single DatasetMatchRecord by match_id."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                row = conn.execute("SELECT match_record_json FROM dataset_matches WHERE match_id = ?", (match_id,)).fetchone()
                if not row:
                    return None
                return DatasetMatchRecord.model_validate_json(row["match_record_json"])
        finally:
            conn.close()

    @classmethod
    def list_matches(cls, limit: int = 100, db_path: Optional[Any] = None) -> List[DatasetMatchRecord]:
        """Lists match records ordered by generation timestamp descending."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                rows = conn.execute("SELECT match_record_json FROM dataset_matches ORDER BY generated_at DESC LIMIT ?", (limit,)).fetchall()
                return [DatasetMatchRecord.model_validate_json(r["match_record_json"]) for r in rows]
        finally:
            conn.close()

    @classmethod
    def get_matches_by_problem(cls, problem_id: str, db_path: Optional[Any] = None) -> List[DatasetMatchRecord]:
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                rows = conn.execute("SELECT match_record_json FROM dataset_matches WHERE problem_id = ? ORDER BY generated_at DESC", (problem_id,)).fetchall()
                return [DatasetMatchRecord.model_validate_json(r["match_record_json"]) for r in rows]
        finally:
            conn.close()

    @classmethod
    def get_matches_by_candidate(cls, candidate_id: str, db_path: Optional[Any] = None) -> List[DatasetMatchRecord]:
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                rows = conn.execute("SELECT match_record_json FROM dataset_matches WHERE candidate_id = ? ORDER BY generated_at DESC", (candidate_id,)).fetchall()
                return [DatasetMatchRecord.model_validate_json(r["match_record_json"]) for r in rows]
        finally:
            conn.close()

    @classmethod
    def get_latest_version_index(cls, candidate_id: str, requirement_id: str, db_path: Optional[Any] = None) -> int:
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                row = conn.execute(
                    "SELECT MAX(version_index) as max_v FROM dataset_matches WHERE candidate_id = ? AND requirement_id = ?",
                    (candidate_id, requirement_id)
                ).fetchone()
                if row and row["max_v"] is not None:
                    return int(row["max_v"])
                return 0
        finally:
            conn.close()


class DatasetMatchingService:
    """Production service for transparent Problem–Dataset Matching intelligence."""

    def __init__(self, db_path: Optional[Any] = None):
        self.db_path = db_path
        DatasetMatchingRegistry.init_db(self.db_path)
        self.engine = DatasetMatchingEngine()

    def match_candidate(
        self,
        problem_id: str,
        requirement_id: str,
        candidate_id: str,
        verification_id: str,
    ) -> DatasetMatchRecord:
        """
        Executes strict evidence-backed problem-dataset compatibility evaluation.
        Validates lineage across Phase 19, Phase 20, Phase 21, and Phase 22.
        """
        # 1. Fetch & Validate Problem
        problem = ProblemIntelligenceRegistry.get_specification(problem_id, db_path=self.db_path)
        if not problem:
            raise ValueError(f"Problem specification '{problem_id}' not found in registry.")

        # 2. Fetch & Validate DRS
        drs = DataRequirementRegistry.get_by_id(requirement_id, db_path=self.db_path)
        if not drs:
            raise ValueError(f"Dataset requirement specification '{requirement_id}' not found in registry.")

        if drs.problem_id != problem_id:
            raise ValueError(
                f"Lineage mismatch: Requirement '{requirement_id}' belongs to problem '{drs.problem_id}', "
                f"not '{problem_id}'."
            )

        # 3. Fetch & Validate Candidate
        candidate = DiscoveryRegistry.get_candidate(candidate_id, db_path=self.db_path)
        if not candidate:
            raise ValueError(f"Dataset candidate '{candidate_id}' not found in registry.")

        # 4. Fetch & Validate Verification
        verification = DatasetVerificationRegistry.get_verification(verification_id, db_path=self.db_path)
        if not verification:
            raise ValueError(f"Dataset verification record '{verification_id}' not found in registry.")

        if verification.candidate_id != candidate_id:
            raise ValueError(
                f"Lineage mismatch: Verification '{verification_id}' verifies candidate '{verification.candidate_id}', "
                f"not '{candidate_id}'."
            )

        # 5. Version index & ID generation
        current_v = DatasetMatchingRegistry.get_latest_version_index(candidate_id, requirement_id, db_path=self.db_path)
        new_version_index = current_v + 1
        match_id = f"MAT-{uuid.uuid4().hex[:8].upper()}"

        # 6. Run Engine
        match_record = self.engine.evaluate_match(
            problem=problem,
            requirement=drs,
            candidate=candidate,
            verification=verification,
            match_id=match_id,
            version_index=new_version_index
        )

        # 7. Persist
        DatasetMatchingRegistry.save_match(match_record, db_path=self.db_path)
        return match_record

    def refresh_match(self, match_id: str) -> DatasetMatchRecord:
        """
        Refreshes a match by re-evaluating with the latest verification record for that candidate,
        creating an immutable new snapshot version while preserving historical records.
        """
        existing = DatasetMatchingRegistry.get_match(match_id, db_path=self.db_path)
        if not existing:
            raise ValueError(f"Match record '{match_id}' not found in registry.")

        # Get latest verification for candidate
        latest_ver = DatasetVerificationRegistry.get_latest_verification_for_candidate(
            existing.candidate_id, db_path=self.db_path
        )
        if not latest_ver:
            latest_ver = DatasetVerificationRegistry.get_verification(existing.verification_id, db_path=self.db_path)

        if not latest_ver:
            raise ValueError(f"No verification record available for candidate '{existing.candidate_id}'.")

        return self.match_candidate(
            problem_id=existing.problem_id,
            requirement_id=existing.requirement_id,
            candidate_id=existing.candidate_id,
            verification_id=latest_ver.verification_id
        )

    def batch_match(
        self,
        problem_id: str,
        requirement_id: str,
        candidate_ids: List[str],
    ) -> List[DatasetMatchRecord]:
        """
        Evaluates each candidate independently.
        Never ranks or compares candidates. Each candidate receives its own evidence-based match record.
        """
        results: List[DatasetMatchRecord] = []
        for cid in candidate_ids:
            # Find latest verification for candidate
            ver = DatasetVerificationRegistry.get_latest_verification_for_candidate(cid, db_path=self.db_path)
            if not ver:
                # Try finding any verification for candidate
                cand_vers = DatasetVerificationRegistry.get_records_by_candidate(cid, db_path=self.db_path)
                if cand_vers:
                    ver = cand_vers[0]

            if not ver:
                # Candidate has not been verified yet; skip or raise descriptive error
                continue

            record = self.match_candidate(
                problem_id=problem_id,
                requirement_id=requirement_id,
                candidate_id=cid,
                verification_id=ver.verification_id
            )
            results.append(record)

        return results

    def get_match(self, match_id: str) -> Optional[DatasetMatchRecord]:
        return DatasetMatchingRegistry.get_match(match_id, db_path=self.db_path)

    def list_matches(self, limit: int = 100) -> List[DatasetMatchRecord]:
        return DatasetMatchingRegistry.list_matches(limit=limit, db_path=self.db_path)

    def get_matches_by_problem(self, problem_id: str) -> List[DatasetMatchRecord]:
        return DatasetMatchingRegistry.get_matches_by_problem(problem_id, db_path=self.db_path)

    def get_matches_by_candidate(self, candidate_id: str) -> List[DatasetMatchRecord]:
        return DatasetMatchingRegistry.get_matches_by_candidate(candidate_id, db_path=self.db_path)
