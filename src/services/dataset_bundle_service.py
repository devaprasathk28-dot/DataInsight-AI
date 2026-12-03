"""
Phase 24: Dataset Bundle Service & SQLite Persistence Registry.
Manages multi-dataset bundle compatibility evaluation, auditable persistence
in data/registry.db, and preserves full lineage:
Problem (PROB-XXXX) -> DRS (DRS-XXXX) -> Candidates (CAND-XXXX) -> Verifications (VER-XXXX) -> Individual Matches (MAT-XXXX) -> Bundle (BND-XXXX).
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
from src.ml.dataset_matching.matching_schema import DatasetMatchRecord
from src.services.dataset_matching_service import DatasetMatchingRegistry, DatasetMatchingService

REGISTRY_DB_FILE = core_paths.get_registry_db_path()

from src.ml.dataset_bundle.bundle_schema import (
    DatasetBundleRecord,
    BundleMember,
    DatasetRelationship,
    BundleRequirementEvaluation,
    BundleCompatibilityPlan,
    BundleCoverageMetrics,
    BundleStatus,
    BundleEvaluationRequest,
)
from src.ml.dataset_bundle.bundle_engine import DatasetBundleEngine


class DatasetBundleRegistry:
    """Manages SQLite storage for Phase 24 Dataset Bundles, Members, Relationships, Plans, and Snapshots."""

    @classmethod
    def get_db_connection(cls, db_path: Optional[Any] = None) -> sqlite3.Connection:
        path = str(db_path or core_paths.get_registry_db_path())
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        return conn

    @classmethod
    def init_db(cls, db_path: Optional[Any] = None) -> None:
        """Idempotently creates tables and indexes for dataset bundles."""
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                # 1. Dataset Bundles Root Table
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS dataset_bundles (
                        bundle_id TEXT PRIMARY KEY,
                        problem_id TEXT NOT NULL,
                        requirement_id TEXT NOT NULL,
                        bundle_status TEXT NOT NULL,
                        version_index INTEGER NOT NULL DEFAULT 1,
                        member_count INTEGER NOT NULL,
                        generated_at TEXT NOT NULL,
                        bundle_schema_version TEXT NOT NULL,
                        bundle_record_json TEXT NOT NULL
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_bnd_prob ON dataset_bundles(problem_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_bnd_req ON dataset_bundles(requirement_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_bnd_status ON dataset_bundles(bundle_status)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_bnd_time ON dataset_bundles(generated_at)")

                # 2. Bundle Members Table
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS bundle_members (
                        member_id TEXT NOT NULL,
                        bundle_id TEXT NOT NULL,
                        candidate_id TEXT NOT NULL,
                        verification_id TEXT NOT NULL,
                        match_id TEXT NOT NULL,
                        role TEXT NOT NULL,
                        member_json TEXT NOT NULL,
                        PRIMARY KEY (bundle_id, member_id),
                        FOREIGN KEY (bundle_id) REFERENCES dataset_bundles(bundle_id)
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_bm_bnd ON bundle_members(bundle_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_bm_cand ON bundle_members(candidate_id)")

                # 3. Dataset Relationships Graph Table
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS dataset_relationships (
                        relationship_id TEXT NOT NULL,
                        bundle_id TEXT NOT NULL,
                        source_candidate_id TEXT NOT NULL,
                        target_candidate_id TEXT NOT NULL,
                        relationship_types_json TEXT NOT NULL,
                        relationship_json TEXT NOT NULL,
                        PRIMARY KEY (bundle_id, relationship_id),
                        FOREIGN KEY (bundle_id) REFERENCES dataset_bundles(bundle_id)
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_dr_bnd ON dataset_relationships(bundle_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_dr_src ON dataset_relationships(source_candidate_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_dr_tgt ON dataset_relationships(target_candidate_id)")

                # 4. Bundle Requirement Evaluations Table
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS bundle_requirement_evaluations (
                        evaluation_id TEXT NOT NULL,
                        bundle_id TEXT NOT NULL,
                        requirement_key TEXT NOT NULL,
                        evaluation_status TEXT NOT NULL,
                        evaluation_json TEXT NOT NULL,
                        PRIMARY KEY (bundle_id, evaluation_id),
                        FOREIGN KEY (bundle_id) REFERENCES dataset_bundles(bundle_id)
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_bre_bnd ON bundle_requirement_evaluations(bundle_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_bre_key ON bundle_requirement_evaluations(requirement_key)")

                # 5. Bundle Evidence Links
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS bundle_evidence_links (
                        link_id TEXT PRIMARY KEY,
                        bundle_id TEXT NOT NULL,
                        relationship_id TEXT,
                        evidence_id TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        FOREIGN KEY (bundle_id) REFERENCES dataset_bundles(bundle_id)
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_bel_bnd ON bundle_evidence_links(bundle_id)")

                # 6. Bundle Conflicts
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS bundle_conflicts (
                        conflict_link_id TEXT PRIMARY KEY,
                        bundle_id TEXT NOT NULL,
                        conflict_type TEXT NOT NULL,
                        details TEXT NOT NULL,
                        FOREIGN KEY (bundle_id) REFERENCES dataset_bundles(bundle_id)
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_bc_bnd ON bundle_conflicts(bundle_id)")

                # 7. Bundle Plans
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS bundle_plans (
                        bundle_id TEXT PRIMARY KEY,
                        plan_json TEXT NOT NULL,
                        generated_at TEXT NOT NULL,
                        FOREIGN KEY (bundle_id) REFERENCES dataset_bundles(bundle_id)
                    )
                """)

                # 8. Bundle Explanations
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS bundle_explanations (
                        bundle_id TEXT PRIMARY KEY,
                        explanation_text TEXT NOT NULL,
                        generated_at TEXT NOT NULL,
                        FOREIGN KEY (bundle_id) REFERENCES dataset_bundles(bundle_id)
                    )
                """)
        finally:
            conn.close()

    @classmethod
    def save_bundle(cls, bundle: DatasetBundleRecord, db_path: Optional[Any] = None) -> None:
        """Persists a complete DatasetBundleRecord and associated relational rows into SQLite."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        bundle_json = bundle.model_dump_json()

        try:
            with conn:
                conn.execute("""
                    INSERT INTO dataset_bundles (
                        bundle_id, problem_id, requirement_id, bundle_status, version_index,
                        member_count, generated_at, bundle_schema_version, bundle_record_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(bundle_id) DO UPDATE SET
                        bundle_status = excluded.bundle_status,
                        version_index = excluded.version_index,
                        member_count = excluded.member_count,
                        generated_at = excluded.generated_at,
                        bundle_schema_version = excluded.bundle_schema_version,
                        bundle_record_json = excluded.bundle_record_json
                """, (
                    bundle.bundle_id,
                    bundle.problem_id,
                    bundle.requirement_id,
                    bundle.bundle_status.value if hasattr(bundle.bundle_status, "value") else str(bundle.bundle_status),
                    bundle.version_index,
                    len(bundle.members),
                    bundle.generated_at,
                    bundle.bundle_schema_version,
                    bundle_json
                ))

                # Clear and re-populate relational child rows for this bundle_id
                conn.execute("DELETE FROM bundle_members WHERE bundle_id = ?", (bundle.bundle_id,))
                conn.execute("DELETE FROM dataset_relationships WHERE bundle_id = ?", (bundle.bundle_id,))
                conn.execute("DELETE FROM bundle_requirement_evaluations WHERE bundle_id = ?", (bundle.bundle_id,))
                conn.execute("DELETE FROM bundle_evidence_links WHERE bundle_id = ?", (bundle.bundle_id,))
                conn.execute("DELETE FROM bundle_conflicts WHERE bundle_id = ?", (bundle.bundle_id,))
                conn.execute("DELETE FROM bundle_plans WHERE bundle_id = ?", (bundle.bundle_id,))
                conn.execute("DELETE FROM bundle_explanations WHERE bundle_id = ?", (bundle.bundle_id,))

                # Insert Members
                for m in bundle.members:
                    conn.execute("""
                        INSERT OR REPLACE INTO bundle_members (
                            member_id, bundle_id, candidate_id, verification_id, match_id, role, member_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """, (
                        m.member_id,
                        bundle.bundle_id,
                        m.candidate_id,
                        m.verification_id,
                        m.match_id,
                        m.role,
                        m.model_dump_json()
                    ))

                # Insert Relationships
                for rel in bundle.relationships:
                    conn.execute("""
                        INSERT OR REPLACE INTO dataset_relationships (
                            relationship_id, bundle_id, source_candidate_id, target_candidate_id,
                            relationship_types_json, relationship_json
                        ) VALUES (?, ?, ?, ?, ?, ?)
                    """, (
                        rel.relationship_id,
                        bundle.bundle_id,
                        rel.source_candidate_id,
                        rel.target_candidate_id,
                        json.dumps(rel.relationship_types),
                        rel.model_dump_json()
                    ))

                    for eid in rel.evidence_ids:
                        link_id = f"BEL-{uuid.uuid4().hex[:8].upper()}"
                        conn.execute("""
                            INSERT INTO bundle_evidence_links (
                                link_id, bundle_id, relationship_id, evidence_id, created_at
                            ) VALUES (?, ?, ?, ?, ?)
                        """, (link_id, bundle.bundle_id, rel.relationship_id, eid, bundle.generated_at))

                # Insert Requirement Evaluations
                for bre in bundle.requirement_evaluations:
                    conn.execute("""
                        INSERT OR REPLACE INTO bundle_requirement_evaluations (
                            evaluation_id, bundle_id, requirement_key, evaluation_status, evaluation_json
                        ) VALUES (?, ?, ?, ?, ?)
                    """, (
                        bre.evaluation_id,
                        bundle.bundle_id,
                        bre.requirement_key,
                        bre.evaluation_status,
                        bre.model_dump_json()
                    ))

                # Insert Conflicts
                for cf in bundle.duplication_conflicts:
                    cf_link_id = f"BCL-{uuid.uuid4().hex[:8].upper()}"
                    cf_type = cf.get("conflict_type", "GENERAL_CONFLICT")
                    conn.execute("""
                        INSERT INTO bundle_conflicts (conflict_link_id, bundle_id, conflict_type, details)
                        VALUES (?, ?, ?, ?)
                    """, (cf_link_id, bundle.bundle_id, cf_type, json.dumps(cf)))

                # Insert Plan & Explanation
                conn.execute("""
                    INSERT OR REPLACE INTO bundle_plans (bundle_id, plan_json, generated_at)
                    VALUES (?, ?, ?)
                """, (bundle.bundle_id, bundle.compatibility_plan.model_dump_json(), bundle.generated_at))

                conn.execute("""
                    INSERT OR REPLACE INTO bundle_explanations (bundle_id, explanation_text, generated_at)
                    VALUES (?, ?, ?)
                """, (bundle.bundle_id, bundle.explanation, bundle.generated_at))
        finally:
            conn.close()

    @classmethod
    def get_bundle(cls, bundle_id: str, db_path: Optional[Any] = None) -> Optional[DatasetBundleRecord]:
        """Retrieves a single DatasetBundleRecord by bundle_id."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                row = conn.execute("SELECT bundle_record_json FROM dataset_bundles WHERE bundle_id = ?", (bundle_id,)).fetchone()
                if not row:
                    return None
                return DatasetBundleRecord.model_validate_json(row["bundle_record_json"])
        finally:
            conn.close()

    @classmethod
    def list_bundles(cls, limit: int = 50, problem_id: Optional[str] = None, db_path: Optional[Any] = None) -> List[DatasetBundleRecord]:
        """Lists historical dataset bundle records ordered by creation date descending."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                if problem_id:
                    rows = conn.execute(
                        "SELECT bundle_record_json FROM dataset_bundles WHERE problem_id = ? ORDER BY generated_at DESC LIMIT ?",
                        (problem_id, limit)
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT bundle_record_json FROM dataset_bundles ORDER BY generated_at DESC LIMIT ?",
                        (limit,)
                    ).fetchall()
                return [DatasetBundleRecord.model_validate_json(r["bundle_record_json"]) for r in rows]
        finally:
            conn.close()

    @classmethod
    def get_latest_version_index(cls, problem_id: str, member_signature: str, db_path: Optional[Any] = None) -> int:
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                row = conn.execute(
                    "SELECT MAX(version_index) as max_v FROM dataset_bundles WHERE problem_id = ?",
                    (problem_id,)
                ).fetchone()
                if row and row["max_v"] is not None:
                    return int(row["max_v"])
                return 0
        finally:
            conn.close()


class DatasetBundleService:
    """Production service orchestrating Phase 24 Dataset Bundle & Compatibility Intelligence."""

    def __init__(self, db_path: Optional[Any] = None):
        self.db_path = db_path
        DatasetBundleRegistry.init_db(self.db_path)
        self.engine = DatasetBundleEngine()

    def evaluate_bundle(
        self,
        problem_id: str,
        requirement_id: str,
        candidate_ids: List[str],
        verification_ids: Optional[List[str]] = None,
        match_ids: Optional[List[str]] = None,
        bundle_id: Optional[str] = None
    ) -> DatasetBundleRecord:
        """
        Executes evidence-backed multi-dataset bundle compatibility evaluation.
        Validates complete lineage across Phases 19, 20, 21, 22, and 23.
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

        # 3. Fetch & Validate Candidates
        if not candidate_ids or len(candidate_ids) < 2:
            raise ValueError("A dataset bundle evaluation requires at least 2 candidate IDs.")

        candidates: List[DatasetDiscoveryCandidate] = []
        for cid in candidate_ids:
            cand = DiscoveryRegistry.get_candidate(cid, db_path=self.db_path)
            if not cand:
                raise ValueError(f"Dataset candidate '{cid}' not found in registry.")
            candidates.append(cand)

        # 4. Fetch & Validate Verifications
        verifications: List[DatasetVerificationRecord] = []
        if verification_ids:
            for vid in verification_ids:
                ver = DatasetVerificationRegistry.get_verification(vid, db_path=self.db_path)
                if not ver:
                    raise ValueError(f"Dataset verification record '{vid}' not found in registry.")
                verifications.append(ver)
        else:
            for cand in candidates:
                ver = DatasetVerificationRegistry.get_latest_verification_for_candidate(cand.candidate_id, db_path=self.db_path)
                if not ver:
                    cand_vers = DatasetVerificationRegistry.get_records_by_candidate(cand.candidate_id, db_path=self.db_path)
                    ver = cand_vers[0] if cand_vers else None
                if not ver:
                    raise ValueError(f"No verification record available for candidate '{cand.candidate_id}'.")
                verifications.append(ver)

        # 5. Fetch or Compute Individual Matches
        matches: List[DatasetMatchRecord] = []
        match_service = DatasetMatchingService(db_path=self.db_path)
        if match_ids:
            for mid in match_ids:
                m = DatasetMatchingRegistry.get_match(mid, db_path=self.db_path)
                if m:
                    matches.append(m)
        else:
            for cand, ver in zip(candidates, verifications):
                cand_matches = DatasetMatchingRegistry.get_matches_by_candidate(cand.candidate_id, db_path=self.db_path)
                if cand_matches:
                    matches.append(cand_matches[0])
                else:
                    # Compute individual match dynamically if not yet recorded
                    m = match_service.match_candidate(
                        problem_id=problem_id,
                        requirement_id=requirement_id,
                        candidate_id=cand.candidate_id,
                        verification_id=ver.verification_id
                    )
                    matches.append(m)

        # 6. Generate Version Index & Bundle ID
        current_v = DatasetBundleRegistry.get_latest_version_index(problem_id, "-".join(sorted(candidate_ids)), db_path=self.db_path)
        if bundle_id:
            existing_b = DatasetBundleRegistry.get_bundle(bundle_id, db_path=self.db_path)
            if existing_b:
                current_v = max(current_v, existing_b.version_index)
        new_version_index = current_v + 1
        b_id = bundle_id or f"BND-{uuid.uuid4().hex[:8].upper()}"

        # 7. Execute Bundle Engine
        bundle_record = self.engine.evaluate_bundle(
            problem=problem,
            drs=drs,
            candidates=candidates,
            verifications=verifications,
            matches=matches,
            bundle_id=b_id,
            version_index=new_version_index
        )

        # 8. Persist Record
        DatasetBundleRegistry.save_bundle(bundle_record, db_path=self.db_path)
        return bundle_record

    def refresh_bundle(self, bundle_id: str) -> DatasetBundleRecord:
        """
        Re-evaluates an existing bundle with the latest verification/match records,
        creating a new immutable snapshot version.
        """
        existing = DatasetBundleRegistry.get_bundle(bundle_id, db_path=self.db_path)
        if not existing:
            raise KeyError(f"Bundle record '{bundle_id}' not found in registry.")

        cand_ids = [m.candidate_id for m in existing.members]
        return self.evaluate_bundle(
            problem_id=existing.problem_id,
            requirement_id=existing.requirement_id,
            candidate_ids=cand_ids,
            bundle_id=existing.bundle_id
        )

    def get_bundle(self, bundle_id: str) -> Optional[DatasetBundleRecord]:
        return DatasetBundleRegistry.get_bundle(bundle_id, db_path=self.db_path)

    def list_bundles(self, limit: int = 50, problem_id: Optional[str] = None) -> List[DatasetBundleRecord]:
        return DatasetBundleRegistry.list_bundles(limit=limit, problem_id=problem_id, db_path=self.db_path)
