"""
Phase 20: Data Requirement Service & Persistence Registry.
Manages SQLite storage in data/registry.db under table 'dataset_requirements',
generates sequential DRS-XXXX identifiers, and maintains lineage with ProblemSpecification.
"""

import sqlite3
import json
from datetime import datetime, timezone
from typing import Optional, Dict, List, Any

from src.core.paths import get_registry_db_path
from src.ml.data_requirements.requirement_schema import DatasetRequirementSpecification
from src.ml.data_requirements.requirement_formulator import RequirementFormulator
from src.services.problem_intelligence_service import ProblemIntelligenceRegistry, ProblemIntelligenceService

REGISTRY_DB_FILE = get_registry_db_path()


class DataRequirementRegistry:
    """Manages SQLite persistence for Phase 20 Dataset Requirement Specifications."""

    @classmethod
    def get_db_connection(cls, db_path: Optional[Any] = None) -> sqlite3.Connection:
        path = str(db_path or get_registry_db_path())
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        return conn

    @classmethod
    def init_db(cls, db_path: Optional[Any] = None) -> None:
        """Idempotently initializes the dataset_requirements table and indexes."""
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS dataset_requirements (
                        requirement_id TEXT PRIMARY KEY,
                        problem_id TEXT NOT NULL,
                        schema_version TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        readiness TEXT NOT NULL,
                        overall_confidence REAL NOT NULL,
                        requirement_json TEXT NOT NULL,
                        FOREIGN KEY (problem_id) REFERENCES problem_specifications(problem_id)
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_dr_problem ON dataset_requirements(problem_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_dr_created ON dataset_requirements(created_at)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_dr_readiness ON dataset_requirements(readiness)")
        finally:
            conn.close()

    @classmethod
    def generate_requirement_id(cls, db_path: Optional[Any] = None) -> str:
        """Generates deterministic, sequential requirement IDs: DRS-0001, DRS-0002, etc."""
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                cursor = conn.execute(
                    "SELECT requirement_id FROM dataset_requirements WHERE requirement_id LIKE 'DRS-%' ORDER BY requirement_id DESC LIMIT 1"
                )
                row = cursor.fetchone()
                if not row:
                    return "DRS-0001"
                last_id = row["requirement_id"]
                try:
                    num = int(last_id.split("-")[1])
                    return f"DRS-{num + 1:04d}"
                except (IndexError, ValueError):
                    return f"DRS-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
        finally:
            conn.close()

    @classmethod
    def save_specification(cls, drs: DatasetRequirementSpecification, db_path: Optional[Any] = None) -> DatasetRequirementSpecification:
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        drs_json = drs.model_dump_json()

        try:
            with conn:
                conn.execute("""
                    INSERT OR REPLACE INTO dataset_requirements (
                        requirement_id, problem_id, schema_version, created_at, updated_at,
                        readiness, overall_confidence, requirement_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    drs.requirement_id,
                    drs.problem_id,
                    drs.schema_version,
                    drs.created_at,
                    drs.updated_at,
                    drs.requirement_readiness,
                    drs.overall_confidence,
                    drs_json
                ))
        finally:
            conn.close()
        return drs

    @classmethod
    def get_by_id(cls, requirement_id: str, db_path: Optional[Any] = None) -> Optional[DatasetRequirementSpecification]:
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                cursor = conn.execute(
                    "SELECT requirement_json FROM dataset_requirements WHERE requirement_id = ?",
                    (requirement_id,)
                )
                row = cursor.fetchone()
                if not row:
                    return None
                return DatasetRequirementSpecification.model_validate_json(row["requirement_json"])
        finally:
            conn.close()

    @classmethod
    def get_by_problem_id(cls, problem_id: str, db_path: Optional[Any] = None) -> Optional[DatasetRequirementSpecification]:
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                cursor = conn.execute(
                    "SELECT requirement_json FROM dataset_requirements WHERE problem_id = ? ORDER BY created_at DESC LIMIT 1",
                    (problem_id,)
                )
                row = cursor.fetchone()
                if not row:
                    return None
                return DatasetRequirementSpecification.model_validate_json(row["requirement_json"])
        finally:
            conn.close()

    @classmethod
    def list_requirements(cls, limit: int = 50, db_path: Optional[Any] = None) -> List[Dict[str, Any]]:
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                cursor = conn.execute("""
                    SELECT requirement_id, problem_id, readiness, overall_confidence, created_at, updated_at
                    FROM dataset_requirements
                    ORDER BY created_at DESC
                    LIMIT ?
                """, (limit,))
                return [dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()


class DataRequirementService:
    """High-level service coordinating requirement formulation, persistence, and refinement."""

    def __init__(self, db_path: Optional[Any] = None):
        self.db_path = db_path
        DataRequirementRegistry.init_db(self.db_path)

    def generate_requirements(self, problem_id: str) -> DatasetRequirementSpecification:
        """Loads a ProblemSpecification by problem_id and formulates a DRS v1.0."""
        prob_svc = ProblemIntelligenceService(db_path=self.db_path)
        spec = prob_svc.get_problem_by_id(problem_id)
        if not spec:
            raise KeyError(f"Problem specification '{problem_id}' does not exist in registry.")

        # Check if one already exists for this problem
        existing = DataRequirementRegistry.get_by_problem_id(problem_id, db_path=self.db_path)
        req_id = existing.requirement_id if existing else DataRequirementRegistry.generate_requirement_id(self.db_path)

        drs = RequirementFormulator.formulate(spec, requirement_id=req_id)
        return DataRequirementRegistry.save_specification(drs, db_path=self.db_path)

    def get_requirement(self, requirement_id: str) -> Optional[DatasetRequirementSpecification]:
        return DataRequirementRegistry.get_by_id(requirement_id, db_path=self.db_path)

    def get_by_problem_id(self, problem_id: str) -> Optional[DatasetRequirementSpecification]:
        return DataRequirementRegistry.get_by_problem_id(problem_id, db_path=self.db_path)

    def list_requirements(self, limit: int = 50) -> List[Dict[str, Any]]:
        return DataRequirementRegistry.list_requirements(limit=limit, db_path=self.db_path)

    def refine_requirements(self, requirement_id: str, refinement_text: str) -> DatasetRequirementSpecification:
        drs = self.get_requirement(requirement_id)
        if not drs:
            raise KeyError(f"Requirement specification '{requirement_id}' not found.")

        updated = RequirementFormulator.refine(drs, refinement_text)
        return DataRequirementRegistry.save_specification(updated, db_path=self.db_path)

    def get_conflicts(self, requirement_id: str) -> List[Dict[str, Any]]:
        drs = self.get_requirement(requirement_id)
        if not drs:
            raise KeyError(f"Requirement specification '{requirement_id}' not found.")
        return [c.model_dump() for c in drs.conflicts]

    def get_questions(self, requirement_id: str) -> List[Dict[str, Any]]:
        drs = self.get_requirement(requirement_id)
        if not drs:
            raise KeyError(f"Requirement specification '{requirement_id}' not found.")
        return drs.clarification_questions
