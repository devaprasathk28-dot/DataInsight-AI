"""
Phase 19: Problem Intelligence Service & Registry.
Manages SQLite persistence of Problem Specifications in data/registry.db,
generates sequential PI-XXXX problem identifiers, coordinates analysis,
and executes iterative non-destructive refinement workflows.
"""

import sqlite3
import json
import os
from datetime import datetime
from typing import Optional, Dict, List, Any

from src.core.paths import get_registry_db_path
from src.ml.problem_intelligence.problem_schema import ProblemSpecification
from src.ml.problem_intelligence.problem_formulator import ProblemFormulator

REGISTRY_DB_FILE = get_registry_db_path()


class ProblemIntelligenceRegistry:
    """Manages SQLite storage and retrieval of Problem Specifications in data/registry.db."""

    @classmethod
    def get_db_connection(cls, db_path: Optional[Any] = None) -> sqlite3.Connection:
        path = str(db_path or get_registry_db_path())
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        return conn

    @classmethod
    def init_db(cls, db_path: Optional[Any] = None) -> None:
        """Idempotently initializes all Phase 19 SQLite tables."""
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS problem_specifications (
                        problem_id TEXT PRIMARY KEY,
                        schema_version TEXT NOT NULL,
                        original_user_prompt TEXT NOT NULL,
                        domain TEXT NOT NULL,
                        subdomain TEXT,
                        objective TEXT NOT NULL,
                        problem_statement TEXT NOT NULL,
                        ml_paradigm TEXT NOT NULL,
                        task_type TEXT NOT NULL,
                        target_concept TEXT,
                        target_status TEXT NOT NULL,
                        target_type TEXT NOT NULL,
                        output_description TEXT,
                        data_modality TEXT NOT NULL,
                        label_requirements TEXT NOT NULL,
                        label_availability TEXT NOT NULL,
                        expected_prediction_horizon TEXT,
                        granularity TEXT,
                        deployment_context TEXT NOT NULL,
                        risk_sensitivity INTEGER NOT NULL,
                        risk_context TEXT NOT NULL,
                        overall_confidence REAL NOT NULL,
                        interpretation_status TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        specification_json TEXT NOT NULL
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_ps_created ON problem_specifications(created_at)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_ps_domain ON problem_specifications(domain)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_ps_status ON problem_specifications(interpretation_status)")
        finally:
            conn.close()

    @classmethod
    def generate_problem_id(cls, db_path: Optional[Any] = None) -> str:
        """Generates deterministic, sequential problem IDs: PI-0001, PI-0002, etc."""
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                cursor = conn.execute(
                    "SELECT problem_id FROM problem_specifications WHERE problem_id LIKE 'PI-%' ORDER BY problem_id DESC LIMIT 1"
                )
                row = cursor.fetchone()
                if not row:
                    return "PI-0001"
                last_id = row["problem_id"]
                try:
                    num = int(last_id.split("-")[1])
                    return f"PI-{num + 1:04d}"
                except (IndexError, ValueError):
                    return f"PI-{datetime.utcnow().strftime('%Y%m%d%H%M%S')}"
        finally:
            conn.close()

    @classmethod
    def save_specification(cls, spec: ProblemSpecification, db_path: Optional[Any] = None) -> ProblemSpecification:
        """Persists or updates a ProblemSpecification in SQLite."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        spec_json = spec.model_dump_json()

        try:
            with conn:
                conn.execute("""
                    INSERT OR REPLACE INTO problem_specifications (
                        problem_id, schema_version, original_user_prompt, domain, subdomain,
                        objective, problem_statement, ml_paradigm, task_type, target_concept,
                        target_status, target_type, output_description, data_modality,
                        label_requirements, label_availability, expected_prediction_horizon,
                        granularity, deployment_context, risk_sensitivity, risk_context,
                        overall_confidence, interpretation_status, created_at, specification_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    spec.problem_id,
                    spec.schema_version,
                    spec.original_user_prompt,
                    spec.domain,
                    spec.subdomain,
                    spec.objective,
                    spec.problem_statement,
                    spec.ml_paradigm,
                    spec.task_type,
                    spec.target_concept,
                    spec.target_status,
                    spec.target_type,
                    spec.output_description,
                    spec.data_modality,
                    spec.label_requirements,
                    spec.label_availability,
                    spec.expected_prediction_horizon,
                    spec.granularity,
                    spec.deployment_context,
                    1 if spec.risk_sensitivity else 0,
                    spec.risk_context,
                    spec.overall_confidence,
                    spec.interpretation_status,
                    spec.created_at,
                    spec_json
                ))
        finally:
            conn.close()

        return spec

    @classmethod
    def get_specification(cls, problem_id: str, db_path: Optional[Any] = None) -> Optional[ProblemSpecification]:
        """Retrieves a ProblemSpecification by ID."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                cursor = conn.execute("SELECT specification_json FROM problem_specifications WHERE problem_id = ?", (problem_id,))
                row = cursor.fetchone()
                if not row:
                    return None
                data = json.loads(row["specification_json"])
                return ProblemSpecification.model_validate(data)
        finally:
            conn.close()

    @classmethod
    def list_specifications(cls, limit: int = 50, db_path: Optional[Any] = None) -> List[Dict[str, Any]]:
        """Lists problem specifications summary rows sorted by created_at descending."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                cursor = conn.execute("""
                    SELECT problem_id, original_user_prompt, domain, subdomain, objective,
                           ml_paradigm, task_type, target_concept, overall_confidence,
                           interpretation_status, created_at
                    FROM problem_specifications
                    ORDER BY created_at DESC
                    LIMIT ?
                """, (limit,))
                rows = cursor.fetchall()
                return [dict(r) for r in rows]
        finally:
            conn.close()


class ProblemIntelligenceService:
    """High-level application service for Problem Intelligence."""

    def __init__(self, db_path: Optional[Any] = None):
        self.db_path = db_path
        ProblemIntelligenceRegistry.init_db(self.db_path)

    def analyze_problem(self, prompt: str) -> ProblemSpecification:
        """Formulates and registers a new ProblemSpecification from natural language."""
        if not prompt or not prompt.strip():
            raise ValueError("Problem description prompt cannot be empty.")

        problem_id = ProblemIntelligenceRegistry.generate_problem_id(self.db_path)
        spec = ProblemFormulator.formulate(prompt=prompt, problem_id=problem_id)
        saved = ProblemIntelligenceRegistry.save_specification(spec, self.db_path)
        return saved

    def refine_problem(
        self,
        problem_id: str,
        refinement_text: str,
        answers: Optional[Dict[str, str]] = None
    ) -> ProblemSpecification:
        """Refines an existing problem specification based on user input or answers."""
        existing = ProblemIntelligenceRegistry.get_specification(problem_id, self.db_path)
        if not existing:
            raise KeyError(f"Problem specification '{problem_id}' not found.")

        updated = ProblemFormulator.refine(
            spec=existing,
            refinement_text=refinement_text,
            answers=answers
        )
        saved = ProblemIntelligenceRegistry.save_specification(updated, self.db_path)
        return saved

    def get_problem_by_id(self, problem_id: str) -> Optional[ProblemSpecification]:
        return ProblemIntelligenceRegistry.get_specification(problem_id, self.db_path)

    def list_problems(self, limit: int = 50) -> List[Dict[str, Any]]:
        return ProblemIntelligenceRegistry.list_specifications(limit=limit, db_path=self.db_path)

    def get_evidence(self, problem_id: str) -> Dict[str, Any]:
        spec = self.get_problem_by_id(problem_id)
        if not spec:
            raise KeyError(f"Problem specification '{problem_id}' not found.")
        return {
            "problem_id": spec.problem_id,
            "overall_confidence": spec.overall_confidence,
            "field_confidence": {k: v.model_dump() for k, v in spec.field_confidence.items()},
            "evidence_spans": [span.model_dump() for span in spec.evidence_spans]
        }

    def get_questions(self, problem_id: str) -> List[Dict[str, Any]]:
        spec = self.get_problem_by_id(problem_id)
        if not spec:
            raise KeyError(f"Problem specification '{problem_id}' not found.")
        return [q.model_dump() for q in spec.clarification_questions]
