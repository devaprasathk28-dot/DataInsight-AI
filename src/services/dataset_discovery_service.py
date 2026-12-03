"""
Phase 21: Dataset Discovery Service & SQLite Persistence Registry.
Manages discovery execution, query/candidate persistence in data/registry.db,
and maintains lineage from DatasetRequirementSpecification (DRS-XXXX) to DiscoverySession (DISC-XXXX).
"""

import sqlite3
import json
from datetime import datetime, timezone
from typing import Optional, Dict, List, Any

from src.core.paths import get_registry_db_path
from src.ml.dataset_discovery.discovery_schema import (
    DiscoverySession, DatasetDiscoveryCandidate, DiscoveryQuery,
    ProviderHealth, DatasetSourceCapabilities
)
from src.ml.dataset_discovery.discovery_executor import DiscoveryExecutor
from src.ml.dataset_discovery.provider_registry import DatasetSourceRegistry
from src.services.data_requirement_service import DataRequirementRegistry

REGISTRY_DB_FILE = get_registry_db_path()


class DiscoveryRegistry:
    """Manages SQLite storage for Phase 21 Discovery Sessions, Queries, and Candidates."""

    @classmethod
    def get_db_connection(cls, db_path: Optional[Any] = None) -> sqlite3.Connection:
        path = str(db_path or get_registry_db_path())
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        return conn

    @classmethod
    def init_db(cls, db_path: Optional[Any] = None) -> None:
        """Idempotently creates tables and indexes for dataset discovery."""
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                # 1. Discovery Sessions
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS discovery_sessions (
                        discovery_id TEXT PRIMARY KEY,
                        requirement_id TEXT NOT NULL,
                        schema_version TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        completed_at TEXT,
                        status TEXT NOT NULL,
                        candidate_count INTEGER NOT NULL,
                        unique_candidate_count INTEGER NOT NULL,
                        session_json TEXT NOT NULL,
                        FOREIGN KEY (requirement_id) REFERENCES dataset_requirements(requirement_id)
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_disc_req ON discovery_sessions(requirement_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_disc_created ON discovery_sessions(created_at)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_disc_status ON discovery_sessions(status)")

                # 2. Discovery Queries
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS discovery_queries (
                        query_id TEXT PRIMARY KEY,
                        discovery_id TEXT NOT NULL,
                        provider TEXT NOT NULL,
                        query_text TEXT NOT NULL,
                        result_count INTEGER NOT NULL,
                        query_json TEXT NOT NULL,
                        FOREIGN KEY (discovery_id) REFERENCES discovery_sessions(discovery_id)
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_dq_disc ON discovery_queries(discovery_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_dq_prov ON discovery_queries(provider)")

                # 3. Discovered Candidates
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS dataset_candidates (
                        candidate_id TEXT PRIMARY KEY,
                        discovery_id TEXT NOT NULL,
                        canonical_dataset_id TEXT NOT NULL,
                        provider TEXT NOT NULL,
                        provider_dataset_id TEXT NOT NULL,
                        name TEXT NOT NULL,
                        license TEXT,
                        candidate_json TEXT NOT NULL,
                        FOREIGN KEY (discovery_id) REFERENCES discovery_sessions(discovery_id)
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_dc_disc ON dataset_candidates(discovery_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_dc_canonical ON dataset_candidates(canonical_dataset_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_dc_prov ON dataset_candidates(provider)")

                # 4. Duplicate Relations
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS dataset_candidate_duplicates (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        discovery_id TEXT NOT NULL,
                        candidate_id_a TEXT NOT NULL,
                        candidate_id_b TEXT NOT NULL,
                        match_level TEXT NOT NULL,
                        reason TEXT,
                        FOREIGN KEY (discovery_id) REFERENCES discovery_sessions(discovery_id)
                    )
                """)
        finally:
            conn.close()

    @classmethod
    def generate_discovery_id(cls, db_path: Optional[Any] = None) -> str:
        """Generates deterministic, sequential discovery IDs: DISC-0001, DISC-0002, etc."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                cursor = conn.execute(
                    "SELECT discovery_id FROM discovery_sessions WHERE discovery_id LIKE 'DISC-%' ORDER BY discovery_id DESC LIMIT 1"
                )
                row = cursor.fetchone()
                if not row:
                    return "DISC-0001"
                last_id = row["discovery_id"]
                try:
                    num = int(last_id.split("-")[1])
                    return f"DISC-{num + 1:04d}"
                except (IndexError, ValueError):
                    return f"DISC-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
        finally:
            conn.close()

    @classmethod
    def save_session(cls, session: DiscoverySession, db_path: Optional[Any] = None) -> DiscoverySession:
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        sess_json = session.model_dump_json()

        try:
            with conn:
                conn.execute("""
                    INSERT OR REPLACE INTO discovery_sessions (
                        discovery_id, requirement_id, schema_version, created_at,
                        completed_at, status, candidate_count, unique_candidate_count, session_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    session.discovery_id,
                    session.requirement_id,
                    session.schema_version,
                    session.started_at,
                    session.completed_at,
                    session.status,
                    session.candidate_count,
                    session.unique_candidate_count,
                    sess_json
                ))

                for q in session.queries:
                    conn.execute("""
                        INSERT OR REPLACE INTO discovery_queries (
                            query_id, discovery_id, provider, query_text, result_count, query_json
                        ) VALUES (?, ?, ?, ?, ?, ?)
                    """, (
                        q.query_id,
                        session.discovery_id,
                        q.provider,
                        q.query_text,
                        q.result_count,
                        q.model_dump_json()
                    ))

                for c in session.candidates:
                    conn.execute("""
                        INSERT OR REPLACE INTO dataset_candidates (
                            candidate_id, discovery_id, canonical_dataset_id, provider,
                            provider_dataset_id, name, license, candidate_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        c.candidate_id,
                        session.discovery_id,
                        c.canonical_dataset_id,
                        c.provider,
                        c.provider_dataset_id,
                        c.name,
                        c.license,
                        c.model_dump_json()
                    ))
        finally:
            conn.close()

        return session

    @classmethod
    def get_session(cls, discovery_id: str, db_path: Optional[Any] = None) -> Optional[DiscoverySession]:
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                cursor = conn.execute("SELECT session_json FROM discovery_sessions WHERE discovery_id = ?", (discovery_id,))
                row = cursor.fetchone()
                if not row:
                    return None
                return DiscoverySession.model_validate_json(row["session_json"])
        finally:
            conn.close()

    @classmethod
    def list_sessions(cls, limit: int = 50, offset: int = 0, db_path: Optional[Any] = None) -> List[Dict[str, Any]]:
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                cursor = conn.execute("""
                    SELECT discovery_id, requirement_id, status, candidate_count, unique_candidate_count, created_at, completed_at
                    FROM discovery_sessions
                    ORDER BY created_at DESC
                    LIMIT ? OFFSET ?
                """, (limit, offset))
                return [dict(r) for r in cursor.fetchall()]
        finally:
            conn.close()

    @classmethod
    def get_candidates(cls, discovery_id: str, db_path: Optional[Any] = None) -> List[DatasetDiscoveryCandidate]:
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                cursor = conn.execute("SELECT candidate_json FROM dataset_candidates WHERE discovery_id = ?", (discovery_id,))
                return [DatasetDiscoveryCandidate.model_validate_json(r["candidate_json"]) for r in cursor.fetchall()]
        finally:
            conn.close()

    @classmethod
    def get_candidate(cls, candidate_id: str, db_path: Optional[Any] = None) -> Optional[DatasetDiscoveryCandidate]:
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                cursor = conn.execute("SELECT candidate_json FROM dataset_candidates WHERE candidate_id = ?", (candidate_id,))
                row = cursor.fetchone()
                if not row:
                    return None
                return DatasetDiscoveryCandidate.model_validate_json(row["candidate_json"])
        finally:
            conn.close()

    @classmethod
    def save_candidate(cls, candidate: DatasetDiscoveryCandidate, db_path: Optional[Any] = None) -> DatasetDiscoveryCandidate:
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                conn.execute("""
                    INSERT OR REPLACE INTO dataset_candidates (
                        candidate_id, discovery_id, canonical_dataset_id, provider,
                        provider_dataset_id, name, license, candidate_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    candidate.candidate_id,
                    getattr(candidate, "discovery_id", "DISC-0000") or "DISC-0000",
                    candidate.canonical_dataset_id,
                    candidate.provider,
                    candidate.provider_dataset_id,
                    candidate.name,
                    candidate.license,
                    candidate.model_dump_json()
                ))
        finally:
            conn.close()
        return candidate

    @classmethod
    def save_candidates(cls, candidates: List[DatasetDiscoveryCandidate], db_path: Optional[Any] = None) -> List[DatasetDiscoveryCandidate]:
        for c in candidates:
            cls.save_candidate(c, db_path=db_path)
        return candidates


class DatasetDiscoveryService:
    """Service facade for Phase 21 Dataset Discovery operations."""

    def __init__(self, db_path: Optional[Any] = None, offline_mode: bool = False):
        self.db_path = db_path
        self.offline_mode = offline_mode
        self.registry = DatasetSourceRegistry(offline_mode=offline_mode)
        self.executor = DiscoveryExecutor(registry=self.registry, offline_mode=offline_mode)

    def discover(
        self,
        requirement_id: str,
        providers: Optional[List[str]] = None,
        max_results_per_provider: int = 25,
        max_queries_per_provider: int = 5,
        use_cache: bool = True
    ) -> DiscoverySession:
        """Executes dataset discovery for a given DRS identifier and persists results."""
        # 1. Load DRS from Phase 20 Registry
        drs = DataRequirementRegistry.get_by_id(requirement_id, db_path=self.db_path)
        if not drs:
            raise KeyError(f"Dataset requirement specification '{requirement_id}' not found.")

        # 2. Generate Discovery ID
        disc_id = DiscoveryRegistry.generate_discovery_id(db_path=self.db_path)

        # 3. Execute Discovery
        session = self.executor.execute_discovery(
            drs=drs,
            discovery_id=disc_id,
            providers=providers,
            max_results_per_provider=max_results_per_provider,
            max_queries_per_provider=max_queries_per_provider,
            use_cache=use_cache
        )

        # 4. Persist in SQLite
        return DiscoveryRegistry.save_session(session, db_path=self.db_path)

    def get_discovery(self, discovery_id: str) -> Optional[DiscoverySession]:
        return DiscoveryRegistry.get_session(discovery_id, db_path=self.db_path)

    def list_discoveries(self, limit: int = 50) -> List[Dict[str, Any]]:
        return DiscoveryRegistry.list_sessions(limit=limit, db_path=self.db_path)

    def get_candidates(self, discovery_id: str) -> List[DatasetDiscoveryCandidate]:
        return DiscoveryRegistry.get_candidates(discovery_id, db_path=self.db_path)

    def get_candidate(self, candidate_id: str) -> Optional[DatasetDiscoveryCandidate]:
        return DiscoveryRegistry.get_candidate(candidate_id, db_path=self.db_path)

    def get_queries(self, discovery_id: str) -> List[Dict[str, Any]]:
        session = self.get_discovery(discovery_id)
        if not session:
            raise KeyError(f"Discovery session '{discovery_id}' not found.")
        return [q.model_dump() for q in session.queries]

    def get_errors(self, discovery_id: str) -> List[Dict[str, Any]]:
        session = self.get_discovery(discovery_id)
        if not session:
            raise KeyError(f"Discovery session '{discovery_id}' not found.")
        return [e.model_dump() for e in session.errors]

    def list_providers(self) -> List[DatasetSourceCapabilities]:
        return self.registry.list_providers()

    def check_provider_health(self, provider_id: str) -> ProviderHealth:
        return self.registry.check_provider_health(provider_id)
