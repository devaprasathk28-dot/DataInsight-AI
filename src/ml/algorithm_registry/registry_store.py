"""
Phase 25: Algorithm Registry SQLite Storage Layer.
Provides normalized, auditable, and snapshot-safe persistence for algorithm capabilities,
requirements, constraints, limitations, implementations, evidence, and provenance in data/registry.db.
"""

import sqlite3
import json
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any

import src.core.paths as core_paths
from src.ml.algorithm_registry.registry_schema import (
    AlgorithmCapabilityRecord,
    AlgorithmRegistrySnapshot,
    AlgorithmFamily,
    MLParadigm,
    RegistryStatus,
)
from src.ml.algorithm_registry.seed_registry import get_curated_seed_algorithms


class AlgorithmRegistryStore:
    """Manages SQLite storage for Phase 25 Algorithm Capabilities and Snapshots."""

    @classmethod
    def get_db_connection(cls, db_path: Optional[Any] = None) -> sqlite3.Connection:
        path = str(db_path or core_paths.REGISTRY_DB_FILE)
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        return conn

    @classmethod
    def init_db(cls, db_path: Optional[Any] = None) -> None:
        """Idempotently initializes all Phase 25 normalized tables and indexes."""
        conn = cls.get_db_connection(db_path)
        with conn:
            # 1. Main Algorithm Registry Table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS algorithm_registry (
                    algorithm_id TEXT PRIMARY KEY,
                    canonical_name TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    record_version TEXT NOT NULL DEFAULT '1.0.0',
                    registry_version TEXT NOT NULL DEFAULT '1.0.0',
                    registry_status TEXT NOT NULL DEFAULT 'ACTIVE',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    record_json TEXT NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_alg_status ON algorithm_registry(registry_status)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_alg_name ON algorithm_registry(canonical_name)")

            # 2. Algorithm Families Table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS algorithm_families (
                    algorithm_id TEXT NOT NULL,
                    family_name TEXT NOT NULL,
                    PRIMARY KEY (algorithm_id, family_name),
                    FOREIGN KEY (algorithm_id) REFERENCES algorithm_registry(algorithm_id) ON DELETE CASCADE
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_alg_fam ON algorithm_families(family_name)")

            # 3. Algorithm Paradigms Table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS algorithm_paradigms (
                    algorithm_id TEXT NOT NULL,
                    paradigm_name TEXT NOT NULL,
                    PRIMARY KEY (algorithm_id, paradigm_name),
                    FOREIGN KEY (algorithm_id) REFERENCES algorithm_registry(algorithm_id) ON DELETE CASCADE
                )
            """)

            # 4. Algorithm Tasks Table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS algorithm_tasks (
                    algorithm_id TEXT NOT NULL,
                    task_name TEXT NOT NULL,
                    PRIMARY KEY (algorithm_id, task_name),
                    FOREIGN KEY (algorithm_id) REFERENCES algorithm_registry(algorithm_id) ON DELETE CASCADE
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_alg_task ON algorithm_tasks(task_name)")

            # 5. Algorithm Modalities Table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS algorithm_modalities (
                    algorithm_id TEXT NOT NULL,
                    modality_name TEXT NOT NULL,
                    is_native INTEGER NOT NULL DEFAULT 1,
                    PRIMARY KEY (algorithm_id, modality_name),
                    FOREIGN KEY (algorithm_id) REFERENCES algorithm_registry(algorithm_id) ON DELETE CASCADE
                )
            """)

            # 6. Algorithm Requirements Table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS algorithm_requirements (
                    requirement_id TEXT PRIMARY KEY,
                    algorithm_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL,
                    is_mandatory INTEGER NOT NULL DEFAULT 1,
                    FOREIGN KEY (algorithm_id) REFERENCES algorithm_registry(algorithm_id) ON DELETE CASCADE
                )
            """)

            # 7. Algorithm Constraints Table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS algorithm_constraints (
                    constraint_id TEXT PRIMARY KEY,
                    algorithm_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    description TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    is_blocking INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY (algorithm_id) REFERENCES algorithm_registry(algorithm_id) ON DELETE CASCADE
                )
            """)

            # 8. Algorithm Limitations Table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS algorithm_limitations (
                    limitation_id TEXT PRIMARY KEY,
                    algorithm_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    description TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    FOREIGN KEY (algorithm_id) REFERENCES algorithm_registry(algorithm_id) ON DELETE CASCADE
                )
            """)

            # 9. Algorithm Implementations Table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS algorithm_implementations (
                    implementation_id TEXT PRIMARY KEY,
                    algorithm_id TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    library TEXT NOT NULL,
                    library_version TEXT NOT NULL,
                    implementation_name TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'ACTIVE',
                    FOREIGN KEY (algorithm_id) REFERENCES algorithm_registry(algorithm_id) ON DELETE CASCADE
                )
            """)

            # 10. Algorithm Evidence Table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS algorithm_evidence (
                    evidence_id TEXT PRIMARY KEY,
                    algorithm_id TEXT NOT NULL,
                    implementation_id TEXT,
                    claim_type TEXT NOT NULL,
                    claim_key TEXT NOT NULL,
                    observed_value TEXT NOT NULL,
                    normalized_value TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    source_title TEXT NOT NULL,
                    evidence_strength TEXT NOT NULL,
                    FOREIGN KEY (algorithm_id) REFERENCES algorithm_registry(algorithm_id) ON DELETE CASCADE
                )
            """)

            # 11. Algorithm Provenance Table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS algorithm_provenance (
                    provenance_id TEXT PRIMARY KEY,
                    algorithm_id TEXT NOT NULL,
                    source TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    library TEXT,
                    version TEXT,
                    license TEXT,
                    FOREIGN KEY (algorithm_id) REFERENCES algorithm_registry(algorithm_id) ON DELETE CASCADE
                )
            """)

            # 12. Algorithm Conflicts Table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS algorithm_conflicts (
                    conflict_id TEXT PRIMARY KEY,
                    algorithm_id TEXT NOT NULL,
                    claim_type TEXT NOT NULL,
                    claim_key TEXT NOT NULL,
                    source_a_id TEXT NOT NULL,
                    source_b_id TEXT NOT NULL,
                    conflict_status TEXT NOT NULL DEFAULT 'CONFLICTING',
                    FOREIGN KEY (algorithm_id) REFERENCES algorithm_registry(algorithm_id) ON DELETE CASCADE
                )
            """)

            # 13. Algorithm Registry Snapshots Table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS algorithm_registry_snapshots (
                    snapshot_id TEXT PRIMARY KEY,
                    registry_version TEXT NOT NULL,
                    algorithm_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    snapshot_json TEXT NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_alg_snap_time ON algorithm_registry_snapshots(created_at)")

    @classmethod
    def save_algorithm(cls, record: AlgorithmCapabilityRecord, db_path: Optional[Any] = None) -> None:
        """Persists or updates an AlgorithmCapabilityRecord into normalized SQLite tables."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        with conn:
            # Upsert into algorithm_registry
            conn.execute("""
                INSERT INTO algorithm_registry (
                    algorithm_id, canonical_name, display_name, record_version,
                    registry_version, registry_status, created_at, updated_at, record_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(algorithm_id) DO UPDATE SET
                    canonical_name = excluded.canonical_name,
                    display_name = excluded.display_name,
                    record_version = excluded.record_version,
                    registry_version = excluded.registry_version,
                    registry_status = excluded.registry_status,
                    updated_at = excluded.updated_at,
                    record_json = excluded.record_json
            """, (
                record.algorithm_id,
                record.canonical_name,
                record.display_name,
                record.record_version,
                record.registry_version,
                record.registry_status.value if isinstance(record.registry_status, RegistryStatus) else str(record.registry_status),
                record.created_at,
                record.updated_at,
                record.model_dump_json()
            ))

            # Delete old relational associations for clean idempotency
            conn.execute("DELETE FROM algorithm_families WHERE algorithm_id = ?", (record.algorithm_id,))
            conn.execute("DELETE FROM algorithm_paradigms WHERE algorithm_id = ?", (record.algorithm_id,))
            conn.execute("DELETE FROM algorithm_tasks WHERE algorithm_id = ?", (record.algorithm_id,))
            conn.execute("DELETE FROM algorithm_modalities WHERE algorithm_id = ?", (record.algorithm_id,))
            conn.execute("DELETE FROM algorithm_requirements WHERE algorithm_id = ?", (record.algorithm_id,))
            conn.execute("DELETE FROM algorithm_constraints WHERE algorithm_id = ?", (record.algorithm_id,))
            conn.execute("DELETE FROM algorithm_limitations WHERE algorithm_id = ?", (record.algorithm_id,))
            conn.execute("DELETE FROM algorithm_implementations WHERE algorithm_id = ?", (record.algorithm_id,))
            conn.execute("DELETE FROM algorithm_evidence WHERE algorithm_id = ?", (record.algorithm_id,))
            conn.execute("DELETE FROM algorithm_provenance WHERE algorithm_id = ?", (record.algorithm_id,))
            conn.execute("DELETE FROM algorithm_conflicts WHERE algorithm_id = ?", (record.algorithm_id,))

            # Insert families
            for fam in record.families:
                fam_str = fam.value if isinstance(fam, AlgorithmFamily) else str(fam)
                conn.execute("INSERT OR IGNORE INTO algorithm_families (algorithm_id, family_name) VALUES (?, ?)", (record.algorithm_id, fam_str))

            # Insert paradigms
            for par in record.paradigms:
                par_str = par.value if isinstance(par, MLParadigm) else str(par)
                conn.execute("INSERT OR IGNORE INTO algorithm_paradigms (algorithm_id, paradigm_name) VALUES (?, ?)", (record.algorithm_id, par_str))

            # Insert tasks
            for task in record.supported_tasks:
                task_str = task.value if hasattr(task, "value") else str(task)
                conn.execute("INSERT OR IGNORE INTO algorithm_tasks (algorithm_id, task_name) VALUES (?, ?)", (record.algorithm_id, task_str))

            # Insert modalities
            for mod in record.modality_capabilities.native_modalities:
                mod_str = mod.value if hasattr(mod, "value") else str(mod)
                conn.execute("INSERT OR IGNORE INTO algorithm_modalities (algorithm_id, modality_name, is_native) VALUES (?, ?, 1)", (record.algorithm_id, mod_str))
            for mod in record.modality_capabilities.derived_modalities:
                mod_str = mod.value if hasattr(mod, "value") else str(mod)
                conn.execute("INSERT OR IGNORE INTO algorithm_modalities (algorithm_id, modality_name, is_native) VALUES (?, ?, 0)", (record.algorithm_id, mod_str))

            # Insert requirements
            for req in record.requirements:
                conn.execute("""
                    INSERT OR REPLACE INTO algorithm_requirements (
                        requirement_id, algorithm_id, category, name, description, is_mandatory
                    ) VALUES (?, ?, ?, ?, ?, ?)
                """, (req.requirement_id, record.algorithm_id, req.category.value if hasattr(req.category, "value") else str(req.category), req.name, req.description, 1 if req.is_mandatory else 0))

            # Insert constraints
            for con in record.constraints:
                conn.execute("""
                    INSERT OR REPLACE INTO algorithm_constraints (
                        constraint_id, algorithm_id, category, description, severity, is_blocking
                    ) VALUES (?, ?, ?, ?, ?, ?)
                """, (con.constraint_id, record.algorithm_id, con.category.value if hasattr(con.category, "value") else str(con.category), con.description, con.severity.value if hasattr(con.severity, "value") else str(con.severity), 1 if con.is_blocking else 0))

            # Insert limitations
            for lim in record.limitations:
                conn.execute("""
                    INSERT OR REPLACE INTO algorithm_limitations (
                        limitation_id, algorithm_id, category, description, severity
                    ) VALUES (?, ?, ?, ?, ?)
                """, (lim.limitation_id, record.algorithm_id, lim.category.value if hasattr(lim.category, "value") else str(lim.category), lim.description, lim.severity.value if hasattr(lim.severity, "value") else str(lim.severity)))

            # Insert implementations
            for impl in record.implementations:
                conn.execute("""
                    INSERT OR REPLACE INTO algorithm_implementations (
                        implementation_id, algorithm_id, provider, library, library_version, implementation_name, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (impl.implementation_id, record.algorithm_id, impl.provider, impl.library, impl.library_version, impl.implementation_name, impl.status.value if hasattr(impl.status, "value") else str(impl.status)))

            # Insert evidence
            for evi in record.evidence:
                conn.execute("""
                    INSERT OR REPLACE INTO algorithm_evidence (
                        evidence_id, algorithm_id, implementation_id, claim_type, claim_key,
                        observed_value, normalized_value, source_type, source_title, evidence_strength
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (evi.evidence_id, record.algorithm_id, evi.implementation_id, evi.claim_type, evi.claim_key, evi.observed_value, evi.normalized_value, evi.source_type.value if hasattr(evi.source_type, "value") else str(evi.source_type), evi.source_title, evi.evidence_strength.value if hasattr(evi.evidence_strength, "value") else str(evi.evidence_strength)))

            # Insert provenance
            for prov in record.provenance:
                conn.execute("""
                    INSERT OR REPLACE INTO algorithm_provenance (
                        provenance_id, algorithm_id, source, provider, library, version, license
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (prov.provenance_id, record.algorithm_id, prov.source, prov.provider, prov.library, prov.version, prov.license))

            # Insert conflicts
            for conf in record.conflicts:
                conn.execute("""
                    INSERT OR REPLACE INTO algorithm_conflicts (
                        conflict_id, algorithm_id, claim_type, claim_key, source_a_id, source_b_id, conflict_status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (conf.conflict_id, record.algorithm_id, conf.claim_type, conf.claim_key, conf.source_a_id, conf.source_b_id, conf.conflict_status))

    @classmethod
    def get_algorithm(cls, algorithm_id: str, db_path: Optional[Any] = None) -> Optional[AlgorithmCapabilityRecord]:
        """Retrieves an AlgorithmCapabilityRecord by algorithm_id or alias."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        # 1. Exact ID match
        row = conn.execute("SELECT record_json FROM algorithm_registry WHERE algorithm_id = ?", (algorithm_id,)).fetchone()
        if row:
            return AlgorithmCapabilityRecord.model_validate_json(row["record_json"])
        
        # 2. Match by canonical name or alias
        rows = conn.execute("SELECT record_json FROM algorithm_registry").fetchall()
        for r in rows:
            rec = AlgorithmCapabilityRecord.model_validate_json(r["record_json"])
            if rec.canonical_name.lower() == algorithm_id.lower() or algorithm_id.lower() in [a.lower() for a in rec.aliases]:
                return rec
        return None

    @classmethod
    def list_algorithms(
        cls,
        family: Optional[str] = None,
        paradigm: Optional[str] = None,
        task: Optional[str] = None,
        modality: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 100,
        db_path: Optional[Any] = None
    ) -> List[AlgorithmCapabilityRecord]:
        """Queries algorithms by filtering criteria with deterministic alphabetical presentation ordering."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        
        query = "SELECT DISTINCT r.record_json FROM algorithm_registry r"
        joins = []
        conditions = []
        params = []

        if family:
            joins.append("JOIN algorithm_families f ON r.algorithm_id = f.algorithm_id")
            conditions.append("f.family_name = ?")
            params.append(family.upper())

        if paradigm:
            joins.append("JOIN algorithm_paradigms p ON r.algorithm_id = p.algorithm_id")
            conditions.append("p.paradigm_name = ?")
            params.append(paradigm.upper())

        if task:
            joins.append("JOIN algorithm_tasks t ON r.algorithm_id = t.algorithm_id")
            conditions.append("t.task_name = ?")
            params.append(task.upper())

        if modality:
            joins.append("JOIN algorithm_modalities m ON r.algorithm_id = m.algorithm_id")
            conditions.append("m.modality_name = ?")
            params.append(modality.upper())

        if status:
            conditions.append("r.registry_status = ?")
            params.append(status.upper())

        if joins:
            query += " " + " ".join(joins)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)

        query += " ORDER BY r.canonical_name ASC LIMIT ?"
        params.append(limit)

        rows = conn.execute(query, tuple(params)).fetchall()
        return [AlgorithmCapabilityRecord.model_validate_json(r["record_json"]) for r in rows]

    @classmethod
    def save_snapshot(cls, snapshot: AlgorithmRegistrySnapshot, db_path: Optional[Any] = None) -> None:
        """Persists an immutable snapshot record."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        with conn:
            conn.execute("""
                INSERT OR REPLACE INTO algorithm_registry_snapshots (
                    snapshot_id, registry_version, algorithm_count, created_at, snapshot_json
                ) VALUES (?, ?, ?, ?, ?)
            """, (
                snapshot.snapshot_id,
                snapshot.registry_version,
                snapshot.algorithm_count,
                snapshot.created_at,
                snapshot.model_dump_json()
            ))

    @classmethod
    def get_snapshot(cls, snapshot_id: str, db_path: Optional[Any] = None) -> Optional[AlgorithmRegistrySnapshot]:
        """Retrieves a snapshot by ID."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        row = conn.execute("SELECT snapshot_json FROM algorithm_registry_snapshots WHERE snapshot_id = ?", (snapshot_id,)).fetchone()
        if row:
            return AlgorithmRegistrySnapshot.model_validate_json(row["snapshot_json"])
        return None

    @classmethod
    def list_snapshots(cls, db_path: Optional[Any] = None) -> List[AlgorithmRegistrySnapshot]:
        """Lists historical snapshots in chronological order."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        rows = conn.execute("SELECT snapshot_json FROM algorithm_registry_snapshots ORDER BY created_at DESC").fetchall()
        return [AlgorithmRegistrySnapshot.model_validate_json(r["snapshot_json"]) for r in rows]

    @classmethod
    def seed_default_algorithms(cls, db_path: Optional[Any] = None) -> int:
        """Populates the database with initial curated seed algorithms idempotently."""
        cls.init_db(db_path)
        seeds = get_curated_seed_algorithms()
        for s in seeds:
            cls.save_algorithm(s, db_path=db_path)
        return len(seeds)
