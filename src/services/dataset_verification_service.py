"""
Phase 22: Dataset Verification Service & SQLite Persistence Registry.
Manages factual evidence verification, auditable persistence in data/registry.db,
and maintains lineage from Candidate (CAND-XXXX) to Verification (VER-XXXX).
"""

import sqlite3
import json
from datetime import datetime, timezone
from typing import Optional, Dict, List, Any

from src.core.paths import get_registry_db_path
from src.ml.dataset_discovery.discovery_schema import DatasetDiscoveryCandidate
from src.services.dataset_discovery_service import DiscoveryRegistry
from src.ml.dataset_verification.verification_schema import (
    DatasetVerificationRecord,
    EvidenceItem,
    ConflictRecord,
    AccessibilityEvidence,
    SchemaEvidence,
    ProviderCapabilityDeclaration,
    VerificationStatus
)
from src.ml.dataset_verification.verification_engine import DatasetVerificationEngine

REGISTRY_DB_FILE = get_registry_db_path()


class DatasetVerificationRegistry:
    """Manages SQLite storage for Phase 22 Dataset Verifications, Evidence, and Conflicts."""

    @classmethod
    def get_db_connection(cls, db_path: Optional[Any] = None) -> sqlite3.Connection:
        path = str(db_path or get_registry_db_path())
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        return conn

    @classmethod
    def init_db(cls, db_path: Optional[Any] = None) -> None:
        """Idempotently creates tables and indexes for dataset verification."""
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                # 1. Dataset Verifications
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS dataset_verifications (
                        verification_id TEXT PRIMARY KEY,
                        candidate_id TEXT NOT NULL,
                        discovery_id TEXT NOT NULL,
                        canonical_dataset_id TEXT NOT NULL,
                        provider TEXT NOT NULL,
                        provider_dataset_id TEXT NOT NULL,
                        verification_status TEXT NOT NULL,
                        version_index INTEGER NOT NULL DEFAULT 1,
                        verified_at TEXT NOT NULL,
                        verification_record_json TEXT NOT NULL
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_ver_cand ON dataset_verifications(candidate_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_ver_disc ON dataset_verifications(discovery_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_ver_status ON dataset_verifications(verification_status)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_ver_time ON dataset_verifications(verified_at)")

                # 2. Verification Evidence Items
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS verification_evidence (
                        evidence_id TEXT PRIMARY KEY,
                        verification_id TEXT NOT NULL,
                        candidate_id TEXT NOT NULL,
                        claim_type TEXT NOT NULL,
                        claim_key TEXT NOT NULL,
                        source_provider TEXT NOT NULL,
                        evidence_method TEXT NOT NULL,
                        evidence_strength TEXT NOT NULL,
                        retrieved_at TEXT NOT NULL,
                        evidence_json TEXT NOT NULL,
                        FOREIGN KEY (verification_id) REFERENCES dataset_verifications(verification_id)
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_ve_ver ON verification_evidence(verification_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_ve_claim ON verification_evidence(claim_type)")

                # 3. Verification Conflicts
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS verification_conflicts (
                        conflict_id TEXT PRIMARY KEY,
                        verification_id TEXT NOT NULL,
                        candidate_id TEXT NOT NULL,
                        claim_type TEXT NOT NULL,
                        field TEXT NOT NULL,
                        severity TEXT NOT NULL,
                        resolution_status TEXT NOT NULL,
                        conflict_json TEXT NOT NULL,
                        FOREIGN KEY (verification_id) REFERENCES dataset_verifications(verification_id)
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_vc_ver ON verification_conflicts(verification_id)")

                # 4. Access Checks Snapshot Table
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS verification_access_checks (
                        verification_id TEXT PRIMARY KEY,
                        candidate_id TEXT NOT NULL,
                        access_state TEXT NOT NULL,
                        http_status INTEGER,
                        checked_at TEXT NOT NULL,
                        access_json TEXT NOT NULL,
                        FOREIGN KEY (verification_id) REFERENCES dataset_verifications(verification_id)
                    )
                """)

                # 5. Schema Snapshots Table
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS verification_schema_snapshots (
                        verification_id TEXT PRIMARY KEY,
                        candidate_id TEXT NOT NULL,
                        schema_status TEXT NOT NULL,
                        column_count INTEGER NOT NULL,
                        schema_json TEXT NOT NULL,
                        FOREIGN KEY (verification_id) REFERENCES dataset_verifications(verification_id)
                    )
                """)
        finally:
            conn.close()

    @classmethod
    def generate_verification_id(cls, db_path: Optional[Any] = None) -> str:
        """Generates deterministic, sequential verification IDs: VER-0001, VER-0002, etc."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                cursor = conn.execute(
                    "SELECT verification_id FROM dataset_verifications WHERE verification_id LIKE 'VER-%' ORDER BY verification_id DESC LIMIT 1"
                )
                row = cursor.fetchone()
                if not row:
                    return "VER-0001"
                last_id = row["verification_id"]
                try:
                    num = int(last_id.split("-")[1])
                    return f"VER-{num + 1:04d}"
                except (IndexError, ValueError):
                    return f"VER-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
        finally:
            conn.close()

    @classmethod
    def save_record(
        cls,
        record: DatasetVerificationRecord,
        db_path: Optional[Any] = None
    ) -> DatasetVerificationRecord:
        """Persists a complete DatasetVerificationRecord and its normalized child rows."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        rec_json = record.model_dump_json()

        try:
            with conn:
                # 1. Main verification record
                conn.execute("""
                    INSERT OR REPLACE INTO dataset_verifications (
                        verification_id, candidate_id, discovery_id, canonical_dataset_id,
                        provider, provider_dataset_id, verification_status, version_index,
                        verified_at, verification_record_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    record.verification_id,
                    record.candidate_id,
                    record.discovery_id,
                    record.canonical_dataset_id,
                    record.provider,
                    record.provider_dataset_id,
                    record.verification_status.value if hasattr(record.verification_status, "value") else str(record.verification_status),
                    record.version_index,
                    record.verified_at,
                    rec_json
                ))

                # 2. Evidence items
                for ev in record.evidence_items:
                    conn.execute("""
                        INSERT OR REPLACE INTO verification_evidence (
                            evidence_id, verification_id, candidate_id, claim_type,
                            claim_key, source_provider, evidence_method, evidence_strength,
                            retrieved_at, evidence_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        ev.evidence_id,
                        record.verification_id,
                        ev.candidate_id,
                        ev.claim_type.value if hasattr(ev.claim_type, "value") else str(ev.claim_type),
                        ev.claim_key,
                        ev.source_provider,
                        ev.evidence_method.value if hasattr(ev.evidence_method, "value") else str(ev.evidence_method),
                        ev.evidence_strength.value if hasattr(ev.evidence_strength, "value") else str(ev.evidence_strength),
                        ev.retrieved_at,
                        ev.model_dump_json()
                    ))

                # 3. Conflicts
                for cf in record.conflicts:
                    conn.execute("""
                        INSERT OR REPLACE INTO verification_conflicts (
                            conflict_id, verification_id, candidate_id, claim_type,
                            field, severity, resolution_status, conflict_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        cf.conflict_id,
                        record.verification_id,
                        cf.candidate_id,
                        cf.claim_type.value if hasattr(cf.claim_type, "value") else str(cf.claim_type),
                        cf.field,
                        cf.severity.value if hasattr(cf.severity, "value") else str(cf.severity),
                        cf.resolution_status.value if hasattr(cf.resolution_status, "value") else str(cf.resolution_status),
                        cf.model_dump_json()
                    ))

                # 4. Access check snapshot
                if record.accessibility:
                    conn.execute("""
                        INSERT OR REPLACE INTO verification_access_checks (
                            verification_id, candidate_id, access_state, http_status,
                            checked_at, access_json
                        ) VALUES (?, ?, ?, ?, ?, ?)
                    """, (
                        record.verification_id,
                        record.candidate_id,
                        record.accessibility.access_state.value if hasattr(record.accessibility.access_state, "value") else str(record.accessibility.access_state),
                        record.accessibility.http_status,
                        record.accessibility.checked_at,
                        record.accessibility.model_dump_json()
                    ))

                # 5. Schema snapshot
                if record.schema_info:
                    conn.execute("""
                        INSERT OR REPLACE INTO verification_schema_snapshots (
                            verification_id, candidate_id, schema_status, column_count,
                            schema_json
                        ) VALUES (?, ?, ?, ?, ?)
                    """, (
                        record.verification_id,
                        record.candidate_id,
                        record.schema_info.schema_status.value if hasattr(record.schema_info.schema_status, "value") else str(record.schema_info.schema_status),
                        len(record.schema_info.columns),
                        record.schema_info.model_dump_json()
                    ))
        finally:
            conn.close()

        return record

    @classmethod
    def get_record(
        cls,
        verification_id: str,
        db_path: Optional[Any] = None
    ) -> Optional[DatasetVerificationRecord]:
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                cursor = conn.execute(
                    "SELECT verification_record_json FROM dataset_verifications WHERE verification_id = ?",
                    (verification_id,)
                )
                row = cursor.fetchone()
                if not row:
                    return None
                return DatasetVerificationRecord.model_validate_json(row["verification_record_json"])
        finally:
            conn.close()

    save_verification = save_record
    get_verification = get_record

    @classmethod
    def get_latest_verification_for_candidate(
        cls,
        candidate_id: str,
        db_path: Optional[Any] = None
    ) -> Optional[DatasetVerificationRecord]:
        records = cls.get_records_by_candidate(candidate_id, db_path=db_path)
        return records[0] if records else None

    @classmethod
    def get_records_by_candidate(
        cls,
        candidate_id: str,
        db_path: Optional[Any] = None
    ) -> List[DatasetVerificationRecord]:
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                cursor = conn.execute(
                    "SELECT verification_record_json FROM dataset_verifications WHERE candidate_id = ? ORDER BY version_index DESC",
                    (candidate_id,)
                )
                return [DatasetVerificationRecord.model_validate_json(r["verification_record_json"]) for r in cursor.fetchall()]
        finally:
            conn.close()

    get_verifications_by_candidate = get_records_by_candidate

    @classmethod
    def list_records(
        cls,
        limit: int = 50,
        offset: int = 0,
        candidate_id: Optional[str] = None,
        db_path: Optional[Any] = None
    ) -> List[Dict[str, Any]]:
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                if candidate_id:
                    cursor = conn.execute("""
                        SELECT verification_id, candidate_id, discovery_id, provider,
                               provider_dataset_id, verification_status, version_index, verified_at
                        FROM dataset_verifications
                        WHERE candidate_id = ?
                        ORDER BY verified_at DESC
                        LIMIT ? OFFSET ?
                    """, (candidate_id, limit, offset))
                else:
                    cursor = conn.execute("""
                        SELECT verification_id, candidate_id, discovery_id, provider,
                               provider_dataset_id, verification_status, version_index, verified_at
                        FROM dataset_verifications
                        ORDER BY verified_at DESC
                        LIMIT ? OFFSET ?
                    """, (limit, offset))
                return [dict(r) for r in cursor.fetchall()]
        finally:
            conn.close()

    @classmethod
    def get_evidence_items(
        cls,
        verification_id: str,
        db_path: Optional[Any] = None
    ) -> List[EvidenceItem]:
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                cursor = conn.execute(
                    "SELECT evidence_json FROM verification_evidence WHERE verification_id = ? ORDER BY retrieved_at ASC",
                    (verification_id,)
                )
                return [EvidenceItem.model_validate_json(r["evidence_json"]) for r in cursor.fetchall()]
        finally:
            conn.close()

    @classmethod
    def get_conflicts(
        cls,
        verification_id: str,
        db_path: Optional[Any] = None
    ) -> List[ConflictRecord]:
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                cursor = conn.execute(
                    "SELECT conflict_json FROM verification_conflicts WHERE verification_id = ?",
                    (verification_id,)
                )
                return [ConflictRecord.model_validate_json(r["conflict_json"]) for r in cursor.fetchall()]
        finally:
            conn.close()


class DatasetVerificationService:
    """Service facade for Phase 22 Dataset Verification & Evidence operations."""

    def __init__(self, db_path: Optional[Any] = None, offline_mode: bool = False):
        self.db_path = db_path
        self.offline_mode = offline_mode
        self.engine = DatasetVerificationEngine(offline_mode=offline_mode)

    def verify_candidate(
        self,
        candidate_id: str,
        verification_scope: Optional[List[str]] = None,
        allow_bounded_network: bool = True,
        custom_candidate: Optional[DatasetDiscoveryCandidate] = None
    ) -> DatasetVerificationRecord:
        """Verifies a dataset discovery candidate and records factual evidence in SQLite."""
        # 1. Fetch candidate from discovery registry or use provided candidate
        candidate = custom_candidate or DiscoveryRegistry.get_candidate(candidate_id, db_path=self.db_path)
        if not candidate:
            raise KeyError(f"Dataset candidate '{candidate_id}' not found in discovery registry.")

        # 2. Generate verification ID
        ver_id = DatasetVerificationRegistry.generate_verification_id(db_path=self.db_path)

        # 3. Determine version_index (how many times this candidate has been verified)
        existing_records = DatasetVerificationRegistry.get_records_by_candidate(candidate.candidate_id, db_path=self.db_path)
        version_index = len(existing_records) + 1

        # 4. Execute factual verification engine
        record = self.engine.verify(
            candidate=candidate,
            verification_id=ver_id,
            verification_scope=verification_scope,
            allow_bounded_network=(not self.offline_mode) and allow_bounded_network,
            version_index=version_index
        )

        # 5. Persist record & evidence
        return DatasetVerificationRegistry.save_record(record, db_path=self.db_path)

    def refresh_verification(
        self,
        verification_id: str,
        allow_bounded_network: bool = True
    ) -> DatasetVerificationRecord:
        """
        Re-verifies an existing verification record by creating a NEW version snapshot.
        Preserves historical verification records for auditability.
        """
        # 1. Retrieve previous record
        prev_record = DatasetVerificationRegistry.get_record(verification_id, db_path=self.db_path)
        if not prev_record:
            raise KeyError(f"Verification record '{verification_id}' not found.")

        # 2. Retrieve candidate
        candidate = DiscoveryRegistry.get_candidate(prev_record.candidate_id, db_path=self.db_path)
        if not candidate:
            # Reconstruct minimal candidate from record identity if candidate row was pruned
            candidate = DatasetDiscoveryCandidate(
                candidate_id=prev_record.candidate_id,
                canonical_dataset_id=prev_record.canonical_dataset_id,
                provider=prev_record.provider,
                provider_dataset_id=prev_record.provider_dataset_id,
                name=prev_record.identity.dataset_title if (prev_record.identity and hasattr(prev_record.identity, "dataset_title")) else prev_record.provider_dataset_id,
                canonical_url=prev_record.identity.canonical_url if prev_record.identity else "UNKNOWN",
                source_url=prev_record.identity.canonical_url if prev_record.identity else "UNKNOWN",
                source_query_id="Q-REFRESH",
                summary="Reconstructed for refresh"
            )

        # 3. Generate new verification ID and increment version index
        new_ver_id = DatasetVerificationRegistry.generate_verification_id(db_path=self.db_path)
        new_version_index = prev_record.version_index + 1

        # 4. Execute verification
        new_record = self.engine.verify(
            candidate=candidate,
            verification_id=new_ver_id,
            allow_bounded_network=(not self.offline_mode) and allow_bounded_network,
            version_index=new_version_index
        )

        # 5. Add note linking to previous verification ID
        new_record.verification_summary += f" (Refreshed from {verification_id} v{prev_record.version_index})"

        # 6. Save new snapshot
        return DatasetVerificationRegistry.save_record(new_record, db_path=self.db_path)

    def get_verification(self, verification_id: str) -> Optional[DatasetVerificationRecord]:
        return DatasetVerificationRegistry.get_record(verification_id, db_path=self.db_path)

    def get_verifications_for_candidate(self, candidate_id: str) -> List[DatasetVerificationRecord]:
        return DatasetVerificationRegistry.get_records_by_candidate(candidate_id, db_path=self.db_path)

    def get_verification_history(self, candidate_id: str) -> List[DatasetVerificationRecord]:
        return self.get_verifications_for_candidate(candidate_id)

    def list_verifications(
        self,
        limit: int = 50,
        offset: int = 0,
        candidate_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        return DatasetVerificationRegistry.list_records(limit=limit, offset=offset, candidate_id=candidate_id, db_path=self.db_path)

    def get_evidence(self, verification_id: str) -> List[EvidenceItem]:
        rec = self.get_verification(verification_id)
        if not rec:
            raise KeyError(f"Verification record '{verification_id}' not found.")
        return rec.evidence_items

    def get_conflicts(self, verification_id: str) -> List[ConflictRecord]:
        rec = self.get_verification(verification_id)
        if not rec:
            raise KeyError(f"Verification record '{verification_id}' not found.")
        return rec.conflicts

    def get_access(self, verification_id: str) -> Optional[AccessibilityEvidence]:
        rec = self.get_verification(verification_id)
        if not rec:
            raise KeyError(f"Verification record '{verification_id}' not found.")
        return rec.accessibility

    def get_schema(self, verification_id: str) -> Optional[SchemaEvidence]:
        rec = self.get_verification(verification_id)
        if not rec:
            raise KeyError(f"Verification record '{verification_id}' not found.")
        return rec.schema_info

    def list_providers(self) -> List[ProviderCapabilityDeclaration]:
        return self.engine.list_provider_capabilities()
