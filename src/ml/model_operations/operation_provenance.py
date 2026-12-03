"""Phase 40: Operational Provenance & Cryptographic Hashing Engine."""

import hashlib
import json
from typing import Dict, Any, Optional
from src.ml.model_operations.operation_schemas import OperationalProvenanceRecord


class OperationalProvenanceEngine:
    """Computes cryptographic content hashes and manages lineage provenance records."""

    @staticmethod
    def compute_content_hash(data: Dict[str, Any]) -> str:
        """Computes a deterministic SHA-256 hash for any serializable dictionary."""
        serialized = json.dumps(data, sort_keys=True, default=str)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    @staticmethod
    def create_provenance_record(
        entity_id: str,
        source_id: str,
        source_phase: str = "P39",
        source_snapshot: Optional[str] = None,
        source_evidence: Optional[list] = None,
        extra_data: Optional[Dict[str, Any]] = None,
    ) -> OperationalProvenanceRecord:
        payload = {
            "entity_id": entity_id,
            "source_phase": source_phase,
            "source_id": source_id,
            "source_snapshot": source_snapshot,
            "source_evidence": source_evidence or [],
            "extra_data": extra_data or {},
        }
        content_hash = OperationalProvenanceEngine.compute_content_hash(payload)
        return OperationalProvenanceRecord(
            entity_id=entity_id,
            source_phase=source_phase,
            source_id=source_id,
            source_snapshot=source_snapshot,
            source_evidence=source_evidence or [],
            content_hash=content_hash,
        )
