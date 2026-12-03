"""Phase 33: Validation Snapshot and Provenance Engine.

Generates deterministic SHA-256 cryptographic snapshots for immutable auditability.
"""

import hashlib
import json
from typing import Any, Dict
import uuid

from src.ml.model_validation.validation_schemas import (
    ChangeValidationRecord,
    ChangeValidationSnapshot,
)


class ValidationProvenanceEngine:
    """Calculates canonical cryptographic hashes."""

    @staticmethod
    def calculate_digest(data: Dict[str, Any]) -> str:
        """Computes deterministic SHA-256 digest of serialized dictionary."""
        serialized = json.dumps(data, sort_keys=True, default=str)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class ValidationSnapshotEngine:
    """Manages creation and verification of point-in-time validation snapshots."""

    @staticmethod
    def create_snapshot(record: ChangeValidationRecord) -> ChangeValidationSnapshot:
        """Generates an immutable cryptographic snapshot of a ChangeValidationRecord."""
        data = record.model_dump(exclude={"snapshot"})
        serialized = json.dumps(data, sort_keys=True, default=str)
        digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()

        return ChangeValidationSnapshot(
            snapshot_id=str(uuid.uuid4()),
            validation_id=record.validation_id,
            digest_sha256=digest,
            serialized_payload=serialized,
            is_immutable=True,
        )

    @staticmethod
    def verify_snapshot(snapshot: ChangeValidationSnapshot) -> bool:
        """Verifies snapshot payload integrity against digest."""
        computed = hashlib.sha256(snapshot.serialized_payload.encode("utf-8")).hexdigest()
        return computed == snapshot.digest_sha256
