"""Phase 32: Model Change Provenance & Snapshot Engine.

Provides SHA-256 cryptographic provenance digest computation and immutable snapshotting.
"""

from typing import Any, Dict
import hashlib
import json
from datetime import datetime, timezone
import uuid

from src.ml.model_change.change_schemas import (
    ModelChangeRequest,
    ModelChangeSnapshot,
)


class ChangeProvenanceEngine:
    """Computes immutable cryptographic digests for change requests."""

    @staticmethod
    def compute_digest(change_request: ModelChangeRequest) -> str:
        """Computes SHA-256 digest of deterministic serialized change request data."""
        payload = change_request.model_dump(
            exclude={"snapshot_id", "updated_at"},
            mode="json",
        )
        serialized = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class ChangeSnapshotEngine:
    """Creates immutable, cryptographically verifiable snapshots."""

    @staticmethod
    def create_snapshot(change_request: ModelChangeRequest) -> ModelChangeSnapshot:
        """Instantiates an immutable snapshot with cryptographic digest."""
        digest = ChangeProvenanceEngine.compute_digest(change_request)
        snapshot_id = f"snap-cr-{uuid.uuid4().hex[:12]}"
        
        # Link snapshot ID into request
        change_request.snapshot_id = snapshot_id

        return ModelChangeSnapshot(
            snapshot_id=snapshot_id,
            change_request_id=change_request.change_request_id,
            change_request=change_request.model_copy(deep=True),
            digest_sha256=digest,
            created_at=datetime.now(timezone.utc).isoformat(),
            is_immutable=True,
        )

    @staticmethod
    def verify_snapshot_integrity(snapshot: ModelChangeSnapshot) -> bool:
        """Verifies that the snapshot content matches its digest."""
        computed = ChangeProvenanceEngine.compute_digest(snapshot.change_request)
        return computed == snapshot.digest_sha256
