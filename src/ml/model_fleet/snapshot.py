"""Phase 34: Snapshot and Provenance Engines.

Generates immutable, cryptographically verifiable SHA-256 snapshots of
Model Fleet records to guarantee auditability and tamper-evidence.
"""

from typing import Dict, Any, Optional
import hashlib
import json
import uuid
from datetime import datetime, timezone

from src.ml.model_fleet.fleet_schemas import (
    ModelFleetRecord,
    ModelFleetSnapshot,
    FleetProvenanceRecord,
)


class SnapshotEngine:
    """Computes reproducible, canonical cryptographic snapshots of model fleets."""

    @staticmethod
    def create_snapshot(
        fleet_record: ModelFleetRecord,
        software_version: str = "3.14.0",
        schema_version: str = "p34.v1",
    ) -> ModelFleetSnapshot:
        """Generates an immutable snapshot with a SHA-256 digest."""
        data = fleet_record.model_dump(exclude={"snapshot"})
        serialized = json.dumps(data, sort_keys=True, default=str)
        digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()

        return ModelFleetSnapshot(
            snapshot_id=f"fltsnap-{uuid.uuid4().hex[:8]}",
            fleet_id=fleet_record.fleet_id,
            digest_sha256=digest,
            policy_version=fleet_record.policy.version if fleet_record.policy else "1.0.0",
            software_version=software_version,
            schema_version=schema_version,
            serialized_payload=serialized,
        )

    @staticmethod
    def verify_snapshot(snapshot: ModelFleetSnapshot) -> bool:
        """Verifies integrity of a snapshot payload against its digest."""
        computed = hashlib.sha256(snapshot.serialized_payload.encode("utf-8")).hexdigest()
        return computed == snapshot.digest_sha256


class ProvenanceEngine:
    """Manages provenance tracking for fleet snapshots and governance events."""

    @staticmethod
    def record_provenance(
        snapshot: ModelFleetSnapshot,
        initiator: str = "SYSTEM_GOVERNANCE",
        reason: str = "Fleet state snapshot computation",
    ) -> FleetProvenanceRecord:
        """Creates an audit provenance record."""
        return FleetProvenanceRecord(
            fleet_id=snapshot.fleet_id,
            snapshot_id=snapshot.snapshot_id,
            digest_sha256=snapshot.digest_sha256,
            initiator=initiator,
            reason=reason,
        )
