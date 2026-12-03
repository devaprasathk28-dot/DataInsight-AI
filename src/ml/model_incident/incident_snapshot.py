"""
Phase 37: Incident Snapshot Engine.

Produces deterministic, immutable, point-in-time snapshots of the complete incident intelligence state.
"""

import json
import hashlib
import uuid
from typing import Dict, Any, List, Optional
from src.ml.model_incident.incident_schemas import IncidentSnapshotRecord, utc_now_iso


class IncidentSnapshotEngine:
    """Creates point-in-time immutable incident snapshots with cryptographic hashing."""

    @staticmethod
    def create_snapshot(
        fleet_id: Optional[str],
        incident_records: List[Dict[str, Any]],
        evidence_snapshot: List[Dict[str, Any]],
        timeline_snapshot: List[Dict[str, Any]],
        investigation_snapshot: List[Dict[str, Any]],
        impact_snapshot: List[Dict[str, Any]],
        causal_snapshot: List[Dict[str, Any]],
        review_snapshot: List[Dict[str, Any]],
        source_versions: Optional[Dict[str, str]] = None,
        created_at: Optional[str] = None,
    ) -> IncidentSnapshotRecord:
        """Constructs an immutable snapshot with content hashing."""
        ts = created_at or utc_now_iso()
        s_versions = source_versions or {"P31": "1.0.0", "P33": "1.0.0", "P34": "1.0.0", "P35": "1.0.0", "P36": "1.0.0", "P37": "1.0.0"}

        payload = {
            "fleet_id": fleet_id,
            "incident_records": incident_records,
            "evidence_snapshot": evidence_snapshot,
            "timeline_snapshot": timeline_snapshot,
            "investigation_snapshot": investigation_snapshot,
            "impact_snapshot": impact_snapshot,
            "causal_snapshot": causal_snapshot,
            "review_snapshot": review_snapshot,
            "source_versions": s_versions,
            "created_at": ts,
        }
        serialized = json.dumps(payload, sort_keys=True, default=str)
        content_hash = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
        snapshot_id = f"snap-inc-{content_hash[:12]}"

        return IncidentSnapshotRecord(
            snapshot_id=snapshot_id,
            fleet_id=fleet_id,
            incident_registry_version="1.0.0",
            incident_records=incident_records,
            evidence_snapshot=evidence_snapshot,
            timeline_snapshot=timeline_snapshot,
            investigation_snapshot=investigation_snapshot,
            impact_snapshot=impact_snapshot,
            causal_snapshot=causal_snapshot,
            review_snapshot=review_snapshot,
            source_versions=s_versions,
            created_at=ts,
            content_hash=content_hash,
            schema_version="P37_V1",
        )
