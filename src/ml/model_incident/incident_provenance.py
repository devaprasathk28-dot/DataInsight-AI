"""
Phase 37: Incident Provenance Engine.

Ensures every incident intelligence finding, assessment, harm evaluation, and causal claim
traces its upstream heritage without mutating P31-P36 records.
"""

import hashlib
import json
from typing import Dict, Any, List, Optional
from src.ml.model_incident.incident_schemas import IncidentProvenanceRecord, utc_now_iso


class IncidentProvenanceEngine:
    """Manages immutable cryptographic provenance for incident intelligence artifacts."""

    @staticmethod
    def compute_content_hash(payload: Dict[str, Any]) -> str:
        """Deterministically hashes payload data."""
        serialized = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    @classmethod
    def create_provenance(
        cls,
        target_id: str,
        upstream_lifecycle_ids: Optional[List[str]] = None,
        upstream_change_ids: Optional[List[str]] = None,
        upstream_fleet_ids: Optional[List[str]] = None,
        upstream_governance_ids: Optional[List[str]] = None,
        upstream_risk_ids: Optional[List[str]] = None,
        creator: str = "system",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> IncidentProvenanceRecord:
        """Creates a provenance trace record linking upstream phases (P31-P36) to P37 entities."""
        meta = metadata or {}
        hash_payload = {
            "target_id": target_id,
            "upstream_lifecycle_ids": upstream_lifecycle_ids or [],
            "upstream_change_ids": upstream_change_ids or [],
            "upstream_fleet_ids": upstream_fleet_ids or [],
            "upstream_governance_ids": upstream_governance_ids or [],
            "upstream_risk_ids": upstream_risk_ids or [],
            "creator": creator,
            "metadata": meta,
        }
        content_hash = cls.compute_content_hash(hash_payload)
        prov_id = f"prov-inc-{content_hash[:12]}"

        return IncidentProvenanceRecord(
            provenance_id=prov_id,
            target_id=target_id,
            source_phase="P37",
            upstream_lifecycle_ids=upstream_lifecycle_ids or [],
            upstream_change_ids=upstream_change_ids or [],
            upstream_fleet_ids=upstream_fleet_ids or [],
            upstream_governance_ids=upstream_governance_ids or [],
            upstream_risk_ids=upstream_risk_ids or [],
            created_at=utc_now_iso(),
            creator=creator,
            content_hash=content_hash,
            metadata=meta,
        )
