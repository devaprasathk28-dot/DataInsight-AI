"""Phase 35: Governance Snapshot Engine.

Produces immutable, content-hashed snapshots of the entire governance state.
Snapshots are permanently locked and cannot be mutated in place.
"""

from typing import Dict, List, Optional, Any
from datetime import datetime, timezone
import hashlib
import json
import uuid

from src.ml.governance.governance_schemas import (
    GovernanceRegistryRecord,
    GovernanceSnapshotRecord,
)


class GovernanceSnapshotEngine:
    """Creates deterministic, content-hashed governance snapshots."""

    @staticmethod
    def create_snapshot(
        registry: GovernanceRegistryRecord,
    ) -> GovernanceSnapshotRecord:
        """Constructs an immutable content-hashed snapshot from a governance registry."""
        evidence_snap = [e.model_dump() for e in registry.evidence_records]
        assessment_snap = [a.model_dump() for a in registry.assessments]
        finding_snap = [f.model_dump() for f in registry.findings]
        review_snap = [r.model_dump() for r in registry.reviews]

        payload = {
            "governance_id": registry.governance_id,
            "policy": registry.policy.model_dump(),
            "requirements": [r.model_dump() for r in registry.requirements],
            "controls": [c.model_dump() for c in registry.controls],
            "evidence": evidence_snap,
            "assessments": assessment_snap,
            "findings": finding_snap,
            "reviews": review_snap,
            "conflicts": [cnf.model_dump() for cnf in registry.conflicts],
        }

        canonical_json = json.dumps(payload, sort_keys=True, default=str)
        content_hash = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()

        return GovernanceSnapshotRecord(
            governance_id=registry.governance_id,
            requirement_registry_version=registry.policy.version,
            control_registry_version="1.0.0",
            evidence_snapshot=evidence_snap,
            assessment_snapshot=assessment_snap,
            finding_snapshot=finding_snap,
            review_snapshot=review_snap,
            source_versions={"policy_version": registry.policy.version, "schema_version": "1.0.0"},
            created_at=datetime.now(timezone.utc).isoformat(),
            content_hash=content_hash,
            schema_version="1.0.0",
        )

    @staticmethod
    def verify_snapshot_integrity(snapshot: GovernanceSnapshotRecord, payload: Dict[str, Any]) -> bool:
        """Verifies that payload matches the recorded content hash."""
        canonical_json = json.dumps(payload, sort_keys=True, default=str)
        computed_hash = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
        return computed_hash == snapshot.content_hash
