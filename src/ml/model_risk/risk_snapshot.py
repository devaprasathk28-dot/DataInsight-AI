"""
Phase 36: Risk Snapshot Engine.

Produces immutable, cryptographically hashed snapshots of risk intelligence states.
CRITICAL INVARIANTS:
- Deterministic SHA-256 content hashing.
- Immutable: No update-in-place.
- Tamper detection via digest verification.
"""

import json
import hashlib
import uuid
from typing import Dict, Any, List, Optional
from datetime import datetime, timezone

from src.ml.model_risk.risk_schemas import RiskSnapshotRecord


class RiskSnapshotEngine:
    """
    Constructs and verifies immutable risk snapshots.
    """

    @classmethod
    def compute_hash(cls, payload: Dict[str, Any]) -> str:
        """
        Computes deterministic SHA-256 hash of a JSON-serializable dictionary.
        """
        norm_json = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(norm_json.encode("utf-8")).hexdigest()

    @classmethod
    def create_snapshot(
        cls,
        risk_id: str,
        fleet_id: Optional[str] = None,
        risk_registry_version: str = "1.0.0",
        assessment_snapshot: Optional[Dict[str, Any]] = None,
        evidence_snapshot: Optional[List[Dict[str, Any]]] = None,
        control_snapshot: Optional[List[Dict[str, Any]]] = None,
        treatment_snapshot: Optional[List[Dict[str, Any]]] = None,
        review_snapshot: Optional[List[Dict[str, Any]]] = None,
        source_versions: Optional[Dict[str, str]] = None
    ) -> RiskSnapshotRecord:
        """
        Constructs an immutable content-hashed RiskSnapshotRecord.
        """
        asmt = assessment_snapshot or {}
        evi = evidence_snapshot or []
        ctrl = control_snapshot or []
        trt = treatment_snapshot or []
        rev = review_snapshot or []
        srcs = source_versions or {}

        digest_payload = {
            "risk_id": risk_id,
            "fleet_id": fleet_id,
            "version": risk_registry_version,
            "assessment": asmt,
            "evidence": evi,
            "controls": ctrl,
            "treatments": trt,
            "reviews": rev,
            "sources": srcs
        }
        content_hash = cls.compute_hash(digest_payload)
        snapshot_id = f"SNAP-RSK-{uuid.uuid4().hex[:8].upper()}"

        return RiskSnapshotRecord(
            snapshot_id=snapshot_id,
            risk_id=risk_id,
            fleet_id=fleet_id,
            risk_registry_version=risk_registry_version,
            assessment_snapshot=asmt,
            evidence_snapshot=evi,
            control_snapshot=ctrl,
            treatment_snapshot=trt,
            review_snapshot=rev,
            source_versions=srcs,
            created_at=datetime.now(timezone.utc).isoformat(),
            content_hash=content_hash,
            schema_version="1.0.0"
        )

    @classmethod
    def verify_snapshot_integrity(cls, snapshot: RiskSnapshotRecord) -> bool:
        """
        Verifies that snapshot contents match its recorded content_hash.
        """
        digest_payload = {
            "risk_id": snapshot.risk_id,
            "fleet_id": snapshot.fleet_id,
            "version": snapshot.risk_registry_version,
            "assessment": snapshot.assessment_snapshot,
            "evidence": snapshot.evidence_snapshot,
            "controls": snapshot.control_snapshot,
            "treatments": snapshot.treatment_snapshot,
            "reviews": snapshot.review_snapshot,
            "sources": snapshot.source_versions
        }
        computed = cls.compute_hash(digest_payload)
        return computed == snapshot.content_hash
