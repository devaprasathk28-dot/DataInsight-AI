"""Phase 39: Cryptographic Provenance Engine for AI Crisis & Decision Intelligence."""

import hashlib
import json
from typing import List, Optional
from src.ml.model_crisis.crisis_schemas import CrisisProvenanceRecord


class CrisisProvenanceEngine:
    """Computes and validates SHA-256 cryptographic provenance chains for crisis decisions."""

    @staticmethod
    def compute_content_hash(data: dict) -> str:
        """Deterministically computes SHA-256 hash of canonical JSON representation."""
        serialized = json.dumps(data, sort_keys=True, default=str)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    @staticmethod
    def create_provenance_record(
        crisis_id: str,
        p31_obs: Optional[List[str]] = None,
        p34_fleets: Optional[List[str]] = None,
        p35_govs: Optional[List[str]] = None,
        p36_risks: Optional[List[str]] = None,
        p37_incidents: Optional[List[str]] = None,
        p38_resiliences: Optional[List[str]] = None,
        evidence_hashes: Optional[List[str]] = None,
    ) -> CrisisProvenanceRecord:
        """Constructs an immutable cryptographic provenance trail."""
        p31 = p31_obs or []
        p34 = p34_fleets or []
        p35 = p35_govs or []
        p36 = p36_risks or []
        p37 = p37_incidents or []
        p38 = p38_resiliences or []
        ev_hashes = evidence_hashes or []

        payload = {
            "crisis_id": crisis_id,
            "p31": sorted(p31),
            "p34": sorted(p34),
            "p35": sorted(p35),
            "p36": sorted(p36),
            "p37": sorted(p37),
            "p38": sorted(p38),
            "evidence_hashes": sorted(ev_hashes),
        }
        content_hash = CrisisProvenanceEngine.compute_content_hash(payload)
        prov_id = f"prov-cr-{crisis_id}-{content_hash[:8]}"

        return CrisisProvenanceRecord(
            provenance_id=prov_id,
            crisis_id=crisis_id,
            upstream_p31_observation_ids=p31,
            upstream_p34_fleet_ids=p34,
            upstream_p35_governance_ids=p35,
            upstream_p36_risk_ids=p36,
            upstream_p37_incident_ids=p37,
            upstream_p38_resilience_ids=p38,
            evidence_hashes=ev_hashes,
            content_hash=content_hash,
        )
