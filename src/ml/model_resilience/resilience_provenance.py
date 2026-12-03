"""
Phase 38: Cryptographic Provenance Engine for Resilience & Recovery Intelligence.

Generates SHA-256 hashes linking P31 observations, P34 fleet dependencies,
P35 governance evidence, P36 risk evidence, P37 incident/harm records, and P38 resilience assessments.
"""

import hashlib
import json
import uuid
from typing import List, Optional, Dict, Any

from src.ml.model_resilience.resilience_schemas import ResilienceProvenanceRecord


class ResilienceProvenanceEngine:
    """Computes deterministic cryptographic hashes across multi-phase upstream evidence."""

    @staticmethod
    def create_provenance(
        resilience_id: str,
        p31_observation_ids: Optional[List[str]] = None,
        p34_fleet_ids: Optional[List[str]] = None,
        p34_dependency_ids: Optional[List[str]] = None,
        p35_governance_ids: Optional[List[str]] = None,
        p36_risk_ids: Optional[List[str]] = None,
        p37_incident_ids: Optional[List[str]] = None,
        p37_harm_ids: Optional[List[str]] = None,
        p37_safety_event_ids: Optional[List[str]] = None,
    ) -> ResilienceProvenanceRecord:
        prov_id = f"PROV-RES-{uuid.uuid4().hex[:10]}"
        p31_ids = sorted(p31_observation_ids or [])
        p34_f = sorted(p34_fleet_ids or [])
        p34_d = sorted(p34_dependency_ids or [])
        p35_ids = sorted(p35_governance_ids or [])
        p36_ids = sorted(p36_risk_ids or [])
        p37_i = sorted(p37_incident_ids or [])
        p37_h = sorted(p37_harm_ids or [])
        p37_s = sorted(p37_safety_event_ids or [])

        payload = {
            "resilience_id": resilience_id,
            "p31": p31_ids,
            "p34_fleet": p34_f,
            "p34_dep": p34_d,
            "p35": p35_ids,
            "p36": p36_ids,
            "p37_inc": p37_i,
            "p37_harm": p37_h,
            "p37_safety": p37_s,
        }
        encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
        prov_hash = hashlib.sha256(encoded).hexdigest()

        return ResilienceProvenanceRecord(
            provenance_id=prov_id,
            resilience_id=resilience_id,
            p31_observation_ids=p31_ids,
            p34_fleet_ids=p34_f,
            p34_dependency_ids=p34_d,
            p35_governance_ids=p35_ids,
            p36_risk_ids=p36_ids,
            p37_incident_ids=p37_i,
            p37_harm_ids=p37_h,
            p37_safety_event_ids=p37_s,
            provenance_hash=prov_hash,
        )

    @staticmethod
    def verify_provenance(record: ResilienceProvenanceRecord) -> bool:
        payload = {
            "resilience_id": record.resilience_id,
            "p31": sorted(record.p31_observation_ids),
            "p34_fleet": sorted(record.p34_fleet_ids),
            "p34_dep": sorted(record.p34_dependency_ids),
            "p35": sorted(record.p35_governance_ids),
            "p36": sorted(record.p36_risk_ids),
            "p37_inc": sorted(record.p37_incident_ids),
            "p37_harm": sorted(record.p37_harm_ids),
            "p37_safety": sorted(record.p37_safety_event_ids),
        }
        encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
        expected_hash = hashlib.sha256(encoded).hexdigest()
        return record.provenance_hash == expected_hash
