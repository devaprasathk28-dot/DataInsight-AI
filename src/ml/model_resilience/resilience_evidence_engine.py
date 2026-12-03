"""
Phase 38: Evidence Vault for Resilience & Recovery Intelligence.
"""

import uuid
from typing import Dict, Any, List, Optional

from src.ml.model_resilience.resilience_enums import (
    RecoveryEvidenceType,
    RecoveryEvidenceStrength,
)
from src.ml.model_resilience.resilience_schemas import RecoveryEvidenceRecord


class RecoveryEvidenceEngine:
    """Vault for attaching, corroborating, and retrieving recovery evidence."""

    def __init__(self):
        self._evidence: Dict[str, RecoveryEvidenceRecord] = {}

    def attach_evidence(
        self,
        resilience_id: str,
        evidence_type: RecoveryEvidenceType,
        strength: RecoveryEvidenceStrength,
        source: str,
        description: str,
        payload: Optional[Dict[str, Any]] = None,
        verified: bool = False,
        collector: str = "system",
    ) -> RecoveryEvidenceRecord:
        eid = f"EVID-REC-{uuid.uuid4().hex[:10]}"
        record = RecoveryEvidenceRecord(
            evidence_id=eid,
            resilience_id=resilience_id,
            evidence_type=evidence_type,
            strength=strength,
            source=source,
            description=description,
            payload=payload or {},
            verified=verified,
            collector=collector,
        )
        self._evidence[eid] = record
        return record

    def get_evidence(self, evidence_id: str) -> Optional[RecoveryEvidenceRecord]:
        return self._evidence.get(evidence_id)

    def list_evidence(self, resilience_id: Optional[str] = None) -> List[RecoveryEvidenceRecord]:
        if resilience_id:
            return [e for e in self._evidence.values() if e.resilience_id == resilience_id]
        return list(self._evidence.values())
