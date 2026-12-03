"""
Phase 38: Recovery Capability Engine.

CRITICAL INVARIANT:
- Documented capability != Proven recovery in production.
- Redundancy != Independence.
"""

import uuid
from typing import Dict, Any, List, Optional

from src.ml.model_resilience.resilience_enums import RecoveryCapabilityType
from src.ml.model_resilience.resilience_schemas import RecoveryCapabilityRecord


class RecoveryCapabilityEngine:
    """Manages technical and operational recovery capabilities."""

    def __init__(self):
        self._capabilities: Dict[str, RecoveryCapabilityRecord] = {}

    def register_capability(
        self,
        resilience_id: str,
        capability_type: RecoveryCapabilityType,
        title: str,
        description: str,
        supported_failure_scenario_ids: Optional[List[str]] = None,
        automated: bool = False,
        evidence_ids: Optional[List[str]] = None,
        documented_procedure_id: Optional[str] = None,
        verified_by_test: bool = False,
        limitations: Optional[List[str]] = None,
    ) -> RecoveryCapabilityRecord:
        cid = f"CAP-REC-{uuid.uuid4().hex[:10]}"
        record = RecoveryCapabilityRecord(
            capability_id=cid,
            resilience_id=resilience_id,
            capability_type=capability_type,
            title=title,
            description=description,
            supported_failure_scenario_ids=supported_failure_scenario_ids or [],
            automated=automated,
            evidence_ids=evidence_ids or [],
            documented_procedure_id=documented_procedure_id,
            verified_by_test=verified_by_test,
            limitations=limitations or [],
        )
        self._capabilities[cid] = record
        return record

    def get_capability(self, capability_id: str) -> Optional[RecoveryCapabilityRecord]:
        return self._capabilities.get(capability_id)

    def list_capabilities(self, resilience_id: Optional[str] = None) -> List[RecoveryCapabilityRecord]:
        if resilience_id:
            return [c for c in self._capabilities.values() if c.resilience_id == resilience_id]
        return list(self._capabilities.values())
