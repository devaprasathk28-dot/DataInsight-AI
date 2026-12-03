"""
Phase 38: Business & Service Continuity Intelligence Engine.

CRITICAL INVARIANTS:
- Continuity plan != Continuity execution.
- Multidimensional domain analysis without composite score reduction.
"""

import uuid
from typing import Dict, Any, List, Optional

from src.ml.model_resilience.resilience_enums import (
    ContinuityDomain,
    ResilienceAssessmentState,
)
from src.ml.model_resilience.resilience_schemas import (
    ContinuityCapabilityRecord,
    ContinuityPlanRecord,
)


class ContinuityEngine:
    """Evaluates domain-specific continuity capabilities, graceful degradation, and escalation plans."""

    def __init__(self):
        self._capabilities: Dict[str, ContinuityCapabilityRecord] = {}
        self._plans: Dict[str, ContinuityPlanRecord] = {}

    def register_capability(
        self,
        resilience_id: str,
        domain: ContinuityDomain,
        description: str,
        degradation_graceful: bool = False,
        minimal_service_definition: str = "",
        evidence_ids: Optional[List[str]] = None,
        status: ResilienceAssessmentState = ResilienceAssessmentState.UNKNOWN,
    ) -> ContinuityCapabilityRecord:
        cid = f"CONT-CAP-{uuid.uuid4().hex[:10]}"
        record = ContinuityCapabilityRecord(
            continuity_id=cid,
            resilience_id=resilience_id,
            domain=domain,
            description=description,
            degradation_graceful=degradation_graceful,
            minimal_service_definition=minimal_service_definition,
            evidence_ids=evidence_ids or [],
            status=status,
        )
        self._capabilities[cid] = record
        return record

    def create_plan(
        self,
        resilience_id: str,
        title: str,
        domains_covered: Optional[List[ContinuityDomain]] = None,
        continuity_capability_ids: Optional[List[str]] = None,
        escalation_contacts: Optional[List[str]] = None,
    ) -> ContinuityPlanRecord:
        pid = f"CONT-PLAN-{uuid.uuid4().hex[:10]}"
        record = ContinuityPlanRecord(
            continuity_plan_id=pid,
            resilience_id=resilience_id,
            title=title,
            domains_covered=domains_covered or [],
            continuity_capability_ids=continuity_capability_ids or [],
            escalation_contacts=escalation_contacts or [],
        )
        self._plans[pid] = record
        return record

    def get_capability(self, continuity_id: str) -> Optional[ContinuityCapabilityRecord]:
        return self._capabilities.get(continuity_id)

    def list_capabilities(self, resilience_id: Optional[str] = None) -> List[ContinuityCapabilityRecord]:
        if resilience_id:
            return [c for c in self._capabilities.values() if c.resilience_id == resilience_id]
        return list(self._capabilities.values())

    def list_plans(self, resilience_id: Optional[str] = None) -> List[ContinuityPlanRecord]:
        if resilience_id:
            return [p for p in self._plans.values() if p.resilience_id == resilience_id]
        return list(self._plans.values())
