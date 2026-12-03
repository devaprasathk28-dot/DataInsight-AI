"""
Phase 38: Failover & Redundancy Intelligence Engine.

CRITICAL INVARIANTS:
- Failover capability != Successful failover in production.
- Failover test != Production continuity guarantee.
- Never infer failover success without test/observation evidence.
"""

import uuid
from typing import Dict, Any, List, Optional

from src.ml.model_resilience.resilience_enums import ResilienceAssessmentState
from src.ml.model_resilience.resilience_schemas import FailoverCapabilityRecord


class FailoverEngine:
    """Evaluates failover targets, automated switchover mechanisms, and tested evidence."""

    def __init__(self):
        self._failovers: Dict[str, FailoverCapabilityRecord] = {}

    def analyze_failover(
        self,
        resilience_id: str,
        source_service: str,
        target_service: str,
        automatic_failover_supported: bool = False,
        manual_intervention_required: bool = True,
        failover_tested: bool = False,
        last_tested_failover_at: Optional[str] = None,
        expected_switchover_seconds: Optional[float] = None,
        observed_switchover_seconds: Optional[float] = None,
        dependencies: Optional[List[str]] = None,
        evidence_ids: Optional[List[str]] = None,
    ) -> FailoverCapabilityRecord:
        fid = f"FAILOVER-{uuid.uuid4().hex[:10]}"

        if failover_tested and observed_switchover_seconds is not None:
            if expected_switchover_seconds is not None and observed_switchover_seconds <= expected_switchover_seconds:
                status = ResilienceAssessmentState.SUPPORTED
            else:
                status = ResilienceAssessmentState.PARTIALLY_SUPPORTED
        elif failover_tested:
            status = ResilienceAssessmentState.SUPPORTED
        elif automatic_failover_supported or not manual_intervention_required:
            status = ResilienceAssessmentState.INSUFFICIENT_EVIDENCE
        else:
            status = ResilienceAssessmentState.UNKNOWN

        record = FailoverCapabilityRecord(
            failover_id=fid,
            resilience_id=resilience_id,
            source_service=source_service,
            target_service=target_service,
            automatic_failover_supported=automatic_failover_supported,
            manual_intervention_required=manual_intervention_required,
            failover_tested=failover_tested,
            last_tested_failover_at=last_tested_failover_at,
            expected_switchover_seconds=expected_switchover_seconds,
            observed_switchover_seconds=observed_switchover_seconds,
            dependencies=dependencies or [],
            evidence_ids=evidence_ids or [],
            status=status,
        )
        self._failovers[fid] = record
        return record

    def get_failover(self, failover_id: str) -> Optional[FailoverCapabilityRecord]:
        return self._failovers.get(failover_id)

    def list_failovers(self, resilience_id: Optional[str] = None) -> List[FailoverCapabilityRecord]:
        if resilience_id:
            return [f for f in self._failovers.values() if f.resilience_id == resilience_id]
        return list(self._failovers.values())
