"""
Phase 38: Recovery Objectives Engine (RTO, RPO, MTTR, MTBF).

CRITICAL INVARIANTS:
- Objective != Observation.
- Target RTO/RPO != Achieved RTO/RPO.
- Observed recovery time != Guaranteed future value.
- Never invent RTO/RPO values; preserve UNKNOWN or CONFLICTING.
"""

import uuid
from typing import Dict, Any, List, Optional

from src.ml.model_resilience.resilience_enums import ResilienceAssessmentState
from src.ml.model_resilience.resilience_schemas import RecoveryObjectiveRecord


class RecoveryObjectiveEngine:
    """Evaluates target vs observed recovery objectives without hidden conversions."""

    def __init__(self):
        self._objectives: Dict[str, RecoveryObjectiveRecord] = {}

    def record_objective(
        self,
        resilience_id: str,
        target_rto_seconds: Optional[float] = None,
        target_rpo_seconds: Optional[float] = None,
        target_mttr_seconds: Optional[float] = None,
        target_mtbf_seconds: Optional[float] = None,
        observed_rto_seconds: Optional[float] = None,
        observed_rpo_seconds: Optional[float] = None,
        observed_mttr_seconds: Optional[float] = None,
        objective_source: str = "POLICY",
        evidence_ids: Optional[List[str]] = None,
    ) -> RecoveryObjectiveRecord:
        oid = f"OBJ-REC-{uuid.uuid4().hex[:10]}"

        # Determine objective satisfaction state based on empirical evidence
        status = ResilienceAssessmentState.UNKNOWN
        if target_rto_seconds is not None and observed_rto_seconds is not None:
            if observed_rto_seconds <= target_rto_seconds:
                status = ResilienceAssessmentState.SUPPORTED
            else:
                status = ResilienceAssessmentState.NOT_SUPPORTED
        elif target_rto_seconds is not None or target_rpo_seconds is not None:
            status = ResilienceAssessmentState.INSUFFICIENT_EVIDENCE

        record = RecoveryObjectiveRecord(
            objective_id=oid,
            resilience_id=resilience_id,
            target_rto_seconds=target_rto_seconds,
            target_rpo_seconds=target_rpo_seconds,
            target_mttr_seconds=target_mttr_seconds,
            target_mtbf_seconds=target_mtbf_seconds,
            observed_rto_seconds=observed_rto_seconds,
            observed_rpo_seconds=observed_rpo_seconds,
            observed_mttr_seconds=observed_mttr_seconds,
            objective_source=objective_source,
            status=status,
            evidence_ids=evidence_ids or [],
        )
        self._objectives[oid] = record
        return record

    def get_objective(self, objective_id: str) -> Optional[RecoveryObjectiveRecord]:
        return self._objectives.get(objective_id)

    def list_objectives(self, resilience_id: Optional[str] = None) -> List[RecoveryObjectiveRecord]:
        if resilience_id:
            return [o for o in self._objectives.values() if o.resilience_id == resilience_id]
        return list(self._objectives.values())
