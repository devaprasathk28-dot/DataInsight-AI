"""
Phase 38: Recovery Observation Engine.
"""

import uuid
from typing import Dict, Any, List, Optional
from datetime import datetime, timezone

from src.ml.model_resilience.resilience_schemas import RecoveryObservationRecord


class RecoveryObservationEngine:
    """Manages real-world or drill operational recovery observations."""

    def __init__(self):
        self._observations: Dict[str, RecoveryObservationRecord] = {}

    def record_observation(
        self,
        resilience_id: str,
        scenario_id: Optional[str] = None,
        recovery_started_at: Optional[str] = None,
        recovery_completed_at: Optional[str] = None,
        duration_seconds: Optional[float] = None,
        success: Optional[bool] = None,
        evidence_ids: Optional[List[str]] = None,
        notes: str = "",
    ) -> RecoveryObservationRecord:
        oid = f"OBS-REC-{uuid.uuid4().hex[:10]}"
        record = RecoveryObservationRecord(
            observation_id=oid,
            resilience_id=resilience_id,
            scenario_id=scenario_id,
            recovery_started_at=recovery_started_at or datetime.now(timezone.utc).isoformat(),
            recovery_completed_at=recovery_completed_at,
            duration_seconds=duration_seconds,
            success=success,
            evidence_ids=evidence_ids or [],
            notes=notes,
        )
        self._observations[oid] = record
        return record

    def get_observation(self, observation_id: str) -> Optional[RecoveryObservationRecord]:
        return self._observations.get(observation_id)

    def list_observations(self, resilience_id: Optional[str] = None) -> List[RecoveryObservationRecord]:
        if resilience_id:
            return [o for o in self._observations.values() if o.resilience_id == resilience_id]
        return list(self._observations.values())
