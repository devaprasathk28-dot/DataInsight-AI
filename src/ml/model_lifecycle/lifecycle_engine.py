"""Lifecycle Engine.

Manages top-level lifecycle states and transitions:
REGISTERED -> STAGED -> DEPLOYED -> MONITORING -> DEGRADED -> INCIDENT -> PAUSED -> ROLLED_BACK -> RETIRED -> SUPERSEDED.

Enforces:
- DEPLOYED != HEALTHY
- MONITORING != HEALTHY
- DEGRADED != FAILED
- INCIDENT != ROOT_CAUSE_CONFIRMED
"""

from typing import Any, Dict, List, Optional, Tuple
from src.ml.model_lifecycle.lifecycle_enums import LifecycleStatus, ModelHealthStatus
from src.ml.model_lifecycle.lifecycle_schemas import ModelLifecycleRecord


class LifecycleEngine:
    """State machine governing model lifecycle transitions."""

    VALID_TRANSITIONS: Dict[LifecycleStatus, List[LifecycleStatus]] = {
        LifecycleStatus.REGISTERED: [LifecycleStatus.STAGED, LifecycleStatus.DEPLOYED, LifecycleStatus.RETIRED],
        LifecycleStatus.STAGED: [LifecycleStatus.DEPLOYED, LifecycleStatus.RETIRED],
        LifecycleStatus.DEPLOYED: [LifecycleStatus.MONITORING, LifecycleStatus.PAUSED, LifecycleStatus.ROLLED_BACK, LifecycleStatus.RETIRED],
        LifecycleStatus.MONITORING: [LifecycleStatus.DEGRADED, LifecycleStatus.INCIDENT, LifecycleStatus.PAUSED, LifecycleStatus.ROLLED_BACK, LifecycleStatus.SUPERSEDED, LifecycleStatus.RETIRED],
        LifecycleStatus.DEGRADED: [LifecycleStatus.MONITORING, LifecycleStatus.INCIDENT, LifecycleStatus.PAUSED, LifecycleStatus.ROLLED_BACK, LifecycleStatus.RETIRED],
        LifecycleStatus.INCIDENT: [LifecycleStatus.MONITORING, LifecycleStatus.DEGRADED, LifecycleStatus.PAUSED, LifecycleStatus.ROLLED_BACK, LifecycleStatus.RETIRED],
        LifecycleStatus.PAUSED: [LifecycleStatus.MONITORING, LifecycleStatus.ROLLED_BACK, LifecycleStatus.RETIRED],
        LifecycleStatus.ROLLED_BACK: [LifecycleStatus.RETIRED, LifecycleStatus.SUPERSEDED, LifecycleStatus.MONITORING],
        LifecycleStatus.RETIRED: [],
        LifecycleStatus.SUPERSEDED: [LifecycleStatus.RETIRED],
        LifecycleStatus.UNKNOWN: [LifecycleStatus.REGISTERED, LifecycleStatus.MONITORING],
    }

    @classmethod
    def can_transition(cls, current_status: LifecycleStatus, target_status: LifecycleStatus) -> Tuple[bool, str]:
        """Validates whether a lifecycle transition is allowed."""
        if current_status == target_status:
            return True, "No transition required."
        allowed = cls.VALID_TRANSITIONS.get(current_status, [])
        if target_status in allowed:
            return True, f"Transition from {current_status.value} to {target_status.value} is valid."
        return False, f"Invalid transition: Cannot move from {current_status.value} to {target_status.value}."

    @classmethod
    def transition_lifecycle(
        cls,
        record: ModelLifecycleRecord,
        target_status: LifecycleStatus,
        reason: str = "",
    ) -> ModelLifecycleRecord:
        """Executes a lifecycle transition if valid."""
        valid, msg = cls.can_transition(record.lifecycle_status, target_status)
        if not valid:
            raise ValueError(msg)
        record.lifecycle_status = target_status
        return record
