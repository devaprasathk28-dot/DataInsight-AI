"""Phase 32: Change Freeze Engine.

Imposes operational and governance freeze conditions locking change request progression.
"""

from typing import Optional
from datetime import datetime, timezone
import uuid

from src.ml.model_change.change_enums import ChangeFreezeReason
from src.ml.model_change.change_schemas import ChangeFreezeRecord


class ChangeFreezeEngine:
    """Manages operational freezes."""

    @staticmethod
    def evaluate_freeze(
        active_critical_incident: bool = False,
        is_governance_freeze_active: bool = False,
        reason: Optional[ChangeFreezeReason] = None,
        rationale: str = "",
        imposed_by: str = "SYSTEM_GOVERNANCE",
    ) -> ChangeFreezeRecord:
        """Determines if a freeze condition is active."""
        if active_critical_incident:
            return ChangeFreezeRecord(
                freeze_id=str(uuid.uuid4()),
                is_frozen=True,
                freeze_reason=ChangeFreezeReason.CRITICAL_INCIDENT,
                rationale="Active critical incident locks automated or routine change progression.",
                imposed_by="INCIDENT_MANAGEMENT_POLICY",
                frozen_at=datetime.now(timezone.utc).isoformat(),
            )

        if is_governance_freeze_active:
            return ChangeFreezeRecord(
                freeze_id=str(uuid.uuid4()),
                is_frozen=True,
                freeze_reason=reason or ChangeFreezeReason.BUSINESS_FREEZE,
                rationale=rationale or "Governance change freeze in effect.",
                imposed_by=imposed_by,
                frozen_at=datetime.now(timezone.utc).isoformat(),
            )

        return ChangeFreezeRecord(
            freeze_id=str(uuid.uuid4()),
            is_frozen=False,
            freeze_reason=ChangeFreezeReason.UNKNOWN,
            rationale="No active change freeze.",
            imposed_by="SYSTEM_GOVERNANCE",
            frozen_at=None,
        )
