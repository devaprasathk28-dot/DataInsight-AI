"""Phase 35: Governance Conflict Engine.

Preserves contradictory governance evidence, conflicting ownership claims,
conflicting approval states, and contradictory control implementations without silent resolution.
"""

from typing import Dict, List, Optional, Any
from datetime import datetime, timezone
import uuid

from src.ml.governance.governance_enums import ConflictResolutionStatus
from src.ml.governance.governance_schemas import GovernanceConflictRecord


class GovernanceConflictEngine:
    """Detects and preserves contradictory governance claims and evidence."""

    @staticmethod
    def create_conflict(
        subject_id: str,
        field_name: str,
        source_a: str,
        value_a: Any,
        source_b: str,
        value_b: Any,
        resolution_status: ConflictResolutionStatus = ConflictResolutionStatus.UNRESOLVED,
    ) -> GovernanceConflictRecord:
        """Constructs a conflict record preserving contradictory evidence."""
        if not subject_id or not str(subject_id).strip():
            raise ValueError("subject_id must be provided.")
        if not field_name or not str(field_name).strip():
            raise ValueError("field_name must be provided.")

        return GovernanceConflictRecord(
            subject_id=subject_id.strip(),
            field_name=field_name.strip(),
            source_a=source_a.strip() if source_a else "SOURCE_A",
            value_a=value_a,
            source_b=source_b.strip() if source_b else "SOURCE_B",
            value_b=value_b,
            detected_at=datetime.now(timezone.utc).isoformat(),
            resolution_status=resolution_status,
        )

    @staticmethod
    def evaluate_ownership_conflict(owners: List[str]) -> bool:
        """Flags contradictory or conflicting owner claims."""
        unique_owners = {o.strip().lower() for o in owners if o and str(o).strip()}
        return len(unique_owners) > 1

    @staticmethod
    def evaluate_approval_conflict(claim_approved: bool, signoff_record_present: bool) -> bool:
        """Flags contradictory approval status (e.g. documentation claims approved but sign-off record is missing/rejected)."""
        return claim_approved and not signoff_record_present

    @staticmethod
    def evaluate_monitoring_conflict(documented_active: bool, telemetry_events_present: bool) -> bool:
        """Flags conflict between documented monitoring status and missing telemetry evidence."""
        return documented_active and not telemetry_events_present

    @staticmethod
    def evaluate_control_implementation_conflict(status_a: str, status_b: str) -> bool:
        """Flags contradictory control implementation claims (e.g. IMPLEMENTED vs NOT_IMPLEMENTED)."""
        if not status_a or not status_b:
            return False
        return status_a.strip().upper() != status_b.strip().upper()
