"""Phase 34: Ownership Engine.

Evaluates evidence-backed ownership assignments across technical, business,
data, security, and operational roles without guessing or inferring from commits.
"""

from typing import Dict, List, Optional
import uuid

from src.ml.model_fleet.fleet_enums import OwnershipRole, OwnershipStatus
from src.ml.model_fleet.fleet_schemas import OwnershipRecord


class OwnershipEngine:
    """Manages explicit and corroborated ownership intelligence."""

    @staticmethod
    def create_ownership_record(
        role: OwnershipRole,
        owner_id: str,
        owner_name: str,
        team: Optional[str] = None,
        status: OwnershipStatus = OwnershipStatus.UNVERIFIED,
        evidence_source: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> OwnershipRecord:
        """Constructs an ownership record."""
        if not owner_id or not owner_id.strip():
            raise ValueError("owner_id must be provided.")
        if not owner_name or not owner_name.strip():
            raise ValueError("owner_name must be provided.")

        return OwnershipRecord(
            role=role,
            owner_id=owner_id.strip(),
            owner_name=owner_name.strip(),
            team=team.strip() if team else None,
            status=status,
            evidence_source=evidence_source.strip() if evidence_source else None,
            notes=notes.strip() if notes else None,
        )

    @staticmethod
    def evaluate_ownership_coverage(owners: List[OwnershipRecord]) -> OwnershipStatus:
        """Determines aggregate ownership status for an asset."""
        if not owners:
            return OwnershipStatus.UNKNOWN

        statuses = {o.status for o in owners}
        if OwnershipStatus.CONFLICTING in statuses:
            return OwnershipStatus.CONFLICTING
        if OwnershipStatus.CONFIRMED in statuses:
            return OwnershipStatus.CONFIRMED
        if OwnershipStatus.CORROBORATED in statuses:
            return OwnershipStatus.CORROBORATED
        if OwnershipStatus.UNVERIFIED in statuses:
            return OwnershipStatus.UNVERIFIED
        return OwnershipStatus.UNKNOWN
