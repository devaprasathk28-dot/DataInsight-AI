"""Phase 39: Affected Assets, Affected Parties & Impact Engines."""

import uuid
from typing import List, Optional
from src.ml.model_crisis.crisis_enums import (
    AssetType,
    ImpactRelationship,
    PartyCategory,
    ImpactDomain,
    ImpactState,
    ImpactMagnitude,
)
from src.ml.model_crisis.crisis_schemas import (
    CrisisAffectedAssetRecord,
    CrisisAffectedPartyRecord,
    CrisisImpactRecord,
)


class AffectedAssetEngine:
    """Tracks technical and business assets without equating asset impact to human harm."""

    @staticmethod
    def record_asset(
        crisis_id: str,
        asset_type: AssetType,
        asset_identifier: str,
        relationship: ImpactRelationship = ImpactRelationship.POTENTIAL,
        evidence_ids: Optional[List[str]] = None,
        impact_summary: str = "",
    ) -> CrisisAffectedAssetRecord:
        """Records an affected asset."""
        asset_record_id = f"ast-cr-{uuid.uuid4().hex[:8]}"
        return CrisisAffectedAssetRecord(
            asset_record_id=asset_record_id,
            crisis_id=crisis_id,
            asset_type=asset_type,
            asset_identifier=asset_identifier,
            relationship=relationship,
            evidence_ids=evidence_ids or [],
            impact_summary=impact_summary,
        )


class AffectedPartyEngine:
    """Tracks human or organizational parties affected with strict evidence requirements."""

    @staticmethod
    def record_party(
        crisis_id: str,
        party_category: PartyCategory,
        party_identifier: str,
        relationship: ImpactRelationship = ImpactRelationship.POTENTIAL,
        evidence_ids: Optional[List[str]] = None,
        impact_description: str = "",
    ) -> CrisisAffectedPartyRecord:
        """Records an affected party. Must never infer individuals merely from infrastructure handling their data."""
        party_record_id = f"pty-cr-{uuid.uuid4().hex[:8]}"
        return CrisisAffectedPartyRecord(
            party_record_id=party_record_id,
            crisis_id=crisis_id,
            party_category=party_category,
            party_identifier=party_identifier,
            relationship=relationship,
            evidence_ids=evidence_ids or [],
            impact_description=impact_description,
        )


class CrisisImpactEngine:
    """Evaluates impact across discrete domains without composite severity scores."""

    @staticmethod
    def record_impact(
        crisis_id: str,
        domain: ImpactDomain,
        magnitude: ImpactMagnitude = ImpactMagnitude.UNKNOWN,
        state: ImpactState = ImpactState.POTENTIAL,
        description: str = "",
        evidence_ids: Optional[List[str]] = None,
    ) -> CrisisImpactRecord:
        """Records an evidence-backed impact observation."""
        impact_id = f"imp-cr-{uuid.uuid4().hex[:8]}"
        return CrisisImpactRecord(
            impact_id=impact_id,
            crisis_id=crisis_id,
            domain=domain,
            state=state,
            magnitude=magnitude,
            description=description,
            evidence_ids=evidence_ids or [],
        )
