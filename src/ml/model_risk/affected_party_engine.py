"""
Phase 36: Affected Party Intelligence Engine.

Identifies, structures, and validates stakeholder and entity groups potentially impacted by model risks.
CRITICAL INVARIANTS:
- Never infer affected populations from model names, identifiers, or dataset column names without explicit evidence.
- Epistemic certainty (CONFIRMED, CORROBORATED, POSSIBLE, UNKNOWN, CONFLICTING) is explicitly maintained.
"""

import uuid
from typing import Dict, Any, List, Optional

from src.ml.model_risk.risk_enums import PartyCertainty, ImpactDomain
from src.ml.model_risk.risk_schemas import AffectedPartyRecord


class AffectedPartyEngine:
    """
    Manages affected party records and impact domain associations.
    """

    @classmethod
    def register_affected_party(
        cls,
        party_type: str,
        description: str,
        relationship_to_model: str,
        impact_domains: Optional[List[ImpactDomain]] = None,
        evidence_ids: Optional[List[str]] = None,
        certainty: PartyCertainty = PartyCertainty.UNKNOWN,
        provenance: Optional[Dict[str, Any]] = None
    ) -> AffectedPartyRecord:
        """
        Registers an explicit affected party record.
        """
        party_id = f"PTY-{uuid.uuid4().hex[:8].upper()}"
        return AffectedPartyRecord(
            party_id=party_id,
            party_type=party_type,
            description=description,
            relationship_to_model=relationship_to_model,
            impact_domains=impact_domains or [ImpactDomain.UNKNOWN],
            evidence_ids=evidence_ids or [],
            certainty=certainty,
            provenance=provenance
        )

    @classmethod
    def validate_party_evidence(cls, record: AffectedPartyRecord) -> bool:
        """
        Validates that a party marked CONFIRMED or CORROBORATED is backed by evidence IDs.
        """
        if record.certainty in (PartyCertainty.CONFIRMED, PartyCertainty.CORROBORATED):
            return len(record.evidence_ids) > 0
        return True
