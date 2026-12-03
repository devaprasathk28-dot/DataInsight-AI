"""
Phase 36: Impact Assessment Engine.

Evaluates multi-domain potential impacts and maintains explicit distinction between potential harm and confirmed observed harm.
CRITICAL INVARIANTS:
- Potential Impact != Observed Harm.
- Observed harm confirmation requires explicit empirical/incident evidence.
- Impact is linked to verified impact domains (INDIVIDUAL, COMMUNITY, FINANCIAL, etc.).
"""

import uuid
from typing import List, Optional
from datetime import datetime, timezone

from src.ml.model_risk.risk_enums import ImpactSeverity, ImpactDomain
from src.ml.model_risk.risk_schemas import ImpactAssessmentRecord


class ImpactAssessmentEngine:
    """
    Evaluates, structures, and validates risk impacts.
    """

    @classmethod
    def evaluate_impact(
        cls,
        risk_id: str,
        potential_impact_description: str,
        impact_domains: Optional[List[ImpactDomain]] = None,
        severity: ImpactSeverity = ImpactSeverity.UNKNOWN,
        affected_party_ids: Optional[List[str]] = None,
        observed_harm_confirmed: bool = False,
        evidence_ids: Optional[List[str]] = None,
        uncertainties: Optional[List[str]] = None
    ) -> ImpactAssessmentRecord:
        """
        Creates an explicit ImpactAssessmentRecord.
        """
        # Invariant check: observed harm confirmation cannot be True without evidence
        ev_ids = evidence_ids or []
        if observed_harm_confirmed and not ev_ids:
            observed_harm_confirmed = False
            unc = list(uncertainties or [])
            unc.append("Observed harm demoted: No empirical incident evidence provided.")
            uncertainties = unc

        impact_id = f"IMP-{uuid.uuid4().hex[:8].upper()}"
        return ImpactAssessmentRecord(
            impact_id=impact_id,
            risk_id=risk_id,
            impact_domains=impact_domains or [ImpactDomain.UNKNOWN],
            severity=severity,
            affected_party_ids=affected_party_ids or [],
            potential_impact_description=potential_impact_description,
            observed_harm_confirmed=observed_harm_confirmed,
            evidence_ids=ev_ids,
            uncertainties=uncertainties or [],
            created_at=datetime.now(timezone.utc).isoformat()
        )
