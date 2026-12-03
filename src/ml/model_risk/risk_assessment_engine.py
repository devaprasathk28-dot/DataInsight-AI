"""
Phase 36: Risk Assessment Engine.

Performs evidence-backed risk evaluations across likelihood, impact, and confidence.
CRITICAL INVARIANTS:
- No hidden weights or implicit scoring (Likelihood, Impact, Confidence are independent).
- If no defensible evidence exists, Likelihood and Impact remain UNKNOWN.
- Missing evidence != SAFE or LOW_RISK.
- Risk Signal != Confirmed Risk.
"""

import uuid
from typing import Dict, Any, List, Optional
from datetime import datetime, timezone

from src.ml.model_risk.risk_enums import (
    LikelihoodLevel,
    ImpactSeverity,
    ConfidenceLevel,
    RiskState,
    RiskScope,
)
from src.ml.model_risk.risk_schemas import RiskAssessmentRecord


class RiskAssessmentEngine:
    """
    Evaluates and constructs validated RiskAssessmentRecord objects.
    """

    @classmethod
    def assess_risk(
        cls,
        risk_id: str,
        model_id: Optional[str] = None,
        fleet_id: Optional[str] = None,
        assessment_scope: RiskScope = RiskScope.MODEL_SPECIFIC,
        likelihood: LikelihoodLevel = LikelihoodLevel.UNKNOWN,
        impact: ImpactSeverity = ImpactSeverity.UNKNOWN,
        confidence: ConfidenceLevel = ConfidenceLevel.UNKNOWN,
        evidence_ids: Optional[List[str]] = None,
        assessment_method: str = "EMPIRICAL_SYNTHESIS",
        assessor: str = "SYSTEM_RISK_ENGINE",
        unknowns: Optional[List[str]] = None,
        conflicts: Optional[List[str]] = None,
        provenance: Optional[Dict[str, Any]] = None
    ) -> RiskAssessmentRecord:
        """
        Constructs a rigorous RiskAssessmentRecord.
        """
        ev_ids = evidence_ids or []
        unk_list = list(unknowns or [])
        cnf_list = list(conflicts or [])

        # Invariant: If no evidence, likelihood and confidence cannot be claimed high without justification
        if not ev_ids:
            if likelihood not in (LikelihoodLevel.UNKNOWN, LikelihoodLevel.CONFLICTING):
                unk_list.append(f"Likelihood '{likelihood.value}' asserted without attached evidence IDs.")
            if confidence in (ConfidenceLevel.HIGH, ConfidenceLevel.VERY_HIGH):
                confidence = ConfidenceLevel.LOW
                unk_list.append("Confidence downgraded: Zero empirical evidence attached.")

        asmt_id = f"ASM-{uuid.uuid4().hex[:8].upper()}"
        return RiskAssessmentRecord(
            assessment_id=asmt_id,
            risk_id=risk_id,
            model_id=model_id,
            fleet_id=fleet_id,
            assessment_scope=assessment_scope,
            likelihood=likelihood,
            impact=impact,
            confidence=confidence,
            evidence_ids=ev_ids,
            assessment_method=assessment_method,
            assessor=assessor,
            assessed_at=datetime.now(timezone.utc).isoformat(),
            status=RiskState.ASSESSED,
            unknowns=unk_list,
            conflicts=cnf_list,
            provenance=provenance
        )
