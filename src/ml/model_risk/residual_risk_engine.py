"""
Phase 36: Residual Risk Engine.

Evaluates inherent vs controlled risk states.
CRITICAL INVARIANTS:
- Inherent Risk != Controlled Risk != Residual Risk.
- Residual Risk != Zero / Safe without defensible evidence.
- Default state is UNKNOWN when control effectiveness evidence is missing.
"""

import uuid
from typing import List, Optional

from src.ml.model_risk.risk_enums import (
    LikelihoodLevel,
    ImpactSeverity,
    ResidualRiskLevel,
    ControlState,
)
from src.ml.model_risk.risk_schemas import ResidualRiskRecord, RiskControlRecord
from src.ml.model_risk.risk_policy import RiskPolicyEngine, FormalRiskPolicy


class ResidualRiskEngine:
    """
    Evaluates and records residual risk posture.
    """

    @classmethod
    def evaluate_residual_risk(
        cls,
        risk_id: str,
        inherent_likelihood: LikelihoodLevel,
        inherent_impact: ImpactSeverity,
        active_controls: Optional[List[RiskControlRecord]] = None,
        evidence_ids: Optional[List[str]] = None,
        policy: Optional[FormalRiskPolicy] = None
    ) -> ResidualRiskRecord:
        """
        Calculates or records residual risk posture.
        """
        controls = active_controls or []
        ev_ids = evidence_ids or []

        # Check if any implemented controls have verified effectiveness evidence
        effective_controls = [
            c for c in controls
            if c.status == ControlState.IMPLEMENTED and c.effectiveness_evaluated and len(c.effectiveness_evidence_ids) > 0
        ]

        if not effective_controls or not ev_ids:
            # Cannot defensibly compute post-control reduction -> remains UNKNOWN
            return ResidualRiskRecord(
                residual_risk_id=f"RES-{uuid.uuid4().hex[:8].upper()}",
                risk_id=risk_id,
                inherent_likelihood=inherent_likelihood,
                inherent_impact=inherent_impact,
                controlled_likelihood=LikelihoodLevel.UNKNOWN,
                controlled_impact=ImpactSeverity.UNKNOWN,
                residual_level=ResidualRiskLevel.UNKNOWN,
                policy_id=policy.policy_id if policy else None,
                evaluation_notes="Insufficient empirical control effectiveness evidence to reduce risk; default UNKNOWN preserved.",
                evidence_ids=ev_ids,
                is_unknown=True
            )

        # If effective controls exist, look up level via explicit policy
        level, pol_id = RiskPolicyEngine.evaluate_matrix_level(
            likelihood=inherent_likelihood,
            impact=inherent_impact,
            policy=policy
        )

        return ResidualRiskRecord(
            residual_risk_id=f"RES-{uuid.uuid4().hex[:8].upper()}",
            risk_id=risk_id,
            inherent_likelihood=inherent_likelihood,
            inherent_impact=inherent_impact,
            controlled_likelihood=inherent_likelihood,
            controlled_impact=inherent_impact,
            residual_level=level,
            policy_id=None if pol_id == "NO_POLICY" else pol_id,
            evaluation_notes=f"Evaluated against {len(effective_controls)} empirically verified controls under policy {pol_id}.",
            evidence_ids=ev_ids,
            is_unknown=(level == ResidualRiskLevel.UNKNOWN)
        )
