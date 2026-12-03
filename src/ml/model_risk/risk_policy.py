"""
Phase 36: Explicit Risk Evaluation Policies.

Defines formal, versioned risk policies.
CRITICAL INVARIANTS:
- No hidden weights or implicit scoring.
- Default: Likelihood, Impact, Confidence are independent categorical states.
- If a matrix calculation is evaluated, it must reference an explicit policy_id, version, and authority.
"""

from typing import Dict, Any, Optional, Tuple
from pydantic import BaseModel, Field, ConfigDict

from src.ml.model_risk.risk_enums import LikelihoodLevel, ImpactSeverity, ResidualRiskLevel


class FormalRiskPolicy(BaseModel):
    """
    Explicit, auditable risk matrix policy.
    """
    model_config = ConfigDict(extra="forbid")

    policy_id: str = Field(..., description="Unique policy ID, e.g. POL-RISK-2026")
    policy_version: str = Field(default="1.0.0", description="Policy semantic version")
    name: str = Field(..., description="Policy name")
    authority: str = Field(..., description="Organizational governance body or authority")
    effective_date: str = Field(..., description="ISO effective date")
    matrix_definition: Dict[str, Dict[str, str]] = Field(
        default_factory=dict,
        description="Explicit mapping: likelihood_str -> impact_str -> residual_risk_level"
    )
    notes: Optional[str] = Field(default=None, description="Policy commentary or references")


class RiskPolicyEngine:
    """
    Evaluates policy-based risk matrix lookups only when explicitly requested.
    """

    DEFAULT_POLICY = FormalRiskPolicy(
        policy_id="POL-STD-RISK-V1",
        policy_version="1.0.0",
        name="Standard Categorical Risk Matrix Policy",
        authority="Enterprise AI Risk Committee",
        effective_date="2026-01-01T00:00:00Z",
        matrix_definition={
            LikelihoodLevel.ALMOST_CERTAIN.value: {
                ImpactSeverity.SEVERE.value: ResidualRiskLevel.RESIDUAL_RISK.value,
                ImpactSeverity.HIGH.value: ResidualRiskLevel.RESIDUAL_RISK.value,
                ImpactSeverity.MODERATE.value: ResidualRiskLevel.CONTROLLED_RISK.value,
                ImpactSeverity.LOW.value: ResidualRiskLevel.CONTROLLED_RISK.value,
                ImpactSeverity.NEGLIGIBLE.value: ResidualRiskLevel.CONTROLLED_RISK.value,
            },
            LikelihoodLevel.LIKELY.value: {
                ImpactSeverity.SEVERE.value: ResidualRiskLevel.RESIDUAL_RISK.value,
                ImpactSeverity.HIGH.value: ResidualRiskLevel.CONTROLLED_RISK.value,
                ImpactSeverity.MODERATE.value: ResidualRiskLevel.CONTROLLED_RISK.value,
                ImpactSeverity.LOW.value: ResidualRiskLevel.CONTROLLED_RISK.value,
                ImpactSeverity.NEGLIGIBLE.value: ResidualRiskLevel.CONTROLLED_RISK.value,
            },
            LikelihoodLevel.POSSIBLE.value: {
                ImpactSeverity.SEVERE.value: ResidualRiskLevel.CONTROLLED_RISK.value,
                ImpactSeverity.HIGH.value: ResidualRiskLevel.CONTROLLED_RISK.value,
                ImpactSeverity.MODERATE.value: ResidualRiskLevel.CONTROLLED_RISK.value,
                ImpactSeverity.LOW.value: ResidualRiskLevel.CONTROLLED_RISK.value,
                ImpactSeverity.NEGLIGIBLE.value: ResidualRiskLevel.CONTROLLED_RISK.value,
            },
            LikelihoodLevel.UNLIKELY.value: {
                ImpactSeverity.SEVERE.value: ResidualRiskLevel.CONTROLLED_RISK.value,
                ImpactSeverity.HIGH.value: ResidualRiskLevel.CONTROLLED_RISK.value,
                ImpactSeverity.MODERATE.value: ResidualRiskLevel.CONTROLLED_RISK.value,
                ImpactSeverity.LOW.value: ResidualRiskLevel.CONTROLLED_RISK.value,
                ImpactSeverity.NEGLIGIBLE.value: ResidualRiskLevel.CONTROLLED_RISK.value,
            },
            LikelihoodLevel.RARE.value: {
                ImpactSeverity.SEVERE.value: ResidualRiskLevel.CONTROLLED_RISK.value,
                ImpactSeverity.HIGH.value: ResidualRiskLevel.CONTROLLED_RISK.value,
                ImpactSeverity.MODERATE.value: ResidualRiskLevel.CONTROLLED_RISK.value,
                ImpactSeverity.LOW.value: ResidualRiskLevel.CONTROLLED_RISK.value,
                ImpactSeverity.NEGLIGIBLE.value: ResidualRiskLevel.CONTROLLED_RISK.value,
            },
        }
    )

    @classmethod
    def evaluate_matrix_level(
        cls,
        likelihood: LikelihoodLevel,
        impact: ImpactSeverity,
        policy: Optional[FormalRiskPolicy] = None
    ) -> Tuple[ResidualRiskLevel, str]:
        """
        Looks up matrix mapping if policy is explicitly provided.
        Returns (UNKNOWN, policy_id) if either dimension is UNKNOWN or CONFLICTING.
        """
        if likelihood in (LikelihoodLevel.UNKNOWN, LikelihoodLevel.CONFLICTING) or \
           impact in (ImpactSeverity.UNKNOWN, ImpactSeverity.CONFLICTING):
            return ResidualRiskLevel.UNKNOWN, (policy.policy_id if policy else "NO_POLICY")

        # A matrix is an organizational policy decision.  Never fall back to a
        # bundled/default matrix: doing so would silently create a risk score.
        if policy is None:
            return ResidualRiskLevel.UNKNOWN, "NO_POLICY"
        pol = policy
        lh_str = likelihood.value if hasattr(likelihood, "value") else str(likelihood)
        imp_str = impact.value if hasattr(impact, "value") else str(impact)

        lh_map = pol.matrix_definition.get(lh_str, {})
        level_str = lh_map.get(imp_str)

        if not level_str:
            return ResidualRiskLevel.UNKNOWN, pol.policy_id

        try:
            return ResidualRiskLevel(level_str), pol.policy_id
        except Exception:
            return ResidualRiskLevel.UNKNOWN, pol.policy_id
