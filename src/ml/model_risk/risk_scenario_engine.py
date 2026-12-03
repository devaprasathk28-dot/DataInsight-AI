"""
Phase 36: Risk Scenario Intelligence Engine.

Structures concrete failure, misuse, and exposure scenarios.
Chain: Model -> Trigger / Exposure -> Failure / Misuse -> Consequence -> Affected Party -> Evidence.
"""

import uuid
from typing import Dict, Any, List, Optional

from src.ml.model_risk.risk_enums import LikelihoodLevel, ImpactSeverity, RiskState
from src.ml.model_risk.risk_schemas import RiskScenarioRecord


class RiskScenarioEngine:
    """
    Constructs, validates, and manages risk scenarios.
    """

    @classmethod
    def create_scenario(
        cls,
        risk_id: str,
        trigger: str,
        failure_mode: str,
        consequence: str,
        model_id: Optional[str] = None,
        misuse_mode: Optional[str] = None,
        affected_party_ids: Optional[List[str]] = None,
        likelihood: LikelihoodLevel = LikelihoodLevel.UNKNOWN,
        impact: ImpactSeverity = ImpactSeverity.UNKNOWN,
        evidence_ids: Optional[List[str]] = None,
        status: RiskState = RiskState.IDENTIFIED,
        provenance: Optional[Dict[str, Any]] = None
    ) -> RiskScenarioRecord:
        """
        Constructs a validated RiskScenarioRecord.
        """
        scenario_id = f"SCEN-{uuid.uuid4().hex[:8].upper()}"
        return RiskScenarioRecord(
            scenario_id=scenario_id,
            risk_id=risk_id,
            model_id=model_id,
            trigger=trigger,
            failure_mode=failure_mode,
            misuse_mode=misuse_mode,
            consequence=consequence,
            affected_party_ids=affected_party_ids or [],
            likelihood=likelihood,
            impact=impact,
            evidence_ids=evidence_ids or [],
            status=status,
            provenance=provenance
        )

    @classmethod
    def filter_high_impact_scenarios(
        cls,
        scenarios: List[RiskScenarioRecord]
    ) -> List[RiskScenarioRecord]:
        """
        Identifies scenarios with HIGH or SEVERE impact for priority review.
        """
        return [s for s in scenarios if s.impact in (ImpactSeverity.HIGH, ImpactSeverity.SEVERE)]
