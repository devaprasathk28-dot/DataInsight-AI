"""
Phase 38: Failure Scenario Modeling Engine.

CRITICAL INVARIANT:
- A failure scenario is a modeled hypothesis/risk condition.
- A modeled scenario does NOT mean the scenario occurred.
- Occurrence evidence must remain separate.
"""

import uuid
from typing import Dict, Any, List, Optional

from src.ml.model_resilience.resilience_enums import (
    FailureScenarioCategory,
    ResilienceAssessmentState,
    ContinuityDomain,
)
from src.ml.model_resilience.resilience_schemas import (
    FailureScenarioRecord,
    ResilienceScenarioRecord,
)


class FailureScenarioEngine:
    """Manages failure scenarios and composite resilience scenarios."""

    def __init__(self):
        self._failure_scenarios: Dict[str, FailureScenarioRecord] = {}
        self._resilience_scenarios: Dict[str, ResilienceScenarioRecord] = {}

    def model_failure_scenario(
        self,
        resilience_id: str,
        category: FailureScenarioCategory,
        title: str,
        description: str,
        trigger_conditions: Optional[List[str]] = None,
        potential_impact: str = "",
        linked_risk_ids: Optional[List[str]] = None,
        linked_incident_ids: Optional[List[str]] = None,
    ) -> FailureScenarioRecord:
        sid = f"SCEN-FAIL-{uuid.uuid4().hex[:10]}"
        record = FailureScenarioRecord(
            scenario_id=sid,
            resilience_id=resilience_id,
            category=category,
            title=title,
            description=description,
            trigger_conditions=trigger_conditions or [],
            potential_impact=potential_impact,
            linked_risk_ids=linked_risk_ids or [],
            linked_incident_ids=linked_incident_ids or [],
        )
        self._failure_scenarios[sid] = record
        return record

    def register_resilience_scenario(
        self,
        resilience_id: str,
        failure_scenario_id: str,
        expected_recovery_capability_ids: Optional[List[str]] = None,
        required_continuity_domains: Optional[List[ContinuityDomain]] = None,
        assessed_state: ResilienceAssessmentState = ResilienceAssessmentState.NOT_ASSESSED,
        evidence_ids: Optional[List[str]] = None,
        limitations: Optional[List[str]] = None,
    ) -> ResilienceScenarioRecord:
        rsid = f"SCEN-RES-{uuid.uuid4().hex[:10]}"
        record = ResilienceScenarioRecord(
            resilience_scenario_id=rsid,
            resilience_id=resilience_id,
            failure_scenario_id=failure_scenario_id,
            expected_recovery_capability_ids=expected_recovery_capability_ids or [],
            required_continuity_domains=required_continuity_domains or [],
            assessed_state=assessed_state,
            evidence_ids=evidence_ids or [],
            limitations=limitations or [],
        )
        self._resilience_scenarios[rsid] = record
        return record

    def get_failure_scenario(self, scenario_id: str) -> Optional[FailureScenarioRecord]:
        return self._failure_scenarios.get(scenario_id)

    def list_failure_scenarios(self, resilience_id: Optional[str] = None) -> List[FailureScenarioRecord]:
        if resilience_id:
            return [s for s in self._failure_scenarios.values() if s.resilience_id == resilience_id]
        return list(self._failure_scenarios.values())

    def list_resilience_scenarios(self, resilience_id: Optional[str] = None) -> List[ResilienceScenarioRecord]:
        if resilience_id:
            return [s for s in self._resilience_scenarios.values() if s.resilience_id == resilience_id]
        return list(self._resilience_scenarios.values())
