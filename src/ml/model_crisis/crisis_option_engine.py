"""Phase 39: Crisis Scenario, Option & Evaluation Engines."""

import uuid
from typing import List, Optional
from src.ml.model_crisis.crisis_enums import (
    ScenarioState,
    CrisisOptionType,
    EvidenceStrength,
)
from src.ml.model_crisis.crisis_schemas import (
    CrisisScenarioRecord,
    CrisisOptionRecord,
    CrisisOptionEvaluationRecord,
)


class CrisisScenarioEngine:
    """Models simulated, historical, or observed crisis progression scenarios."""

    @staticmethod
    def create_scenario(
        crisis_id: str,
        name: str,
        description: str,
        state: ScenarioState = ScenarioState.HYPOTHETICAL,
        trigger_conditions: Optional[List[str]] = None,
        potential_cascades: Optional[List[str]] = None,
        associated_risk_ids: Optional[List[str]] = None,
    ) -> CrisisScenarioRecord:
        """Creates a crisis scenario model."""
        scenario_id = f"scn-cr-{uuid.uuid4().hex[:8]}"
        return CrisisScenarioRecord(
            scenario_id=scenario_id,
            crisis_id=crisis_id,
            name=name,
            state=state,
            description=description,
            trigger_conditions=trigger_conditions or [],
            potential_cascades=potential_cascades or [],
            associated_risk_ids=associated_risk_ids or [],
        )


class CrisisOptionEngine:
    """Manages candidate continuity and response options and their multi-dimensional evaluations."""

    @staticmethod
    def create_option(
        crisis_id: str,
        option_type: CrisisOptionType,
        title: str,
        description: str,
        prerequisites: Optional[List[str]] = None,
        target_asset_ids: Optional[List[str]] = None,
        is_reversible: bool = True,
    ) -> CrisisOptionRecord:
        """Creates a candidate decision option."""
        option_id = f"opt-cr-{uuid.uuid4().hex[:8]}"
        return CrisisOptionRecord(
            option_id=option_id,
            crisis_id=crisis_id,
            option_type=option_type,
            title=title,
            description=description,
            prerequisites=prerequisites or [],
            target_asset_ids=target_asset_ids or [],
            is_reversible=is_reversible,
        )

    @staticmethod
    def evaluate_option(
        crisis_id: str,
        option_id: str,
        evaluator: str,
        expected_benefits: Optional[List[str]] = None,
        known_risks: Optional[List[str]] = None,
        potential_harms: Optional[List[str]] = None,
        resource_requirements: str = "MODERATE",
        reversibility_notes: str = "Reversible within standard procedure",
        operational_impact: str = "Minimal service degradation",
        continuity_impact: str = "Maintains essential workloads",
        safety_impact: str = "Safe under monitored conditions",
        security_impact: str = "Preserves encryption and boundary controls",
        privacy_impact: str = "No data exposure",
        governance_constraints: Optional[List[str]] = None,
        evidence_strength: EvidenceStrength = EvidenceStrength.CORROBORATED,
        uncertainty_level: str = "LOW",
        time_sensitivity: str = "URGENT",
    ) -> CrisisOptionEvaluationRecord:
        """Evaluates an option across discrete dimensions without creating a weighted composite score."""
        eval_id = f"evl-cr-{uuid.uuid4().hex[:8]}"
        return CrisisOptionEvaluationRecord(
            evaluation_id=eval_id,
            crisis_id=crisis_id,
            option_id=option_id,
            expected_benefits=expected_benefits or [],
            known_risks=known_risks or [],
            potential_harms=potential_harms or [],
            resource_requirements=resource_requirements,
            reversibility_notes=reversibility_notes,
            operational_impact=operational_impact,
            continuity_impact=continuity_impact,
            safety_impact=safety_impact,
            security_impact=security_impact,
            privacy_impact=privacy_impact,
            governance_constraints=governance_constraints or [],
            evidence_strength=evidence_strength,
            uncertainty_level=uncertainty_level,
            time_sensitivity=time_sensitivity,
            evaluator=evaluator,
        )
