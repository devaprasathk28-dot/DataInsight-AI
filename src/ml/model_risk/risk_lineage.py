"""
Phase 36: Risk Lineage & Graph Engine.

Constructs end-to-end traceable lineage graphs for model risk intelligence.
Graph: Model -> Governance -> Evidence -> Scenario -> Assessment -> Control -> Treatment -> Residual Risk -> Reviews.
"""

from typing import Dict, Any, List, Optional
from src.ml.model_risk.risk_schemas import (
    RiskDefinitionRecord,
    RiskAssessmentRecord,
    ImpactAssessmentRecord,
    RiskScenarioRecord,
    RiskEvidenceRecord,
    RiskControlRecord,
    RiskTreatmentRecord,
    ResidualRiskRecord,
    ResponsibleAIReviewRecord,
)


class RiskLineageEngine:
    """
    Constructs comprehensive lineage trace representations.
    """

    @classmethod
    def build_lineage_trace(
        cls,
        risk_def: RiskDefinitionRecord,
        assessment: Optional[RiskAssessmentRecord] = None,
        impact: Optional[ImpactAssessmentRecord] = None,
        scenarios: Optional[List[RiskScenarioRecord]] = None,
        evidence: Optional[List[RiskEvidenceRecord]] = None,
        controls: Optional[List[RiskControlRecord]] = None,
        treatments: Optional[List[RiskTreatmentRecord]] = None,
        residual_risk: Optional[ResidualRiskRecord] = None,
        reviews: Optional[List[ResponsibleAIReviewRecord]] = None
    ) -> Dict[str, Any]:
        """
        Builds a structured lineage dictionary.
        """
        return {
            "risk_id": risk_def.risk_id,
            "risk_name": risk_def.name,
            "category": risk_def.category.value,
            "model_id": risk_def.model_id,
            "fleet_id": risk_def.fleet_id,
            "assessment_id": assessment.assessment_id if assessment else None,
            "impact_id": impact.impact_id if impact else None,
            "scenarios_count": len(scenarios or []),
            "scenario_ids": [s.scenario_id for s in (scenarios or [])],
            "evidence_count": len(evidence or []),
            "evidence_ids": [e.evidence_id for e in (evidence or [])],
            "controls_count": len(controls or []),
            "control_ids": [c.control_id for c in (controls or [])],
            "treatments_count": len(treatments or []),
            "treatment_ids": [t.treatment_id for t in (treatments or [])],
            "residual_risk_id": residual_risk.residual_risk_id if residual_risk else None,
            "reviews_count": len(reviews or []),
            "review_ids": [r.review_id for r in (reviews or [])],
            "trace_complete": bool(assessment and impact and evidence and controls)
        }
