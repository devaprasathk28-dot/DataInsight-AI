"""
Phase 36: Model Risk & Responsible AI REST API Router.

Exposes the 15 canonical risk endpoints + extensions with strict validation and error handling.
"""

from typing import Dict, Any, List, Optional
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from src.ml.model_risk.risk_enums import (
    RiskCategory,
    LikelihoodLevel,
    ImpactSeverity,
    ConfidenceLevel,
    ImpactDomain,
    PartyCertainty,
    ControlState,
    RiskTreatmentOption,
    RiskAcceptanceState,
    RiskScope,
    RiskEvidenceStrength,
)
from src.ml.model_risk.risk_schemas import (
    RiskDefinitionRecord,
    RiskAssessmentRecord,
    ImpactAssessmentRecord,
    RiskEvidenceRecord,
    RiskScenarioRecord,
    AffectedPartyRecord,
    RiskControlRecord,
    RiskTreatmentRecord,
    ResidualRiskRecord,
    ResponsibleAIReviewRecord,
    RiskFindingRecord,
    RiskSnapshotRecord,
)
from src.ml.model_risk.risk_service import ModelRiskService

router = APIRouter(prefix="/api/risks", tags=["Model Risk & Responsible AI"])
_service = ModelRiskService()


def get_risk_service() -> ModelRiskService:
    return _service


# Request Models
class CreateRiskRequest(BaseModel):
    name: str = Field(..., min_length=2)
    category: RiskCategory = RiskCategory.UNKNOWN
    description: str = ""
    scope: RiskScope = RiskScope.MODEL_SPECIFIC
    model_id: Optional[str] = None
    fleet_id: Optional[str] = None


class AssessRiskRequest(BaseModel):
    likelihood: LikelihoodLevel = LikelihoodLevel.UNKNOWN
    impact: ImpactSeverity = ImpactSeverity.UNKNOWN
    confidence: ConfidenceLevel = ConfidenceLevel.UNKNOWN
    evidence_ids: Optional[List[str]] = None
    assessment_method: str = "EMPIRICAL_SYNTHESIS"
    assessor: str = "SYSTEM_RISK_ENGINE"


class EvaluateImpactRequest(BaseModel):
    potential_impact_description: str
    impact_domains: Optional[List[ImpactDomain]] = None
    severity: ImpactSeverity = ImpactSeverity.UNKNOWN
    affected_party_ids: Optional[List[str]] = None
    observed_harm_confirmed: bool = False
    evidence_ids: Optional[List[str]] = None
    uncertainties: Optional[List[str]] = None


class AddScenarioRequest(BaseModel):
    trigger: str
    failure_mode: str
    consequence: str
    misuse_mode: Optional[str] = None
    affected_party_ids: Optional[List[str]] = None
    likelihood: LikelihoodLevel = LikelihoodLevel.UNKNOWN
    impact: ImpactSeverity = ImpactSeverity.UNKNOWN
    evidence_ids: Optional[List[str]] = None


class AddAffectedPartyRequest(BaseModel):
    party_type: str
    description: str
    relationship_to_model: str
    impact_domains: Optional[List[ImpactDomain]] = None
    evidence_ids: Optional[List[str]] = None
    certainty: PartyCertainty = PartyCertainty.UNKNOWN


class AddEvidenceRequest(BaseModel):
    source: str
    source_type: str
    dimension: str
    observed_content: Dict[str, Any]
    strength: RiskEvidenceStrength = RiskEvidenceStrength.UNKNOWN
    verified: bool = False
    notes: Optional[str] = None


class AddControlRequest(BaseModel):
    name: str
    control_type: str
    description: str
    status: ControlState = ControlState.UNKNOWN
    effectiveness_evaluated: bool = False
    effectiveness_evidence_ids: Optional[List[str]] = None
    owner: str = "UNASSIGNED"


class AddTreatmentRequest(BaseModel):
    treatment_option: RiskTreatmentOption
    rationale: str
    assigned_owner: str = "UNASSIGNED"
    target_date: Optional[str] = None
    linked_control_ids: Optional[List[str]] = None
    status: str = "PENDING"


class RecordReviewRequest(BaseModel):
    reviewer: str
    decision: RiskAcceptanceState
    decision_reason: str
    evidence_acknowledged: Optional[List[str]] = None
    unknowns_acknowledged: Optional[List[str]] = None
    conflicts_acknowledged: Optional[List[str]] = None
    conditions: Optional[List[str]] = None
    next_review_date: Optional[str] = None


# Endpoints
@router.get("", response_model=List[RiskDefinitionRecord])
def list_risks():
    """1. List all risk definitions."""
    return _service.list_risk_registries()


@router.post("", response_model=Dict[str, Any], status_code=status.HTTP_201_CREATED)
def create_risk(req: CreateRiskRequest):
    """Create a new risk registry."""
    reg = _service.create_risk_registry(
        name=req.name,
        category=req.category,
        description=req.description,
        scope=req.scope,
        model_id=req.model_id,
        fleet_id=req.fleet_id
    )
    return reg.model_dump()


@router.get("/{risk_id}", response_model=Dict[str, Any])
def get_risk_registry(risk_id: str):
    """2. Retrieve full risk registry by risk_id."""
    reg = _service.get_risk_registry(risk_id)
    if not reg:
        raise HTTPException(status_code=404, detail=f"Risk registry '{risk_id}' not found.")
    return reg.model_dump()


@router.get("/{risk_id}/assessment", response_model=Optional[RiskAssessmentRecord])
def get_assessment(risk_id: str):
    """3. GET /api/risks/{risk_id}/assessment"""
    reg = _service.get_risk_registry(risk_id)
    if not reg:
        raise HTTPException(status_code=404, detail=f"Risk registry '{risk_id}' not found.")
    return reg.assessment


@router.post("/{risk_id}/assessment", response_model=RiskAssessmentRecord)
def assess_risk(risk_id: str, req: AssessRiskRequest):
    """Record or update risk assessment."""
    asmt = _service.assess_risk(
        risk_id=risk_id,
        likelihood=req.likelihood,
        impact=req.impact,
        confidence=req.confidence,
        evidence_ids=req.evidence_ids,
        assessment_method=req.assessment_method,
        assessor=req.assessor
    )
    if not asmt:
        raise HTTPException(status_code=404, detail=f"Risk registry '{risk_id}' not found.")
    return asmt


@router.get("/{risk_id}/impact", response_model=Optional[ImpactAssessmentRecord])
def get_impact(risk_id: str):
    """4. GET /api/risks/{risk_id}/impact"""
    reg = _service.get_risk_registry(risk_id)
    if not reg:
        raise HTTPException(status_code=404, detail=f"Risk registry '{risk_id}' not found.")
    return reg.impact


@router.post("/{risk_id}/impact", response_model=ImpactAssessmentRecord)
def evaluate_impact(risk_id: str, req: EvaluateImpactRequest):
    """Record impact evaluation."""
    imp = _service.evaluate_impact(
        risk_id=risk_id,
        potential_impact_description=req.potential_impact_description,
        impact_domains=req.impact_domains,
        severity=req.severity,
        affected_party_ids=req.affected_party_ids,
        observed_harm_confirmed=req.observed_harm_confirmed,
        evidence_ids=req.evidence_ids,
        uncertainties=req.uncertainties
    )
    if not imp:
        raise HTTPException(status_code=404, detail=f"Risk registry '{risk_id}' not found.")
    return imp


@router.get("/{risk_id}/scenarios", response_model=List[RiskScenarioRecord])
def get_scenarios(risk_id: str):
    """5. GET /api/risks/{risk_id}/scenarios"""
    scens = _service.get_scenarios(risk_id)
    if scens is None:
        raise HTTPException(status_code=404, detail=f"Risk registry '{risk_id}' not found.")
    return scens


@router.post("/{risk_id}/scenarios", response_model=RiskScenarioRecord, status_code=status.HTTP_201_CREATED)
def add_scenario(risk_id: str, req: AddScenarioRequest):
    """Add a risk scenario."""
    scen = _service.add_scenario(
        risk_id=risk_id,
        trigger=req.trigger,
        failure_mode=req.failure_mode,
        consequence=req.consequence,
        misuse_mode=req.misuse_mode,
        affected_party_ids=req.affected_party_ids,
        likelihood=req.likelihood,
        impact=req.impact,
        evidence_ids=req.evidence_ids
    )
    if not scen:
        raise HTTPException(status_code=404, detail=f"Risk registry '{risk_id}' not found.")
    return scen


@router.get("/{risk_id}/affected-parties", response_model=List[AffectedPartyRecord])
def get_affected_parties(risk_id: str):
    """6. GET /api/risks/{risk_id}/affected-parties"""
    parties = _service.get_affected_parties(risk_id)
    if parties is None:
        raise HTTPException(status_code=404, detail=f"Risk registry '{risk_id}' not found.")
    return parties


@router.post("/{risk_id}/affected-parties", response_model=AffectedPartyRecord, status_code=status.HTTP_201_CREATED)
def add_affected_party(risk_id: str, req: AddAffectedPartyRequest):
    """Register an affected party."""
    pty = _service.add_affected_party(
        risk_id=risk_id,
        party_type=req.party_type,
        description=req.description,
        relationship_to_model=req.relationship_to_model,
        impact_domains=req.impact_domains,
        evidence_ids=req.evidence_ids,
        certainty=req.certainty
    )
    if not pty:
        raise HTTPException(status_code=404, detail=f"Risk registry '{risk_id}' not found.")
    return pty


@router.get("/{risk_id}/evidence", response_model=List[RiskEvidenceRecord])
def get_evidence(risk_id: str):
    """7. GET /api/risks/{risk_id}/evidence"""
    ev = _service.get_evidence(risk_id)
    if ev is None:
        raise HTTPException(status_code=404, detail=f"Risk registry '{risk_id}' not found.")
    return ev


@router.post("/{risk_id}/evidence", response_model=RiskEvidenceRecord, status_code=status.HTTP_201_CREATED)
def add_evidence(risk_id: str, req: AddEvidenceRequest):
    """Attach evidence to risk."""
    evi = _service.add_evidence(
        risk_id=risk_id,
        source=req.source,
        source_type=req.source_type,
        dimension=req.dimension,
        observed_content=req.observed_content,
        strength=req.strength,
        verified=req.verified,
        notes=req.notes
    )
    if not evi:
        raise HTTPException(status_code=404, detail=f"Risk registry '{risk_id}' not found.")
    return evi


@router.get("/{risk_id}/controls", response_model=List[RiskControlRecord])
def get_controls(risk_id: str):
    """8. GET /api/risks/{risk_id}/controls"""
    ctrls = _service.get_controls(risk_id)
    if ctrls is None:
        raise HTTPException(status_code=404, detail=f"Risk registry '{risk_id}' not found.")
    return ctrls


@router.post("/{risk_id}/controls", response_model=RiskControlRecord, status_code=status.HTTP_201_CREATED)
def add_control(risk_id: str, req: AddControlRequest):
    """Register a control."""
    ctrl = _service.add_control(
        risk_id=risk_id,
        name=req.name,
        control_type=req.control_type,
        description=req.description,
        status=req.status,
        effectiveness_evaluated=req.effectiveness_evaluated,
        effectiveness_evidence_ids=req.effectiveness_evidence_ids,
        owner=req.owner
    )
    if not ctrl:
        raise HTTPException(status_code=404, detail=f"Risk registry '{risk_id}' not found.")
    return ctrl


@router.get("/{risk_id}/treatment", response_model=List[RiskTreatmentRecord])
def get_treatment(risk_id: str):
    """9. GET /api/risks/{risk_id}/treatment"""
    trts = _service.get_treatments(risk_id)
    if trts is None:
        raise HTTPException(status_code=404, detail=f"Risk registry '{risk_id}' not found.")
    return trts


@router.post("/{risk_id}/treatment", response_model=RiskTreatmentRecord, status_code=status.HTTP_201_CREATED)
def record_treatment(risk_id: str, req: AddTreatmentRequest):
    """Record a treatment decision."""
    trt = _service.record_treatment(
        risk_id=risk_id,
        treatment_option=req.treatment_option,
        rationale=req.rationale,
        assigned_owner=req.assigned_owner,
        target_date=req.target_date,
        linked_control_ids=req.linked_control_ids,
        status=req.status
    )
    if not trt:
        raise HTTPException(status_code=404, detail=f"Risk registry '{risk_id}' not found.")
    return trt


@router.get("/{risk_id}/residual-risk", response_model=Optional[ResidualRiskRecord])
def get_residual_risk(risk_id: str):
    """10. GET /api/risks/{risk_id}/residual-risk"""
    res = _service.get_residual_risk(risk_id)
    if res is None:
        raise HTTPException(status_code=404, detail=f"Risk registry '{risk_id}' not found.")
    return res


@router.post("/{risk_id}/residual-risk", response_model=ResidualRiskRecord)
def evaluate_residual_risk(risk_id: str):
    """Evaluate and update residual risk."""
    res = _service.evaluate_residual(risk_id)
    if not res:
        raise HTTPException(status_code=404, detail=f"Risk registry '{risk_id}' not found.")
    return res


@router.get("/{risk_id}/responsible-ai", response_model=Dict[str, Any])
def get_responsible_ai(risk_id: str):
    """11. GET /api/risks/{risk_id}/responsible-ai"""
    rai = _service.get_responsible_ai(risk_id)
    if not rai:
        raise HTTPException(status_code=404, detail=f"Risk registry '{risk_id}' not found.")
    return rai


@router.get("/{risk_id}/findings", response_model=List[RiskFindingRecord])
def get_findings(risk_id: str):
    """12. GET /api/risks/{risk_id}/findings"""
    fnds = _service.get_findings(risk_id)
    if fnds is None:
        raise HTTPException(status_code=404, detail=f"Risk registry '{risk_id}' not found.")
    return fnds


@router.get("/{risk_id}/reviews", response_model=List[ResponsibleAIReviewRecord])
def get_reviews(risk_id: str):
    """13. GET /api/risks/{risk_id}/reviews"""
    revs = _service.get_reviews(risk_id)
    if revs is None:
        raise HTTPException(status_code=404, detail=f"Risk registry '{risk_id}' not found.")
    return revs


@router.post("/{risk_id}/reviews", response_model=ResponsibleAIReviewRecord, status_code=status.HTTP_201_CREATED)
def record_review(risk_id: str, req: RecordReviewRequest):
    """Record human review decision."""
    try:
        rev = _service.record_review(
            risk_id=risk_id,
            reviewer=req.reviewer,
            decision=req.decision,
            decision_reason=req.decision_reason,
            evidence_acknowledged=req.evidence_acknowledged,
            unknowns_acknowledged=req.unknowns_acknowledged,
            conflicts_acknowledged=req.conflicts_acknowledged,
            conditions=req.conditions,
            next_review_date=req.next_review_date
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not rev:
        raise HTTPException(status_code=404, detail=f"Risk registry '{risk_id}' not found.")
    return rev


@router.get("/{risk_id}/lineage", response_model=Dict[str, Any])
def get_lineage(risk_id: str):
    """14. GET /api/risks/{risk_id}/lineage"""
    lin = _service.get_lineage(risk_id)
    if not lin:
        raise HTTPException(status_code=404, detail=f"Risk registry '{risk_id}' not found.")
    return lin


@router.get("/{risk_id}/snapshot", response_model=RiskSnapshotRecord)
def get_snapshot(risk_id: str):
    """15. GET /api/risks/{risk_id}/snapshot"""
    snap = _service.get_snapshot(risk_id)
    if not snap:
        raise HTTPException(status_code=404, detail=f"Risk registry '{risk_id}' not found.")
    return snap


@router.get("/{risk_id}/validate", response_model=Dict[str, Any])
def validate_risk(risk_id: str):
    """Validate consistency and integrity."""
    res = _service.validate_risk(risk_id)
    if not res:
        raise HTTPException(status_code=404, detail=f"Risk registry '{risk_id}' not found.")
    return res
