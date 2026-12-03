"""
Phase 37: AI Incident, Harm & Safety Intelligence REST API Router.

Exposes exactly 15 Canonical GET Endpoints + Clearly Separated Extension Endpoints.
"""

from typing import Dict, Any, List, Optional
from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel, Field

from src.ml.model_incident.incident_enums import (
    IncidentState,
    IncidentSeverity,
    IncidentType,
    IncidentEvidenceType,
    IncidentEvidenceStrength,
    IncidentImpactDomain,
    IncidentImpactStatus,
    HarmState,
    CausalityState,
    RootCauseCategory,
    InvestigationStatus,
    CorrectiveActionType,
    IncidentReviewDecision,
    PartyCertainty,
    TimelineEventType,
)
from src.ml.model_incident.incident_schemas import (
    IncidentRecord,
    IncidentEvidenceRecord,
    IncidentSignalRecord,
    IncidentTimelineRecord,
    IncidentImpactRecord,
    AffectedPartyRecord,
    HarmAssessmentRecord,
    CausalAssessmentRecord,
    RootCauseHypothesisRecord,
    IncidentInvestigationRecord,
    IncidentFindingRecord,
    CorrectiveActionRecommendationRecord,
    IncidentReviewRecord,
    IncidentSnapshotRecord,
)
from src.ml.model_incident.incident_service import ModelIncidentService

router = APIRouter(prefix="/api/incidents", tags=["AI Incident, Harm & Safety Intelligence"])
_service = ModelIncidentService()


def get_incident_service() -> ModelIncidentService:
    return _service


# Request Models for Extensions
class CreateIncidentRequest(BaseModel):
    model_id: str
    incident_type: IncidentType = IncidentType.UNKNOWN
    title: str
    description: str
    fleet_id: Optional[str] = None
    severity: IncidentSeverity = IncidentSeverity.UNKNOWN
    status: IncidentState = IncidentState.DETECTED
    signal_ids: Optional[List[str]] = None
    evidence_ids: Optional[List[str]] = None
    risk_ids: Optional[List[str]] = None
    creator: str = "api_operator"


class RecordSignalRequest(BaseModel):
    model_id: str
    source: str = "api_source"
    observation: str
    signal_type: IncidentType = IncidentType.UNKNOWN
    fleet_id: Optional[str] = None
    severity: IncidentSeverity = IncidentSeverity.UNKNOWN


class AttachEvidenceRequest(BaseModel):
    evidence_type: IncidentEvidenceType = IncidentEvidenceType.LOG
    strength: IncidentEvidenceStrength = IncidentEvidenceStrength.CORROBORATED
    source: str
    description: str
    payload: Optional[Dict[str, Any]] = None
    creator: str = "api_operator"


class RecordImpactRequest(BaseModel):
    domain: IncidentImpactDomain
    status: IncidentImpactStatus = IncidentImpactStatus.POTENTIAL
    description: str
    severity: IncidentSeverity = IncidentSeverity.UNKNOWN
    evidence_ids: Optional[List[str]] = None
    affected_party_ids: Optional[List[str]] = None


class RecordHarmRequest(BaseModel):
    description: str
    harm_type: str = "GENERAL_HARM"
    state: HarmState = HarmState.UNKNOWN
    observed: bool = False
    severity: IncidentSeverity = IncidentSeverity.UNKNOWN
    affected_party_ids: Optional[List[str]] = None
    evidence_ids: Optional[List[str]] = None
    confidence: str = "MEDIUM"
    causal_status: CausalityState = CausalityState.NOT_ASSESSED
    assessor: str = "safety_team"


class AssessCausalityRequest(BaseModel):
    causal_claim: str
    causality_state: CausalityState = CausalityState.NOT_ASSESSED
    evidence_ids: Optional[List[str]] = None
    alternative_explanations: Optional[List[str]] = None
    independent_evidence: Optional[List[str]] = None
    assessment_method: str = "EMPIRICAL_CORROBORATION"
    assessor: str = "lead_investigator"
    limitations: Optional[List[str]] = None
    counterevidence: Optional[List[str]] = None


class ProposeRootCauseRequest(BaseModel):
    category: RootCauseCategory
    statement: str
    supporting_evidence_ids: Optional[List[str]] = None
    refuting_evidence_ids: Optional[List[str]] = None
    proposed_by: str = "api_operator"


class StartInvestigationRequest(BaseModel):
    investigator: str
    scope: str
    questions: Optional[List[str]] = None
    evidence_ids: Optional[List[str]] = None
    status: InvestigationStatus = InvestigationStatus.ACTIVE


class RecordReviewRequest(BaseModel):
    reviewer: str
    decision: IncidentReviewDecision
    reason: str
    evidence_acknowledged: Optional[List[str]] = None
    unknowns_acknowledged: Optional[List[str]] = None
    conflicts_acknowledged: Optional[List[str]] = None
    conditions: Optional[List[str]] = None
    follow_up: Optional[List[str]] = None


# =========================================================================
# EXACT 15 CANONICAL GET ENDPOINTS
# =========================================================================

@router.get("", response_model=List[IncidentRecord])
def list_incidents_endpoint(
    model_id: Optional[str] = Query(None),
    fleet_id: Optional[str] = Query(None),
    status: Optional[IncidentState] = Query(None),
):
    """1. GET /api/incidents — List all incidents."""
    return _service.list_incidents(model_id=model_id, fleet_id=fleet_id, status=status)


@router.get("/{incident_id}", response_model=IncidentRecord)
def get_incident_endpoint(incident_id: str):
    """2. GET /api/incidents/{incident_id} — Retrieve a single incident."""
    inc = _service.get_incident(incident_id)
    if not inc:
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")
    return inc


@router.get("/{incident_id}/signals", response_model=List[IncidentSignalRecord])
def get_incident_signals_endpoint(incident_id: str):
    """3. GET /api/incidents/{incident_id}/signals — Ingested signals."""
    inc = _service.get_incident(incident_id)
    if not inc:
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")
    return _service.get_signals(incident_id)


@router.get("/{incident_id}/timeline", response_model=List[IncidentTimelineRecord])
def get_incident_timeline_endpoint(incident_id: str):
    """4. GET /api/incidents/{incident_id}/timeline — Immutable chronological timeline."""
    inc = _service.get_incident(incident_id)
    if not inc:
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")
    return _service.get_timeline(incident_id)


@router.get("/{incident_id}/evidence", response_model=List[IncidentEvidenceRecord])
def get_incident_evidence_endpoint(incident_id: str):
    """5. GET /api/incidents/{incident_id}/evidence — Empirical evidence records."""
    inc = _service.get_incident(incident_id)
    if not inc:
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")
    return _service.get_evidence(incident_id)


@router.get("/{incident_id}/impact", response_model=Dict[str, Any])
def get_incident_impact_endpoint(incident_id: str):
    """6. GET /api/incidents/{incident_id}/impact — Impact domains & affected parties."""
    inc = _service.get_incident(incident_id)
    if not inc:
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")
    return _service.get_impact(incident_id)


@router.get("/{incident_id}/harm", response_model=List[HarmAssessmentRecord])
def get_incident_harm_endpoint(incident_id: str):
    """7. GET /api/incidents/{incident_id}/harm — Explicit harm evaluations."""
    inc = _service.get_incident(incident_id)
    if not inc:
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")
    return _service.get_harm(incident_id)


@router.get("/{incident_id}/causality", response_model=List[CausalAssessmentRecord])
def get_incident_causality_endpoint(incident_id: str):
    """8. GET /api/incidents/{incident_id}/causality — Conservative causal assessments."""
    inc = _service.get_incident(incident_id)
    if not inc:
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")
    return _service.get_causality(incident_id)


@router.get("/{incident_id}/root-cause", response_model=List[RootCauseHypothesisRecord])
def get_incident_root_cause_endpoint(incident_id: str):
    """9. GET /api/incidents/{incident_id}/root-cause — Root-cause hypotheses."""
    inc = _service.get_incident(incident_id)
    if not inc:
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")
    return _service.get_root_cause(incident_id)


@router.get("/{incident_id}/investigation", response_model=List[IncidentInvestigationRecord])
def get_incident_investigation_endpoint(incident_id: str):
    """10. GET /api/incidents/{incident_id}/investigation — Active/completed investigations."""
    inc = _service.get_incident(incident_id)
    if not inc:
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")
    return _service.get_investigation(incident_id)


@router.get("/{incident_id}/findings", response_model=List[IncidentFindingRecord])
def get_incident_findings_endpoint(incident_id: str):
    """11. GET /api/incidents/{incident_id}/findings — Synthesized findings."""
    inc = _service.get_incident(incident_id)
    if not inc:
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")
    return _service.get_findings(incident_id)


@router.get("/{incident_id}/recommendations", response_model=List[CorrectiveActionRecommendationRecord])
def get_incident_recommendations_endpoint(incident_id: str):
    """12. GET /api/incidents/{incident_id}/recommendations — Advisory corrective actions."""
    inc = _service.get_incident(incident_id)
    if not inc:
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")
    return _service.get_recommendations(incident_id)


@router.get("/{incident_id}/safety-case", response_model=Dict[str, Any])
def get_incident_safety_case_endpoint(incident_id: str):
    """13. GET /api/incidents/{incident_id}/safety-case — Safety case & safety events."""
    inc = _service.get_incident(incident_id)
    if not inc:
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")
    return _service.get_safety_case(incident_id)


@router.get("/{incident_id}/reviews", response_model=List[IncidentReviewRecord])
def get_incident_reviews_endpoint(incident_id: str):
    """14. GET /api/incidents/{incident_id}/reviews — Human governance decisions."""
    inc = _service.get_incident(incident_id)
    if not inc:
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")
    return _service.get_reviews(incident_id)


@router.get("/{incident_id}/snapshot", response_model=IncidentSnapshotRecord)
def get_incident_snapshot_endpoint(incident_id: str):
    """15. GET /api/incidents/{incident_id}/snapshot — Cryptographically hashed snapshot."""
    inc = _service.get_incident(incident_id)
    if not inc:
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")
    return _service.get_snapshot(incident_id)


# =========================================================================
# EXTENSION MUTATION ENDPOINTS (Clearly Separated)
# =========================================================================

@router.post("", response_model=IncidentRecord, status_code=status.HTTP_201_CREATED)
def create_incident_endpoint(req: CreateIncidentRequest):
    """Extension: Create a new incident."""
    return _service.create_incident(
        model_id=req.model_id,
        incident_type=req.incident_type,
        title=req.title,
        description=req.description,
        fleet_id=req.fleet_id,
        severity=req.severity,
        status=req.status,
        signal_ids=req.signal_ids,
        evidence_ids=req.evidence_ids,
        risk_ids=req.risk_ids,
        creator=req.creator,
    )


@router.post("/{incident_id}/evidence", response_model=IncidentEvidenceRecord, status_code=status.HTTP_201_CREATED)
def attach_evidence_endpoint(incident_id: str, req: AttachEvidenceRequest):
    """Extension: Attach evidence to incident."""
    inc = _service.get_incident(incident_id)
    if not inc:
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")
    return _service.attach_evidence(
        incident_id=incident_id,
        evidence_type=req.evidence_type,
        strength=req.strength,
        source=req.source,
        description=req.description,
        payload=req.payload,
        creator=req.creator,
    )


@router.post("/{incident_id}/impact", response_model=IncidentImpactRecord, status_code=status.HTTP_201_CREATED)
def record_impact_endpoint(incident_id: str, req: RecordImpactRequest):
    """Extension: Record domain impact."""
    inc = _service.get_incident(incident_id)
    if not inc:
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")
    return _service.record_impact(
        incident_id=incident_id,
        domain=req.domain,
        status=req.status,
        description=req.description,
        severity=req.severity,
        evidence_ids=req.evidence_ids,
        affected_party_ids=req.affected_party_ids,
    )


@router.post("/{incident_id}/harm", response_model=HarmAssessmentRecord, status_code=status.HTTP_201_CREATED)
def record_harm_endpoint(incident_id: str, req: RecordHarmRequest):
    """Extension: Record harm assessment."""
    inc = _service.get_incident(incident_id)
    if not inc:
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")
    return _service.assess_harm(
        incident_id=incident_id,
        description=req.description,
        harm_type=req.harm_type,
        state=req.state,
        observed=req.observed,
        severity=req.severity,
        affected_party_ids=req.affected_party_ids,
        evidence_ids=req.evidence_ids,
        confidence=req.confidence,
        causal_status=req.causal_status,
        assessor=req.assessor,
    )


@router.post("/{incident_id}/causality", response_model=CausalAssessmentRecord, status_code=status.HTTP_201_CREATED)
def assess_causality_endpoint(incident_id: str, req: AssessCausalityRequest):
    """Extension: Record causal assessment."""
    inc = _service.get_incident(incident_id)
    if not inc:
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")
    return _service.assess_causality(
        incident_id=incident_id,
        causal_claim=req.causal_claim,
        causality_state=req.causality_state,
        evidence_ids=req.evidence_ids,
        alternative_explanations=req.alternative_explanations,
        independent_evidence=req.independent_evidence,
        assessment_method=req.assessment_method,
        assessor=req.assessor,
        limitations=req.limitations,
        counterevidence=req.counterevidence,
    )


@router.post("/{incident_id}/reviews", response_model=IncidentReviewRecord, status_code=status.HTTP_201_CREATED)
def record_review_endpoint(incident_id: str, req: RecordReviewRequest):
    """Extension: Record human review decision."""
    inc = _service.get_incident(incident_id)
    if not inc:
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")
    return _service.record_review(
        incident_id=incident_id,
        reviewer=req.reviewer,
        decision=req.decision,
        reason=req.reason,
        evidence_acknowledged=req.evidence_acknowledged,
        unknowns_acknowledged=req.unknowns_acknowledged,
        conflicts_acknowledged=req.conflicts_acknowledged,
        conditions=req.conditions,
        follow_up=req.follow_up,
    )
