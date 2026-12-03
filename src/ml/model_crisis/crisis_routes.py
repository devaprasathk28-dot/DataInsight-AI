"""Phase 39: AI Crisis, Continuity & Decision Intelligence REST API Routes."""

from typing import List, Optional, Dict, Any
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from src.ml.model_crisis.crisis_enums import (
    CrisisState,
    CrisisType,
    CrisisAssessmentStatus,
    ScopeType,
    ScopeState,
    AssetType,
    ImpactRelationship,
    PartyCategory,
    ImpactDomain,
    ImpactState,
    ImpactMagnitude,
    ScenarioState,
    CrisisOptionType,
    TradeoffType,
    ConstraintType,
    AssumptionStatus,
    AuthorityRole,
    AuthorityStatus,
    DecisionState,
    DecisionEvidenceType,
    EvidenceStrength,
    ActionRecommendationType,
    ExecutionState,
    TimelineEventType,
    ReviewDecision,
    ClosureState,
)
from src.ml.model_crisis.crisis_schemas import (
    CrisisRecord,
    CrisisSignalRecord,
    CrisisAssessmentRecord,
    CrisisContextRecord,
    CrisisScopeRecord,
    CrisisAffectedAssetRecord,
    CrisisAffectedPartyRecord,
    CrisisImpactRecord,
    CrisisScenarioRecord,
    CrisisOptionRecord,
    CrisisOptionEvaluationRecord,
    CrisisTradeoffRecord,
    CrisisDependencyRecord,
    CrisisConstraintRecord,
    CrisisAssumptionRecord,
    CrisisDecisionRecord,
    CrisisDecisionAuthorityRecord,
    CrisisDecisionEvidenceRecord,
    CrisisActionRecommendationRecord,
    CrisisActionExecutionRecord,
    CrisisTimelineRecord,
    CrisisReviewRecord,
    CrisisClosureRecord,
    CrisisSnapshotRecord,
)
from src.ml.model_crisis.crisis_service import CrisisService

model_crisis_router = APIRouter(tags=["AI Crisis & Decision Intelligence"])
service = CrisisService()


# ============================================================
# 15 CANONICAL GET ENDPOINTS
# ============================================================

@model_crisis_router.get("/api/crises", response_model=List[CrisisRecord])
def list_crises():
    """1. Lists all registered crisis intelligence profiles."""
    return service.list_crises()


@model_crisis_router.get("/api/crises/{crisis_id}", response_model=CrisisRecord)
def get_crisis(crisis_id: str):
    """2. Retrieves a specific crisis intelligence profile."""
    rec = service.get_crisis(crisis_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Crisis '{crisis_id}' not found.")
    return rec


@model_crisis_router.get("/api/crises/{crisis_id}/signals", response_model=List[CrisisSignalRecord])
def get_signals(crisis_id: str):
    """3. Retrieves all early warning indicators and alert signals for a crisis."""
    return service.get_signals(crisis_id)


@model_crisis_router.get("/api/crises/{crisis_id}/assessment", response_model=List[CrisisAssessmentRecord])
def get_assessments(crisis_id: str):
    """4. Retrieves multi-dimensional assessments for a crisis."""
    return service.get_assessments(crisis_id)


@model_crisis_router.get("/api/crises/{crisis_id}/context", response_model=Optional[CrisisContextRecord])
def get_context(crisis_id: str):
    """5. Retrieves operational context at crisis time."""
    return service.get_context(crisis_id)


@model_crisis_router.get("/api/crises/{crisis_id}/scope", response_model=List[CrisisScopeRecord])
def get_scope(crisis_id: str):
    """6. Retrieves boundary and reach scope evaluations."""
    return service.get_scopes(crisis_id)


@model_crisis_router.get("/api/crises/{crisis_id}/assets", response_model=List[CrisisAffectedAssetRecord])
def get_assets(crisis_id: str):
    """7. Retrieves affected technical and business assets."""
    return service.get_affected_assets(crisis_id)


@model_crisis_router.get("/api/crises/{crisis_id}/parties", response_model=List[CrisisAffectedPartyRecord])
def get_parties(crisis_id: str):
    """8. Retrieves evidence-backed affected party groups."""
    return service.get_affected_parties(crisis_id)


@model_crisis_router.get("/api/crises/{crisis_id}/impacts", response_model=List[CrisisImpactRecord])
def get_impacts(crisis_id: str):
    """9. Retrieves domain-specific impact observations."""
    return service.get_impacts(crisis_id)


@model_crisis_router.get("/api/crises/{crisis_id}/scenarios", response_model=List[CrisisScenarioRecord])
def get_scenarios(crisis_id: str):
    """10. Retrieves modeled crisis progression scenarios."""
    return service.get_scenarios(crisis_id)


@model_crisis_router.get("/api/crises/{crisis_id}/options", response_model=List[CrisisOptionRecord])
def get_options(crisis_id: str):
    """11. Retrieves candidate continuity / decision options."""
    return service.get_options(crisis_id)


@model_crisis_router.get("/api/crises/{crisis_id}/decisions", response_model=List[CrisisDecisionRecord])
def get_decisions(crisis_id: str):
    """12. Retrieves human decision records."""
    return service.get_decisions(crisis_id)


@model_crisis_router.get("/api/crises/{crisis_id}/evidence", response_model=List[CrisisDecisionEvidenceRecord])
def get_evidence(crisis_id: str):
    """13. Retrieves attached decision evidence."""
    return service.get_decision_evidences(crisis_id)


@model_crisis_router.get("/api/crises/{crisis_id}/timeline", response_model=List[CrisisTimelineRecord])
def get_timeline(crisis_id: str):
    """14. Retrieves immutable chronological timeline."""
    return service.get_timeline(crisis_id)


@model_crisis_router.get("/api/crises/{crisis_id}/snapshot", response_model=Optional[CrisisSnapshotRecord])
def get_snapshot(crisis_id: str):
    """15. Retrieves or generates an immutable reproducible snapshot."""
    snapshots = service.get_snapshots(crisis_id)
    if snapshots:
        return snapshots[-1]
    try:
        return service.create_snapshot(crisis_id)
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))


# ============================================================
# EXTENSION GET ENDPOINTS (Clearly Separated Extensions)
# ============================================================

@model_crisis_router.get("/api/crises/{crisis_id}/posture")
def get_posture_endpoint(crisis_id: str):
    """Extension: Multi-dimensional crisis posture across 16 independent categories."""
    rec = service.get_crisis(crisis_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Crisis '{crisis_id}' not found.")
    return service.get_posture(crisis_id)


@model_crisis_router.get("/api/crises/{crisis_id}/affected-entities")
def get_affected_entities_endpoint(crisis_id: str):
    """Extension: Combined affected technical assets and affected parties."""
    return {
        "assets": service.get_affected_assets(crisis_id),
        "parties": service.get_affected_parties(crisis_id),
    }


@model_crisis_router.get("/api/crises/{crisis_id}/tradeoffs", response_model=List[CrisisTradeoffRecord])
def get_tradeoffs_endpoint(crisis_id: str):
    """Extension: Explicit multi-dimensional trade-offs."""
    return service.get_tradeoffs(crisis_id)


@model_crisis_router.get("/api/crises/{crisis_id}/recommendations", response_model=List[CrisisActionRecommendationRecord])
def get_recommendations_endpoint(crisis_id: str):
    """Extension: Actionable decision intelligence recommendations."""
    return service.get_recommendations(crisis_id)


@model_crisis_router.get("/api/crises/{crisis_id}/executions", response_model=List[CrisisActionExecutionRecord])
def get_executions_endpoint(crisis_id: str):
    """Extension: Execution records for authorized human actions."""
    return service.get_executions(crisis_id)


@model_crisis_router.get("/api/crises/{crisis_id}/lineage")
def get_lineage_endpoint(crisis_id: str):
    """Extension: End-to-end decision lineage graph."""
    return service.get_lineage(crisis_id)


# ============================================================
# MUTATION EXTENSION ENDPOINTS (Clearly Separated Extensions)
# ============================================================

class CreateCrisisRequest(BaseModel):
    crisis_id: str
    title: str
    crisis_type: CrisisType = CrisisType.MODEL_CRISIS
    description: str
    state: CrisisState = CrisisState.SIGNAL
    fleet_id: Optional[str] = None
    model_id: Optional[str] = None
    dataset_version_id: Optional[str] = None


@model_crisis_router.post("/api/crises", response_model=CrisisRecord)
def create_crisis_endpoint(req: CreateCrisisRequest):
    return service.create_crisis(
        crisis_id=req.crisis_id,
        title=req.title,
        crisis_type=req.crisis_type,
        description=req.description,
        state=req.state,
        fleet_id=req.fleet_id,
        model_id=req.model_id,
        dataset_version_id=req.dataset_version_id,
    )


class AddSignalRequest(BaseModel):
    signal_type: str
    source_system: str
    description: str
    severity_indicator: str = "UNKNOWN"
    raw_payload: Dict[str, Any] = Field(default_factory=dict)


@model_crisis_router.post("/api/crises/{crisis_id}/signals", response_model=CrisisSignalRecord)
def add_signal_endpoint(crisis_id: str, req: AddSignalRequest):
    return service.add_signal(
        crisis_id=crisis_id,
        signal_type=req.signal_type,
        source_system=req.source_system,
        description=req.description,
        severity_indicator=req.severity_indicator,
        raw_payload=req.raw_payload,
    )


class AssessCrisisRequest(BaseModel):
    assessor: str
    rationale: str
    status: CrisisAssessmentStatus = CrisisAssessmentStatus.INCONCLUSIVE
    supporting_evidence: List[str] = Field(default_factory=list)
    contradictory_evidence: List[str] = Field(default_factory=list)
    unknowns: List[str] = Field(default_factory=list)
    alternative_explanations: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)


@model_crisis_router.post("/api/crises/{crisis_id}/assessment", response_model=CrisisAssessmentRecord)
def assess_crisis_endpoint(crisis_id: str, req: AssessCrisisRequest):
    return service.assess_crisis(
        crisis_id=crisis_id,
        assessor=req.assessor,
        rationale=req.rationale,
        status=req.status,
        supporting_evidence=req.supporting_evidence,
        contradictory_evidence=req.contradictory_evidence,
        unknowns=req.unknowns,
        alternative_explanations=req.alternative_explanations,
        limitations=req.limitations,
    )


class CreateOptionRequest(BaseModel):
    option_type: CrisisOptionType
    title: str
    description: str
    prerequisites: List[str] = Field(default_factory=list)
    target_asset_ids: List[str] = Field(default_factory=list)
    is_reversible: bool = True


@model_crisis_router.post("/api/crises/{crisis_id}/options", response_model=CrisisOptionRecord)
def create_option_endpoint(crisis_id: str, req: CreateOptionRequest):
    return service.add_option(
        crisis_id=crisis_id,
        option_type=req.option_type,
        title=req.title,
        description=req.description,
        prerequisites=req.prerequisites,
        target_asset_ids=req.target_asset_ids,
        is_reversible=req.is_reversible,
    )


class RecordDecisionRequest(BaseModel):
    decision_authority_id: str
    rationale: str
    selected_option_id: Optional[str] = None
    state: DecisionState = DecisionState.SELECTED
    alternatives_considered: List[str] = Field(default_factory=list)
    conditions: List[str] = Field(default_factory=list)
    evidence_ids: List[str] = Field(default_factory=list)


@model_crisis_router.post("/api/crises/{crisis_id}/decisions", response_model=CrisisDecisionRecord)
def record_decision_endpoint(crisis_id: str, req: RecordDecisionRequest):
    return service.record_decision(
        crisis_id=crisis_id,
        decision_authority_id=req.decision_authority_id,
        rationale=req.rationale,
        selected_option_id=req.selected_option_id,
        state=req.state,
        alternatives_considered=req.alternatives_considered,
        conditions=req.conditions,
        evidence_ids=req.evidence_ids,
    )


@model_crisis_router.post("/api/crises/{crisis_id}/snapshot", response_model=CrisisSnapshotRecord)
def create_snapshot_endpoint(crisis_id: str):
    return service.create_snapshot(crisis_id)
