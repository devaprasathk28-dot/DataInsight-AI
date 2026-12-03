"""
Phase 38: AI Resilience, Recovery & Continuity Intelligence REST API Router.

Exposes exactly 15 Canonical GET Endpoints + Clearly Separated Extension Mutation Endpoints.
"""

from typing import Dict, Any, List, Optional
from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel, Field

from src.ml.model_resilience.resilience_enums import (
    ResilienceAssessmentState,
    RecoveryReadinessState,
    FailureScenarioCategory,
    RecoveryCapabilityType,
    RecoveryTestType,
    RecoveryTestOutcome,
    RecoveryEvidenceType,
    RecoveryEvidenceStrength,
    RecoveryDependencyType,
    DependencyRelationState,
    ContinuityDomain,
    ResilienceGapCategory,
    ResilienceReviewDecision,
    RecoveryRecommendationType,
)
from src.ml.model_resilience.resilience_schemas import (
    ResilienceProfileRecord,
    ResilienceSnapshotRecord,
    ResilienceScenarioRecord,
    FailureScenarioRecord,
    RecoveryCapabilityRecord,
    RecoveryPlanRecord,
    RecoveryProcedureRecord,
    RecoveryDependencyRecord,
    RecoveryTestRecord,
    RecoveryEvidenceRecord,
    RecoveryObjectiveRecord,
    RecoveryObservationRecord,
    RecoveryAssessmentRecord,
    ResilienceGapRecord,
    ResilienceReviewRecord,
)
from src.ml.model_resilience.resilience_service import ModelResilienceService

router = APIRouter(prefix="/api/resilience", tags=["AI Resilience, Recovery & Continuity Intelligence"])
_service = ModelResilienceService()


def get_resilience_service() -> ModelResilienceService:
    return _service


# Request Models for Extensions
class CreateResilienceProfileRequest(BaseModel):
    model_id: str
    title: str
    description: str = ""
    fleet_id: Optional[str] = None


class ModelFailureScenarioRequest(BaseModel):
    category: FailureScenarioCategory = FailureScenarioCategory.UNKNOWN
    title: str
    description: str
    trigger_conditions: Optional[List[str]] = None
    potential_impact: str = ""
    linked_risk_ids: Optional[List[str]] = None
    linked_incident_ids: Optional[List[str]] = None


class RegisterCapabilityRequest(BaseModel):
    capability_type: RecoveryCapabilityType = RecoveryCapabilityType.UNKNOWN
    title: str
    description: str
    supported_failure_scenario_ids: Optional[List[str]] = None
    automated: bool = False
    evidence_ids: Optional[List[str]] = None
    documented_procedure_id: Optional[str] = None
    verified_by_test: bool = False
    limitations: Optional[List[str]] = None


class RegisterProcedureRequest(BaseModel):
    title: str
    steps: List[str]
    prerequisites: Optional[List[str]] = None
    required_roles: Optional[List[str]] = None
    estimated_duration_seconds: Optional[float] = None
    automated_steps: Optional[List[str]] = None
    manual_steps: Optional[List[str]] = None
    version: str = "1.0.0"
    verified_executable: bool = False
    evidence_ids: Optional[List[str]] = None


class CreatePlanRequest(BaseModel):
    title: str
    scope: str
    capability_ids: Optional[List[str]] = None
    procedure_ids: Optional[List[str]] = None
    dependency_ids: Optional[List[str]] = None
    target_rto_seconds: Optional[float] = None
    target_rpo_seconds: Optional[float] = None


class RegisterDependencyRequest(BaseModel):
    name: str
    dependency_type: RecoveryDependencyType = RecoveryDependencyType.UNKNOWN
    relation_state: DependencyRelationState = DependencyRelationState.POSSIBLE
    is_single_point_of_failure: bool = False
    redundancy_available: bool = False
    redundancy_independent: bool = False
    substitute_provider: Optional[str] = None
    substitute_proven: bool = False
    evidence_ids: Optional[List[str]] = None
    notes: str = ""


class RecordTestRequest(BaseModel):
    test_type: RecoveryTestType = RecoveryTestType.UNKNOWN
    title: str
    tested_scenario_id: Optional[str] = None
    tested_plan_id: Optional[str] = None
    outcome: RecoveryTestOutcome = RecoveryTestOutcome.COMPLETED
    conditions: Optional[List[str]] = None
    observed_recovery_time_seconds: Optional[float] = None
    observed_data_loss_seconds: Optional[float] = None
    evidence_ids: Optional[List[str]] = None
    findings: Optional[List[str]] = None
    executed_by: str = "drill_coordinator"


class AttachEvidenceRequest(BaseModel):
    evidence_type: RecoveryEvidenceType = RecoveryEvidenceType.SERVICE_LOG
    strength: RecoveryEvidenceStrength = RecoveryEvidenceStrength.UNVERIFIED
    source: str
    description: str
    payload: Optional[Dict[str, Any]] = None
    verified: bool = False


class RecordObjectiveRequest(BaseModel):
    target_rto_seconds: Optional[float] = None
    target_rpo_seconds: Optional[float] = None
    target_mttr_seconds: Optional[float] = None
    target_mtbf_seconds: Optional[float] = None
    observed_rto_seconds: Optional[float] = None
    observed_rpo_seconds: Optional[float] = None
    observed_mttr_seconds: Optional[float] = None
    objective_source: str = "POLICY"
    evidence_ids: Optional[List[str]] = None


class RecordReviewRequest(BaseModel):
    reviewer: str
    decision: ResilienceReviewDecision
    rationale: str
    evidence_acknowledged: Optional[List[str]] = None
    unknowns_acknowledged: Optional[List[str]] = None
    conflicts_acknowledged: Optional[List[str]] = None
    conditions: Optional[List[str]] = None


# =========================================================================
# EXACT 15 CANONICAL GET ENDPOINTS
# =========================================================================

@router.get("", response_model=List[ResilienceProfileRecord])
def list_resilience_endpoint(
    model_id: Optional[str] = Query(None),
    fleet_id: Optional[str] = Query(None),
):
    """1. GET /api/resilience — List all resilience profiles."""
    return _service.list_resilience_profiles(model_id=model_id, fleet_id=fleet_id)


@router.get("/{resilience_id}", response_model=ResilienceProfileRecord)
def get_resilience_endpoint(resilience_id: str):
    """2. GET /api/resilience/{resilience_id} — Retrieve a single resilience profile."""
    prof = _service.get_resilience_profile(resilience_id)
    if not prof:
        raise HTTPException(status_code=404, detail=f"Resilience profile '{resilience_id}' not found.")
    return prof


@router.get("/{resilience_id}/scenarios", response_model=Dict[str, Any])
def get_resilience_scenarios_endpoint(resilience_id: str):
    """3. GET /api/resilience/{resilience_id}/scenarios — Modeled failure and composite scenarios."""
    prof = _service.get_resilience_profile(resilience_id)
    if not prof:
        raise HTTPException(status_code=404, detail=f"Resilience profile '{resilience_id}' not found.")
    return _service.get_scenarios(resilience_id)


@router.get("/{resilience_id}/capabilities", response_model=List[RecoveryCapabilityRecord])
def get_resilience_capabilities_endpoint(resilience_id: str):
    """4. GET /api/resilience/{resilience_id}/capabilities — Documented recovery capabilities."""
    prof = _service.get_resilience_profile(resilience_id)
    if not prof:
        raise HTTPException(status_code=404, detail=f"Resilience profile '{resilience_id}' not found.")
    return _service.get_capabilities(resilience_id)


@router.get("/{resilience_id}/plans", response_model=List[RecoveryPlanRecord])
def get_resilience_plans_endpoint(resilience_id: str):
    """5. GET /api/resilience/{resilience_id}/plans — Recovery plans."""
    prof = _service.get_resilience_profile(resilience_id)
    if not prof:
        raise HTTPException(status_code=404, detail=f"Resilience profile '{resilience_id}' not found.")
    return _service.get_plans(resilience_id)


@router.get("/{resilience_id}/procedures", response_model=List[RecoveryProcedureRecord])
def get_resilience_procedures_endpoint(resilience_id: str):
    """6. GET /api/resilience/{resilience_id}/procedures — Runbooks and step-by-step procedures."""
    prof = _service.get_resilience_profile(resilience_id)
    if not prof:
        raise HTTPException(status_code=404, detail=f"Resilience profile '{resilience_id}' not found.")
    return _service.get_procedures(resilience_id)


@router.get("/{resilience_id}/dependencies", response_model=List[RecoveryDependencyRecord])
def get_resilience_dependencies_endpoint(resilience_id: str):
    """7. GET /api/resilience/{resilience_id}/dependencies — Critical recovery dependencies and SPOFs."""
    prof = _service.get_resilience_profile(resilience_id)
    if not prof:
        raise HTTPException(status_code=404, detail=f"Resilience profile '{resilience_id}' not found.")
    return _service.get_dependencies(resilience_id)


@router.get("/{resilience_id}/tests", response_model=List[RecoveryTestRecord])
def get_resilience_tests_endpoint(resilience_id: str):
    """8. GET /api/resilience/{resilience_id}/tests — Empirical recovery tests and drills."""
    prof = _service.get_resilience_profile(resilience_id)
    if not prof:
        raise HTTPException(status_code=404, detail=f"Resilience profile '{resilience_id}' not found.")
    return _service.get_tests(resilience_id)


@router.get("/{resilience_id}/evidence", response_model=List[RecoveryEvidenceRecord])
def get_resilience_evidence_endpoint(resilience_id: str):
    """9. GET /api/resilience/{resilience_id}/evidence — Empirical recovery evidence vault."""
    prof = _service.get_resilience_profile(resilience_id)
    if not prof:
        raise HTTPException(status_code=404, detail=f"Resilience profile '{resilience_id}' not found.")
    return _service.get_evidence(resilience_id)


@router.get("/{resilience_id}/objectives", response_model=List[RecoveryObjectiveRecord])
def get_resilience_objectives_endpoint(resilience_id: str):
    """10. GET /api/resilience/{resilience_id}/objectives — RTO, RPO, MTTR, MTBF objectives vs observations."""
    prof = _service.get_resilience_profile(resilience_id)
    if not prof:
        raise HTTPException(status_code=404, detail=f"Resilience profile '{resilience_id}' not found.")
    return _service.get_objectives(resilience_id)


@router.get("/{resilience_id}/observations", response_model=List[RecoveryObservationRecord])
def get_resilience_observations_endpoint(resilience_id: str):
    """11. GET /api/resilience/{resilience_id}/observations — Operational recovery observations."""
    prof = _service.get_resilience_profile(resilience_id)
    if not prof:
        raise HTTPException(status_code=404, detail=f"Resilience profile '{resilience_id}' not found.")
    return _service.get_observations(resilience_id)


@router.get("/{resilience_id}/assessment", response_model=RecoveryAssessmentRecord)
def get_resilience_assessment_endpoint(resilience_id: str):
    """12. GET /api/resilience/{resilience_id}/assessment — Multi-dimensional independent assessment."""
    prof = _service.get_resilience_profile(resilience_id)
    if not prof:
        raise HTTPException(status_code=404, detail=f"Resilience profile '{resilience_id}' not found.")
    return _service.get_assessment(resilience_id)


@router.get("/{resilience_id}/gaps", response_model=List[ResilienceGapRecord])
def get_resilience_gaps_endpoint(resilience_id: str):
    """13. GET /api/resilience/{resilience_id}/gaps — Identified resilience and recovery gaps."""
    prof = _service.get_resilience_profile(resilience_id)
    if not prof:
        raise HTTPException(status_code=404, detail=f"Resilience profile '{resilience_id}' not found.")
    return _service.get_gaps(resilience_id)


@router.get("/{resilience_id}/review", response_model=List[ResilienceReviewRecord])
def get_resilience_review_endpoint(resilience_id: str):
    """14. GET /api/resilience/{resilience_id}/review — Human governance reviews."""
    prof = _service.get_resilience_profile(resilience_id)
    if not prof:
        raise HTTPException(status_code=404, detail=f"Resilience profile '{resilience_id}' not found.")
    return _service.get_reviews(resilience_id)


@router.get("/{resilience_id}/snapshot", response_model=ResilienceSnapshotRecord)
def get_resilience_snapshot_endpoint(resilience_id: str):
    """15. GET /api/resilience/{resilience_id}/snapshot — Cryptographically hashed immutable snapshot."""
    prof = _service.get_resilience_profile(resilience_id)
    if not prof:
        raise HTTPException(status_code=404, detail=f"Resilience profile '{resilience_id}' not found.")
    return _service.get_snapshot(resilience_id)


# =========================================================================
# EXTENSION MUTATION ENDPOINTS (Clearly Separated)
# =========================================================================

@router.post("", response_model=ResilienceProfileRecord, status_code=status.HTTP_201_CREATED)
def create_resilience_profile_endpoint(req: CreateResilienceProfileRequest):
    """Extension: Create a new resilience profile."""
    return _service.create_resilience_profile(
        model_id=req.model_id,
        title=req.title,
        description=req.description,
        fleet_id=req.fleet_id,
    )


@router.post("/{resilience_id}/scenarios", response_model=FailureScenarioRecord, status_code=status.HTTP_201_CREATED)
def model_scenario_endpoint(resilience_id: str, req: ModelFailureScenarioRequest):
    """Extension: Model a failure scenario."""
    prof = _service.get_resilience_profile(resilience_id)
    if not prof:
        raise HTTPException(status_code=404, detail=f"Resilience profile '{resilience_id}' not found.")
    return _service._engine.model_failure_scenario(
        resilience_id=resilience_id,
        category=req.category,
        title=req.title,
        description=req.description,
        trigger_conditions=req.trigger_conditions,
        potential_impact=req.potential_impact,
        linked_risk_ids=req.linked_risk_ids,
        linked_incident_ids=req.linked_incident_ids,
    )


@router.post("/{resilience_id}/capabilities", response_model=RecoveryCapabilityRecord, status_code=status.HTTP_201_CREATED)
def register_capability_endpoint(resilience_id: str, req: RegisterCapabilityRequest):
    """Extension: Register a recovery capability."""
    prof = _service.get_resilience_profile(resilience_id)
    if not prof:
        raise HTTPException(status_code=404, detail=f"Resilience profile '{resilience_id}' not found.")
    return _service._engine.register_capability(
        resilience_id=resilience_id,
        capability_type=req.capability_type,
        title=req.title,
        description=req.description,
        supported_failure_scenario_ids=req.supported_failure_scenario_ids,
        automated=req.automated,
        evidence_ids=req.evidence_ids,
        documented_procedure_id=req.documented_procedure_id,
        verified_by_test=req.verified_by_test,
        limitations=req.limitations,
    )


@router.post("/{resilience_id}/procedures", response_model=RecoveryProcedureRecord, status_code=status.HTTP_201_CREATED)
def register_procedure_endpoint(resilience_id: str, req: RegisterProcedureRequest):
    """Extension: Register a recovery procedure."""
    prof = _service.get_resilience_profile(resilience_id)
    if not prof:
        raise HTTPException(status_code=404, detail=f"Resilience profile '{resilience_id}' not found.")
    return _service._engine.register_procedure(
        resilience_id=resilience_id,
        title=req.title,
        steps=req.steps,
        prerequisites=req.prerequisites,
        required_roles=req.required_roles,
        estimated_duration_seconds=req.estimated_duration_seconds,
        automated_steps=req.automated_steps,
        manual_steps=req.manual_steps,
        version=req.version,
        verified_executable=req.verified_executable,
        evidence_ids=req.evidence_ids,
    )


@router.post("/{resilience_id}/plans", response_model=RecoveryPlanRecord, status_code=status.HTTP_201_CREATED)
def create_plan_endpoint(resilience_id: str, req: CreatePlanRequest):
    """Extension: Create a recovery plan."""
    prof = _service.get_resilience_profile(resilience_id)
    if not prof:
        raise HTTPException(status_code=404, detail=f"Resilience profile '{resilience_id}' not found.")
    return _service._engine.create_plan(
        resilience_id=resilience_id,
        title=req.title,
        scope=req.scope,
        capability_ids=req.capability_ids,
        procedure_ids=req.procedure_ids,
        dependency_ids=req.dependency_ids,
        target_rto_seconds=req.target_rto_seconds,
        target_rpo_seconds=req.target_rpo_seconds,
    )


@router.post("/{resilience_id}/dependencies", response_model=RecoveryDependencyRecord, status_code=status.HTTP_201_CREATED)
def register_dependency_endpoint(resilience_id: str, req: RegisterDependencyRequest):
    """Extension: Register a critical recovery dependency."""
    prof = _service.get_resilience_profile(resilience_id)
    if not prof:
        raise HTTPException(status_code=404, detail=f"Resilience profile '{resilience_id}' not found.")
    return _service._engine.register_dependency(
        resilience_id=resilience_id,
        name=req.name,
        dependency_type=req.dependency_type,
        relation_state=req.relation_state,
        is_single_point_of_failure=req.is_single_point_of_failure,
        redundancy_available=req.redundancy_available,
        redundancy_independent=req.redundancy_independent,
        substitute_provider=req.substitute_provider,
        substitute_proven=req.substitute_proven,
        evidence_ids=req.evidence_ids,
        notes=req.notes,
    )


@router.post("/{resilience_id}/tests", response_model=RecoveryTestRecord, status_code=status.HTTP_201_CREATED)
def record_test_endpoint(resilience_id: str, req: RecordTestRequest):
    """Extension: Record a recovery drill or test."""
    prof = _service.get_resilience_profile(resilience_id)
    if not prof:
        raise HTTPException(status_code=404, detail=f"Resilience profile '{resilience_id}' not found.")
    return _service._engine.record_test(
        resilience_id=resilience_id,
        test_type=req.test_type,
        title=req.title,
        tested_scenario_id=req.tested_scenario_id,
        tested_plan_id=req.tested_plan_id,
        outcome=req.outcome,
        conditions=req.conditions,
        observed_recovery_time_seconds=req.observed_recovery_time_seconds,
        observed_data_loss_seconds=req.observed_data_loss_seconds,
        evidence_ids=req.evidence_ids,
        findings=req.findings,
        executed_by=req.executed_by,
    )


@router.post("/{resilience_id}/evidence", response_model=RecoveryEvidenceRecord, status_code=status.HTTP_201_CREATED)
def attach_evidence_endpoint(resilience_id: str, req: AttachEvidenceRequest):
    """Extension: Attach evidence to resilience profile."""
    prof = _service.get_resilience_profile(resilience_id)
    if not prof:
        raise HTTPException(status_code=404, detail=f"Resilience profile '{resilience_id}' not found.")
    return _service._engine.attach_evidence(
        resilience_id=resilience_id,
        evidence_type=req.evidence_type,
        strength=req.strength,
        source=req.source,
        description=req.description,
        payload=req.payload,
        verified=req.verified,
    )


@router.post("/{resilience_id}/objectives", response_model=RecoveryObjectiveRecord, status_code=status.HTTP_201_CREATED)
def record_objective_endpoint(resilience_id: str, req: RecordObjectiveRequest):
    """Extension: Record target/observed recovery objectives."""
    prof = _service.get_resilience_profile(resilience_id)
    if not prof:
        raise HTTPException(status_code=404, detail=f"Resilience profile '{resilience_id}' not found.")
    return _service._engine.record_objective(
        resilience_id=resilience_id,
        target_rto_seconds=req.target_rto_seconds,
        target_rpo_seconds=req.target_rpo_seconds,
        target_mttr_seconds=req.target_mttr_seconds,
        target_mtbf_seconds=req.target_mtbf_seconds,
        observed_rto_seconds=req.observed_rto_seconds,
        observed_rpo_seconds=req.observed_rpo_seconds,
        observed_mttr_seconds=req.observed_mttr_seconds,
        objective_source=req.objective_source,
        evidence_ids=req.evidence_ids,
    )


@router.post("/{resilience_id}/review", response_model=ResilienceReviewRecord, status_code=status.HTTP_201_CREATED)
def record_review_endpoint(resilience_id: str, req: RecordReviewRequest):
    """Extension: Record human review decision."""
    prof = _service.get_resilience_profile(resilience_id)
    if not prof:
        raise HTTPException(status_code=404, detail=f"Resilience profile '{resilience_id}' not found.")
    return _service._engine.record_review(
        resilience_id=resilience_id,
        reviewer=req.reviewer,
        decision=req.decision,
        rationale=req.rationale,
        evidence_acknowledged=req.evidence_acknowledged,
        unknowns_acknowledged=req.unknowns_acknowledged,
        conflicts_acknowledged=req.conflicts_acknowledged,
        conditions=req.conditions,
    )


@router.get("/{resilience_id}/validate", response_model=Dict[str, Any])
def validate_resilience_endpoint(resilience_id: str):
    """Extension: Validate resilience profile consistency and integrity."""
    return _service.validate_resilience(resilience_id)
