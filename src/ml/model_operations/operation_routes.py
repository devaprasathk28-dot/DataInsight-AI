"""Phase 40: AI Crisis Operations, Command & Continuity Orchestration REST API Routes."""

from typing import List, Optional, Dict, Any
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from src.ml.model_operations.operation_enums import (
    OperationalPlanState,
    TaskState,
    TaskPriority,
    TaskDependencyType,
    DependencyState,
    OwnerType,
    OwnerAssignmentState,
    ResourceType,
    ResourceState,
    BlockerType,
    BlockerStatus,
    VerificationResult,
    OperationalClosureState,
    OperationalReviewDecision,
    EvidenceStrength,
)
from src.ml.model_operations.operation_schemas import (
    OperationalPlanRecord,
    OperationalObjectiveRecord,
    WorkstreamRecord,
    OperationalTaskRecord,
    TaskDependencyRecord,
    TaskOwnerRecord,
    ResourceRequirementRecord,
    ExecutionAuthorizationRecord,
    ExecutionRecord,
    ExecutionVerificationRecord,
    OperationalBlockerRecord,
    OperationalHandoffRecord,
    OperationalTimelineRecord,
    OperationalStatusRecord,
    OperationalClosureRecord,
    OperationalReviewRecord,
    OperationalSnapshotRecord,
)
from src.ml.model_operations.operation_service import OperationalService

model_operations_router = APIRouter(tags=["AI Crisis Operations & Command Intelligence"])
service = OperationalService()


# ============================================================
# 15 CANONICAL GET ENDPOINTS (EXACT LOCKED CONTRACT)
# ============================================================

@model_operations_router.get("/api/operations", response_model=List[OperationalPlanRecord])
def list_operations():
    """1. Lists all registered operational response plans."""
    return service.list_plans()


@model_operations_router.get("/api/operations/{operation_id}", response_model=OperationalPlanRecord)
def get_operation(operation_id: str):
    """2. Retrieves a specific operational response plan."""
    rec = service.get_plan(operation_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Operation '{operation_id}' not found.")
    return rec


@model_operations_router.get("/api/operations/{operation_id}/plan", response_model=OperationalPlanRecord)
def get_operation_plan(operation_id: str):
    """3. Retrieves the authorized operational plan details."""
    rec = service.get_plan(operation_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Operation '{operation_id}' not found.")
    return rec


@model_operations_router.get("/api/operations/{operation_id}/objectives", response_model=List[OperationalObjectiveRecord])
def get_operation_objectives(operation_id: str):
    """4. Retrieves all explicit objectives for an operational plan."""
    return service.get_objectives(operation_id)


@model_operations_router.get("/api/operations/{operation_id}/workstreams", response_model=List[WorkstreamRecord])
def get_operation_workstreams(operation_id: str):
    """5. Retrieves all workstreams for an operational plan."""
    return service.get_workstreams(operation_id)


@model_operations_router.get("/api/operations/{operation_id}/tasks", response_model=List[OperationalTaskRecord])
def get_operation_tasks(operation_id: str):
    """6. Retrieves atomic operational tasks for a plan."""
    return service.get_tasks(operation_id)


@model_operations_router.get("/api/operations/{operation_id}/dependencies", response_model=List[TaskDependencyRecord])
def get_operation_dependencies(operation_id: str):
    """7. Retrieves explicit task dependencies."""
    return service.get_dependencies(operation_id)


@model_operations_router.get("/api/operations/{operation_id}/owners", response_model=List[TaskOwnerRecord])
def get_operation_owners(operation_id: str):
    """8. Retrieves explicit task ownership records."""
    return service.get_owners(operation_id)


@model_operations_router.get("/api/operations/{operation_id}/resources", response_model=List[ResourceRequirementRecord])
def get_operation_resources(operation_id: str):
    """9. Retrieves required operational resources."""
    return service.get_resources(operation_id)


@model_operations_router.get("/api/operations/{operation_id}/execution", response_model=List[ExecutionRecord])
def get_operation_execution(operation_id: str):
    """10. Retrieves logged execution evidence records."""
    return service.get_executions(operation_id)


@model_operations_router.get("/api/operations/{operation_id}/verification", response_model=List[ExecutionVerificationRecord])
def get_operation_verification(operation_id: str):
    """11. Retrieves execution verification evaluations."""
    return service.get_verifications(operation_id)


@model_operations_router.get("/api/operations/{operation_id}/blockers", response_model=List[OperationalBlockerRecord])
def get_operation_blockers(operation_id: str):
    """12. Retrieves tracked operational blockers."""
    return service.get_blockers(operation_id)


@model_operations_router.get("/api/operations/{operation_id}/handoffs", response_model=List[OperationalHandoffRecord])
def get_operation_handoffs(operation_id: str):
    """13. Retrieves operational responsibility handoffs."""
    return service.get_handoffs(operation_id)


@model_operations_router.get("/api/operations/{operation_id}/timeline", response_model=List[OperationalTimelineRecord])
def get_operation_timeline(operation_id: str):
    """14. Retrieves immutable chronological operational audit log."""
    return service.get_timeline(operation_id)


@model_operations_router.get("/api/operations/{operation_id}/snapshot", response_model=Optional[OperationalSnapshotRecord])
def get_operation_snapshot(operation_id: str):
    """15. Retrieves or creates an immutable reproducible operational snapshot."""
    snapshots = service.get_snapshots(operation_id)
    if snapshots:
        return snapshots[-1]
    try:
        return service.create_snapshot(operation_id)
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))


# ============================================================
# EXTENSION GET ENDPOINTS (Clearly Separated Extensions)
# ============================================================

@model_operations_router.get("/api/operations/{operation_id}/status", response_model=OperationalStatusRecord)
def get_operation_status(operation_id: str):
    """Extension: Retrieves multi-dimensional operational status across 15 discrete dimensions."""
    rec = service.get_plan(operation_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Operation '{operation_id}' not found.")
    return service.get_status(operation_id)


@model_operations_router.get("/api/operations/{operation_id}/reviews", response_model=List[OperationalReviewRecord])
def get_operation_reviews(operation_id: str):
    """Extension: Retrieves human governance reviews."""
    return service.get_reviews(operation_id)


# ============================================================
# MUTATION EXTENSION ENDPOINTS (Clearly Separated Extensions)
# ============================================================

class CreatePlanRequest(BaseModel):
    plan_id: str
    title: str
    crisis_id: Optional[str] = None
    decision_id: Optional[str] = None
    description: str = ""
    state: OperationalPlanState = OperationalPlanState.DRAFT
    incident_commander: Optional[str] = None
    tags: List[str] = Field(default_factory=list)


@model_operations_router.post("/api/operations", response_model=OperationalPlanRecord)
def create_plan_endpoint(req: CreatePlanRequest):
    return service.create_plan(
        plan_id=req.plan_id,
        title=req.title,
        crisis_id=req.crisis_id,
        decision_id=req.decision_id,
        description=req.description,
        state=req.state,
        incident_commander=req.incident_commander,
        tags=req.tags,
    )


class CreateTaskRequest(BaseModel):
    title: str
    workstream_id: Optional[str] = None
    description: str = ""
    state: TaskState = TaskState.PENDING
    priority: TaskPriority = TaskPriority.MEDIUM
    estimated_duration_minutes: Optional[int] = None
    acceptance_criteria: List[str] = Field(default_factory=list)
    is_reversible: bool = True
    reversibility_procedure: Optional[str] = None


@model_operations_router.post("/api/operations/{operation_id}/tasks", response_model=OperationalTaskRecord)
def create_task_endpoint(operation_id: str, req: CreateTaskRequest):
    return service.add_task(
        plan_id=operation_id,
        title=req.title,
        workstream_id=req.workstream_id,
        description=req.description,
        state=req.state,
        priority=req.priority,
        estimated_duration_minutes=req.estimated_duration_minutes,
        acceptance_criteria=req.acceptance_criteria,
        is_reversible=req.is_reversible,
        reversibility_procedure=req.reversibility_procedure,
    )


class RecordExecutionRequest(BaseModel):
    task_id: str
    executor_name: str
    executor_role: str
    authorization_id: Optional[str] = None
    raw_output: Optional[str] = None
    observed_state: str = "REPORTED_COMPLETED"
    state: TaskState = TaskState.COMPLETED
    completed_at: Optional[str] = None
    evidence_ids: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)


@model_operations_router.post("/api/operations/{operation_id}/execution", response_model=ExecutionRecord)
def record_execution_endpoint(operation_id: str, req: RecordExecutionRequest):
    return service.record_execution(
        task_id=req.task_id,
        executor_name=req.executor_name,
        executor_role=req.executor_role,
        authorization_id=req.authorization_id,
        raw_output=req.raw_output,
        observed_state=req.observed_state,
        state=req.state,
        completed_at=req.completed_at,
        evidence_ids=req.evidence_ids,
        limitations=req.limitations,
    )


class RecordVerificationRequest(BaseModel):
    execution_id: str
    task_id: str
    verifier_name: str
    verifier_role: str
    criteria: str
    expected_state: str
    observed_state: str
    result: VerificationResult = VerificationResult.PASS
    discrepancies: List[str] = Field(default_factory=list)
    evidence_ids: List[str] = Field(default_factory=list)


@model_operations_router.post("/api/operations/{operation_id}/verification", response_model=ExecutionVerificationRecord)
def record_verification_endpoint(operation_id: str, req: RecordVerificationRequest):
    return service.record_verification(
        execution_id=req.execution_id,
        task_id=req.task_id,
        verifier_name=req.verifier_name,
        verifier_role=req.verifier_role,
        criteria=req.criteria,
        expected_state=req.expected_state,
        observed_state=req.observed_state,
        result=req.result,
        discrepancies=req.discrepancies,
        evidence_ids=req.evidence_ids,
    )


@model_operations_router.post("/api/operations/{operation_id}/snapshot", response_model=OperationalSnapshotRecord)
def create_snapshot_endpoint(operation_id: str):
    return service.create_snapshot(operation_id)
