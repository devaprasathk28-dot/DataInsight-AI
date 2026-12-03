"""Phase 40: AI Crisis Operations, Command & Continuity Orchestration Schemas."""

import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any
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
    OperationalTimelineEventType,
    OperationalStatusDimension,
    DimensionState,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class OperationalObjectiveRecord(BaseModel):
    """1. Explicit objective inherited from an authorized decision."""
    objective_id: str = Field(default_factory=lambda: f"obj-op-{uuid.uuid4().hex[:8]}")
    plan_id: str
    title: str
    description: str = ""
    source_decision_id: Optional[str] = None
    target_metric: Optional[str] = None
    target_value: Optional[str] = None
    state: OperationalPlanState = OperationalPlanState.PLANNED
    created_at: str = Field(default_factory=_utc_now_iso)


class WorkstreamRecord(BaseModel):
    """2. Groups related operational work."""
    workstream_id: str = Field(default_factory=lambda: f"ws-op-{uuid.uuid4().hex[:8]}")
    plan_id: str
    name: str
    description: str = ""
    lead_owner_id: Optional[str] = None
    state: OperationalPlanState = OperationalPlanState.PLANNED
    tags: List[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=_utc_now_iso)


class OperationalTaskRecord(BaseModel):
    """3. Atomic operational activity."""
    task_id: str = Field(default_factory=lambda: f"tsk-op-{uuid.uuid4().hex[:8]}")
    plan_id: str
    workstream_id: Optional[str] = None
    title: str
    description: str = ""
    state: TaskState = TaskState.PENDING
    priority: TaskPriority = TaskPriority.MEDIUM
    estimated_duration_minutes: Optional[int] = None
    acceptance_criteria: List[str] = Field(default_factory=list)
    is_reversible: bool = True
    reversibility_procedure: Optional[str] = None
    created_at: str = Field(default_factory=_utc_now_iso)


class TaskDependencyRecord(BaseModel):
    """4. Explicit dependency between tasks."""
    dependency_id: str = Field(default_factory=lambda: f"dep-op-{uuid.uuid4().hex[:8]}")
    plan_id: str
    source_task_id: str
    target_task_id: str
    dependency_type: TaskDependencyType = TaskDependencyType.DEPENDS_ON
    state: DependencyState = DependencyState.CONFIRMED
    rationale: str = ""
    evidence_ids: List[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=_utc_now_iso)


class TaskOwnerRecord(BaseModel):
    """5. Explicit ownership assignment."""
    owner_id: str = Field(default_factory=lambda: f"own-op-{uuid.uuid4().hex[:8]}")
    task_id: str
    owner_type: OwnerType = OwnerType.PERSON
    identifier: str
    name: str
    email: Optional[str] = None
    role_description: Optional[str] = None
    assignment_state: OwnerAssignmentState = OwnerAssignmentState.CONFIRMED
    assigned_by: Optional[str] = None
    assigned_at: str = Field(default_factory=_utc_now_iso)


class ResourceRequirementRecord(BaseModel):
    """6. Required personnel, infrastructure, tooling, access, data, or other resources."""
    resource_id: str = Field(default_factory=lambda: f"res-op-{uuid.uuid4().hex[:8]}")
    task_id: str
    resource_type: ResourceType = ResourceType.COMPUTE
    name: str
    quantity: float = 1.0
    unit: str = "units"
    state: ResourceState = ResourceState.AVAILABLE
    reservation_window: Optional[str] = None
    access_reference: Optional[str] = None
    evidence_ids: List[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=_utc_now_iso)


class ExecutionAuthorizationRecord(BaseModel):
    """7. Explicit authorization evidence."""
    authorization_id: str = Field(default_factory=lambda: f"ath-op-{uuid.uuid4().hex[:8]}")
    task_id: str
    authorizer_name: str
    authorizer_role: str
    jurisdiction: str = "SYSTEM_OPERATIONS"
    scope_description: str = ""
    conditions: List[str] = Field(default_factory=list)
    evidence_ids: List[str] = Field(default_factory=list)
    authorized_at: str = Field(default_factory=_utc_now_iso)


class ExecutionRecord(BaseModel):
    """8. Records actual execution evidence (never autonomous execution)."""
    execution_id: str = Field(default_factory=lambda: f"exc-op-{uuid.uuid4().hex[:8]}")
    task_id: str
    executor_name: str
    executor_role: str
    authorization_id: Optional[str] = None
    executed_at: str = Field(default_factory=_utc_now_iso)
    completed_at: Optional[str] = None
    raw_output: Optional[str] = None
    observed_state: str = "REPORTED_COMPLETED"
    state: TaskState = TaskState.COMPLETED
    evidence_ids: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)


class ExecutionVerificationRecord(BaseModel):
    """9. Verifies whether an execution outcome satisfies explicit criteria."""
    verification_id: str = Field(default_factory=lambda: f"vrf-op-{uuid.uuid4().hex[:8]}")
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
    verified_at: str = Field(default_factory=_utc_now_iso)


class OperationalBlockerRecord(BaseModel):
    """10. Records blockers preventing progress."""
    blocker_id: str = Field(default_factory=lambda: f"blk-op-{uuid.uuid4().hex[:8]}")
    plan_id: str
    task_id: Optional[str] = None
    blocker_type: BlockerType = BlockerType.TECHNICAL
    description: str
    severity: str = "HIGH"
    status: BlockerStatus = BlockerStatus.OPEN
    mitigation: Optional[str] = None
    mitigation_owner: Optional[str] = None
    evidence_ids: List[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=_utc_now_iso)
    resolved_at: Optional[str] = None


class OperationalHandoffRecord(BaseModel):
    """11. Transfers responsibility between explicit parties."""
    handoff_id: str = Field(default_factory=lambda: f"hnd-op-{uuid.uuid4().hex[:8]}")
    plan_id: str
    from_party: str
    to_party: str
    transferred_items: List[str] = Field(default_factory=list)
    conditions: List[str] = Field(default_factory=list)
    acknowledged_by_recipient: bool = False
    evidence_ids: List[str] = Field(default_factory=list)
    initiated_at: str = Field(default_factory=_utc_now_iso)
    accepted_at: Optional[str] = None


class OperationalCheckpointRecord(BaseModel):
    """12. Represents explicit operational checkpoints."""
    checkpoint_id: str = Field(default_factory=lambda: f"chk-op-{uuid.uuid4().hex[:8]}")
    plan_id: str
    name: str
    scheduled_at: str = Field(default_factory=_utc_now_iso)
    criteria: List[str] = Field(default_factory=list)
    evaluated_state: VerificationResult = VerificationResult.NOT_ASSESSED
    notes: str = ""


class OperationalEvidenceRecord(BaseModel):
    """13. Evidence supporting operational claims."""
    evidence_id: str = Field(default_factory=lambda: f"evd-op-{uuid.uuid4().hex[:8]}")
    entity_id: str
    claim_type: str
    claim: str
    observed_value: Any = None
    source: str
    source_type: str = "TELEMETRY"
    method: str = "DIRECT_OBSERVATION"
    strength: EvidenceStrength = EvidenceStrength.DIRECT
    retrieved_at: str = Field(default_factory=_utc_now_iso)
    observed_at: str = Field(default_factory=_utc_now_iso)
    valid_from: Optional[str] = None
    valid_until: Optional[str] = None
    provenance: Optional[str] = None
    hash: Optional[str] = None


class OperationalTimelineRecord(BaseModel):
    """14. Immutable chronological operational timeline."""
    event_id: str = Field(default_factory=lambda: f"tml-op-{uuid.uuid4().hex[:8]}")
    plan_id: str
    timestamp: str = Field(default_factory=_utc_now_iso)
    actor: str
    actor_type: str = "HUMAN_OPERATOR"
    event_type: OperationalTimelineEventType
    entity_id: Optional[str] = None
    summary: str = ""
    details: Dict[str, Any] = Field(default_factory=dict)
    previous_event_hash: Optional[str] = None
    event_hash: str = ""
    evidence_ids: List[str] = Field(default_factory=list)


class DimensionEvaluation(BaseModel):
    """Individual dimension evaluation for operational status."""
    dimension: OperationalStatusDimension
    state: DimensionState = DimensionState.NOMINAL
    observations: List[str] = Field(default_factory=list)
    confidence: float = 1.0
    unknowns: List[str] = Field(default_factory=list)
    conflicts: List[str] = Field(default_factory=list)
    evidence_ids: List[str] = Field(default_factory=list)
    evaluated_at: str = Field(default_factory=_utc_now_iso)


class OperationalStatusRecord(BaseModel):
    """15. Current multidimensional operational status (no composite score)."""
    status_id: str = Field(default_factory=lambda: f"sts-op-{uuid.uuid4().hex[:8]}")
    plan_id: str
    dimensions: Dict[str, DimensionEvaluation] = Field(default_factory=dict)
    overall_readiness: OperationalPlanState = OperationalPlanState.READY
    evaluated_at: str = Field(default_factory=_utc_now_iso)


class OperationalClosureRecord(BaseModel):
    """16. Evidence-based closure assessment."""
    closure_id: str = Field(default_factory=lambda: f"cls-op-{uuid.uuid4().hex[:8]}")
    plan_id: str
    assessed_by: str
    state: OperationalClosureState = OperationalClosureState.OPERATIONALLY_COMPLETE
    mandatory_tasks_completed: bool = True
    verification_passed: bool = True
    blockers_resolved: bool = True
    handoffs_completed: bool = True
    rationale: str
    evidence_ids: List[str] = Field(default_factory=list)
    closed_at: str = Field(default_factory=_utc_now_iso)


class OperationalReviewRecord(BaseModel):
    """17. Human review of operational completion."""
    review_id: str = Field(default_factory=lambda: f"rev-op-{uuid.uuid4().hex[:8]}")
    plan_id: str
    reviewer: str
    reviewer_role: str
    decision: OperationalReviewDecision = OperationalReviewDecision.ACCEPT
    rationale: str
    evidence_ids: List[str] = Field(default_factory=list)
    unknowns: List[str] = Field(default_factory=list)
    conflicts: List[str] = Field(default_factory=list)
    conditions: List[str] = Field(default_factory=list)
    timestamp: str = Field(default_factory=_utc_now_iso)


class OperationalPlanRecord(BaseModel):
    """18. Represents an authorized operational response plan."""
    plan_id: str
    crisis_id: Optional[str] = None
    decision_id: Optional[str] = None
    title: str
    description: str = ""
    state: OperationalPlanState = OperationalPlanState.DRAFT
    incident_commander: Optional[str] = None
    source_phase: str = "P39"
    objectives: List[str] = Field(default_factory=list)
    workstreams: List[str] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=_utc_now_iso)
    updated_at: str = Field(default_factory=_utc_now_iso)


class OperationalProvenanceRecord(BaseModel):
    """19. Source/evidence lineage."""
    provenance_id: str = Field(default_factory=lambda: f"prv-op-{uuid.uuid4().hex[:8]}")
    entity_id: str
    source_phase: str = "P39"
    source_id: str
    source_snapshot: Optional[str] = None
    source_evidence: List[str] = Field(default_factory=list)
    content_hash: str
    timestamp: str = Field(default_factory=_utc_now_iso)


class OperationalConflictRecord(BaseModel):
    """20. Conflicting operational evidence or claims."""
    conflict_id: str = Field(default_factory=lambda: f"cnf-op-{uuid.uuid4().hex[:8]}")
    plan_id: str
    topic: str
    evidence_a_id: str
    evidence_a_summary: str
    evidence_b_id: str
    evidence_b_summary: str
    conflict_state: str = "OPEN"
    detected_at: str = Field(default_factory=_utc_now_iso)


class OperationalSnapshotRecord(BaseModel):
    """21. Deterministic immutable snapshot."""
    snapshot_id: str = Field(default_factory=lambda: f"snp-op-{uuid.uuid4().hex[:8]}")
    plan_id: str
    crisis_id: Optional[str] = None
    plan_record: OperationalPlanRecord
    objectives: List[OperationalObjectiveRecord] = Field(default_factory=list)
    workstreams: List[WorkstreamRecord] = Field(default_factory=list)
    tasks: List[OperationalTaskRecord] = Field(default_factory=list)
    dependencies: List[TaskDependencyRecord] = Field(default_factory=list)
    owners: List[TaskOwnerRecord] = Field(default_factory=list)
    resources: List[ResourceRequirementRecord] = Field(default_factory=list)
    authorizations: List[ExecutionAuthorizationRecord] = Field(default_factory=list)
    executions: List[ExecutionRecord] = Field(default_factory=list)
    verifications: List[ExecutionVerificationRecord] = Field(default_factory=list)
    blockers: List[OperationalBlockerRecord] = Field(default_factory=list)
    handoffs: List[OperationalHandoffRecord] = Field(default_factory=list)
    status: Optional[OperationalStatusRecord] = None
    timeline: List[OperationalTimelineRecord] = Field(default_factory=list)
    reviews: List[OperationalReviewRecord] = Field(default_factory=list)
    closure: Optional[OperationalClosureRecord] = None
    content_hash: str
    schema_version: str = "40.0.0"
    created_at: str = Field(default_factory=_utc_now_iso)
