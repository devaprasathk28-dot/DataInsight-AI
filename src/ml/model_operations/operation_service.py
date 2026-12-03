"""Phase 40: Operational Coordination Service Layer."""

from typing import List, Optional, Dict, Any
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
    OperationalTimelineEventType,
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
from src.ml.model_operations.operation_engine import OperationalEngine


class OperationalService:
    """Service layer exposing operations for AI Crisis Operations, Command & Continuity Orchestration."""

    def __init__(self, engine: Optional[OperationalEngine] = None):
        self.engine = engine or OperationalEngine()

    def create_plan(
        self,
        plan_id: str,
        title: str,
        crisis_id: Optional[str] = None,
        decision_id: Optional[str] = None,
        description: str = "",
        state: OperationalPlanState = OperationalPlanState.DRAFT,
        incident_commander: Optional[str] = None,
        tags: Optional[List[str]] = None,
    ) -> OperationalPlanRecord:
        return self.engine.create_plan(
            plan_id=plan_id,
            title=title,
            crisis_id=crisis_id,
            decision_id=decision_id,
            description=description,
            state=state,
            incident_commander=incident_commander,
            tags=tags,
        )

    def get_plan(self, plan_id: str) -> Optional[OperationalPlanRecord]:
        return self.engine.get_plan(plan_id)

    def list_plans(self) -> List[OperationalPlanRecord]:
        return self.engine.list_plans()

    def add_objective(
        self,
        plan_id: str,
        title: str,
        description: str = "",
        source_decision_id: Optional[str] = None,
        target_metric: Optional[str] = None,
        target_value: Optional[str] = None,
        state: OperationalPlanState = OperationalPlanState.PLANNED,
    ) -> OperationalObjectiveRecord:
        return self.engine.add_objective(
            plan_id=plan_id,
            title=title,
            description=description,
            source_decision_id=source_decision_id,
            target_metric=target_metric,
            target_value=target_value,
            state=state,
        )

    def get_objectives(self, plan_id: str) -> List[OperationalObjectiveRecord]:
        return self.engine.store.get_objectives(plan_id)

    def add_workstream(
        self,
        plan_id: str,
        name: str,
        description: str = "",
        lead_owner_id: Optional[str] = None,
        state: OperationalPlanState = OperationalPlanState.PLANNED,
        tags: Optional[List[str]] = None,
    ) -> WorkstreamRecord:
        return self.engine.add_workstream(
            plan_id=plan_id,
            name=name,
            description=description,
            lead_owner_id=lead_owner_id,
            state=state,
            tags=tags,
        )

    def get_workstreams(self, plan_id: str) -> List[WorkstreamRecord]:
        return self.engine.store.get_workstreams(plan_id)

    def add_task(
        self,
        plan_id: str,
        title: str,
        workstream_id: Optional[str] = None,
        description: str = "",
        state: TaskState = TaskState.PENDING,
        priority: TaskPriority = TaskPriority.MEDIUM,
        estimated_duration_minutes: Optional[int] = None,
        acceptance_criteria: Optional[List[str]] = None,
        is_reversible: bool = True,
        reversibility_procedure: Optional[str] = None,
    ) -> OperationalTaskRecord:
        return self.engine.add_task(
            plan_id=plan_id,
            title=title,
            workstream_id=workstream_id,
            description=description,
            state=state,
            priority=priority,
            estimated_duration_minutes=estimated_duration_minutes,
            acceptance_criteria=acceptance_criteria,
            is_reversible=is_reversible,
            reversibility_procedure=reversibility_procedure,
        )

    def get_tasks(self, plan_id: str) -> List[OperationalTaskRecord]:
        return self.engine.store.get_tasks(plan_id)

    def declare_dependency(
        self,
        plan_id: str,
        source_task_id: str,
        target_task_id: str,
        dependency_type: TaskDependencyType = TaskDependencyType.DEPENDS_ON,
        state: DependencyState = DependencyState.CONFIRMED,
        rationale: str = "",
        evidence_ids: Optional[List[str]] = None,
    ) -> TaskDependencyRecord:
        return self.engine.declare_dependency(
            plan_id=plan_id,
            source_task_id=source_task_id,
            target_task_id=target_task_id,
            dependency_type=dependency_type,
            state=state,
            rationale=rationale,
            evidence_ids=evidence_ids,
        )

    def get_dependencies(self, plan_id: str) -> List[TaskDependencyRecord]:
        return self.engine.store.get_dependencies(plan_id)

    def assign_owner(
        self,
        task_id: str,
        name: str,
        identifier: str,
        owner_type: OwnerType = OwnerType.PERSON,
        email: Optional[str] = None,
        role_description: Optional[str] = None,
        assignment_state: OwnerAssignmentState = OwnerAssignmentState.CONFIRMED,
        assigned_by: Optional[str] = None,
    ) -> TaskOwnerRecord:
        return self.engine.assign_owner(
            task_id=task_id,
            name=name,
            identifier=identifier,
            owner_type=owner_type,
            email=email,
            role_description=role_description,
            assignment_state=assignment_state,
            assigned_by=assigned_by,
        )

    def get_owners(self, plan_id: str) -> List[TaskOwnerRecord]:
        return self.engine.store.get_all_owners_for_plan(plan_id)

    def record_resource_requirement(
        self,
        task_id: str,
        name: str,
        resource_type: ResourceType = ResourceType.COMPUTE,
        quantity: float = 1.0,
        unit: str = "units",
        state: ResourceState = ResourceState.AVAILABLE,
        reservation_window: Optional[str] = None,
        access_reference: Optional[str] = None,
        evidence_ids: Optional[List[str]] = None,
    ) -> ResourceRequirementRecord:
        return self.engine.record_resource_requirement(
            task_id=task_id,
            name=name,
            resource_type=resource_type,
            quantity=quantity,
            unit=unit,
            state=state,
            reservation_window=reservation_window,
            access_reference=access_reference,
            evidence_ids=evidence_ids,
        )

    def get_resources(self, plan_id: str) -> List[ResourceRequirementRecord]:
        return self.engine.store.get_all_resources_for_plan(plan_id)

    def record_authorization(
        self,
        task_id: str,
        authorizer_name: str,
        authorizer_role: str,
        jurisdiction: str = "SYSTEM_OPERATIONS",
        scope_description: str = "",
        conditions: Optional[List[str]] = None,
        evidence_ids: Optional[List[str]] = None,
    ) -> ExecutionAuthorizationRecord:
        return self.engine.record_authorization(
            task_id=task_id,
            authorizer_name=authorizer_name,
            authorizer_role=authorizer_role,
            jurisdiction=jurisdiction,
            scope_description=scope_description,
            conditions=conditions,
            evidence_ids=evidence_ids,
        )

    def record_execution(
        self,
        task_id: str,
        executor_name: str,
        executor_role: str,
        authorization_id: Optional[str] = None,
        raw_output: Optional[str] = None,
        observed_state: str = "REPORTED_COMPLETED",
        state: TaskState = TaskState.COMPLETED,
        completed_at: Optional[str] = None,
        evidence_ids: Optional[List[str]] = None,
        limitations: Optional[List[str]] = None,
    ) -> ExecutionRecord:
        return self.engine.record_execution(
            task_id=task_id,
            executor_name=executor_name,
            executor_role=executor_role,
            authorization_id=authorization_id,
            raw_output=raw_output,
            observed_state=observed_state,
            state=state,
            completed_at=completed_at,
            evidence_ids=evidence_ids,
            limitations=limitations,
        )

    def get_executions(self, plan_id: str) -> List[ExecutionRecord]:
        return self.engine.store.get_all_executions_for_plan(plan_id)

    def record_verification(
        self,
        execution_id: str,
        task_id: str,
        verifier_name: str,
        verifier_role: str,
        criteria: str,
        expected_state: str,
        observed_state: str,
        result: VerificationResult = VerificationResult.PASS,
        discrepancies: Optional[List[str]] = None,
        evidence_ids: Optional[List[str]] = None,
    ) -> ExecutionVerificationRecord:
        return self.engine.record_verification(
            execution_id=execution_id,
            task_id=task_id,
            verifier_name=verifier_name,
            verifier_role=verifier_role,
            criteria=criteria,
            expected_state=expected_state,
            observed_state=observed_state,
            result=result,
            discrepancies=discrepancies,
            evidence_ids=evidence_ids,
        )

    def get_verifications(self, plan_id: str) -> List[ExecutionVerificationRecord]:
        return self.engine.store.get_all_verifications_for_plan(plan_id)

    def record_blocker(
        self,
        plan_id: str,
        description: str,
        task_id: Optional[str] = None,
        blocker_type: BlockerType = BlockerType.TECHNICAL,
        severity: str = "HIGH",
        status: BlockerStatus = BlockerStatus.OPEN,
        mitigation: Optional[str] = None,
        mitigation_owner: Optional[str] = None,
        evidence_ids: Optional[List[str]] = None,
    ) -> OperationalBlockerRecord:
        return self.engine.record_blocker(
            plan_id=plan_id,
            description=description,
            task_id=task_id,
            blocker_type=blocker_type,
            severity=severity,
            status=status,
            mitigation=mitigation,
            mitigation_owner=mitigation_owner,
            evidence_ids=evidence_ids,
        )

    def get_blockers(self, plan_id: str) -> List[OperationalBlockerRecord]:
        return self.engine.store.get_blockers(plan_id)

    def initiate_handoff(
        self,
        plan_id: str,
        from_party: str,
        to_party: str,
        transferred_items: Optional[List[str]] = None,
        conditions: Optional[List[str]] = None,
        evidence_ids: Optional[List[str]] = None,
    ) -> OperationalHandoffRecord:
        return self.engine.initiate_handoff(
            plan_id=plan_id,
            from_party=from_party,
            to_party=to_party,
            transferred_items=transferred_items,
            conditions=conditions,
            evidence_ids=evidence_ids,
        )

    def get_handoffs(self, plan_id: str) -> List[OperationalHandoffRecord]:
        return self.engine.store.get_handoffs(plan_id)

    def get_timeline(self, plan_id: str) -> List[OperationalTimelineRecord]:
        return self.engine.store.get_timeline(plan_id)

    def get_status(self, plan_id: str) -> OperationalStatusRecord:
        return self.engine.evaluate_status(plan_id)

    def assess_closure(
        self,
        plan_id: str,
        assessed_by: str,
        rationale: str,
        state: OperationalClosureState = OperationalClosureState.OPERATIONALLY_COMPLETE,
        mandatory_tasks_completed: bool = True,
        verification_passed: bool = True,
        blockers_resolved: bool = True,
        handoffs_completed: bool = True,
        evidence_ids: Optional[List[str]] = None,
    ) -> OperationalClosureRecord:
        return self.engine.assess_closure(
            plan_id=plan_id,
            assessed_by=assessed_by,
            rationale=rationale,
            state=state,
            mandatory_tasks_completed=mandatory_tasks_completed,
            verification_passed=verification_passed,
            blockers_resolved=blockers_resolved,
            handoffs_completed=handoffs_completed,
            evidence_ids=evidence_ids,
        )

    def record_review(
        self,
        plan_id: str,
        reviewer: str,
        reviewer_role: str,
        decision: OperationalReviewDecision,
        rationale: str,
        evidence_ids: Optional[List[str]] = None,
        unknowns: Optional[List[str]] = None,
        conflicts: Optional[List[str]] = None,
        conditions: Optional[List[str]] = None,
    ) -> OperationalReviewRecord:
        return self.engine.record_review(
            plan_id=plan_id,
            reviewer=reviewer,
            reviewer_role=reviewer_role,
            decision=decision,
            rationale=rationale,
            evidence_ids=evidence_ids,
            unknowns=unknowns,
            conflicts=conflicts,
            conditions=conditions,
        )

    def get_reviews(self, plan_id: str) -> List[OperationalReviewRecord]:
        return self.engine.store.get_reviews(plan_id)

    def create_snapshot(self, plan_id: str) -> OperationalSnapshotRecord:
        return self.engine.create_snapshot(plan_id)

    def get_snapshots(self, plan_id: str) -> List[OperationalSnapshotRecord]:
        return self.engine.store.get_snapshots(plan_id)
