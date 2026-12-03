"""Phase 40: Operational Coordination Engine Facade."""

from typing import List, Optional, Dict, Any
from src.ml.model_operations.operation_store import OperationalStore, global_operational_store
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
from src.ml.model_operations.operational_plan_engine import OperationalPlanEngine
from src.ml.model_operations.objective_engine import OperationalObjectiveEngine
from src.ml.model_operations.workstream_engine import WorkstreamEngine
from src.ml.model_operations.task_engine import OperationalTaskEngine
from src.ml.model_operations.dependency_engine import TaskDependencyEngine
from src.ml.model_operations.owner_engine import TaskOwnerEngine
from src.ml.model_operations.resource_engine import ResourceRequirementEngine
from src.ml.model_operations.authorization_engine import ExecutionAuthorizationEngine
from src.ml.model_operations.execution_engine import ExecutionEngine
from src.ml.model_operations.verification_engine import ExecutionVerificationEngine
from src.ml.model_operations.blocker_engine import OperationalBlockerEngine
from src.ml.model_operations.handoff_engine import OperationalHandoffEngine
from src.ml.model_operations.operational_status_engine import OperationalStatusEngine
from src.ml.model_operations.operational_closure_engine import OperationalClosureEngine
from src.ml.model_operations.operational_review_engine import OperationalReviewEngine
from src.ml.model_operations.operation_timeline import OperationalTimelineEngine
from src.ml.model_operations.operation_snapshot import OperationalSnapshotEngine


class OperationalEngine:
    """Central engine orchestrating all Phase 40 operational coordination components."""

    def __init__(self, store: Optional[OperationalStore] = None):
        self.store = store or global_operational_store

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
        plan = OperationalPlanEngine.create_plan(
            plan_id=plan_id,
            title=title,
            crisis_id=crisis_id,
            decision_id=decision_id,
            description=description,
            state=state,
            incident_commander=incident_commander,
            tags=tags,
        )
        self.store.save_plan(plan)
        self.append_timeline_event(
            plan_id=plan_id,
            event_type=OperationalTimelineEventType.PLAN_CREATED,
            actor=incident_commander or "SYSTEM",
            summary=f"Operational Plan '{title}' created with state {state.value}",
        )
        return plan

    def get_plan(self, plan_id: str) -> Optional[OperationalPlanRecord]:
        return self.store.get_plan(plan_id)

    def list_plans(self) -> List[OperationalPlanRecord]:
        return self.store.list_plans()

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
        obj = OperationalObjectiveEngine.create_objective(
            plan_id=plan_id,
            title=title,
            description=description,
            source_decision_id=source_decision_id,
            target_metric=target_metric,
            target_value=target_value,
            state=state,
        )
        self.store.add_objective(obj)
        self.append_timeline_event(
            plan_id=plan_id,
            event_type=OperationalTimelineEventType.OBJECTIVE_DEFINED,
            actor="SYSTEM",
            entity_id=obj.objective_id,
            summary=f"Objective defined: {title}",
        )
        return obj

    def add_workstream(
        self,
        plan_id: str,
        name: str,
        description: str = "",
        lead_owner_id: Optional[str] = None,
        state: OperationalPlanState = OperationalPlanState.PLANNED,
        tags: Optional[List[str]] = None,
    ) -> WorkstreamRecord:
        ws = WorkstreamEngine.create_workstream(
            plan_id=plan_id,
            name=name,
            description=description,
            lead_owner_id=lead_owner_id,
            state=state,
            tags=tags,
        )
        self.store.add_workstream(ws)
        self.append_timeline_event(
            plan_id=plan_id,
            event_type=OperationalTimelineEventType.WORKSTREAM_CREATED,
            actor="SYSTEM",
            entity_id=ws.workstream_id,
            summary=f"Workstream created: {name}",
        )
        return ws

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
        task = OperationalTaskEngine.create_task(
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
        self.store.add_task(task)
        self.append_timeline_event(
            plan_id=plan_id,
            event_type=OperationalTimelineEventType.TASK_CREATED,
            actor="SYSTEM",
            entity_id=task.task_id,
            summary=f"Task created: {title} [{priority.value}]",
        )
        return task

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
        dep = TaskDependencyEngine.declare_dependency(
            plan_id=plan_id,
            source_task_id=source_task_id,
            target_task_id=target_task_id,
            dependency_type=dependency_type,
            state=state,
            rationale=rationale,
            evidence_ids=evidence_ids,
        )
        self.store.add_dependency(dep)
        self.append_timeline_event(
            plan_id=plan_id,
            event_type=OperationalTimelineEventType.DEPENDENCY_DECLARED,
            actor="SYSTEM",
            entity_id=dep.dependency_id,
            summary=f"Dependency declared: {source_task_id} -> {dependency_type.value} -> {target_task_id}",
        )
        return dep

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
        owner = TaskOwnerEngine.assign_owner(
            task_id=task_id,
            name=name,
            identifier=identifier,
            owner_type=owner_type,
            email=email,
            role_description=role_description,
            assignment_state=assignment_state,
            assigned_by=assigned_by,
        )
        self.store.add_owner(owner)
        return owner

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
        res = ResourceRequirementEngine.record_resource_requirement(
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
        self.store.add_resource(res)
        return res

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
        auth = ExecutionAuthorizationEngine.record_authorization(
            task_id=task_id,
            authorizer_name=authorizer_name,
            authorizer_role=authorizer_role,
            jurisdiction=jurisdiction,
            scope_description=scope_description,
            conditions=conditions,
            evidence_ids=evidence_ids,
        )
        self.store.add_authorization(auth)
        return auth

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
        exc = ExecutionEngine.record_execution(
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
        self.store.add_execution(exc)
        return exc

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
        vrf = ExecutionVerificationEngine.record_verification(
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
        self.store.add_verification(vrf)
        return vrf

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
        blk = OperationalBlockerEngine.record_blocker(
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
        self.store.add_blocker(blk)
        self.append_timeline_event(
            plan_id=plan_id,
            event_type=OperationalTimelineEventType.TASK_BLOCKED,
            actor="SYSTEM",
            entity_id=blk.blocker_id,
            summary=f"Blocker recorded: {description}",
        )
        return blk

    def initiate_handoff(
        self,
        plan_id: str,
        from_party: str,
        to_party: str,
        transferred_items: Optional[List[str]] = None,
        conditions: Optional[List[str]] = None,
        evidence_ids: Optional[List[str]] = None,
    ) -> OperationalHandoffRecord:
        hnd = OperationalHandoffEngine.initiate_handoff(
            plan_id=plan_id,
            from_party=from_party,
            to_party=to_party,
            transferred_items=transferred_items,
            conditions=conditions,
            evidence_ids=evidence_ids,
        )
        self.store.add_handoff(hnd)
        self.append_timeline_event(
            plan_id=plan_id,
            event_type=OperationalTimelineEventType.HANDOFF_CREATED,
            actor=from_party,
            entity_id=hnd.handoff_id,
            summary=f"Handoff initiated from {from_party} to {to_party}",
        )
        return hnd

    def evaluate_status(self, plan_id: str) -> OperationalStatusRecord:
        plan = self.store.get_plan(plan_id)
        tasks = self.store.get_tasks(plan_id)
        deps = self.store.get_dependencies(plan_id)
        owners = self.store.get_all_owners_for_plan(plan_id)
        resources = self.store.get_all_resources_for_plan(plan_id)
        execs = self.store.get_all_executions_for_plan(plan_id)
        vrfs = self.store.get_all_verifications_for_plan(plan_id)
        blockers = self.store.get_blockers(plan_id)
        handoffs = self.store.get_handoffs(plan_id)
        timeline = self.store.get_timeline(plan_id)

        sts = OperationalStatusEngine.evaluate_status(
            plan_id=plan_id,
            plan=plan,
            tasks=tasks,
            dependencies=deps,
            owners=owners,
            resources=resources,
            executions=execs,
            verifications=vrfs,
            blockers=blockers,
            handoffs=handoffs,
            timeline=timeline,
        )
        self.store.save_status(sts)
        return sts

    def append_timeline_event(
        self,
        plan_id: str,
        event_type: OperationalTimelineEventType,
        actor: str,
        actor_type: str = "HUMAN_OPERATOR",
        entity_id: Optional[str] = None,
        summary: str = "",
        details: Optional[Dict[str, Any]] = None,
        evidence_ids: Optional[List[str]] = None,
    ) -> OperationalTimelineRecord:
        timeline = self.store.get_timeline(plan_id)
        prev_hash = timeline[-1].event_hash if timeline else None
        event = OperationalTimelineEngine.append_event(
            plan_id=plan_id,
            event_type=event_type,
            actor=actor,
            actor_type=actor_type,
            entity_id=entity_id,
            summary=summary,
            details=details,
            previous_event_hash=prev_hash,
            evidence_ids=evidence_ids,
        )
        self.store.add_timeline_event(event)
        return event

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
        cls_rec = OperationalClosureEngine.assess_closure(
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
        self.store.save_closure(cls_rec)
        self.append_timeline_event(
            plan_id=plan_id,
            event_type=OperationalTimelineEventType.CLOSURE_ASSESSED,
            actor=assessed_by,
            entity_id=cls_rec.closure_id,
            summary=f"Operational closure assessed: {state.value}",
        )
        return cls_rec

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
        rev = OperationalReviewEngine.record_review(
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
        self.store.add_review(rev)
        self.append_timeline_event(
            plan_id=plan_id,
            event_type=OperationalTimelineEventType.REVIEW_CREATED,
            actor=reviewer,
            entity_id=rev.review_id,
            summary=f"Operational review recorded: {decision.value}",
        )
        return rev

    def create_snapshot(self, plan_id: str) -> OperationalSnapshotRecord:
        plan = self.store.get_plan(plan_id)
        if not plan:
            raise ValueError(f"Operational Plan '{plan_id}' not found.")
        status = self.evaluate_status(plan_id)
        snap = OperationalSnapshotEngine.create_snapshot(
            plan_record=plan,
            objectives=self.store.get_objectives(plan_id),
            workstreams=self.store.get_workstreams(plan_id),
            tasks=self.store.get_tasks(plan_id),
            dependencies=self.store.get_dependencies(plan_id),
            owners=self.store.get_all_owners_for_plan(plan_id),
            resources=self.store.get_all_resources_for_plan(plan_id),
            authorizations=self.store.get_all_authorizations_for_plan(plan_id),
            executions=self.store.get_all_executions_for_plan(plan_id),
            verifications=self.store.get_all_verifications_for_plan(plan_id),
            blockers=self.store.get_blockers(plan_id),
            handoffs=self.store.get_handoffs(plan_id),
            status=status,
            timeline=self.store.get_timeline(plan_id),
            reviews=self.store.get_reviews(plan_id),
            closure=self.store.get_closure(plan_id),
        )
        self.store.add_snapshot(snap)
        return snap
