"""Phase 40: Thread-Safe In-Memory Operational Coordination Store."""

import threading
from typing import Dict, List, Optional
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
    OperationalCheckpointRecord,
    OperationalEvidenceRecord,
    OperationalTimelineRecord,
    OperationalStatusRecord,
    OperationalClosureRecord,
    OperationalReviewRecord,
    OperationalSnapshotRecord,
    OperationalProvenanceRecord,
    OperationalConflictRecord,
)


class OperationalStore:
    """Thread-safe store for all Phase 40 operational records."""

    def __init__(self):
        self._lock = threading.Lock()
        self.plans: Dict[str, OperationalPlanRecord] = {}
        self.objectives: Dict[str, List[OperationalObjectiveRecord]] = {}
        self.workstreams: Dict[str, List[WorkstreamRecord]] = {}
        self.tasks: Dict[str, List[OperationalTaskRecord]] = {}
        self.dependencies: Dict[str, List[TaskDependencyRecord]] = {}
        self.owners: Dict[str, List[TaskOwnerRecord]] = {}
        self.resources: Dict[str, List[ResourceRequirementRecord]] = {}
        self.authorizations: Dict[str, List[ExecutionAuthorizationRecord]] = {}
        self.executions: Dict[str, List[ExecutionRecord]] = {}
        self.verifications: Dict[str, List[ExecutionVerificationRecord]] = {}
        self.blockers: Dict[str, List[OperationalBlockerRecord]] = {}
        self.handoffs: Dict[str, List[OperationalHandoffRecord]] = {}
        self.checkpoints: Dict[str, List[OperationalCheckpointRecord]] = {}
        self.evidences: Dict[str, List[OperationalEvidenceRecord]] = {}
        self.timelines: Dict[str, List[OperationalTimelineRecord]] = {}
        self.statuses: Dict[str, OperationalStatusRecord] = {}
        self.closures: Dict[str, OperationalClosureRecord] = {}
        self.reviews: Dict[str, List[OperationalReviewRecord]] = {}
        self.snapshots: Dict[str, List[OperationalSnapshotRecord]] = {}
        self.provenances: Dict[str, OperationalProvenanceRecord] = {}
        self.conflicts: Dict[str, List[OperationalConflictRecord]] = {}

    def save_plan(self, plan: OperationalPlanRecord):
        with self._lock:
            self.plans[plan.plan_id] = plan

    def get_plan(self, plan_id: str) -> Optional[OperationalPlanRecord]:
        with self._lock:
            return self.plans.get(plan_id)

    def list_plans(self) -> List[OperationalPlanRecord]:
        with self._lock:
            return list(self.plans.values())

    def add_objective(self, obj: OperationalObjectiveRecord):
        with self._lock:
            self.objectives.setdefault(obj.plan_id, []).append(obj)

    def get_objectives(self, plan_id: str) -> List[OperationalObjectiveRecord]:
        with self._lock:
            return list(self.objectives.get(plan_id, []))

    def add_workstream(self, ws: WorkstreamRecord):
        with self._lock:
            self.workstreams.setdefault(ws.plan_id, []).append(ws)

    def get_workstreams(self, plan_id: str) -> List[WorkstreamRecord]:
        with self._lock:
            return list(self.workstreams.get(plan_id, []))

    def add_task(self, task: OperationalTaskRecord):
        with self._lock:
            self.tasks.setdefault(task.plan_id, []).append(task)

    def get_tasks(self, plan_id: str) -> List[OperationalTaskRecord]:
        with self._lock:
            return list(self.tasks.get(plan_id, []))

    def add_dependency(self, dep: TaskDependencyRecord):
        with self._lock:
            self.dependencies.setdefault(dep.plan_id, []).append(dep)

    def get_dependencies(self, plan_id: str) -> List[TaskDependencyRecord]:
        with self._lock:
            return list(self.dependencies.get(plan_id, []))

    def add_owner(self, owner: TaskOwnerRecord):
        with self._lock:
            self.owners.setdefault(owner.task_id, []).append(owner)

    def get_owners_by_task(self, task_id: str) -> List[TaskOwnerRecord]:
        with self._lock:
            return list(self.owners.get(task_id, []))

    def get_all_owners_for_plan(self, plan_id: str) -> List[TaskOwnerRecord]:
        with self._lock:
            task_ids = {t.task_id for t in self.tasks.get(plan_id, [])}
            all_owners = []
            for tid in task_ids:
                all_owners.extend(self.owners.get(tid, []))
            return all_owners

    def add_resource(self, res: ResourceRequirementRecord):
        with self._lock:
            self.resources.setdefault(res.task_id, []).append(res)

    def get_resources_by_task(self, task_id: str) -> List[ResourceRequirementRecord]:
        with self._lock:
            return list(self.resources.get(task_id, []))

    def get_all_resources_for_plan(self, plan_id: str) -> List[ResourceRequirementRecord]:
        with self._lock:
            task_ids = {t.task_id for t in self.tasks.get(plan_id, [])}
            all_resources = []
            for tid in task_ids:
                all_resources.extend(self.resources.get(tid, []))
            return all_resources

    def add_authorization(self, auth: ExecutionAuthorizationRecord):
        with self._lock:
            self.authorizations.setdefault(auth.task_id, []).append(auth)

    def get_authorizations_by_task(self, task_id: str) -> List[ExecutionAuthorizationRecord]:
        with self._lock:
            return list(self.authorizations.get(task_id, []))

    def get_all_authorizations_for_plan(self, plan_id: str) -> List[ExecutionAuthorizationRecord]:
        with self._lock:
            task_ids = {t.task_id for t in self.tasks.get(plan_id, [])}
            all_auths = []
            for tid in task_ids:
                all_auths.extend(self.authorizations.get(tid, []))
            return all_auths

    def add_execution(self, exc: ExecutionRecord):
        with self._lock:
            self.executions.setdefault(exc.task_id, []).append(exc)

    def get_executions_by_task(self, task_id: str) -> List[ExecutionRecord]:
        with self._lock:
            return list(self.executions.get(task_id, []))

    def get_all_executions_for_plan(self, plan_id: str) -> List[ExecutionRecord]:
        with self._lock:
            task_ids = {t.task_id for t in self.tasks.get(plan_id, [])}
            all_execs = []
            for tid in task_ids:
                all_execs.extend(self.executions.get(tid, []))
            return all_execs

    def add_verification(self, vrf: ExecutionVerificationRecord):
        with self._lock:
            self.verifications.setdefault(vrf.task_id, []).append(vrf)

    def get_verifications_by_task(self, task_id: str) -> List[ExecutionVerificationRecord]:
        with self._lock:
            return list(self.verifications.get(task_id, []))

    def get_all_verifications_for_plan(self, plan_id: str) -> List[ExecutionVerificationRecord]:
        with self._lock:
            task_ids = {t.task_id for t in self.tasks.get(plan_id, [])}
            all_vrfs = []
            for tid in task_ids:
                all_vrfs.extend(self.verifications.get(tid, []))
            return all_vrfs

    def add_blocker(self, blk: OperationalBlockerRecord):
        with self._lock:
            self.blockers.setdefault(blk.plan_id, []).append(blk)

    def get_blockers(self, plan_id: str) -> List[OperationalBlockerRecord]:
        with self._lock:
            return list(self.blockers.get(plan_id, []))

    def add_handoff(self, hnd: OperationalHandoffRecord):
        with self._lock:
            self.handoffs.setdefault(hnd.plan_id, []).append(hnd)

    def get_handoffs(self, plan_id: str) -> List[OperationalHandoffRecord]:
        with self._lock:
            return list(self.handoffs.get(plan_id, []))

    def add_timeline_event(self, tml: OperationalTimelineRecord):
        with self._lock:
            self.timelines.setdefault(tml.plan_id, []).append(tml)

    def get_timeline(self, plan_id: str) -> List[OperationalTimelineRecord]:
        with self._lock:
            return list(self.timelines.get(plan_id, []))

    def save_status(self, sts: OperationalStatusRecord):
        with self._lock:
            self.statuses[sts.plan_id] = sts

    def get_status(self, plan_id: str) -> Optional[OperationalStatusRecord]:
        with self._lock:
            return self.statuses.get(plan_id)

    def save_closure(self, cls_rec: OperationalClosureRecord):
        with self._lock:
            self.closures[cls_rec.plan_id] = cls_rec

    def get_closure(self, plan_id: str) -> Optional[OperationalClosureRecord]:
        with self._lock:
            return self.closures.get(plan_id)

    def add_review(self, rev: OperationalReviewRecord):
        with self._lock:
            self.reviews.setdefault(rev.plan_id, []).append(rev)

    def get_reviews(self, plan_id: str) -> List[OperationalReviewRecord]:
        with self._lock:
            return list(self.reviews.get(plan_id, []))

    def add_snapshot(self, snp: OperationalSnapshotRecord):
        with self._lock:
            self.snapshots.setdefault(snp.plan_id, []).append(snp)

    def get_snapshots(self, plan_id: str) -> List[OperationalSnapshotRecord]:
        with self._lock:
            return list(self.snapshots.get(plan_id, []))


global_operational_store = OperationalStore()
