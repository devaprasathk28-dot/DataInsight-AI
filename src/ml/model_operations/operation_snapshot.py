"""Phase 40: Operational Snapshot & Deterministic Reproducibility Engine."""

from typing import List, Optional
from src.ml.model_operations.operation_provenance import OperationalProvenanceEngine
from src.ml.model_operations.operation_schemas import (
    OperationalSnapshotRecord,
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
    OperationalStatusRecord,
    OperationalTimelineRecord,
    OperationalReviewRecord,
    OperationalClosureRecord,
)


class OperationalSnapshotEngine:
    """Generates deterministic, content-hashed snapshots of entire operational response plans."""

    @staticmethod
    def create_snapshot(
        plan_record: OperationalPlanRecord,
        objectives: Optional[List[OperationalObjectiveRecord]] = None,
        workstreams: Optional[List[WorkstreamRecord]] = None,
        tasks: Optional[List[OperationalTaskRecord]] = None,
        dependencies: Optional[List[TaskDependencyRecord]] = None,
        owners: Optional[List[TaskOwnerRecord]] = None,
        resources: Optional[List[ResourceRequirementRecord]] = None,
        authorizations: Optional[List[ExecutionAuthorizationRecord]] = None,
        executions: Optional[List[ExecutionRecord]] = None,
        verifications: Optional[List[ExecutionVerificationRecord]] = None,
        blockers: Optional[List[OperationalBlockerRecord]] = None,
        handoffs: Optional[List[OperationalHandoffRecord]] = None,
        status: Optional[OperationalStatusRecord] = None,
        timeline: Optional[List[OperationalTimelineRecord]] = None,
        reviews: Optional[List[OperationalReviewRecord]] = None,
        closure: Optional[OperationalClosureRecord] = None,
    ) -> OperationalSnapshotRecord:
        objs = objectives or []
        ws = workstreams or []
        tsks = tasks or []
        deps = dependencies or []
        owns = owners or []
        res = resources or []
        auths = authorizations or []
        execs = executions or []
        vrfs = verifications or []
        blks = blockers or []
        hnds = handoffs or []
        tml = timeline or []
        revs = reviews or []

        payload = {
            "plan_id": plan_record.plan_id,
            "crisis_id": plan_record.crisis_id,
            "plan_record": plan_record.model_dump(),
            "objectives": [o.model_dump() for o in objs],
            "workstreams": [w.model_dump() for w in ws],
            "tasks": [t.model_dump() for t in tsks],
            "dependencies": [d.model_dump() for d in deps],
            "owners": [o.model_dump() for o in owns],
            "resources": [r.model_dump() for r in res],
            "authorizations": [a.model_dump() for a in auths],
            "executions": [e.model_dump() for e in execs],
            "verifications": [v.model_dump() for v in vrfs],
            "blockers": [b.model_dump() for b in blks],
            "handoffs": [h.model_dump() for h in hnds],
            "status": status.model_dump() if status else None,
            "timeline": [t.model_dump() for t in tml],
            "reviews": [r.model_dump() for r in revs],
            "closure": closure.model_dump() if closure else None,
            "schema_version": "40.0.0",
        }
        content_hash = OperationalProvenanceEngine.compute_content_hash(payload)

        return OperationalSnapshotRecord(
            plan_id=plan_record.plan_id,
            crisis_id=plan_record.crisis_id,
            plan_record=plan_record,
            objectives=objs,
            workstreams=ws,
            tasks=tsks,
            dependencies=deps,
            owners=owns,
            resources=res,
            authorizations=auths,
            executions=execs,
            verifications=vrfs,
            blockers=blks,
            handoffs=hnds,
            status=status,
            timeline=tml,
            reviews=revs,
            closure=closure,
            content_hash=content_hash,
            schema_version="40.0.0",
        )
