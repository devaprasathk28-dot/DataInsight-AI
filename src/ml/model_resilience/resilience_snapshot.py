"""
Phase 38: Cryptographic Snapshot Engine for Resilience & Recovery Intelligence.

Generates deterministic, content-hashed snapshots of the entire resilience state.
"""

import hashlib
import json
import uuid
from typing import Dict, Any, List, Optional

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
    ContinuityPlanRecord,
    ContinuityCapabilityRecord,
    FailoverCapabilityRecord,
    BackupRecoveryRecord,
    ResilienceGapRecord,
    RecoveryFindingRecord,
    RecoveryRecommendationRecord,
    ResilienceReviewRecord,
    ResilienceProvenanceRecord,
    ResilienceConflictRecord,
)


class ResilienceSnapshotEngine:
    """Generates immutable cryptographic snapshots for resilience registries."""

    @staticmethod
    def create_snapshot(
        profile: ResilienceProfileRecord,
        scenarios: Optional[List[ResilienceScenarioRecord]] = None,
        failure_scenarios: Optional[List[FailureScenarioRecord]] = None,
        capabilities: Optional[List[RecoveryCapabilityRecord]] = None,
        plans: Optional[List[RecoveryPlanRecord]] = None,
        procedures: Optional[List[RecoveryProcedureRecord]] = None,
        dependencies: Optional[List[RecoveryDependencyRecord]] = None,
        tests: Optional[List[RecoveryTestRecord]] = None,
        evidence: Optional[List[RecoveryEvidenceRecord]] = None,
        objectives: Optional[List[RecoveryObjectiveRecord]] = None,
        observations: Optional[List[RecoveryObservationRecord]] = None,
        assessments: Optional[List[RecoveryAssessmentRecord]] = None,
        continuity_plans: Optional[List[ContinuityPlanRecord]] = None,
        continuity_capabilities: Optional[List[ContinuityCapabilityRecord]] = None,
        failover_capabilities: Optional[List[FailoverCapabilityRecord]] = None,
        backup_records: Optional[List[BackupRecoveryRecord]] = None,
        gaps: Optional[List[ResilienceGapRecord]] = None,
        findings: Optional[List[RecoveryFindingRecord]] = None,
        recommendations: Optional[List[RecoveryRecommendationRecord]] = None,
        reviews: Optional[List[ResilienceReviewRecord]] = None,
        provenance: Optional[ResilienceProvenanceRecord] = None,
        conflicts: Optional[List[ResilienceConflictRecord]] = None,
        source_versions: Optional[Dict[str, str]] = None,
    ) -> ResilienceSnapshotRecord:
        snap_id = f"SNAP-RES-{uuid.uuid4().hex[:10]}"

        scens = scenarios or []
        fscens = failure_scenarios or []
        caps = capabilities or []
        plns = plans or []
        procs = procedures or []
        deps = dependencies or []
        tsts = tests or []
        evids = evidence or []
        objs = objectives or []
        obs = observations or []
        asmts = assessments or []
        cplns = continuity_plans or []
        ccaps = continuity_capabilities or []
        fcaps = failover_capabilities or []
        baks = backup_records or []
        gps = gaps or []
        fnds = findings or []
        recs = recommendations or []
        revs = reviews or []
        confs = conflicts or []

        payload = {
            "profile": profile.model_dump(),
            "scenarios": [s.model_dump() for s in scens],
            "failure_scenarios": [f.model_dump() for f in fscens],
            "capabilities": [c.model_dump() for c in caps],
            "plans": [p.model_dump() for p in plns],
            "procedures": [pr.model_dump() for pr in procs],
            "dependencies": [d.model_dump() for d in deps],
            "tests": [t.model_dump() for t in tsts],
            "evidence": [e.model_dump() for e in evids],
            "objectives": [o.model_dump() for o in objs],
            "observations": [ob.model_dump() for ob in obs],
            "assessments": [a.model_dump() for a in asmts],
            "continuity_plans": [cp.model_dump() for cp in cplns],
            "continuity_capabilities": [cc.model_dump() for cc in ccaps],
            "failover_capabilities": [fc.model_dump() for fc in fcaps],
            "backup_records": [b.model_dump() for b in baks],
            "gaps": [g.model_dump() for g in gps],
            "findings": [fn.model_dump() for fn in fnds],
            "recommendations": [rc.model_dump() for rc in recs],
            "reviews": [rv.model_dump() for rv in revs],
            "provenance": provenance.model_dump() if provenance else None,
            "conflicts": [cf.model_dump() for cf in confs],
            "source_versions": source_versions or {},
        }

        encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        content_hash = hashlib.sha256(encoded).hexdigest()

        return ResilienceSnapshotRecord(
            snapshot_id=snap_id,
            resilience_id=profile.resilience_id,
            fleet_id=profile.fleet_id,
            model_id=profile.model_id,
            profile=profile,
            scenarios=scens,
            failure_scenarios=fscens,
            capabilities=caps,
            plans=plns,
            procedures=procs,
            dependencies=deps,
            tests=tsts,
            evidence=evids,
            objectives=objs,
            observations=obs,
            assessments=asmts,
            continuity_plans=cplns,
            continuity_capabilities=ccaps,
            failover_capabilities=fcaps,
            backup_records=baks,
            gaps=gps,
            findings=fnds,
            recommendations=recs,
            reviews=revs,
            provenance=provenance,
            conflicts=confs,
            source_versions=source_versions or {},
            content_hash=content_hash,
        )

    @staticmethod
    def verify_snapshot(snapshot: ResilienceSnapshotRecord) -> bool:
        payload = {
            "profile": snapshot.profile.model_dump(),
            "scenarios": [s.model_dump() for s in snapshot.scenarios],
            "failure_scenarios": [f.model_dump() for f in snapshot.failure_scenarios],
            "capabilities": [c.model_dump() for c in snapshot.capabilities],
            "plans": [p.model_dump() for p in snapshot.plans],
            "procedures": [pr.model_dump() for pr in snapshot.procedures],
            "dependencies": [d.model_dump() for d in snapshot.dependencies],
            "tests": [t.model_dump() for t in snapshot.tests],
            "evidence": [e.model_dump() for e in snapshot.evidence],
            "objectives": [o.model_dump() for o in snapshot.objectives],
            "observations": [ob.model_dump() for ob in snapshot.observations],
            "assessments": [a.model_dump() for a in snapshot.assessments],
            "continuity_plans": [cp.model_dump() for cp in snapshot.continuity_plans],
            "continuity_capabilities": [cc.model_dump() for cc in snapshot.continuity_capabilities],
            "failover_capabilities": [fc.model_dump() for fc in snapshot.failover_capabilities],
            "backup_records": [b.model_dump() for b in snapshot.backup_records],
            "gaps": [g.model_dump() for g in snapshot.gaps],
            "findings": [fn.model_dump() for fn in snapshot.findings],
            "recommendations": [rc.model_dump() for rc in snapshot.recommendations],
            "reviews": [rv.model_dump() for rv in snapshot.reviews],
            "provenance": snapshot.provenance.model_dump() if snapshot.provenance else None,
            "conflicts": [cf.model_dump() for cf in snapshot.conflicts],
            "source_versions": snapshot.source_versions,
        }
        encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        expected_hash = hashlib.sha256(encoded).hexdigest()
        return snapshot.content_hash == expected_hash
