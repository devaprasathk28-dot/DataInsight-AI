"""
Phase 38: Multi-Dimensional Resilience Assessment Engine.

CRITICAL INVARIANTS:
- Evaluates 15 resilience dimensions independently.
- NEVER collapses dimensions into a single opaque resilience score.
- Preserves explicit uncertainty (UNKNOWN, INSUFFICIENT_EVIDENCE, CONFLICTING).
- READY does not mean "guaranteed recovery".
"""

import uuid
from typing import Dict, Any, List, Optional

from src.ml.model_resilience.resilience_enums import (
    ResilienceAssessmentState,
    RecoveryReadinessState,
)
from src.ml.model_resilience.resilience_schemas import RecoveryAssessmentRecord


class ResilienceAssessmentEngine:
    """Evaluates multi-dimensional resilience posture across 15 independent categories."""

    def __init__(self):
        self._assessments: Dict[str, RecoveryAssessmentRecord] = {}

    def assess(
        self,
        resilience_id: str,
        scenarios: Optional[List[Any]] = None,
        capabilities: Optional[List[Any]] = None,
        procedures: Optional[List[Any]] = None,
        backups: Optional[List[Any]] = None,
        failovers: Optional[List[Any]] = None,
        dependencies: Optional[List[Any]] = None,
        tests: Optional[List[Any]] = None,
        objectives: Optional[List[Any]] = None,
        continuity_caps: Optional[List[Any]] = None,
        evidence: Optional[List[Any]] = None,
        observations: Optional[List[Any]] = None,
        limitations: Optional[List[str]] = None,
    ) -> RecoveryAssessmentRecord:
        aid = f"ASMT-RES-{uuid.uuid4().hex[:10]}"

        scens = scenarios or []
        caps = capabilities or []
        procs = procedures or []
        baks = backups or []
        fails = failovers or []
        deps = dependencies or []
        tsts = tests or []
        objs = objectives or []
        conts = continuity_caps or []
        evids = evidence or []
        obs = observations or []

        # 1. Failure Scenario Coverage
        scenario_coverage = (
            ResilienceAssessmentState.SUPPORTED if len(scens) > 0 and all(getattr(s, "assessed_state", None) == ResilienceAssessmentState.SUPPORTED for s in scens)
            else ResilienceAssessmentState.PARTIALLY_SUPPORTED if len(scens) > 0
            else ResilienceAssessmentState.INSUFFICIENT_EVIDENCE
        )

        # 2. Recovery Capability
        recovery_capability_state = (
            ResilienceAssessmentState.SUPPORTED if len(caps) > 0 and any(getattr(c, "verified_by_test", False) for c in caps)
            else ResilienceAssessmentState.PARTIALLY_SUPPORTED if len(caps) > 0
            else ResilienceAssessmentState.INSUFFICIENT_EVIDENCE
        )

        # 3. Recovery Procedure
        recovery_procedure_state = (
            ResilienceAssessmentState.SUPPORTED if len(procs) > 0 and any(getattr(p, "verified_executable", False) for p in procs)
            else ResilienceAssessmentState.PARTIALLY_SUPPORTED if len(procs) > 0
            else ResilienceAssessmentState.INSUFFICIENT_EVIDENCE
        )

        # 4. Backup/Restore
        backup_restore_state = (
            ResilienceAssessmentState.SUPPORTED if len(baks) > 0 and all(getattr(b, "status", None) == ResilienceAssessmentState.SUPPORTED for b in baks)
            else ResilienceAssessmentState.PARTIALLY_SUPPORTED if len(baks) > 0 and any(getattr(b, "status", None) == ResilienceAssessmentState.SUPPORTED for b in baks)
            else ResilienceAssessmentState.INSUFFICIENT_EVIDENCE if len(baks) > 0
            else ResilienceAssessmentState.UNKNOWN
        )

        # 5. Failover
        failover_state = (
            ResilienceAssessmentState.SUPPORTED if len(fails) > 0 and all(getattr(f, "status", None) == ResilienceAssessmentState.SUPPORTED for f in fails)
            else ResilienceAssessmentState.PARTIALLY_SUPPORTED if len(fails) > 0 and any(getattr(f, "status", None) == ResilienceAssessmentState.SUPPORTED for f in fails)
            else ResilienceAssessmentState.INSUFFICIENT_EVIDENCE if len(fails) > 0
            else ResilienceAssessmentState.UNKNOWN
        )

        # 6. Dependency Resilience
        has_spof = any(getattr(d, "is_single_point_of_failure", False) for d in deps)
        dependency_resilience_state = (
            ResilienceAssessmentState.NOT_SUPPORTED if has_spof
            else ResilienceAssessmentState.SUPPORTED if len(deps) > 0 and all(getattr(d, "redundancy_independent", False) for d in deps)
            else ResilienceAssessmentState.PARTIALLY_SUPPORTED if len(deps) > 0
            else ResilienceAssessmentState.UNKNOWN
        )

        # 7. Recovery Testing
        recovery_testing_state = (
            ResilienceAssessmentState.SUPPORTED if len(tsts) > 0 and any(getattr(t, "outcome", "").name == "PASSED" if hasattr(getattr(t, "outcome", ""), "name") else str(getattr(t, "outcome", "")) == "PASSED" for t in tsts)
            else ResilienceAssessmentState.PARTIALLY_SUPPORTED if len(tsts) > 0
            else ResilienceAssessmentState.INSUFFICIENT_EVIDENCE
        )

        # 8. Recovery Objectives
        recovery_objectives_state = (
            ResilienceAssessmentState.SUPPORTED if len(objs) > 0 and all(getattr(o, "status", None) == ResilienceAssessmentState.SUPPORTED for o in objs)
            else ResilienceAssessmentState.NOT_SUPPORTED if len(objs) > 0 and any(getattr(o, "status", None) == ResilienceAssessmentState.NOT_SUPPORTED for o in objs)
            else ResilienceAssessmentState.INSUFFICIENT_EVIDENCE if len(objs) > 0
            else ResilienceAssessmentState.UNKNOWN
        )

        # 9. Continuity Capability
        continuity_capability_state = (
            ResilienceAssessmentState.SUPPORTED if len(conts) > 0 and any(getattr(c, "degradation_graceful", False) for c in conts)
            else ResilienceAssessmentState.PARTIALLY_SUPPORTED if len(conts) > 0
            else ResilienceAssessmentState.INSUFFICIENT_EVIDENCE
        )

        # 10. Human Recovery Readiness
        human_readiness_state = (
            ResilienceAssessmentState.SUPPORTED if len(procs) > 0 and any(len(getattr(p, "required_roles", [])) > 0 for p in procs)
            else ResilienceAssessmentState.INSUFFICIENT_EVIDENCE
        )

        # 11. Security Recovery
        security_recovery_state = (
            ResilienceAssessmentState.SUPPORTED if any(getattr(b, "encryption_verified", False) for b in baks)
            else ResilienceAssessmentState.INSUFFICIENT_EVIDENCE
        )

        # 12. Data Recovery
        data_recovery_state = (
            ResilienceAssessmentState.SUPPORTED if any(getattr(b, "restoration_tested", False) for b in baks)
            else ResilienceAssessmentState.INSUFFICIENT_EVIDENCE
        )

        # 13. Model Recovery
        model_recovery_state = (
            ResilienceAssessmentState.SUPPORTED if any(getattr(c, "capability_type", "") in ("MODEL_ROLLBACK", "VERSION_RESTORE") for c in caps)
            else ResilienceAssessmentState.INSUFFICIENT_EVIDENCE
        )

        # 14. Evidence Coverage
        evidence_coverage_state = (
            ResilienceAssessmentState.SUPPORTED if len(evids) >= 3 and any(getattr(e, "verified", False) for e in evids)
            else ResilienceAssessmentState.PARTIALLY_SUPPORTED if len(evids) > 0
            else ResilienceAssessmentState.INSUFFICIENT_EVIDENCE
        )

        # 15. Historical Recovery Performance
        historical_performance_state = (
            ResilienceAssessmentState.SUPPORTED if len(obs) > 0 and all(getattr(o, "success", None) is True for o in obs)
            else ResilienceAssessmentState.NOT_SUPPORTED if len(obs) > 0 and any(getattr(o, "success", None) is False for o in obs)
            else ResilienceAssessmentState.INSUFFICIENT_EVIDENCE if len(obs) > 0
            else ResilienceAssessmentState.UNKNOWN
        )

        # Overall readiness state (evidence-driven categorization)
        if has_spof or recovery_objectives_state == ResilienceAssessmentState.NOT_SUPPORTED:
            readiness_state = RecoveryReadinessState.BLOCKED
        elif (
            recovery_capability_state == ResilienceAssessmentState.SUPPORTED
            and recovery_testing_state == ResilienceAssessmentState.SUPPORTED
            and backup_restore_state == ResilienceAssessmentState.SUPPORTED
        ):
            readiness_state = RecoveryReadinessState.READY
        elif (
            recovery_capability_state in (ResilienceAssessmentState.SUPPORTED, ResilienceAssessmentState.PARTIALLY_SUPPORTED)
            and len(tsts) > 0
        ):
            readiness_state = RecoveryReadinessState.READY_WITH_CONDITIONS
        elif len(caps) == 0 and len(baks) == 0 and len(tsts) == 0:
            readiness_state = RecoveryReadinessState.UNKNOWN
        else:
            readiness_state = RecoveryReadinessState.INSUFFICIENT_EVIDENCE

        details = {
            "total_scenarios": len(scens),
            "total_capabilities": len(caps),
            "total_procedures": len(procs),
            "total_backups": len(baks),
            "total_failovers": len(fails),
            "total_dependencies": len(deps),
            "total_tests": len(tsts),
            "total_objectives": len(objs),
            "total_continuity_capabilities": len(conts),
            "total_evidence_records": len(evids),
            "total_observations": len(obs),
        }

        record = RecoveryAssessmentRecord(
            assessment_id=aid,
            resilience_id=resilience_id,
            readiness_state=readiness_state,
            scenario_coverage_state=scenario_coverage,
            recovery_capability_state=recovery_capability_state,
            recovery_procedure_state=recovery_procedure_state,
            backup_restore_state=backup_restore_state,
            failover_state=failover_state,
            dependency_resilience_state=dependency_resilience_state,
            recovery_testing_state=recovery_testing_state,
            recovery_objectives_state=recovery_objectives_state,
            continuity_capability_state=continuity_capability_state,
            human_readiness_state=human_readiness_state,
            security_recovery_state=security_recovery_state,
            data_recovery_state=data_recovery_state,
            model_recovery_state=model_recovery_state,
            evidence_coverage_state=evidence_coverage_state,
            historical_performance_state=historical_performance_state,
            dimension_details=details,
            limitations=limitations or [],
        )
        self._assessments[aid] = record
        return record

    def get_assessment(self, assessment_id: str) -> Optional[RecoveryAssessmentRecord]:
        return self._assessments.get(assessment_id)

    def list_assessments(self, resilience_id: Optional[str] = None) -> List[RecoveryAssessmentRecord]:
        if resilience_id:
            return [a for a in self._assessments.values() if a.resilience_id == resilience_id]
        return list(self._assessments.values())
