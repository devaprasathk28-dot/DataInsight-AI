"""
Phase 38: Main Unified Resilience, Recovery & Continuity Intelligence Engine.

Coordinating Facade over all specialized sub-engines with zero autonomous execution.
"""

from typing import Dict, Any, List, Optional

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
from src.ml.model_resilience.resilience_store import ResilienceStore
from src.ml.model_resilience.resilience_registry import ResilienceRegistry
from src.ml.model_resilience.resilience_provenance import ResilienceProvenanceEngine
from src.ml.model_resilience.resilience_lineage import ResilienceLineageEngine
from src.ml.model_resilience.resilience_conflict_engine import ResilienceConflictEngine
from src.ml.model_resilience.resilience_evidence_engine import RecoveryEvidenceEngine
from src.ml.model_resilience.failure_scenario_engine import FailureScenarioEngine
from src.ml.model_resilience.recovery_capability_engine import RecoveryCapabilityEngine
from src.ml.model_resilience.recovery_procedure_engine import RecoveryProcedureEngine
from src.ml.model_resilience.recovery_plan_engine import RecoveryPlanEngine
from src.ml.model_resilience.recovery_dependency_engine import RecoveryDependencyEngine
from src.ml.model_resilience.recovery_test_engine import RecoveryTestEngine
from src.ml.model_resilience.recovery_objective_engine import RecoveryObjectiveEngine
from src.ml.model_resilience.recovery_observation_engine import RecoveryObservationEngine
from src.ml.model_resilience.backup_recovery_engine import BackupRecoveryEngine
from src.ml.model_resilience.failover_engine import FailoverEngine
from src.ml.model_resilience.continuity_engine import ContinuityEngine
from src.ml.model_resilience.resilience_gap_engine import ResilienceGapEngine
from src.ml.model_resilience.recovery_finding_engine import (
    RecoveryFindingEngine,
    RecoveryRecommendationEngine,
)
from src.ml.model_resilience.resilience_assessment_engine import ResilienceAssessmentEngine
from src.ml.model_resilience.resilience_review_engine import ResilienceReviewEngine
from src.ml.model_resilience.resilience_snapshot import ResilienceSnapshotEngine


class ResilienceIntelligenceEngine:
    """Unified Facade for AI Resilience, Recovery & Continuity Intelligence."""

    def __init__(self, store: Optional[ResilienceStore] = None):
        self.store = store or ResilienceStore()
        self.registry = ResilienceRegistry(self.store)
        self.provenance_engine = ResilienceProvenanceEngine()
        self.conflict_engine = ResilienceConflictEngine()
        self.evidence_engine = RecoveryEvidenceEngine()
        self.scenario_engine = FailureScenarioEngine()
        self.capability_engine = RecoveryCapabilityEngine()
        self.procedure_engine = RecoveryProcedureEngine()
        self.plan_engine = RecoveryPlanEngine()
        self.dependency_engine = RecoveryDependencyEngine()
        self.test_engine = RecoveryTestEngine()
        self.objective_engine = RecoveryObjectiveEngine()
        self.observation_engine = RecoveryObservationEngine()
        self.backup_engine = BackupRecoveryEngine()
        self.failover_engine = FailoverEngine()
        self.continuity_engine = ContinuityEngine()
        self.gap_engine = ResilienceGapEngine()
        self.finding_engine = RecoveryFindingEngine()
        self.recommendation_engine = RecoveryRecommendationEngine()
        self.assessment_engine = ResilienceAssessmentEngine()
        self.review_engine = ResilienceReviewEngine()
        self.snapshot_engine = ResilienceSnapshotEngine()

    def create_resilience_profile(
        self,
        model_id: str,
        title: str,
        description: str = "",
        fleet_id: Optional[str] = None,
    ) -> ResilienceProfileRecord:
        profile = self.registry.create_profile(
            model_id=model_id,
            title=title,
            description=description,
            fleet_id=fleet_id,
        )
        prov = self.provenance_engine.create_provenance(resilience_id=profile.resilience_id)
        profile.provenance_id = prov.provenance_id
        return self.registry.store.save_profile(profile)

    def attach_evidence(
        self,
        resilience_id: str,
        evidence_type: RecoveryEvidenceType,
        strength: RecoveryEvidenceStrength,
        source: str,
        description: str,
        payload: Optional[Dict[str, Any]] = None,
        verified: bool = False,
    ) -> RecoveryEvidenceRecord:
        ev = self.evidence_engine.attach_evidence(
            resilience_id=resilience_id,
            evidence_type=evidence_type,
            strength=strength,
            source=source,
            description=description,
            payload=payload,
            verified=verified,
        )
        profile = self.registry.get_profile(resilience_id)
        if profile and ev.evidence_id not in profile.evidence_ids:
            profile.evidence_ids.append(ev.evidence_id)
            self.registry.store.save_profile(profile)
        return ev

    def model_failure_scenario(
        self,
        resilience_id: str,
        category: FailureScenarioCategory,
        title: str,
        description: str,
        trigger_conditions: Optional[List[str]] = None,
        potential_impact: str = "",
        linked_risk_ids: Optional[List[str]] = None,
        linked_incident_ids: Optional[List[str]] = None,
    ) -> FailureScenarioRecord:
        scen = self.scenario_engine.model_failure_scenario(
            resilience_id=resilience_id,
            category=category,
            title=title,
            description=description,
            trigger_conditions=trigger_conditions,
            potential_impact=potential_impact,
            linked_risk_ids=linked_risk_ids,
            linked_incident_ids=linked_incident_ids,
        )
        profile = self.registry.get_profile(resilience_id)
        if profile and scen.scenario_id not in profile.scenario_ids:
            profile.scenario_ids.append(scen.scenario_id)
            self.registry.store.save_profile(profile)
        return scen

    def register_capability(
        self,
        resilience_id: str,
        capability_type: RecoveryCapabilityType,
        title: str,
        description: str,
        supported_failure_scenario_ids: Optional[List[str]] = None,
        automated: bool = False,
        evidence_ids: Optional[List[str]] = None,
        documented_procedure_id: Optional[str] = None,
        verified_by_test: bool = False,
        limitations: Optional[List[str]] = None,
    ) -> RecoveryCapabilityRecord:
        cap = self.capability_engine.register_capability(
            resilience_id=resilience_id,
            capability_type=capability_type,
            title=title,
            description=description,
            supported_failure_scenario_ids=supported_failure_scenario_ids,
            automated=automated,
            evidence_ids=evidence_ids,
            documented_procedure_id=documented_procedure_id,
            verified_by_test=verified_by_test,
            limitations=limitations,
        )
        profile = self.registry.get_profile(resilience_id)
        if profile and cap.capability_id not in profile.capability_ids:
            profile.capability_ids.append(cap.capability_id)
            self.registry.store.save_profile(profile)
        return cap

    def register_procedure(
        self,
        resilience_id: str,
        title: str,
        steps: List[str],
        prerequisites: Optional[List[str]] = None,
        required_roles: Optional[List[str]] = None,
        estimated_duration_seconds: Optional[float] = None,
        automated_steps: Optional[List[str]] = None,
        manual_steps: Optional[List[str]] = None,
        version: str = "1.0.0",
        verified_executable: bool = False,
        evidence_ids: Optional[List[str]] = None,
    ) -> RecoveryProcedureRecord:
        proc = self.procedure_engine.register_procedure(
            resilience_id=resilience_id,
            title=title,
            steps=steps,
            prerequisites=prerequisites,
            required_roles=required_roles,
            estimated_duration_seconds=estimated_duration_seconds,
            automated_steps=automated_steps,
            manual_steps=manual_steps,
            version=version,
            verified_executable=verified_executable,
            evidence_ids=evidence_ids,
        )
        profile = self.registry.get_profile(resilience_id)
        if profile and proc.procedure_id not in profile.procedure_ids:
            profile.procedure_ids.append(proc.procedure_id)
            self.registry.store.save_profile(profile)
        return proc

    def create_plan(
        self,
        resilience_id: str,
        title: str,
        scope: str,
        capability_ids: Optional[List[str]] = None,
        procedure_ids: Optional[List[str]] = None,
        dependency_ids: Optional[List[str]] = None,
        target_rto_seconds: Optional[float] = None,
        target_rpo_seconds: Optional[float] = None,
    ) -> RecoveryPlanRecord:
        plan = self.plan_engine.create_plan(
            resilience_id=resilience_id,
            title=title,
            scope=scope,
            capability_ids=capability_ids,
            procedure_ids=procedure_ids,
            dependency_ids=dependency_ids,
            target_rto_seconds=target_rto_seconds,
            target_rpo_seconds=target_rpo_seconds,
        )
        profile = self.registry.get_profile(resilience_id)
        if profile and plan.plan_id not in profile.plan_ids:
            profile.plan_ids.append(plan.plan_id)
            self.registry.store.save_profile(profile)
        return plan

    def register_dependency(
        self,
        resilience_id: str,
        name: str,
        dependency_type: RecoveryDependencyType = RecoveryDependencyType.UNKNOWN,
        relation_state: DependencyRelationState = DependencyRelationState.POSSIBLE,
        is_single_point_of_failure: bool = False,
        redundancy_available: bool = False,
        redundancy_independent: bool = False,
        substitute_provider: Optional[str] = None,
        substitute_proven: bool = False,
        evidence_ids: Optional[List[str]] = None,
        notes: str = "",
    ) -> RecoveryDependencyRecord:
        dep = self.dependency_engine.register_dependency(
            resilience_id=resilience_id,
            name=name,
            dependency_type=dependency_type,
            relation_state=relation_state,
            is_single_point_of_failure=is_single_point_of_failure,
            redundancy_available=redundancy_available,
            redundancy_independent=redundancy_independent,
            substitute_provider=substitute_provider,
            substitute_proven=substitute_proven,
            evidence_ids=evidence_ids,
            notes=notes,
        )
        profile = self.registry.get_profile(resilience_id)
        if profile and dep.dependency_id not in profile.dependency_ids:
            profile.dependency_ids.append(dep.dependency_id)
            self.registry.store.save_profile(profile)
        return dep

    def record_test(
        self,
        resilience_id: str,
        test_type: RecoveryTestType,
        title: str,
        tested_scenario_id: Optional[str] = None,
        tested_plan_id: Optional[str] = None,
        outcome: RecoveryTestOutcome = RecoveryTestOutcome.COMPLETED,
        conditions: Optional[List[str]] = None,
        observed_recovery_time_seconds: Optional[float] = None,
        observed_data_loss_seconds: Optional[float] = None,
        evidence_ids: Optional[List[str]] = None,
        findings: Optional[List[str]] = None,
        executed_by: str = "drill_coordinator",
    ) -> RecoveryTestRecord:
        tst = self.test_engine.record_test(
            resilience_id=resilience_id,
            test_type=test_type,
            title=title,
            tested_scenario_id=tested_scenario_id,
            tested_plan_id=tested_plan_id,
            outcome=outcome,
            conditions=conditions,
            observed_recovery_time_seconds=observed_recovery_time_seconds,
            observed_data_loss_seconds=observed_data_loss_seconds,
            evidence_ids=evidence_ids,
            findings=findings,
            executed_by=executed_by,
        )
        profile = self.registry.get_profile(resilience_id)
        if profile and tst.test_id not in profile.test_ids:
            profile.test_ids.append(tst.test_id)
            self.registry.store.save_profile(profile)
        return tst

    def record_objective(
        self,
        resilience_id: str,
        target_rto_seconds: Optional[float] = None,
        target_rpo_seconds: Optional[float] = None,
        target_mttr_seconds: Optional[float] = None,
        target_mtbf_seconds: Optional[float] = None,
        observed_rto_seconds: Optional[float] = None,
        observed_rpo_seconds: Optional[float] = None,
        observed_mttr_seconds: Optional[float] = None,
        objective_source: str = "POLICY",
        evidence_ids: Optional[List[str]] = None,
    ) -> RecoveryObjectiveRecord:
        obj = self.objective_engine.record_objective(
            resilience_id=resilience_id,
            target_rto_seconds=target_rto_seconds,
            target_rpo_seconds=target_rpo_seconds,
            target_mttr_seconds=target_mttr_seconds,
            target_mtbf_seconds=target_mtbf_seconds,
            observed_rto_seconds=observed_rto_seconds,
            observed_rpo_seconds=observed_rpo_seconds,
            observed_mttr_seconds=observed_mttr_seconds,
            objective_source=objective_source,
            evidence_ids=evidence_ids,
        )
        profile = self.registry.get_profile(resilience_id)
        if profile and obj.objective_id not in profile.objective_ids:
            profile.objective_ids.append(obj.objective_id)
            self.registry.store.save_profile(profile)
        return obj

    def analyze_backup(
        self,
        resilience_id: str,
        backup_scope: str,
        backup_exists: bool = False,
        backup_freshness_seconds: Optional[float] = None,
        integrity_verified: bool = False,
        restoration_tested: bool = False,
        last_tested_restore_at: Optional[str] = None,
        encryption_verified: bool = False,
        retention_verified: bool = False,
        limitations: Optional[List[str]] = None,
        evidence_ids: Optional[List[str]] = None,
    ) -> BackupRecoveryRecord:
        return self.backup_engine.analyze_backup(
            resilience_id=resilience_id,
            backup_scope=backup_scope,
            backup_exists=backup_exists,
            backup_freshness_seconds=backup_freshness_seconds,
            integrity_verified=integrity_verified,
            restoration_tested=restoration_tested,
            last_tested_restore_at=last_tested_restore_at,
            encryption_verified=encryption_verified,
            retention_verified=retention_verified,
            limitations=limitations,
            evidence_ids=evidence_ids,
        )

    def analyze_failover(
        self,
        resilience_id: str,
        source_service: str,
        target_service: str,
        automatic_failover_supported: bool = False,
        manual_intervention_required: bool = True,
        failover_tested: bool = False,
        last_tested_failover_at: Optional[str] = None,
        expected_switchover_seconds: Optional[float] = None,
        observed_switchover_seconds: Optional[float] = None,
        dependencies: Optional[List[str]] = None,
        evidence_ids: Optional[List[str]] = None,
    ) -> FailoverCapabilityRecord:
        return self.failover_engine.analyze_failover(
            resilience_id=resilience_id,
            source_service=source_service,
            target_service=target_service,
            automatic_failover_supported=automatic_failover_supported,
            manual_intervention_required=manual_intervention_required,
            failover_tested=failover_tested,
            last_tested_failover_at=last_tested_failover_at,
            expected_switchover_seconds=expected_switchover_seconds,
            observed_switchover_seconds=observed_switchover_seconds,
            dependencies=dependencies,
            evidence_ids=evidence_ids,
        )

    def register_gap(
        self,
        resilience_id: str,
        category: ResilienceGapCategory,
        title: str,
        description: str,
        linked_scenario_ids: Optional[List[str]] = None,
        linked_dependency_ids: Optional[List[str]] = None,
        evidence_ids: Optional[List[str]] = None,
        severity: str = "MEDIUM",
    ) -> ResilienceGapRecord:
        gap = self.gap_engine.register_gap(
            resilience_id=resilience_id,
            category=category,
            title=title,
            description=description,
            linked_scenario_ids=linked_scenario_ids,
            linked_dependency_ids=linked_dependency_ids,
            evidence_ids=evidence_ids,
            severity=severity,
        )
        profile = self.registry.get_profile(resilience_id)
        if profile and gap.gap_id not in profile.gap_ids:
            profile.gap_ids.append(gap.gap_id)
            self.registry.store.save_profile(profile)
        return gap

    def record_review(
        self,
        resilience_id: str,
        reviewer: str,
        decision: ResilienceReviewDecision,
        rationale: str,
        evidence_acknowledged: Optional[List[str]] = None,
        unknowns_acknowledged: Optional[List[str]] = None,
        conflicts_acknowledged: Optional[List[str]] = None,
        conditions: Optional[List[str]] = None,
    ) -> ResilienceReviewRecord:
        rev = self.review_engine.record_review(
            resilience_id=resilience_id,
            reviewer=reviewer,
            decision=decision,
            rationale=rationale,
            evidence_acknowledged=evidence_acknowledged,
            unknowns_acknowledged=unknowns_acknowledged,
            conflicts_acknowledged=conflicts_acknowledged,
            conditions=conditions,
        )
        profile = self.registry.get_profile(resilience_id)
        if profile and rev.review_id not in profile.review_ids:
            profile.review_ids.append(rev.review_id)
            self.registry.store.save_profile(profile)
        return rev

    def assess_resilience(self, resilience_id: str) -> RecoveryAssessmentRecord:
        scens = self.scenario_engine.list_resilience_scenarios(resilience_id)
        caps = self.capability_engine.list_capabilities(resilience_id)
        procs = self.procedure_engine.list_procedures(resilience_id)
        baks = self.backup_engine.list_backups(resilience_id)
        fails = self.failover_engine.list_failovers(resilience_id)
        deps = self.dependency_engine.list_dependencies(resilience_id)
        tsts = self.test_engine.list_tests(resilience_id)
        objs = self.objective_engine.list_objectives(resilience_id)
        conts = self.continuity_engine.list_capabilities(resilience_id)
        evids = self.evidence_engine.list_evidence(resilience_id)
        obs = self.observation_engine.list_observations(resilience_id)

        asmt = self.assessment_engine.assess(
            resilience_id=resilience_id,
            scenarios=scens,
            capabilities=caps,
            procedures=procs,
            backups=baks,
            failovers=fails,
            dependencies=deps,
            tests=tsts,
            objectives=objs,
            continuity_caps=conts,
            evidence=evids,
            observations=obs,
        )

        # Update profile state
        self.registry.update_profile_state(
            resilience_id=resilience_id,
            readiness_state=asmt.readiness_state,
        )
        return asmt

    def create_snapshot(self, resilience_id: str) -> ResilienceSnapshotRecord:
        profile = self.registry.get_profile(resilience_id)
        if not profile:
            raise KeyError(f"Resilience profile '{resilience_id}' not found.")

        scens = self.scenario_engine.list_resilience_scenarios(resilience_id)
        fscens = self.scenario_engine.list_failure_scenarios(resilience_id)
        caps = self.capability_engine.list_capabilities(resilience_id)
        plns = self.plan_engine.list_plans(resilience_id)
        procs = self.procedure_engine.list_procedures(resilience_id)
        deps = self.dependency_engine.list_dependencies(resilience_id)
        tsts = self.test_engine.list_tests(resilience_id)
        evids = self.evidence_engine.list_evidence(resilience_id)
        objs = self.objective_engine.list_objectives(resilience_id)
        obs = self.observation_engine.list_observations(resilience_id)
        asmts = self.assessment_engine.list_assessments(resilience_id)
        cplns = self.continuity_engine.list_plans(resilience_id)
        ccaps = self.continuity_engine.list_capabilities(resilience_id)
        fcaps = self.failover_engine.list_failovers(resilience_id)
        baks = self.backup_engine.list_backups(resilience_id)
        gps = self.gap_engine.list_gaps(resilience_id)
        fnds = self.finding_engine.list_findings(resilience_id)
        recs = self.recommendation_engine.list_recommendations(resilience_id)
        revs = self.review_engine.list_reviews(resilience_id)
        confs = self.conflict_engine.list_conflicts(resilience_id)

        snap = self.snapshot_engine.create_snapshot(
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
            conflicts=confs,
        )
        return self.store.save_snapshot(snap)
