"""Phase 39: Crisis Intelligence Engine Master Facade Orchestrator."""

from typing import Dict, List, Optional, Any
from src.ml.model_crisis.crisis_enums import (
    CrisisState,
    CrisisType,
    CrisisAssessmentStatus,
    CrisisPostureState,
    ScopeType,
    ScopeState,
    AssetType,
    ImpactRelationship,
    PartyCategory,
    ImpactDomain,
    ImpactState,
    ImpactMagnitude,
    ScenarioState,
    CrisisOptionType,
    TradeoffType,
    ConstraintType,
    AssumptionStatus,
    AuthorityRole,
    AuthorityStatus,
    DecisionState,
    DecisionEvidenceType,
    EvidenceStrength,
    ActionRecommendationType,
    ExecutionState,
    TimelineEventType,
    ReviewDecision,
    ClosureState,
)
from src.ml.model_crisis.crisis_schemas import (
    CrisisRecord,
    CrisisSignalRecord,
    CrisisAssessmentRecord,
    CrisisContextRecord,
    CrisisScopeRecord,
    CrisisAffectedAssetRecord,
    CrisisAffectedPartyRecord,
    CrisisImpactRecord,
    CrisisScenarioRecord,
    CrisisOptionRecord,
    CrisisOptionEvaluationRecord,
    CrisisTradeoffRecord,
    CrisisDependencyRecord,
    CrisisConstraintRecord,
    CrisisAssumptionRecord,
    CrisisDecisionRecord,
    CrisisDecisionAuthorityRecord,
    CrisisDecisionEvidenceRecord,
    CrisisActionRecommendationRecord,
    CrisisActionExecutionRecord,
    CrisisTimelineRecord,
    CrisisReviewRecord,
    CrisisClosureRecord,
    CrisisSnapshotRecord,
    CrisisProvenanceRecord,
    CrisisConflictRecord,
)
from src.ml.model_crisis.crisis_store import CrisisStore, global_crisis_store
from src.ml.model_crisis.crisis_registry import CrisisRegistry
from src.ml.model_crisis.crisis_signal_engine import CrisisSignalEngine
from src.ml.model_crisis.crisis_assessment_engine import CrisisAssessmentEngine
from src.ml.model_crisis.crisis_context_engine import CrisisContextEngine, CrisisScopeEngine
from src.ml.model_crisis.affected_entities_engine import AffectedAssetEngine, AffectedPartyEngine, CrisisImpactEngine
from src.ml.model_crisis.crisis_option_engine import CrisisScenarioEngine, CrisisOptionEngine
from src.ml.model_crisis.tradeoff_constraint_engine import (
    CrisisTradeoffEngine,
    CrisisDependencyEngine,
    CrisisConstraintEngine,
    CrisisAssumptionEngine,
)
from src.ml.model_crisis.crisis_decision_engine import (
    DecisionAuthorityEngine,
    CrisisDecisionEvidenceEngine,
    CrisisDecisionEngine,
)
from src.ml.model_crisis.crisis_action_engine import (
    CrisisActionRecommendationEngine,
    CrisisActionExecutionEngine,
)
from src.ml.model_crisis.crisis_timeline_engine import CrisisTimelineEngine
from src.ml.model_crisis.crisis_review_closure_engine import CrisisReviewEngine, CrisisClosureEngine
from src.ml.model_crisis.crisis_snapshot import CrisisSnapshotEngine
from src.ml.model_crisis.crisis_provenance import CrisisProvenanceEngine
from src.ml.model_crisis.crisis_conflict_engine import CrisisConflictEngine


class CrisisEngine:
    """Master facade coordinator for all Phase 39 Crisis, Continuity & Decision Intelligence operations."""

    def __init__(self, store: Optional[CrisisStore] = None):
        self.store = store or global_crisis_store
        self.registry = CrisisRegistry(self.store)

    def create_crisis(
        self,
        crisis_id: str,
        title: str,
        crisis_type: CrisisType,
        description: str,
        state: CrisisState = CrisisState.SIGNAL,
        fleet_id: Optional[str] = None,
        model_id: Optional[str] = None,
        dataset_version_id: Optional[str] = None,
    ) -> CrisisRecord:
        """Registers a new crisis profile and initializes timeline."""
        rec = self.registry.register_crisis(
            crisis_id=crisis_id,
            title=title,
            crisis_type=crisis_type,
            description=description,
            state=state,
            fleet_id=fleet_id,
            model_id=model_id,
            dataset_version_id=dataset_version_id,
        )
        self.append_timeline_event(
            crisis_id=crisis_id,
            event_type=TimelineEventType.SIGNAL if state == CrisisState.SIGNAL else TimelineEventType.REPORT,
            summary=f"Crisis registered: {title} ({crisis_type.value})",
            actor="SYSTEM_REGISTRY",
            details={"state": state.value},
        )
        return rec

    def get_crisis(self, crisis_id: str) -> Optional[CrisisRecord]:
        return self.registry.get_crisis(crisis_id)

    def list_crises(self) -> List[CrisisRecord]:
        return self.registry.list_crises()

    def add_signal(
        self,
        crisis_id: str,
        signal_type: str,
        source_system: str,
        description: str,
        severity_indicator: str = "UNKNOWN",
        raw_payload: Optional[Dict[str, Any]] = None,
    ) -> CrisisSignalRecord:
        sig = CrisisSignalEngine.record_signal(
            crisis_id=crisis_id,
            signal_type=signal_type,
            source_system=source_system,
            description=description,
            severity_indicator=severity_indicator,
            raw_payload=raw_payload,
        )
        self.store.add_signal(sig)
        self.append_timeline_event(
            crisis_id=crisis_id,
            event_type=TimelineEventType.SIGNAL,
            summary=f"Signal ingested from {source_system}: {signal_type}",
            actor="SYSTEM_SIGNAL_MONITOR",
            source_record_id=sig.signal_id,
        )
        return sig

    def assess_crisis(
        self,
        crisis_id: str,
        assessor: str,
        rationale: str,
        status: CrisisAssessmentStatus = CrisisAssessmentStatus.INCONCLUSIVE,
        supporting_evidence: Optional[List[str]] = None,
        contradictory_evidence: Optional[List[str]] = None,
        unknowns: Optional[List[str]] = None,
        alternative_explanations: Optional[List[str]] = None,
        limitations: Optional[List[str]] = None,
        posture_dimensions: Optional[Dict[str, CrisisPostureState]] = None,
    ) -> CrisisAssessmentRecord:
        asm = CrisisAssessmentEngine.create_assessment(
            crisis_id=crisis_id,
            assessor=assessor,
            rationale=rationale,
            status=status,
            supporting_evidence=supporting_evidence,
            contradictory_evidence=contradictory_evidence,
            unknowns=unknowns,
            alternative_explanations=alternative_explanations,
            limitations=limitations,
            posture_dimensions=posture_dimensions,
        )
        self.store.add_assessment(asm)
        self.append_timeline_event(
            crisis_id=crisis_id,
            event_type=TimelineEventType.ASSESSMENT,
            summary=f"Assessment performed: {status.value} by {assessor}",
            actor=assessor,
            source_record_id=asm.assessment_id,
        )
        return asm

    def set_context(
        self,
        crisis_id: str,
        environment: str = "production",
        geography: str = "GLOBAL",
        business_unit: str = "DEFAULT",
        active_deployments: Optional[List[str]] = None,
        operating_conditions: Optional[Dict[str, Any]] = None,
        known_external_factors: Optional[List[str]] = None,
    ) -> CrisisContextRecord:
        ctx = CrisisContextEngine.capture_context(
            crisis_id=crisis_id,
            environment=environment,
            geography=geography,
            business_unit=business_unit,
            active_deployments=active_deployments,
            operating_conditions=operating_conditions,
            known_external_factors=known_external_factors,
        )
        self.store.set_context(ctx)
        return ctx

    def add_scope(
        self,
        crisis_id: str,
        scope_type: ScopeType,
        scope_identifier: str,
        scope_state: ScopeState = ScopeState.POSSIBLE,
        evidence_ids: Optional[List[str]] = None,
        description: str = "",
    ) -> CrisisScopeRecord:
        scp = CrisisScopeEngine.record_scope(
            crisis_id=crisis_id,
            scope_type=scope_type,
            scope_identifier=scope_identifier,
            scope_state=scope_state,
            evidence_ids=evidence_ids,
            description=description,
        )
        self.store.add_scope(scp)
        return scp

    def add_affected_asset(
        self,
        crisis_id: str,
        asset_type: AssetType,
        asset_identifier: str,
        relationship: ImpactRelationship = ImpactRelationship.POTENTIAL,
        evidence_ids: Optional[List[str]] = None,
        impact_summary: str = "",
    ) -> CrisisAffectedAssetRecord:
        ast = AffectedAssetEngine.record_asset(
            crisis_id=crisis_id,
            asset_type=asset_type,
            asset_identifier=asset_identifier,
            relationship=relationship,
            evidence_ids=evidence_ids,
            impact_summary=impact_summary,
        )
        self.store.add_affected_asset(ast)
        return ast

    def add_affected_party(
        self,
        crisis_id: str,
        party_category: PartyCategory,
        party_identifier: str,
        relationship: ImpactRelationship = ImpactRelationship.POTENTIAL,
        evidence_ids: Optional[List[str]] = None,
        impact_description: str = "",
    ) -> CrisisAffectedPartyRecord:
        pty = AffectedPartyEngine.record_party(
            crisis_id=crisis_id,
            party_category=party_category,
            party_identifier=party_identifier,
            relationship=relationship,
            evidence_ids=evidence_ids,
            impact_description=impact_description,
        )
        self.store.add_affected_party(pty)
        return pty

    def add_impact(
        self,
        crisis_id: str,
        domain: ImpactDomain,
        magnitude: ImpactMagnitude = ImpactMagnitude.UNKNOWN,
        state: ImpactState = ImpactState.POTENTIAL,
        description: str = "",
        evidence_ids: Optional[List[str]] = None,
    ) -> CrisisImpactRecord:
        imp = CrisisImpactEngine.record_impact(
            crisis_id=crisis_id,
            domain=domain,
            magnitude=magnitude,
            state=state,
            description=description,
            evidence_ids=evidence_ids,
        )
        self.store.add_impact(imp)
        self.append_timeline_event(
            crisis_id=crisis_id,
            event_type=TimelineEventType.IMPACT_OBSERVED,
            summary=f"Impact recorded: {domain.value} ({magnitude.value})",
            actor="SYSTEM_IMPACT_MONITOR",
            source_record_id=imp.impact_id,
        )
        return imp

    def add_scenario(
        self,
        crisis_id: str,
        name: str,
        description: str,
        state: ScenarioState = ScenarioState.HYPOTHETICAL,
        trigger_conditions: Optional[List[str]] = None,
        potential_cascades: Optional[List[str]] = None,
        associated_risk_ids: Optional[List[str]] = None,
    ) -> CrisisScenarioRecord:
        scn = CrisisScenarioEngine.create_scenario(
            crisis_id=crisis_id,
            name=name,
            description=description,
            state=state,
            trigger_conditions=trigger_conditions,
            potential_cascades=potential_cascades,
            associated_risk_ids=associated_risk_ids,
        )
        self.store.add_scenario(scn)
        return scn

    def add_option(
        self,
        crisis_id: str,
        option_type: CrisisOptionType,
        title: str,
        description: str,
        prerequisites: Optional[List[str]] = None,
        target_asset_ids: Optional[List[str]] = None,
        is_reversible: bool = True,
    ) -> CrisisOptionRecord:
        opt = CrisisOptionEngine.create_option(
            crisis_id=crisis_id,
            option_type=option_type,
            title=title,
            description=description,
            prerequisites=prerequisites,
            target_asset_ids=target_asset_ids,
            is_reversible=is_reversible,
        )
        self.store.add_option(opt)
        self.append_timeline_event(
            crisis_id=crisis_id,
            event_type=TimelineEventType.DECISION_OPTION_CREATED,
            summary=f"Option created: {title} ({option_type.value})",
            actor="DECISION_SUPPORT_ENGINE",
            source_record_id=opt.option_id,
        )
        return opt

    def evaluate_option(
        self,
        crisis_id: str,
        option_id: str,
        evaluator: str,
        expected_benefits: Optional[List[str]] = None,
        known_risks: Optional[List[str]] = None,
        potential_harms: Optional[List[str]] = None,
        resource_requirements: str = "MODERATE",
        reversibility_notes: str = "Reversible",
        operational_impact: str = "Minimal",
        continuity_impact: str = "Maintains operations",
        safety_impact: str = "Safe",
        security_impact: str = "Secure",
        privacy_impact: str = "Private",
        governance_constraints: Optional[List[str]] = None,
        evidence_strength: EvidenceStrength = EvidenceStrength.CORROBORATED,
        uncertainty_level: str = "LOW",
        time_sensitivity: str = "URGENT",
    ) -> CrisisOptionEvaluationRecord:
        evl = CrisisOptionEngine.evaluate_option(
            crisis_id=crisis_id,
            option_id=option_id,
            evaluator=evaluator,
            expected_benefits=expected_benefits,
            known_risks=known_risks,
            potential_harms=potential_harms,
            resource_requirements=resource_requirements,
            reversibility_notes=reversibility_notes,
            operational_impact=operational_impact,
            continuity_impact=continuity_impact,
            safety_impact=safety_impact,
            security_impact=security_impact,
            privacy_impact=privacy_impact,
            governance_constraints=governance_constraints,
            evidence_strength=evidence_strength,
            uncertainty_level=uncertainty_level,
            time_sensitivity=time_sensitivity,
        )
        self.store.add_option_evaluation(evl)
        self.append_timeline_event(
            crisis_id=crisis_id,
            event_type=TimelineEventType.OPTION_EVALUATED,
            summary=f"Option {option_id} evaluated by {evaluator}",
            actor=evaluator,
            source_record_id=evl.evaluation_id,
        )
        return evl

    def add_tradeoff(
        self,
        crisis_id: str,
        tradeoff_type: TradeoffType,
        option_a_id: str,
        dimension_a: str,
        dimension_b: str,
        analysis: str,
        option_b_id: Optional[str] = None,
        resolution_notes: Optional[str] = None,
    ) -> CrisisTradeoffRecord:
        trd = CrisisTradeoffEngine.record_tradeoff(
            crisis_id=crisis_id,
            tradeoff_type=tradeoff_type,
            option_a_id=option_a_id,
            dimension_a=dimension_a,
            dimension_b=dimension_b,
            analysis=analysis,
            option_b_id=option_b_id,
            resolution_notes=resolution_notes,
        )
        self.store.add_tradeoff(trd)
        return trd

    def add_dependency(
        self,
        crisis_id: str,
        name: str,
        dependency_type: str = "TECHNICAL",
        criticality: str = "HIGH",
        is_compromised: bool = False,
        substitute_available: bool = False,
        evidence_ids: Optional[List[str]] = None,
    ) -> CrisisDependencyRecord:
        dep = CrisisDependencyEngine.record_dependency(
            crisis_id=crisis_id,
            name=name,
            dependency_type=dependency_type,
            criticality=criticality,
            is_compromised=is_compromised,
            substitute_available=substitute_available,
            evidence_ids=evidence_ids,
        )
        self.store.add_dependency(dep)
        return dep

    def add_constraint(
        self,
        crisis_id: str,
        constraint_type: ConstraintType,
        description: str,
        enforcement_level: str = "MANDATORY",
        is_satisfied: bool = False,
        evidence_ids: Optional[List[str]] = None,
    ) -> CrisisConstraintRecord:
        cst = CrisisConstraintEngine.record_constraint(
            crisis_id=crisis_id,
            constraint_type=constraint_type,
            description=description,
            enforcement_level=enforcement_level,
            is_satisfied=is_satisfied,
            evidence_ids=evidence_ids,
        )
        self.store.add_constraint(cst)
        return cst

    def add_assumption(
        self,
        crisis_id: str,
        statement: str,
        basis: str,
        status: AssumptionStatus = AssumptionStatus.PROPOSED,
        validation_evidence_ids: Optional[List[str]] = None,
    ) -> CrisisAssumptionRecord:
        asm = CrisisAssumptionEngine.record_assumption(
            crisis_id=crisis_id,
            statement=statement,
            basis=basis,
            status=status,
            validation_evidence_ids=validation_evidence_ids,
        )
        self.store.add_assumption(asm)
        return asm

    def register_authority(
        self,
        crisis_id: str,
        authority_role: AuthorityRole,
        name: str,
        email: str,
        jurisdiction: str,
        status: AuthorityStatus = AuthorityStatus.CONFIRMED,
        delegated_by: Optional[str] = None,
    ) -> CrisisDecisionAuthorityRecord:
        ath = DecisionAuthorityEngine.register_authority(
            crisis_id=crisis_id,
            authority_role=authority_role,
            name=name,
            email=email,
            jurisdiction=jurisdiction,
            status=status,
            delegated_by=delegated_by,
        )
        self.store.add_decision_authority(ath)
        self.append_timeline_event(
            crisis_id=crisis_id,
            event_type=TimelineEventType.AUTHORIZATION,
            summary=f"Authority registered: {name} ({authority_role.value})",
            actor="SYSTEM_GOVERNANCE",
            source_record_id=ath.authority_id,
        )
        return ath

    def attach_decision_evidence(
        self,
        crisis_id: str,
        decision_id: str,
        evidence_type: DecisionEvidenceType,
        source_id: str,
        summary: str,
        strength: EvidenceStrength = EvidenceStrength.CORROBORATED,
    ) -> CrisisDecisionEvidenceRecord:
        dev = CrisisDecisionEvidenceEngine.attach_evidence(
            crisis_id=crisis_id,
            decision_id=decision_id,
            evidence_type=evidence_type,
            source_id=source_id,
            summary=summary,
            strength=strength,
        )
        self.store.add_decision_evidence(dev)
        return dev

    def record_decision(
        self,
        crisis_id: str,
        decision_authority_id: str,
        rationale: str,
        selected_option_id: Optional[str] = None,
        state: DecisionState = DecisionState.SELECTED,
        alternatives_considered: Optional[List[str]] = None,
        conditions: Optional[List[str]] = None,
        evidence_ids: Optional[List[str]] = None,
    ) -> CrisisDecisionRecord:
        dec = CrisisDecisionEngine.record_decision(
            crisis_id=crisis_id,
            decision_authority_id=decision_authority_id,
            rationale=rationale,
            selected_option_id=selected_option_id,
            state=state,
            alternatives_considered=alternatives_considered,
            conditions=conditions,
            evidence_ids=evidence_ids,
        )
        self.store.add_decision(dec)
        self.append_timeline_event(
            crisis_id=crisis_id,
            event_type=TimelineEventType.DECISION_MADE,
            summary=f"Decision made: state={state.value}, authority={decision_authority_id}",
            actor=decision_authority_id,
            source_record_id=dec.decision_id,
        )
        return dec

    def add_recommendation(
        self,
        crisis_id: str,
        recommendation_type: ActionRecommendationType,
        title: str,
        rationale: str,
        suggested_authority: AuthorityRole = AuthorityRole.INCIDENT_COMMANDER,
        prerequisites: Optional[List[str]] = None,
    ) -> CrisisActionRecommendationRecord:
        rec = CrisisActionRecommendationEngine.create_recommendation(
            crisis_id=crisis_id,
            recommendation_type=recommendation_type,
            title=title,
            rationale=rationale,
            suggested_authority=suggested_authority,
            prerequisites=prerequisites,
        )
        self.store.add_recommendation(rec)
        return rec

    def record_execution(
        self,
        crisis_id: str,
        decision_id: str,
        action_name: str,
        executor: str,
        authorized_by: str,
        state: ExecutionState = ExecutionState.IN_PROGRESS,
        started_at: Optional[str] = None,
        completed_at: Optional[str] = None,
        observed_result: Optional[str] = None,
        limitations: Optional[List[str]] = None,
        evidence_ids: Optional[List[str]] = None,
    ) -> CrisisActionExecutionRecord:
        exe = CrisisActionExecutionEngine.record_execution(
            crisis_id=crisis_id,
            decision_id=decision_id,
            action_name=action_name,
            executor=executor,
            authorized_by=authorized_by,
            state=state,
            started_at=started_at,
            completed_at=completed_at,
            observed_result=observed_result,
            limitations=limitations,
            evidence_ids=evidence_ids,
        )
        self.store.add_execution(exe)
        evt_type = TimelineEventType.ACTION_COMPLETED if state == ExecutionState.COMPLETED else (
            TimelineEventType.ACTION_FAILED if state == ExecutionState.FAILED else TimelineEventType.ACTION_STARTED
        )
        self.append_timeline_event(
            crisis_id=crisis_id,
            event_type=evt_type,
            summary=f"Action execution: {action_name} ({state.value}) by {executor}",
            actor=executor,
            source_record_id=exe.execution_id,
        )
        return exe

    def append_timeline_event(
        self,
        crisis_id: str,
        event_type: TimelineEventType,
        summary: str,
        actor: str,
        details: Optional[Dict[str, Any]] = None,
        source_record_id: Optional[str] = None,
    ) -> CrisisTimelineRecord:
        tml = CrisisTimelineEngine.append_event(
            crisis_id=crisis_id,
            event_type=event_type,
            summary=summary,
            actor=actor,
            details=details,
            source_record_id=source_record_id,
        )
        self.store.add_timeline(tml)
        return tml

    def record_review(
        self,
        crisis_id: str,
        reviewer: str,
        decision: ReviewDecision,
        rationale: str,
        conditions: Optional[List[str]] = None,
        unknowns: Optional[List[str]] = None,
        conflicts: Optional[List[str]] = None,
        evidence_ids: Optional[List[str]] = None,
    ) -> CrisisReviewRecord:
        rev = CrisisReviewEngine.record_review(
            crisis_id=crisis_id,
            reviewer=reviewer,
            decision=decision,
            rationale=rationale,
            conditions=conditions,
            unknowns=unknowns,
            conflicts=conflicts,
            evidence_ids=evidence_ids,
        )
        self.store.add_review(rev)
        self.append_timeline_event(
            crisis_id=crisis_id,
            event_type=TimelineEventType.REVIEW,
            summary=f"Governance review decision: {decision.value} by {reviewer}",
            actor=reviewer,
            source_record_id=rev.review_id,
        )
        return rev

    def close_crisis(
        self,
        crisis_id: str,
        closed_by: str,
        rationale: str,
        state: ClosureState = ClosureState.CLOSED,
        is_service_recovered: bool = True,
        is_impact_stabilized: bool = True,
        is_monitoring_continuing: bool = True,
        post_crisis_action_items: Optional[List[str]] = None,
        evidence_ids: Optional[List[str]] = None,
    ) -> CrisisClosureRecord:
        cls_rec = CrisisClosureEngine.close_crisis(
            crisis_id=crisis_id,
            closed_by=closed_by,
            rationale=rationale,
            state=state,
            is_service_recovered=is_service_recovered,
            is_impact_stabilized=is_impact_stabilized,
            is_monitoring_continuing=is_monitoring_continuing,
            post_crisis_action_items=post_crisis_action_items,
            evidence_ids=evidence_ids,
        )
        self.store.set_closure(cls_rec)
        self.append_timeline_event(
            crisis_id=crisis_id,
            event_type=TimelineEventType.CLOSURE,
            summary=f"Crisis closure formalization: {state.value} by {closed_by}",
            actor=closed_by,
            source_record_id=cls_rec.closure_id,
        )
        return cls_rec

    def add_conflict(
        self,
        crisis_id: str,
        topic: str,
        evidence_a_id: str,
        evidence_a_summary: str,
        evidence_b_id: str,
        evidence_b_summary: str,
        conflict_type: str = "CONTRADICTORY_EVIDENCE",
        notes: Optional[str] = None,
    ) -> CrisisConflictRecord:
        cnf = CrisisConflictEngine.detect_conflict(
            crisis_id=crisis_id,
            topic=topic,
            evidence_a_id=evidence_a_id,
            evidence_a_summary=evidence_a_summary,
            evidence_b_id=evidence_b_id,
            evidence_b_summary=evidence_b_summary,
            conflict_type=conflict_type,
            notes=notes,
        )
        self.store.add_conflict(cnf)
        return cnf

    def establish_provenance(
        self,
        crisis_id: str,
        p31_obs=None,
        p34_fleets=None,
        p35_govs=None,
        p36_risks=None,
        p37_incidents=None,
        p38_resiliences=None,
        evidence_hashes=None,
    ) -> CrisisProvenanceRecord:
        prov = CrisisProvenanceEngine.create_provenance_record(
            crisis_id=crisis_id,
            p31_obs=p31_obs,
            p34_fleets=p34_fleets,
            p35_govs=p35_govs,
            p36_risks=p36_risks,
            p37_incidents=p37_incidents,
            p38_resiliences=p38_resiliences,
            evidence_hashes=evidence_hashes,
        )
        self.store.set_provenance(prov)
        return prov

    def create_snapshot(self, crisis_id: str) -> CrisisSnapshotRecord:
        crisis = self.get_crisis(crisis_id)
        if not crisis:
            raise ValueError(f"Crisis {crisis_id} does not exist.")

        snap = CrisisSnapshotEngine.create_snapshot(
            crisis_record=crisis,
            signals=self.store.get_signals(crisis_id),
            assessments=self.store.get_assessments(crisis_id),
            context=self.store.get_context(crisis_id),
            scopes=self.store.get_scopes(crisis_id),
            affected_assets=self.store.get_affected_assets(crisis_id),
            affected_parties=self.store.get_affected_parties(crisis_id),
            impacts=self.store.get_impacts(crisis_id),
            scenarios=self.store.get_scenarios(crisis_id),
            options=self.store.get_options(crisis_id),
            option_evaluations=self.store.get_option_evaluations(crisis_id),
            tradeoffs=self.store.get_tradeoffs(crisis_id),
            dependencies=self.store.get_dependencies(crisis_id),
            constraints=self.store.get_constraints(crisis_id),
            assumptions=self.store.get_assumptions(crisis_id),
            decisions=self.store.get_decisions(crisis_id),
            decision_authorities=self.store.get_decision_authorities(crisis_id),
            decision_evidences=self.store.get_decision_evidences(crisis_id),
            recommendations=self.store.get_recommendations(crisis_id),
            executions=self.store.get_executions(crisis_id),
            timeline=self.store.get_timelines(crisis_id),
            reviews=self.store.get_reviews(crisis_id),
            closure=self.store.get_closure(crisis_id),
            conflicts=self.store.get_conflicts(crisis_id),
            provenance=self.store.get_provenance(crisis_id),
        )
        self.store.add_snapshot(snap)
        return snap
