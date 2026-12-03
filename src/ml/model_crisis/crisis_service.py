"""Phase 39: AI Crisis, Continuity & Decision Intelligence Service Layer."""

from typing import List, Optional, Dict, Any
from src.ml.model_crisis.crisis_enums import (
    CrisisState,
    CrisisType,
    CrisisAssessmentStatus,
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
from src.ml.model_crisis.crisis_engine import CrisisEngine
from src.ml.model_crisis.crisis_store import global_crisis_store


class CrisisService:
    """Service layer exposing operations for Crisis, Continuity & Decision Intelligence."""

    def __init__(self, engine: Optional[CrisisEngine] = None):
        self.engine = engine or CrisisEngine(global_crisis_store)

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
        return self.engine.create_crisis(
            crisis_id=crisis_id,
            title=title,
            crisis_type=crisis_type,
            description=description,
            state=state,
            fleet_id=fleet_id,
            model_id=model_id,
            dataset_version_id=dataset_version_id,
        )

    def get_crisis(self, crisis_id: str) -> Optional[CrisisRecord]:
        return self.engine.get_crisis(crisis_id)

    def list_crises(self) -> List[CrisisRecord]:
        return self.engine.list_crises()

    def add_signal(
        self,
        crisis_id: str,
        signal_type: str,
        source_system: str,
        description: str,
        severity_indicator: str = "UNKNOWN",
        raw_payload: Optional[Dict[str, Any]] = None,
    ) -> CrisisSignalRecord:
        return self.engine.add_signal(
            crisis_id=crisis_id,
            signal_type=signal_type,
            source_system=source_system,
            description=description,
            severity_indicator=severity_indicator,
            raw_payload=raw_payload,
        )

    def get_signals(self, crisis_id: str) -> List[CrisisSignalRecord]:
        return self.engine.store.get_signals(crisis_id)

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
    ) -> CrisisAssessmentRecord:
        return self.engine.assess_crisis(
            crisis_id=crisis_id,
            assessor=assessor,
            rationale=rationale,
            status=status,
            supporting_evidence=supporting_evidence,
            contradictory_evidence=contradictory_evidence,
            unknowns=unknowns,
            alternative_explanations=alternative_explanations,
            limitations=limitations,
        )

    def get_assessments(self, crisis_id: str) -> List[CrisisAssessmentRecord]:
        return self.engine.store.get_assessments(crisis_id)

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
        return self.engine.set_context(
            crisis_id=crisis_id,
            environment=environment,
            geography=geography,
            business_unit=business_unit,
            active_deployments=active_deployments,
            operating_conditions=operating_conditions,
            known_external_factors=known_external_factors,
        )

    def get_context(self, crisis_id: str) -> Optional[CrisisContextRecord]:
        return self.engine.store.get_context(crisis_id)

    def add_scope(
        self,
        crisis_id: str,
        scope_type: ScopeType,
        scope_identifier: str,
        scope_state: ScopeState = ScopeState.POSSIBLE,
        evidence_ids: Optional[List[str]] = None,
        description: str = "",
    ) -> CrisisScopeRecord:
        return self.engine.add_scope(
            crisis_id=crisis_id,
            scope_type=scope_type,
            scope_identifier=scope_identifier,
            scope_state=scope_state,
            evidence_ids=evidence_ids,
            description=description,
        )

    def get_scopes(self, crisis_id: str) -> List[CrisisScopeRecord]:
        return self.engine.store.get_scopes(crisis_id)

    def add_affected_asset(
        self,
        crisis_id: str,
        asset_type: AssetType,
        asset_identifier: str,
        relationship: ImpactRelationship = ImpactRelationship.POTENTIAL,
        evidence_ids: Optional[List[str]] = None,
        impact_summary: str = "",
    ) -> CrisisAffectedAssetRecord:
        return self.engine.add_affected_asset(
            crisis_id=crisis_id,
            asset_type=asset_type,
            asset_identifier=asset_identifier,
            relationship=relationship,
            evidence_ids=evidence_ids,
            impact_summary=impact_summary,
        )

    def get_affected_assets(self, crisis_id: str) -> List[CrisisAffectedAssetRecord]:
        return self.engine.store.get_affected_assets(crisis_id)

    def add_affected_party(
        self,
        crisis_id: str,
        party_category: PartyCategory,
        party_identifier: str,
        relationship: ImpactRelationship = ImpactRelationship.POTENTIAL,
        evidence_ids: Optional[List[str]] = None,
        impact_description: str = "",
    ) -> CrisisAffectedPartyRecord:
        return self.engine.add_affected_party(
            crisis_id=crisis_id,
            party_category=party_category,
            party_identifier=party_identifier,
            relationship=relationship,
            evidence_ids=evidence_ids,
            impact_description=impact_description,
        )

    def get_affected_parties(self, crisis_id: str) -> List[CrisisAffectedPartyRecord]:
        return self.engine.store.get_affected_parties(crisis_id)

    def add_impact(
        self,
        crisis_id: str,
        domain: ImpactDomain,
        magnitude: ImpactMagnitude = ImpactMagnitude.UNKNOWN,
        state: ImpactState = ImpactState.POTENTIAL,
        description: str = "",
        evidence_ids: Optional[List[str]] = None,
    ) -> CrisisImpactRecord:
        return self.engine.add_impact(
            crisis_id=crisis_id,
            domain=domain,
            magnitude=magnitude,
            state=state,
            description=description,
            evidence_ids=evidence_ids,
        )

    def get_impacts(self, crisis_id: str) -> List[CrisisImpactRecord]:
        return self.engine.store.get_impacts(crisis_id)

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
        return self.engine.add_scenario(
            crisis_id=crisis_id,
            name=name,
            description=description,
            state=state,
            trigger_conditions=trigger_conditions,
            potential_cascades=potential_cascades,
            associated_risk_ids=associated_risk_ids,
        )

    def get_scenarios(self, crisis_id: str) -> List[CrisisScenarioRecord]:
        return self.engine.store.get_scenarios(crisis_id)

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
        return self.engine.add_option(
            crisis_id=crisis_id,
            option_type=option_type,
            title=title,
            description=description,
            prerequisites=prerequisites,
            target_asset_ids=target_asset_ids,
            is_reversible=is_reversible,
        )

    def get_options(self, crisis_id: str) -> List[CrisisOptionRecord]:
        return self.engine.store.get_options(crisis_id)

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
        return self.engine.evaluate_option(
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
        return self.engine.register_authority(
            crisis_id=crisis_id,
            authority_role=authority_role,
            name=name,
            email=email,
            jurisdiction=jurisdiction,
            status=status,
            delegated_by=delegated_by,
        )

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
        return self.engine.record_decision(
            crisis_id=crisis_id,
            decision_authority_id=decision_authority_id,
            rationale=rationale,
            selected_option_id=selected_option_id,
            state=state,
            alternatives_considered=alternatives_considered,
            conditions=conditions,
            evidence_ids=evidence_ids,
        )

    def get_decisions(self, crisis_id: str) -> List[CrisisDecisionRecord]:
        return self.engine.store.get_decisions(crisis_id)

    def attach_decision_evidence(
        self,
        crisis_id: str,
        decision_id: str,
        evidence_type: DecisionEvidenceType,
        source_id: str,
        summary: str,
        strength: EvidenceStrength = EvidenceStrength.CORROBORATED,
    ) -> CrisisDecisionEvidenceRecord:
        return self.engine.attach_decision_evidence(
            crisis_id=crisis_id,
            decision_id=decision_id,
            evidence_type=evidence_type,
            source_id=source_id,
            summary=summary,
            strength=strength,
        )

    def get_decision_evidences(self, crisis_id: str) -> List[CrisisDecisionEvidenceRecord]:
        return self.engine.store.get_decision_evidences(crisis_id)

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
        return self.engine.record_execution(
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

    def get_executions(self, crisis_id: str) -> List[CrisisActionExecutionRecord]:
        return self.engine.store.get_executions(crisis_id)

    def append_timeline_event(
        self,
        crisis_id: str,
        event_type: TimelineEventType,
        summary: str,
        actor: str,
        details: Optional[Dict[str, Any]] = None,
        source_record_id: Optional[str] = None,
    ) -> CrisisTimelineRecord:
        return self.engine.append_timeline_event(
            crisis_id=crisis_id,
            event_type=event_type,
            summary=summary,
            actor=actor,
            details=details,
            source_record_id=source_record_id,
        )

    def get_timeline(self, crisis_id: str) -> List[CrisisTimelineRecord]:
        return self.engine.store.get_timelines(crisis_id)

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
        return self.engine.record_review(
            crisis_id=crisis_id,
            reviewer=reviewer,
            decision=decision,
            rationale=rationale,
            conditions=conditions,
            unknowns=unknowns,
            conflicts=conflicts,
            evidence_ids=evidence_ids,
        )

    def get_reviews(self, crisis_id: str) -> List[CrisisReviewRecord]:
        return self.engine.store.get_reviews(crisis_id)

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
        return self.engine.close_crisis(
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

    def get_closure(self, crisis_id: str) -> Optional[CrisisClosureRecord]:
        return self.engine.store.get_closure(crisis_id)

    def create_snapshot(self, crisis_id: str) -> CrisisSnapshotRecord:
        return self.engine.create_snapshot(crisis_id)

    def get_snapshots(self, crisis_id: str) -> List[CrisisSnapshotRecord]:
        return self.engine.store.get_snapshots(crisis_id)

    def get_posture(self, crisis_id: Optional[str] = None) -> Dict[str, Any]:
        from src.ml.model_crisis.crisis_posture_engine import CrisisPostureEngine
        return CrisisPostureEngine.evaluate_posture()

    def get_tradeoffs(self, crisis_id: str) -> List[CrisisTradeoffRecord]:
        return self.engine.store.get_tradeoffs(crisis_id)

    def get_recommendations(self, crisis_id: str) -> List[CrisisActionRecommendationRecord]:
        return self.engine.store.get_recommendations(crisis_id)

    def get_lineage(self, crisis_id: str) -> Dict[str, Any]:
        from src.ml.model_crisis.crisis_lineage import CrisisLineageEngine
        return CrisisLineageEngine.build_lineage_graph(
            crisis_id=crisis_id,
            signals=[s.signal_id for s in self.get_signals(crisis_id)],
            assessments=[a.assessment_id for a in self.get_assessments(crisis_id)],
            options=[o.option_id for o in self.get_options(crisis_id)],
            decisions=[d.decision_id for d in self.get_decisions(crisis_id)],
            executions=[e.execution_id for e in self.get_executions(crisis_id)],
            reviews=[r.review_id for r in self.get_reviews(crisis_id)],
        )

