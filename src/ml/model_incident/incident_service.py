"""
Phase 37: Model Incident & Harm Intelligence Service Layer.

Provides unified service-level interface consumed by REST API, CLI, and downstream orchestrators.
"""

from typing import Dict, Any, List, Optional

from src.ml.model_incident.incident_enums import (
    IncidentState,
    IncidentSeverity,
    IncidentType,
    IncidentEvidenceType,
    IncidentEvidenceStrength,
    IncidentImpactDomain,
    IncidentImpactStatus,
    HarmState,
    CausalityState,
    RootCauseCategory,
    RootCauseHypothesisStatus,
    InvestigationStatus,
    SafetyEventState,
    NearMissState,
    SafetyCaseStatus,
    IncidentFindingCategory,
    CorrectiveActionType,
    IncidentReviewDecision,
    PartyCertainty,
    TimelineEventType,
)
from src.ml.model_incident.incident_schemas import (
    IncidentRecord,
    IncidentEvidenceRecord,
    IncidentSignalRecord,
    IncidentTimelineRecord,
    IncidentImpactRecord,
    AffectedPartyRecord,
    HarmAssessmentRecord,
    CausalAssessmentRecord,
    RootCauseHypothesisRecord,
    IncidentInvestigationRecord,
    SafetyEventRecord,
    NearMissRecord,
    SafetyCaseRecord,
    IncidentFindingRecord,
    CorrectiveActionRecommendationRecord,
    IncidentReviewRecord,
    IncidentSnapshotRecord,
    IncidentAssessmentRecord,
    IncidentConflictRecord,
)
from src.ml.model_incident.incident_engine import IncidentIntelligenceEngine
from src.ml.model_incident.incident_store import IncidentStore


class ModelIncidentService:
    """Service layer exposing operations for AI incident, harm, and safety intelligence."""

    def __init__(self, engine: Optional[IncidentIntelligenceEngine] = None):
        self.engine = engine or IncidentIntelligenceEngine()

    # 1. Canonical Listing & Retrieval
    def list_incidents(
        self,
        model_id: Optional[str] = None,
        fleet_id: Optional[str] = None,
        status: Optional[IncidentState] = None,
    ) -> List[IncidentRecord]:
        """Lists incidents with optional filters."""
        return self.engine.registry.list_incidents(model_id=model_id, fleet_id=fleet_id, status=status)

    def get_incident(self, incident_id: str) -> Optional[IncidentRecord]:
        """Retrieves a single incident by ID."""
        return self.engine.registry.get_incident(incident_id)

    def create_incident(
        self,
        model_id: str,
        incident_type: IncidentType,
        title: str,
        description: str,
        fleet_id: Optional[str] = None,
        severity: IncidentSeverity = IncidentSeverity.UNKNOWN,
        status: IncidentState = IncidentState.DETECTED,
        signal_ids: Optional[List[str]] = None,
        evidence_ids: Optional[List[str]] = None,
        risk_ids: Optional[List[str]] = None,
        safety_event_ids: Optional[List[str]] = None,
        impact_ids: Optional[List[str]] = None,
        affected_party_ids: Optional[List[str]] = None,
        upstream_lifecycle_ids: Optional[List[str]] = None,
        upstream_change_ids: Optional[List[str]] = None,
        upstream_fleet_ids: Optional[List[str]] = None,
        upstream_governance_ids: Optional[List[str]] = None,
        upstream_risk_ids: Optional[List[str]] = None,
        creator: str = "incident_engineer",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> IncidentRecord:
        """Creates and registers a new incident."""
        return self.engine.create_incident(
            model_id=model_id,
            incident_type=incident_type,
            title=title,
            description=description,
            fleet_id=fleet_id,
            severity=severity,
            status=status,
            signal_ids=signal_ids,
            evidence_ids=evidence_ids,
            risk_ids=risk_ids,
            safety_event_ids=safety_event_ids,
            impact_ids=impact_ids,
            affected_party_ids=affected_party_ids,
            upstream_lifecycle_ids=upstream_lifecycle_ids,
            upstream_change_ids=upstream_change_ids,
            upstream_fleet_ids=upstream_fleet_ids,
            upstream_governance_ids=upstream_governance_ids,
            upstream_risk_ids=upstream_risk_ids,
            creator=creator,
            metadata=metadata,
        )

    # 2. Signals
    def get_signals(self, incident_id: str) -> List[IncidentSignalRecord]:
        """Retrieves signals linked to an incident."""
        inc = self.get_incident(incident_id)
        if not inc:
            return []
        all_signals = self.engine.signal_engine.list_signals()
        return [s for s in all_signals if s.signal_id in inc.signal_ids or s.model_id == inc.model_id]

    def record_signal(
        self,
        model_id: str,
        source: str = "system",
        observation: str = "",
        signal_type: IncidentType = IncidentType.UNKNOWN,
        fleet_id: Optional[str] = None,
        severity: IncidentSeverity = IncidentSeverity.UNKNOWN,
        evidence_ids: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> IncidentSignalRecord:
        """Records an incoming incident signal."""
        return self.engine.signal_engine.ingest_signal(
            model_id=model_id,
            signal_type=signal_type,
            source=source,
            observation=observation,
            fleet_id=fleet_id,
            severity=severity,
            evidence_ids=evidence_ids,
            metadata=metadata,
        )

    # 3. Timeline
    def get_timeline(self, incident_id: str) -> List[IncidentTimelineRecord]:
        """Retrieves the chronological timeline of events for an incident."""
        return self.engine.timeline_engine.get_timeline_for_incident(incident_id)

    def record_timeline_event(
        self,
        incident_id: str,
        event_type: TimelineEventType,
        description: str,
        source: str = "system",
        actor: str = "operator",
        evidence_ids: Optional[List[str]] = None,
    ) -> IncidentTimelineRecord:
        """Appends an event to the incident timeline."""
        return self.engine.timeline_engine.record_event(
            incident_id=incident_id,
            event_type=event_type,
            description=description,
            source=source,
            actor=actor,
            evidence_ids=evidence_ids,
        )

    # 4. Evidence
    def get_evidence(self, incident_id: str) -> List[IncidentEvidenceRecord]:
        """Retrieves evidence items linked to an incident."""
        return self.engine.evidence_engine.list_evidence_for_incident(incident_id)

    def attach_evidence(
        self,
        incident_id: str,
        evidence_type: IncidentEvidenceType,
        strength: IncidentEvidenceStrength,
        source: str,
        description: str,
        payload: Optional[Dict[str, Any]] = None,
        creator: str = "system",
    ) -> IncidentEvidenceRecord:
        """Attaches an evidence record to an incident."""
        return self.engine.attach_evidence(
            incident_id=incident_id,
            evidence_type=evidence_type,
            strength=strength,
            source=source,
            description=description,
            payload=payload,
            creator=creator,
        )

    # 5. Impact & Affected Parties
    def get_impact(self, incident_id: str) -> Dict[str, Any]:
        """Retrieves impact records and affected parties."""
        impacts = self.engine.impact_engine.get_impacts_for_incident(incident_id)
        parties = self.engine.impact_engine.get_parties_for_incident(incident_id)
        return {
            "incident_id": incident_id,
            "impacts": [i.model_dump() for i in impacts],
            "affected_parties": [p.model_dump() for p in parties],
        }

    def record_impact(
        self,
        incident_id: str,
        domain: IncidentImpactDomain,
        status: IncidentImpactStatus = IncidentImpactStatus.POTENTIAL,
        description: str = "",
        severity: IncidentSeverity = IncidentSeverity.UNKNOWN,
        evidence_ids: Optional[List[str]] = None,
        affected_party_ids: Optional[List[str]] = None,
    ) -> IncidentImpactRecord:
        """Records domain impact."""
        imp = self.engine.impact_engine.record_impact(
            incident_id=incident_id,
            domain=domain,
            status=status,
            description=description,
            severity=severity,
            evidence_ids=evidence_ids,
            affected_party_ids=affected_party_ids,
        )
        self.engine.registry.update_incident_relations(
            incident_id=incident_id,
            impact_ids=[imp.impact_id],
        )
        return imp

    def record_affected_party(
        self,
        incident_id: str,
        party_name: str,
        domain: IncidentImpactDomain = IncidentImpactDomain.UNKNOWN,
        certainty: PartyCertainty = PartyCertainty.UNKNOWN,
        evidence_ids: Optional[List[str]] = None,
        impact_description: str = "",
    ) -> AffectedPartyRecord:
        """Records an affected party."""
        party = self.engine.impact_engine.record_affected_party(
            incident_id=incident_id,
            domain=domain,
            party_name=party_name,
            certainty=certainty,
            evidence_ids=evidence_ids,
            impact_description=impact_description,
        )
        self.engine.registry.update_incident_relations(
            incident_id=incident_id,
            affected_party_ids=[party.party_id],
        )
        return party

    # 6. Harm Assessment
    def get_harm(self, incident_id: str) -> List[HarmAssessmentRecord]:
        """Retrieves harm assessment records."""
        return self.engine.harm_engine.get_harm_assessments_for_incident(incident_id)

    def assess_harm(
        self,
        incident_id: str,
        description: str,
        harm_type: str = "GENERAL_HARM",
        state: HarmState = HarmState.UNKNOWN,
        observed: bool = False,
        severity: IncidentSeverity = IncidentSeverity.UNKNOWN,
        affected_party_ids: Optional[List[str]] = None,
        evidence_ids: Optional[List[str]] = None,
        confidence: str = "MEDIUM",
        causal_status: CausalityState = CausalityState.NOT_ASSESSED,
        assessor: str = "safety_team",
    ) -> HarmAssessmentRecord:
        """Records an explicit harm evaluation."""
        harm = self.engine.harm_engine.assess_harm(
            incident_id=incident_id,
            description=description,
            harm_type=harm_type,
            state=state,
            observed=observed,
            severity=severity,
            affected_party_ids=affected_party_ids,
            evidence_ids=evidence_ids,
            confidence=confidence,
            causal_status=causal_status,
            assessor=assessor,
        )
        self.engine.registry.update_incident_relations(
            incident_id=incident_id,
            harm_ids=[harm.harm_id],
        )
        return harm

    # 7. Causality
    def get_causality(self, incident_id: str) -> List[CausalAssessmentRecord]:
        """Retrieves causal assessments."""
        return self.engine.causal_engine.get_causal_assessments_for_incident(incident_id)

    def assess_causality(
        self,
        incident_id: str,
        causal_claim: str,
        causality_state: CausalityState = CausalityState.NOT_ASSESSED,
        evidence_ids: Optional[List[str]] = None,
        alternative_explanations: Optional[List[str]] = None,
        independent_evidence: Optional[List[str]] = None,
        assessment_method: str = "EMPIRICAL_CORROBORATION",
        assessor: str = "lead_investigator",
        limitations: Optional[List[str]] = None,
        counterevidence: Optional[List[str]] = None,
    ) -> CausalAssessmentRecord:
        """Records a causal assessment."""
        causal = self.engine.causal_engine.assess_causality(
            incident_id=incident_id,
            causal_claim=causal_claim,
            causality_state=causality_state,
            evidence_ids=evidence_ids,
            alternative_explanations=alternative_explanations,
            independent_evidence=independent_evidence,
            assessment_method=assessment_method,
            assessor=assessor,
            limitations=limitations,
            counterevidence=counterevidence,
        )
        self.engine.registry.update_incident_relations(
            incident_id=incident_id,
            causal_ids=[causal.causal_id],
        )
        return causal

    # 8. Root Cause
    def get_root_cause(self, incident_id: str) -> List[RootCauseHypothesisRecord]:
        """Retrieves root-cause hypotheses."""
        return self.engine.root_cause_engine.get_hypotheses_for_incident(incident_id)

    def propose_root_cause(
        self,
        incident_id: str,
        category: RootCauseCategory,
        statement: str,
        supporting_evidence_ids: Optional[List[str]] = None,
        refuting_evidence_ids: Optional[List[str]] = None,
        proposed_by: str = "system",
    ) -> RootCauseHypothesisRecord:
        """Proposes a root-cause hypothesis."""
        return self.engine.root_cause_engine.propose_hypothesis(
            incident_id=incident_id,
            category=category,
            statement=statement,
            supporting_evidence_ids=supporting_evidence_ids,
            refuting_evidence_ids=refuting_evidence_ids,
            proposed_by=proposed_by,
        )

    # 9. Investigation
    def get_investigation(self, incident_id: str) -> List[IncidentInvestigationRecord]:
        """Retrieves investigation dossiers for an incident."""
        return self.engine.investigation_engine.get_investigations_for_incident(incident_id)

    def start_investigation(
        self,
        incident_id: str,
        investigator: str,
        scope: str,
        questions: Optional[List[str]] = None,
        evidence_ids: Optional[List[str]] = None,
        status: InvestigationStatus = InvestigationStatus.ACTIVE,
    ) -> IncidentInvestigationRecord:
        """Initiates an investigation."""
        inv = self.engine.investigation_engine.start_investigation(
            incident_id=incident_id,
            investigator=investigator,
            scope=scope,
            questions=questions,
            evidence_ids=evidence_ids,
            status=status,
        )
        self.engine.registry.update_incident_relations(
            incident_id=incident_id,
            investigation_id=inv.investigation_id,
        )
        return inv

    # 10. Findings
    def get_findings(self, incident_id: str) -> List[IncidentFindingRecord]:
        """Retrieves findings for an incident."""
        return self.engine.finding_engine.get_findings_for_incident(incident_id)

    def create_finding(
        self,
        incident_id: str,
        category: IncidentFindingCategory,
        title: str,
        description: str,
        severity: IncidentSeverity = IncidentSeverity.UNKNOWN,
        evidence_ids: Optional[List[str]] = None,
    ) -> IncidentFindingRecord:
        """Creates an incident finding."""
        fnd = self.engine.finding_engine.create_finding(
            incident_id=incident_id,
            category=category,
            title=title,
            description=description,
            severity=severity,
            evidence_ids=evidence_ids,
        )
        self.engine.registry.update_incident_relations(
            incident_id=incident_id,
            finding_ids=[fnd.finding_id],
        )
        return fnd

    # 11. Recommendations
    def get_recommendations(self, incident_id: str) -> List[CorrectiveActionRecommendationRecord]:
        """Retrieves advisory action recommendations."""
        return self.engine.corrective_action_engine.get_recommendations_for_incident(incident_id)

    def recommend_action(
        self,
        incident_id: str,
        action_type: CorrectiveActionType,
        title: str,
        rationale: str,
        priority: IncidentSeverity = IncidentSeverity.MEDIUM,
        evidence_ids: Optional[List[str]] = None,
    ) -> CorrectiveActionRecommendationRecord:
        """Creates an advisory recommendation."""
        rec = self.engine.corrective_action_engine.recommend_action(
            incident_id=incident_id,
            action_type=action_type,
            title=title,
            rationale=rationale,
            priority=priority,
            evidence_ids=evidence_ids,
        )
        self.engine.registry.update_incident_relations(
            incident_id=incident_id,
            recommendation_ids=[rec.recommendation_id],
        )
        return rec

    # 12. Safety Case & Safety Events
    def get_safety_case(self, incident_id: str) -> Dict[str, Any]:
        """Retrieves safety cases and safety events linked to model/incident."""
        inc = self.get_incident(incident_id)
        if not inc:
            return {"incident_id": incident_id, "safety_cases": [], "safety_events": [], "near_misses": []}
        cases = self.engine.safety_case_engine.get_safety_cases_for_model(inc.model_id)
        events = self.engine.safety_event_engine.get_safety_events_for_model(inc.model_id)
        near_misses = self.engine.near_miss_engine.get_near_misses_for_model(inc.model_id)
        return {
            "incident_id": incident_id,
            "model_id": inc.model_id,
            "safety_cases": [c.model_dump() for c in cases],
            "safety_events": [e.model_dump() for e in events],
            "near_misses": [n.model_dump() for n in near_misses],
        }

    # 13. Reviews
    def get_reviews(self, incident_id: str) -> List[IncidentReviewRecord]:
        """Retrieves human review decisions for an incident."""
        return self.engine.review_engine.get_reviews_for_incident(incident_id)

    def record_review(
        self,
        incident_id: str,
        reviewer: str,
        decision: IncidentReviewDecision,
        reason: str,
        evidence_acknowledged: Optional[List[str]] = None,
        unknowns_acknowledged: Optional[List[str]] = None,
        conflicts_acknowledged: Optional[List[str]] = None,
        conditions: Optional[List[str]] = None,
        follow_up: Optional[List[str]] = None,
    ) -> IncidentReviewRecord:
        """Records human review."""
        rev = self.engine.review_engine.submit_review(
            incident_id=incident_id,
            reviewer=reviewer,
            decision=decision,
            reason=reason,
            evidence_acknowledged=evidence_acknowledged,
            unknowns_acknowledged=unknowns_acknowledged,
            conflicts_acknowledged=conflicts_acknowledged,
            conditions=conditions,
            follow_up=follow_up,
        )
        self.engine.registry.update_incident_relations(
            incident_id=incident_id,
            review_ids=[rev.review_id],
        )
        return rev

    # 14. Holistic Assessment
    def assess_incident(self, incident_id: str) -> IncidentAssessmentRecord:
        """Synthesizes comprehensive assessment."""
        return self.engine.assess_incident(incident_id)

    # 15. Snapshot
    def get_snapshot(self, incident_id: str) -> IncidentSnapshotRecord:
        """Generates or retrieves an immutable snapshot for an incident context."""
        inc = self.get_incident(incident_id)
        fleet_id = inc.fleet_id if inc else None
        return self.engine.create_fleet_snapshot(fleet_id=fleet_id)

    def triage_incident(
        self,
        incident_id: str,
        new_state: IncidentState,
        actor: str = "operator",
        rationale: str = "",
    ) -> IncidentRecord:
        """Transitions an incident to a new valid state."""
        return self.engine.registry.transition_state(
            incident_id=incident_id,
            new_state=new_state,
            actor=actor,
            rationale=rationale,
        )

    def validate_incident(self, incident_id: str) -> Dict[str, Any]:
        """Validates consistency, provenance, and data integrity of an incident."""
        inc = self.get_incident(incident_id)
        if not inc:
            return {"valid": False, "error": f"Incident {incident_id} not found."}

        checks = {
            "has_id": bool(inc.incident_id),
            "has_model_id": bool(inc.model_id),
            "valid_status": isinstance(inc.status, IncidentState),
            "valid_severity": isinstance(inc.severity, IncidentSeverity),
            "valid_provenance": bool(inc.provenance and inc.provenance.content_hash),
            "immutable_timeline": len(self.get_timeline(incident_id)) > 0,
        }
        return {
            "incident_id": incident_id,
            "valid": all(checks.values()),
            "checks": checks,
        }
