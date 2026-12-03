"""
Phase 37: Incident Intelligence Engine (Master Facade).

Unifies all Phase 37 sub-engines into a cohesive, evidence-backed, epistemology-first incident intelligence framework.
Enforces all core invariants:
1. Incident Signal != Confirmed Incident
2. Incident != Harm
3. Potential Harm != Observed Harm
4. Observed Harm != Model-Caused Harm
5. Root-Cause Hypothesis != Confirmed Root Cause
6. Shared Dependency != Shared Root Cause
7. Mitigation/Action Recommendation != Executed Remediation
8. Safety Concern != Safety Failure
9. Near Miss != Harmful Incident
10. Absence of Evidence != Evidence of Safety
11. Preserves Contradictions without forced consensus
12. Explicit cryptographic provenance across P31-P37
"""

import uuid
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
    utc_now_iso,
)
from src.ml.model_incident.incident_store import IncidentStore
from src.ml.model_incident.incident_registry import IncidentRegistry
from src.ml.model_incident.incident_provenance import IncidentProvenanceEngine
from src.ml.model_incident.incident_lineage import IncidentLineageEngine
from src.ml.model_incident.incident_conflict_engine import IncidentConflictEngine
from src.ml.model_incident.incident_evidence_engine import IncidentEvidenceEngine
from src.ml.model_incident.incident_signal_engine import IncidentSignalEngine
from src.ml.model_incident.incident_timeline import IncidentTimelineEngine
from src.ml.model_incident.incident_impact_engine import IncidentImpactEngine
from src.ml.model_incident.harm_assessment_engine import HarmAssessmentEngine
from src.ml.model_incident.causal_assessment_engine import CausalAssessmentEngine
from src.ml.model_incident.root_cause_engine import RootCauseEngine
from src.ml.model_incident.incident_investigation import IncidentInvestigationEngine
from src.ml.model_incident.safety_event_engine import SafetyEventEngine
from src.ml.model_incident.near_miss_engine import NearMissEngine
from src.ml.model_incident.safety_case_engine import SafetyCaseEngine
from src.ml.model_incident.incident_finding_engine import IncidentFindingEngine
from src.ml.model_incident.corrective_action_engine import CorrectiveActionEngine
from src.ml.model_incident.incident_review_engine import IncidentReviewEngine
from src.ml.model_incident.incident_snapshot import IncidentSnapshotEngine
from src.ml.model_incident.incident_assessment_engine import IncidentAssessmentEngine


class IncidentIntelligenceEngine:
    """Master facade for AI Incident and Harm Intelligence."""

    def __init__(self, store: Optional[IncidentStore] = None):
        self.store = store or IncidentStore()
        self.registry = IncidentRegistry(self.store)
        self.provenance_engine = IncidentProvenanceEngine()
        self.lineage_engine = IncidentLineageEngine()
        self.conflict_engine = IncidentConflictEngine()
        self.evidence_engine = IncidentEvidenceEngine()
        self.signal_engine = IncidentSignalEngine()
        self.timeline_engine = IncidentTimelineEngine()
        self.impact_engine = IncidentImpactEngine()
        self.harm_engine = HarmAssessmentEngine()
        self.causal_engine = CausalAssessmentEngine()
        self.root_cause_engine = RootCauseEngine()
        self.investigation_engine = IncidentInvestigationEngine()
        self.safety_event_engine = SafetyEventEngine()
        self.near_miss_engine = NearMissEngine()
        self.safety_case_engine = SafetyCaseEngine()
        self.finding_engine = IncidentFindingEngine()
        self.corrective_action_engine = CorrectiveActionEngine()
        self.review_engine = IncidentReviewEngine()
        self.snapshot_engine = IncidentSnapshotEngine()
        self.assessment_engine = IncidentAssessmentEngine()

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
        """Registers a new incident and initializes its timeline."""
        incident = self.registry.register_incident(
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
        # Record initial timeline event
        self.timeline_engine.record_event(
            incident_id=incident.incident_id,
            event_type=TimelineEventType.DETECTION if status == IncidentState.DETECTED else TimelineEventType.REPORT,
            description=f"Incident '{title}' recorded with initial state {status.value if hasattr(status, 'value') else status}.",
            actor=creator,
            evidence_ids=evidence_ids or [],
        )
        return incident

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
        """Records evidence and associates it with the incident."""
        evidence = self.evidence_engine.record_evidence(
            incident_id=incident_id,
            evidence_type=evidence_type,
            strength=strength,
            source=source,
            description=description,
            payload=payload,
            creator=creator,
        )
        self.registry.update_incident_relations(
            incident_id=incident_id,
            evidence_ids=[evidence.evidence_id],
        )
        self.timeline_engine.record_event(
            incident_id=incident_id,
            event_type=TimelineEventType.EVIDENCE_ADDED,
            description=f"Evidence {evidence.evidence_id} ({evidence_type.value if hasattr(evidence_type, 'value') else evidence_type}) added from source {source}.",
            actor=creator,
            evidence_ids=[evidence.evidence_id],
        )
        return evidence

    def assess_incident(self, incident_id: str) -> IncidentAssessmentRecord:
        """Performs a comprehensive synthesis of an incident's evidence, timeline, impact, and causality."""
        incident = self.registry.get_incident(incident_id)
        if not incident:
            raise ValueError(f"Incident {incident_id} not found.")

        evidence_items = self.evidence_engine.list_evidence_for_incident(incident_id)
        timeline_events = self.timeline_engine.get_timeline_for_incident(incident_id)
        impacts = self.impact_engine.get_impacts_for_incident(incident_id)
        parties = self.impact_engine.get_parties_for_incident(incident_id)
        harms = self.harm_engine.get_harm_assessments_for_incident(incident_id)
        causalities = self.causal_engine.get_causal_assessments_for_incident(incident_id)
        hypotheses = self.root_cause_engine.get_hypotheses_for_incident(incident_id)
        findings = self.finding_engine.get_findings_for_incident(incident_id)
        recommendations = self.corrective_action_engine.get_recommendations_for_incident(incident_id)
        reviews = self.review_engine.get_reviews_for_incident(incident_id)
        conflicts = self.conflict_engine.list_conflicts_for_subject(incident_id)

        assessment = self.assessment_engine.synthesize_assessment(
            incident=incident,
            evidence=evidence_items,
            timeline=timeline_events,
            impacts=impacts,
            affected_parties=parties,
            harm_assessments=harms,
            causal_assessments=causalities,
            hypotheses=hypotheses,
            findings=findings,
            recommendations=recommendations,
            reviews=reviews,
            conflicts=conflicts,
        )
        self.store.save_assessment(assessment)
        return assessment

    def create_fleet_snapshot(
        self,
        fleet_id: Optional[str] = None,
        source_versions: Optional[Dict[str, str]] = None,
    ) -> IncidentSnapshotRecord:
        """Constructs an immutable snapshot containing all incident records and associated artifacts."""
        incidents = self.registry.list_incidents(fleet_id=fleet_id)
        inc_ids = {i.incident_id for i in incidents}

        all_evidence = [e.model_dump() for e in self.evidence_engine.list_all_evidence() if e.incident_id in inc_ids or e.incident_id is None]
        all_timeline = [t.model_dump() for t in self.timeline_engine.get_all_timeline_events() if t.incident_id in inc_ids]
        all_investigations = [inv.model_dump() for inv in self.investigation_engine.get_all_investigations() if inv.incident_id in inc_ids]
        all_impacts = [imp.model_dump() for imp in self.impact_engine.get_all_impacts() if imp.incident_id in inc_ids]
        all_causal = [c.model_dump() for c in self.causal_engine.get_all_causal_assessments() if c.incident_id in inc_ids]
        all_reviews = [r.model_dump() for r in self.review_engine.get_all_reviews() if r.incident_id in inc_ids]

        snapshot = self.snapshot_engine.create_snapshot(
            fleet_id=fleet_id,
            incident_records=[i.model_dump() for i in incidents],
            evidence_snapshot=all_evidence,
            timeline_snapshot=all_timeline,
            investigation_snapshot=all_investigations,
            impact_snapshot=all_impacts,
            causal_snapshot=all_causal,
            review_snapshot=all_reviews,
            source_versions=source_versions,
        )
        self.store.save_snapshot(snapshot)

        # Update snapshots on incidents
        for inc in incidents:
            self.registry.update_incident_relations(inc.incident_id, snapshot_id=snapshot.snapshot_id)

        return snapshot
