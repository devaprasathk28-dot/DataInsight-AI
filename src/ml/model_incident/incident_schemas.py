"""
Phase 37: AI Incident, Harm & Safety Intelligence - Canonical Schemas.

Defines Pydantic models for all Phase 37 entities, adhering strictly to:
- Evidence traceability
- Conservative causality
- Immutable historical provenance
- Categorical uncertainty preservation (UNKNOWN, CONFLICTING, INCONCLUSIVE)
"""

from datetime import datetime, timezone
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field

from src.ml.model_incident.incident_enums import (
    IncidentState,
    IncidentType,
    IncidentSignalState,
    IncidentSeverity,
    IncidentImpactDomain,
    IncidentImpactStatus,
    HarmState,
    CausalityState,
    RootCauseHypothesisStatus,
    RootCauseCategory,
    TimelineEventType,
    NearMissState,
    SafetyEventState,
    PartyCertainty,
    IncidentEvidenceType,
    IncidentEvidenceStrength,
    InvestigationStatus,
    IncidentFindingCategory,
    CorrectiveActionType,
    IncidentReviewDecision,
    SafetyCaseStatus,
    RecurrenceRelation,
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class IncidentProvenanceRecord(BaseModel):
    """Lineage and provenance trace for an incident intelligence asset."""
    provenance_id: str
    target_id: str
    source_phase: str = "P37"
    upstream_lifecycle_ids: List[str] = Field(default_factory=list)
    upstream_change_ids: List[str] = Field(default_factory=list)
    upstream_fleet_ids: List[str] = Field(default_factory=list)
    upstream_governance_ids: List[str] = Field(default_factory=list)
    upstream_risk_ids: List[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)
    creator: str = "system"
    content_hash: str = ""
    metadata: Dict[str, Any] = Field(default_factory=dict)


class IncidentConflictRecord(BaseModel):
    """Contradictory evidence or conflicting reports recorded without automatic resolution."""
    conflict_id: str
    subject_id: str
    field: str = "general_finding"
    source_a: str = ""
    value_a: Any = None
    source_b: str = ""
    value_b: Any = None
    claim_a: Optional[str] = None
    claim_b: Optional[str] = None
    evidence_ids_a: List[str] = Field(default_factory=list)
    evidence_ids_b: List[str] = Field(default_factory=list)
    detected_at: str = Field(default_factory=utc_now_iso)
    resolution_status: str = "UNRESOLVED"
    resolution_strategy: str = "PRESERVED"
    resolution_owner: Optional[str] = None
    resolution_evidence: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @property
    def is_resolved(self) -> bool:
        return self.resolution_status != "UNRESOLVED"


class IncidentEvidenceRecord(BaseModel):
    """Specific empirical or observable evidence backing an incident, harm, or causal claim."""
    evidence_id: str
    incident_id: Optional[str] = None
    evidence_type: IncidentEvidenceType = IncidentEvidenceType.LOG
    strength: IncidentEvidenceStrength = IncidentEvidenceStrength.CORROBORATED
    source: str
    description: str
    payload: Dict[str, Any] = Field(default_factory=dict)
    observed_at: str = Field(default_factory=utc_now_iso)
    recorded_at: str = Field(default_factory=utc_now_iso)
    provenance: Optional[IncidentProvenanceRecord] = None


class IncidentSignalRecord(BaseModel):
    """An observation that may indicate an incident. Does not automatically become an incident."""
    signal_id: str
    model_id: str
    fleet_id: Optional[str] = None
    signal_type: IncidentType = IncidentType.UNKNOWN
    observed_at: str = Field(default_factory=utc_now_iso)
    source: str
    observation: str
    severity: IncidentSeverity = IncidentSeverity.UNKNOWN
    evidence_ids: List[str] = Field(default_factory=list)
    status: IncidentSignalState = IncidentSignalState.NEW
    provenance: Optional[IncidentProvenanceRecord] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @property
    def is_confirmed_incident(self) -> bool:
        return False


class AffectedPartyRecord(BaseModel):
    """Incident-specific affected party with required evidence backing."""
    party_id: str
    incident_id: str
    domain: IncidentImpactDomain = IncidentImpactDomain.UNKNOWN
    party_name: str = ""
    certainty: PartyCertainty = PartyCertainty.UNKNOWN
    evidence_ids: List[str] = Field(default_factory=list)
    impact_description: str = ""
    impact_domains: List[IncidentImpactDomain] = Field(default_factory=list)
    recorded_at: str = Field(default_factory=utc_now_iso)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @property
    def party_type(self) -> str:
        return self.party_name or self.domain.value

    @property
    def description(self) -> str:
        return self.impact_description


class IncidentImpactRecord(BaseModel):
    """Impact assessment record for an incident across specific domains."""
    impact_id: str
    incident_id: str
    domain: IncidentImpactDomain = IncidentImpactDomain.UNKNOWN
    status: IncidentImpactStatus = IncidentImpactStatus.POTENTIAL
    description: str
    evidence_ids: List[str] = Field(default_factory=list)
    affected_party_ids: List[str] = Field(default_factory=list)
    severity: IncidentSeverity = IncidentSeverity.UNKNOWN
    assessed_at: str = Field(default_factory=utc_now_iso)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class HarmAssessmentRecord(BaseModel):
    """Explicit harm assessment record. Differentiates potential harm from observed/confirmed harm."""
    harm_id: str
    incident_id: str
    harm_type: str
    description: str
    affected_party_ids: List[str] = Field(default_factory=list)
    observed: bool = False
    state: HarmState = HarmState.UNKNOWN
    severity: IncidentSeverity = IncidentSeverity.UNKNOWN
    evidence_ids: List[str] = Field(default_factory=list)
    confidence: str = "MEDIUM"
    causal_status: CausalityState = CausalityState.NOT_ASSESSED
    assessor: str = "system"
    assessed_at: str = Field(default_factory=utc_now_iso)
    provenance: Optional[IncidentProvenanceRecord] = None

    @property
    def harm_state(self) -> HarmState:
        return self.state


class CausalAssessmentRecord(BaseModel):
    """Rigorous causal evaluation. Separates correlation from causality with counterevidence & limitations."""
    causal_id: str
    incident_id: str
    causal_claim: str
    causality_state: CausalityState = CausalityState.NOT_ASSESSED
    evidence_ids: List[str] = Field(default_factory=list)
    alternative_explanations: List[str] = Field(default_factory=list)
    independent_evidence: List[str] = Field(default_factory=list)
    assessment_method: str = "EMPIRICAL_CORROBORATION"
    assessor: str = "human_investigator"
    assessed_at: str = Field(default_factory=utc_now_iso)
    limitations: List[str] = Field(default_factory=list)
    counterevidence: List[str] = Field(default_factory=list)
    provenance: Optional[IncidentProvenanceRecord] = None


class RootCauseHypothesisRecord(BaseModel):
    """Root-cause hypothesis that must never automatically become a confirmed root cause without evidence."""
    hypothesis_id: str
    incident_id: str
    category: RootCauseCategory = RootCauseCategory.UNKNOWN
    statement: str
    status: RootCauseHypothesisStatus = RootCauseHypothesisStatus.PROPOSED
    supporting_evidence_ids: List[str] = Field(default_factory=list)
    refuting_evidence_ids: List[str] = Field(default_factory=list)
    proposed_by: str = "system"
    proposed_at: str = Field(default_factory=utc_now_iso)
    reviewed_at: Optional[str] = None
    reviewer: Optional[str] = None


class IncidentTimelineRecord(BaseModel):
    """Immutable single timeline event in the life of an incident."""
    timeline_id: str
    incident_id: str
    event_type: TimelineEventType = TimelineEventType.OBSERVATION
    timestamp: str = Field(default_factory=utc_now_iso)
    source: str = "system"
    actor: str = "operator"
    description: str = ""
    evidence_ids: List[str] = Field(default_factory=list)
    immutable: bool = True
    metadata: Dict[str, Any] = Field(default_factory=dict)


class NearMissRecord(BaseModel):
    """Near miss intelligence - potentially harmful scenario detected without realized harm."""
    near_miss_id: str
    model_id: str
    incident_id: Optional[str] = None
    title: str
    description: str
    state: NearMissState = NearMissState.IDENTIFIED
    evidence_ids: List[str] = Field(default_factory=list)
    potential_impact_domains: List[IncidentImpactDomain] = Field(default_factory=list)
    preventive_factor: str = ""
    recorded_at: str = Field(default_factory=utc_now_iso)
    provenance: Optional[IncidentProvenanceRecord] = None


class SafetyEventRecord(BaseModel):
    """Safety-specific event tracking from signal to concern to failure."""
    safety_event_id: str
    model_id: str
    incident_id: Optional[str] = None
    title: str
    description: str
    state: SafetyEventState = SafetyEventState.SAFETY_SIGNAL
    evidence_ids: List[str] = Field(default_factory=list)
    severity: IncidentSeverity = IncidentSeverity.UNKNOWN
    safety_domain: str = "GENERAL_SAFETY"
    recorded_at: str = Field(default_factory=utc_now_iso)
    provenance: Optional[IncidentProvenanceRecord] = None


class SafetyCaseRecord(BaseModel):
    """Structured, evidence-backed safety argument. Not an unconditional safety guarantee."""
    safety_case_id: str
    model_id: str
    claim: str
    argument: str
    evidence_ids: List[str] = Field(default_factory=list)
    assumptions: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    counterevidence: List[str] = Field(default_factory=list)
    confidence: str = "MEDIUM"
    status: SafetyCaseStatus = SafetyCaseStatus.DRAFT
    reviewer: Optional[str] = None
    reviewed_at: Optional[str] = None
    created_at: str = Field(default_factory=utc_now_iso)
    provenance: Optional[IncidentProvenanceRecord] = None


class IncidentFindingRecord(BaseModel):
    """Advisory finding resulting from incident intelligence synthesis."""
    finding_id: str
    incident_id: str
    category: IncidentFindingCategory = IncidentFindingCategory.UNKNOWN
    title: str
    description: str
    evidence_ids: List[str] = Field(default_factory=list)
    severity: IncidentSeverity = IncidentSeverity.UNKNOWN
    created_at: str = Field(default_factory=utc_now_iso)


class CorrectiveActionRecommendationRecord(BaseModel):
    """Advisory recommendation for human response. Never automatically executed."""
    recommendation_id: str
    incident_id: str
    action_type: CorrectiveActionType = CorrectiveActionType.INVESTIGATE
    title: str
    rationale: str
    priority: IncidentSeverity = IncidentSeverity.MEDIUM
    is_executed: bool = False
    evidence_ids: List[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)


class IncidentInvestigationRecord(BaseModel):
    """Investigation dossier containing scope, questions, hypotheses, and findings."""
    investigation_id: str
    incident_id: str
    investigator: str = "assigned_investigator"
    started_at: str = Field(default_factory=utc_now_iso)
    completed_at: Optional[str] = None
    scope: str = ""
    questions: List[str] = Field(default_factory=list)
    evidence_ids: List[str] = Field(default_factory=list)
    hypotheses: List[str] = Field(default_factory=list)
    findings: List[str] = Field(default_factory=list)
    causal_assessments: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    status: InvestigationStatus = InvestigationStatus.PLANNED
    provenance: Optional[IncidentProvenanceRecord] = None


class IncidentReviewRecord(BaseModel):
    """Human review decision on an incident."""
    review_id: str
    incident_id: str
    reviewer: str
    reviewed_at: str = Field(default_factory=utc_now_iso)
    decision: IncidentReviewDecision = IncidentReviewDecision.UNKNOWN
    reason: str = ""
    evidence_acknowledged: List[str] = Field(default_factory=list)
    unknowns_acknowledged: List[str] = Field(default_factory=list)
    conflicts_acknowledged: List[str] = Field(default_factory=list)
    conditions: List[str] = Field(default_factory=list)
    follow_up: List[str] = Field(default_factory=list)


class IncidentRecord(BaseModel):
    """Canonical Incident Entity."""
    incident_id: str
    model_id: str
    fleet_id: Optional[str] = None
    incident_type: IncidentType = IncidentType.UNKNOWN
    title: str = ""
    description: str = ""
    detected_at: str = Field(default_factory=utc_now_iso)
    occurred_at: Optional[str] = None
    reported_at: Optional[str] = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    status: IncidentState = IncidentState.DETECTED
    severity: IncidentSeverity = IncidentSeverity.UNKNOWN
    severity_basis: str = ""
    policy_id: Optional[str] = None
    scope: str = "MODEL_SPECIFIC"
    signal_ids: List[str] = Field(default_factory=list)
    evidence_ids: List[str] = Field(default_factory=list)
    risk_ids: List[str] = Field(default_factory=list)
    safety_event_ids: List[str] = Field(default_factory=list)
    impact_ids: List[str] = Field(default_factory=list)
    affected_party_ids: List[str] = Field(default_factory=list)
    finding_ids: List[str] = Field(default_factory=list)
    recommendation_ids: List[str] = Field(default_factory=list)
    review_ids: List[str] = Field(default_factory=list)
    causal_ids: List[str] = Field(default_factory=list)
    harm_ids: List[str] = Field(default_factory=list)
    timeline_event_ids: List[str] = Field(default_factory=list)
    investigation_id: Optional[str] = None
    provenance: Optional[IncidentProvenanceRecord] = None
    snapshot_id: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class IncidentAssessmentRecord(BaseModel):
    """Synthesis assessment bundling all incident intelligence dimensions."""
    assessment_id: str
    incident_id: str
    model_id: str
    fleet_id: Optional[str] = None
    status: IncidentState = IncidentState.TRIAGED
    severity: IncidentSeverity = IncidentSeverity.UNKNOWN
    harm_state: HarmState = HarmState.UNKNOWN
    causality_state: CausalityState = CausalityState.NOT_ASSESSED
    has_conflicts: bool = False
    evidence_count: int = 0
    signals_count: int = 0
    impact_count: int = 0
    findings_count: int = 0
    recommendations_count: int = 0
    evidence: List[IncidentEvidenceRecord] = Field(default_factory=list)
    timeline: List[IncidentTimelineRecord] = Field(default_factory=list)
    impacts: List[IncidentImpactRecord] = Field(default_factory=list)
    affected_parties: List[AffectedPartyRecord] = Field(default_factory=list)
    harm_assessments: List[HarmAssessmentRecord] = Field(default_factory=list)
    causal_assessments: List[CausalAssessmentRecord] = Field(default_factory=list)
    hypotheses: List[RootCauseHypothesisRecord] = Field(default_factory=list)
    findings: List[IncidentFindingRecord] = Field(default_factory=list)
    recommendations: List[CorrectiveActionRecommendationRecord] = Field(default_factory=list)
    reviews: List[IncidentReviewRecord] = Field(default_factory=list)
    conflicts: List[IncidentConflictRecord] = Field(default_factory=list)
    assessed_at: str = Field(default_factory=utc_now_iso)
    provenance: Optional[IncidentProvenanceRecord] = None


class IncidentSnapshotRecord(BaseModel):
    """Immutable, point-in-time snapshot of the entire incident intelligence state."""
    snapshot_id: str
    fleet_id: Optional[str] = None
    incident_registry_version: str = "1.0.0"
    incident_records: List[Dict[str, Any]] = Field(default_factory=list)
    evidence_snapshot: List[Dict[str, Any]] = Field(default_factory=list)
    timeline_snapshot: List[Dict[str, Any]] = Field(default_factory=list)
    investigation_snapshot: List[Dict[str, Any]] = Field(default_factory=list)
    impact_snapshot: List[Dict[str, Any]] = Field(default_factory=list)
    causal_snapshot: List[Dict[str, Any]] = Field(default_factory=list)
    review_snapshot: List[Dict[str, Any]] = Field(default_factory=list)
    source_versions: Dict[str, str] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now_iso)
    content_hash: str = ""
    schema_version: str = "P37_V1"
