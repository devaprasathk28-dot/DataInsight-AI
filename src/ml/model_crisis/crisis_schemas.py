"""Phase 39: AI Crisis, Continuity & Decision Intelligence - Core Canonical Schemas."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from src.ml.model_crisis.crisis_enums import (
    CrisisState,
    CrisisAssessmentStatus,
    CrisisPostureState,
    CrisisType,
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


class CrisisProvenanceRecord(BaseModel):
    """Cryptographic provenance trail linking upstream P31-P38 to P39 decisions."""
    provenance_id: str
    crisis_id: str
    upstream_p31_observation_ids: List[str] = Field(default_factory=list)
    upstream_p34_fleet_ids: List[str] = Field(default_factory=list)
    upstream_p35_governance_ids: List[str] = Field(default_factory=list)
    upstream_p36_risk_ids: List[str] = Field(default_factory=list)
    upstream_p37_incident_ids: List[str] = Field(default_factory=list)
    upstream_p38_resilience_ids: List[str] = Field(default_factory=list)
    evidence_hashes: List[str] = Field(default_factory=list)
    content_hash: str
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class CrisisConflictRecord(BaseModel):
    """Explicit contradictory findings representation."""
    conflict_id: str
    crisis_id: str
    topic: str
    evidence_a_id: str
    evidence_a_summary: str
    evidence_b_id: str
    evidence_b_summary: str
    conflict_type: str
    resolution_status: str = "UNRESOLVED"
    notes: Optional[str] = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class CrisisSignalRecord(BaseModel):
    """Observed early warning signal or alert indicator."""
    signal_id: str
    crisis_id: str
    signal_type: str
    source_system: str
    description: str
    severity_indicator: str
    raw_payload: Dict[str, Any] = Field(default_factory=dict)
    detected_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class CrisisAssessmentRecord(BaseModel):
    """Evidence-driven crisis assessment evaluation."""
    assessment_id: str
    crisis_id: str
    assessment_status: CrisisAssessmentStatus
    supporting_evidence_ids: List[str] = Field(default_factory=list)
    contradictory_evidence_ids: List[str] = Field(default_factory=list)
    unknown_factors: List[str] = Field(default_factory=list)
    alternative_explanations: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    posture_dimensions: Dict[str, CrisisPostureState] = Field(default_factory=dict)
    assessor: str
    rationale: str
    assessed_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class CrisisContextRecord(BaseModel):
    """Operational, environmental, and business context at crisis time."""
    context_id: str
    crisis_id: str
    environment: str  # e.g., production, staging
    geography: str
    business_unit: str
    active_deployments: List[str] = Field(default_factory=list)
    operating_conditions: Dict[str, Any] = Field(default_factory=dict)
    known_external_factors: List[str] = Field(default_factory=list)
    captured_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class CrisisScopeRecord(BaseModel):
    """Boundary and scope analysis."""
    scope_id: str
    crisis_id: str
    scope_type: ScopeType
    scope_identifier: str
    scope_state: ScopeState
    evidence_ids: List[str] = Field(default_factory=list)
    description: str
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class CrisisAffectedAssetRecord(BaseModel):
    """Specific technical or business asset potentially or confirmed affected."""
    asset_record_id: str
    crisis_id: str
    asset_type: AssetType
    asset_identifier: str
    relationship: ImpactRelationship
    evidence_ids: List[str] = Field(default_factory=list)
    impact_summary: str
    discovered_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class CrisisAffectedPartyRecord(BaseModel):
    """Evidence-backed human or organizational group affected."""
    party_record_id: str
    crisis_id: str
    party_category: PartyCategory
    party_identifier: str
    relationship: ImpactRelationship
    evidence_ids: List[str] = Field(default_factory=list)
    impact_description: str
    identified_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class CrisisImpactRecord(BaseModel):
    """Specific impact observation across standard impact domains."""
    impact_id: str
    crisis_id: str
    domain: ImpactDomain
    state: ImpactState
    magnitude: ImpactMagnitude
    description: str
    evidence_ids: List[str] = Field(default_factory=list)
    observed_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class CrisisScenarioRecord(BaseModel):
    """Modeled crisis evolution or hypothetical continuity scenario."""
    scenario_id: str
    crisis_id: str
    name: str
    state: ScenarioState
    description: str
    trigger_conditions: List[str] = Field(default_factory=list)
    potential_cascades: List[str] = Field(default_factory=list)
    associated_risk_ids: List[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class CrisisOptionRecord(BaseModel):
    """Candidate continuity or response option for human decision."""
    option_id: str
    crisis_id: str
    option_type: CrisisOptionType
    title: str
    description: str
    prerequisites: List[str] = Field(default_factory=list)
    target_asset_ids: List[str] = Field(default_factory=list)
    is_reversible: bool = True
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class CrisisOptionEvaluationRecord(BaseModel):
    """Multi-dimensional evaluation of a single option without composite scoring."""
    evaluation_id: str
    crisis_id: str
    option_id: str
    expected_benefits: List[str] = Field(default_factory=list)
    known_risks: List[str] = Field(default_factory=list)
    potential_harms: List[str] = Field(default_factory=list)
    resource_requirements: str
    reversibility_notes: str
    operational_impact: str
    continuity_impact: str
    safety_impact: str
    security_impact: str
    privacy_impact: str
    governance_constraints: List[str] = Field(default_factory=list)
    evidence_strength: EvidenceStrength
    uncertainty_level: str
    time_sensitivity: str
    evaluator: str
    evaluated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class CrisisTradeoffRecord(BaseModel):
    """Explicit trade-off between conflicting objectives."""
    tradeoff_id: str
    crisis_id: str
    tradeoff_type: TradeoffType
    option_a_id: str
    option_b_id: Optional[str] = None
    dimension_a: str
    dimension_b: str
    analysis: str
    resolution_notes: Optional[str] = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class CrisisDependencyRecord(BaseModel):
    """Technical or organizational dependency impacting crisis continuity."""
    dependency_id: str
    crisis_id: str
    name: str
    dependency_type: str
    criticality: str
    is_compromised: bool = False
    substitute_available: bool = False
    evidence_ids: List[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class CrisisConstraintRecord(BaseModel):
    """Hard or policy constraint governing response actions."""
    constraint_id: str
    crisis_id: str
    constraint_type: ConstraintType
    description: str
    enforcement_level: str  # MANDATORY, ADVISORY
    is_satisfied: bool = False
    evidence_ids: List[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class CrisisAssumptionRecord(BaseModel):
    """Explicitly tracked operational or technical assumption."""
    assumption_id: str
    crisis_id: str
    statement: str
    status: AssumptionStatus
    basis: str
    validation_evidence_ids: List[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class CrisisDecisionAuthorityRecord(BaseModel):
    """Human authority role and verification for making crisis decisions."""
    authority_id: str
    crisis_id: str
    authority_role: AuthorityRole
    name: str
    email: str
    status: AuthorityStatus
    jurisdiction: str
    delegated_by: Optional[str] = None
    verified_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class CrisisDecisionEvidenceRecord(BaseModel):
    """Evidence artifact attached specifically to a decision."""
    decision_evidence_id: str
    crisis_id: str
    decision_id: str
    evidence_type: DecisionEvidenceType
    source_id: str
    strength: EvidenceStrength
    summary: str
    attached_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class CrisisDecisionRecord(BaseModel):
    """Explicit human decision record."""
    decision_id: str
    crisis_id: str
    state: DecisionState
    selected_option_id: Optional[str] = None
    decision_authority_id: str
    rationale: str
    alternatives_considered: List[str] = Field(default_factory=list)
    conditions: List[str] = Field(default_factory=list)
    evidence_ids: List[str] = Field(default_factory=list)
    decision_timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class CrisisActionRecommendationRecord(BaseModel):
    """Advisory action recommendation generated for human review."""
    recommendation_id: str
    crisis_id: str
    recommendation_type: ActionRecommendationType
    title: str
    rationale: str
    suggested_authority: AuthorityRole
    prerequisites: List[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class CrisisActionExecutionRecord(BaseModel):
    """Separated record of real-world response action execution."""
    execution_id: str
    crisis_id: str
    decision_id: str
    action_name: str
    state: ExecutionState
    executor: str
    authorized_by: str
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    observed_result: Optional[str] = None
    limitations: List[str] = Field(default_factory=list)
    evidence_ids: List[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class CrisisTimelineRecord(BaseModel):
    """Immutable sequential timeline entry."""
    timeline_id: str
    crisis_id: str
    event_type: TimelineEventType
    summary: str
    details: Dict[str, Any] = Field(default_factory=dict)
    actor: str
    source_record_id: Optional[str] = None
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class CrisisReviewRecord(BaseModel):
    """Human governance review or escalation evaluation."""
    review_id: str
    crisis_id: str
    reviewer: str
    decision: ReviewDecision
    rationale: str
    conditions: List[str] = Field(default_factory=list)
    unknowns: List[str] = Field(default_factory=list)
    conflicts: List[str] = Field(default_factory=list)
    evidence_ids: List[str] = Field(default_factory=list)
    reviewed_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class CrisisClosureRecord(BaseModel):
    """Formal crisis closure verification."""
    closure_id: str
    crisis_id: str
    state: ClosureState
    closed_by: str
    rationale: str
    is_service_recovered: bool = False
    is_impact_stabilized: bool = False
    is_monitoring_continuing: bool = True
    post_crisis_action_items: List[str] = Field(default_factory=list)
    evidence_ids: List[str] = Field(default_factory=list)
    closed_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class CrisisRecord(BaseModel):
    """Canonical root crisis intelligence record."""
    crisis_id: str
    title: str
    crisis_type: CrisisType
    state: CrisisState
    description: str
    fleet_id: Optional[str] = None
    model_id: Optional[str] = None
    dataset_version_id: Optional[str] = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    schema_version: str = "39.0.0"


class CrisisSnapshotRecord(BaseModel):
    """Immutable reproducible snapshot of entire crisis intelligence state."""
    snapshot_id: str
    crisis_id: str
    fleet_id: Optional[str] = None
    crisis_record: CrisisRecord
    signals: List[CrisisSignalRecord] = Field(default_factory=list)
    assessments: List[CrisisAssessmentRecord] = Field(default_factory=list)
    context: Optional[CrisisContextRecord] = None
    scopes: List[CrisisScopeRecord] = Field(default_factory=list)
    affected_assets: List[CrisisAffectedAssetRecord] = Field(default_factory=list)
    affected_parties: List[CrisisAffectedPartyRecord] = Field(default_factory=list)
    impacts: List[CrisisImpactRecord] = Field(default_factory=list)
    scenarios: List[CrisisScenarioRecord] = Field(default_factory=list)
    options: List[CrisisOptionRecord] = Field(default_factory=list)
    option_evaluations: List[CrisisOptionEvaluationRecord] = Field(default_factory=list)
    tradeoffs: List[CrisisTradeoffRecord] = Field(default_factory=list)
    dependencies: List[CrisisDependencyRecord] = Field(default_factory=list)
    constraints: List[CrisisConstraintRecord] = Field(default_factory=list)
    assumptions: List[CrisisAssumptionRecord] = Field(default_factory=list)
    decisions: List[CrisisDecisionRecord] = Field(default_factory=list)
    decision_authorities: List[CrisisDecisionAuthorityRecord] = Field(default_factory=list)
    decision_evidences: List[CrisisDecisionEvidenceRecord] = Field(default_factory=list)
    recommendations: List[CrisisActionRecommendationRecord] = Field(default_factory=list)
    executions: List[CrisisActionExecutionRecord] = Field(default_factory=list)
    timeline: List[CrisisTimelineRecord] = Field(default_factory=list)
    reviews: List[CrisisReviewRecord] = Field(default_factory=list)
    closure: Optional[CrisisClosureRecord] = None
    conflicts: List[CrisisConflictRecord] = Field(default_factory=list)
    provenance: Optional[CrisisProvenanceRecord] = None
    content_hash: str
    schema_version: str = "39.0.0"
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
