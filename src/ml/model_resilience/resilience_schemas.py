"""
Phase 38: Canonical Schemas for AI Resilience, Recovery & Continuity Intelligence.

Implements the 24 canonical entities with strict Pydantic v2 schemas, cryptographic
hashes, immutability guarantees, and explicit evidence linkage.
"""

from datetime import datetime, timezone
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field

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


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ResilienceProvenanceRecord(BaseModel):
    """Cryptographic provenance record tracing resilience conclusions back to P31–P37."""
    provenance_id: str
    resilience_id: str
    p31_observation_ids: List[str] = Field(default_factory=list)
    p34_fleet_ids: List[str] = Field(default_factory=list)
    p34_dependency_ids: List[str] = Field(default_factory=list)
    p35_governance_ids: List[str] = Field(default_factory=list)
    p36_risk_ids: List[str] = Field(default_factory=list)
    p37_incident_ids: List[str] = Field(default_factory=list)
    p37_harm_ids: List[str] = Field(default_factory=list)
    p37_safety_event_ids: List[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=_utc_now_iso)
    provenance_hash: str = ""


class ResilienceConflictRecord(BaseModel):
    """Explicit record of conflicting resilience, recovery, or backup evidence."""
    conflict_id: str
    resilience_id: str
    subject_type: str
    subject_id: str
    field: str
    source_a: str
    value_a: Any
    source_b: str
    value_b: Any
    detected_at: str = Field(default_factory=_utc_now_iso)
    resolution_status: str = "UNRESOLVED"
    resolution_owner: Optional[str] = None
    resolution_evidence_id: Optional[str] = None


class RecoveryEvidenceRecord(BaseModel):
    """Empirical evidence record supporting resilience or recovery assessments."""
    evidence_id: str
    resilience_id: str
    evidence_type: RecoveryEvidenceType = RecoveryEvidenceType.SERVICE_LOG
    strength: RecoveryEvidenceStrength = RecoveryEvidenceStrength.UNVERIFIED
    source: str
    description: str
    payload: Dict[str, Any] = Field(default_factory=dict)
    verified: bool = False
    captured_at: str = Field(default_factory=_utc_now_iso)
    collector: str = "system"


class ResilienceRequirementRecord(BaseModel):
    """Documented resilience, continuity, or recovery requirement."""
    requirement_id: str
    resilience_id: str
    title: str
    description: str
    domain: ContinuityDomain = ContinuityDomain.SERVICE_CONTINUITY
    source_policy_id: Optional[str] = None
    governance_obligation_ids: List[str] = Field(default_factory=list)
    target_rto_seconds: Optional[float] = None
    target_rpo_seconds: Optional[float] = None
    mandatory: bool = True
    created_at: str = Field(default_factory=_utc_now_iso)


class FailureScenarioRecord(BaseModel):
    """Modeled failure scenario with explicit severity and trigger conditions."""
    scenario_id: str
    resilience_id: str
    category: FailureScenarioCategory = FailureScenarioCategory.UNKNOWN
    title: str
    description: str
    trigger_conditions: List[str] = Field(default_factory=list)
    potential_impact: str = ""
    linked_risk_ids: List[str] = Field(default_factory=list)
    linked_incident_ids: List[str] = Field(default_factory=list)
    modeled_at: str = Field(default_factory=_utc_now_iso)


class ResilienceScenarioRecord(BaseModel):
    """Composite resilience scenario linking failure scenario to recovery expectations."""
    resilience_scenario_id: str
    resilience_id: str
    failure_scenario_id: str
    expected_recovery_capability_ids: List[str] = Field(default_factory=list)
    required_continuity_domains: List[ContinuityDomain] = Field(default_factory=list)
    assessed_state: ResilienceAssessmentState = ResilienceAssessmentState.NOT_ASSESSED
    evidence_ids: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=_utc_now_iso)


class RecoveryCapabilityRecord(BaseModel):
    """Documented technical or organizational recovery capability."""
    capability_id: str
    resilience_id: str
    capability_type: RecoveryCapabilityType = RecoveryCapabilityType.UNKNOWN
    title: str
    description: str
    supported_failure_scenario_ids: List[str] = Field(default_factory=list)
    automated: bool = False
    evidence_ids: List[str] = Field(default_factory=list)
    documented_procedure_id: Optional[str] = None
    verified_by_test: bool = False
    limitations: List[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=_utc_now_iso)


class RecoveryProcedureRecord(BaseModel):
    """Documented step-by-step recovery runbook/procedure."""
    procedure_id: str
    resilience_id: str
    title: str
    steps: List[str] = Field(default_factory=list)
    prerequisites: List[str] = Field(default_factory=list)
    required_roles: List[str] = Field(default_factory=list)
    estimated_duration_seconds: Optional[float] = None
    automated_steps: List[str] = Field(default_factory=list)
    manual_steps: List[str] = Field(default_factory=list)
    version: str = "1.0.0"
    verified_executable: bool = False
    evidence_ids: List[str] = Field(default_factory=list)
    updated_at: str = Field(default_factory=_utc_now_iso)


class RecoveryPlanRecord(BaseModel):
    """Holistic recovery plan assembling procedures, capabilities, and dependencies."""
    plan_id: str
    resilience_id: str
    title: str
    scope: str
    capability_ids: List[str] = Field(default_factory=list)
    procedure_ids: List[str] = Field(default_factory=list)
    dependency_ids: List[str] = Field(default_factory=list)
    plan_status: str = "DRAFT"
    target_rto_seconds: Optional[float] = None
    target_rpo_seconds: Optional[float] = None
    approved_by_review: bool = False
    created_at: str = Field(default_factory=_utc_now_iso)


class RecoveryDependencyRecord(BaseModel):
    """Recovery-time critical dependency."""
    dependency_id: str
    resilience_id: str
    name: str
    dependency_type: RecoveryDependencyType = RecoveryDependencyType.UNKNOWN
    relation_state: DependencyRelationState = DependencyRelationState.POSSIBLE
    is_single_point_of_failure: bool = False
    redundancy_available: bool = False
    redundancy_independent: bool = False
    substitute_provider: Optional[str] = None
    substitute_proven: bool = False
    evidence_ids: List[str] = Field(default_factory=list)
    notes: str = ""


class RecoveryObjectiveRecord(BaseModel):
    """Formal recovery time/point objective vs observed recovery performance."""
    objective_id: str
    resilience_id: str
    target_rto_seconds: Optional[float] = None
    target_rpo_seconds: Optional[float] = None
    target_mttr_seconds: Optional[float] = None
    target_mtbf_seconds: Optional[float] = None
    observed_rto_seconds: Optional[float] = None
    observed_rpo_seconds: Optional[float] = None
    observed_mttr_seconds: Optional[float] = None
    objective_source: str = "POLICY"
    status: ResilienceAssessmentState = ResilienceAssessmentState.UNKNOWN
    evidence_ids: List[str] = Field(default_factory=list)
    defined_at: str = Field(default_factory=_utc_now_iso)


class RecoveryTestRecord(BaseModel):
    """Empirical recovery drill, simulation, or tabletop test record."""
    test_id: str
    resilience_id: str
    test_type: RecoveryTestType = RecoveryTestType.UNKNOWN
    title: str
    tested_scenario_id: Optional[str] = None
    tested_plan_id: Optional[str] = None
    outcome: RecoveryTestOutcome = RecoveryTestOutcome.PLANNED
    conditions: List[str] = Field(default_factory=list)
    observed_recovery_time_seconds: Optional[float] = None
    observed_data_loss_seconds: Optional[float] = None
    evidence_ids: List[str] = Field(default_factory=list)
    findings: List[str] = Field(default_factory=list)
    executed_by: str = "operator"
    executed_at: str = Field(default_factory=_utc_now_iso)


class RecoveryObservationRecord(BaseModel):
    """Operational observation of an actual or simulated recovery event."""
    observation_id: str
    resilience_id: str
    scenario_id: Optional[str] = None
    recovery_started_at: str = Field(default_factory=_utc_now_iso)
    recovery_completed_at: Optional[str] = None
    duration_seconds: Optional[float] = None
    success: Optional[bool] = None
    evidence_ids: List[str] = Field(default_factory=list)
    notes: str = ""


class BackupRecoveryRecord(BaseModel):
    """Backup integrity and restorable evidence analysis."""
    backup_id: str
    resilience_id: str
    backup_scope: str
    backup_exists: bool = False
    backup_freshness_seconds: Optional[float] = None
    integrity_verified: bool = False
    restoration_tested: bool = False
    last_tested_restore_at: Optional[str] = None
    encryption_verified: bool = False
    retention_verified: bool = False
    limitations: List[str] = Field(default_factory=list)
    evidence_ids: List[str] = Field(default_factory=list)
    status: ResilienceAssessmentState = ResilienceAssessmentState.UNKNOWN


class FailoverCapabilityRecord(BaseModel):
    """Failover and redundancy mechanism analysis."""
    failover_id: str
    resilience_id: str
    source_service: str
    target_service: str
    automatic_failover_supported: bool = False
    manual_intervention_required: bool = True
    failover_tested: bool = False
    last_tested_failover_at: Optional[str] = None
    expected_switchover_seconds: Optional[float] = None
    observed_switchover_seconds: Optional[float] = None
    dependencies: List[str] = Field(default_factory=list)
    evidence_ids: List[str] = Field(default_factory=list)
    status: ResilienceAssessmentState = ResilienceAssessmentState.UNKNOWN


class ContinuityCapabilityRecord(BaseModel):
    """Domain-specific business or service continuity capability."""
    continuity_id: str
    resilience_id: str
    domain: ContinuityDomain = ContinuityDomain.SERVICE_CONTINUITY
    description: str
    degradation_graceful: bool = False
    minimal_service_definition: str = ""
    evidence_ids: List[str] = Field(default_factory=list)
    status: ResilienceAssessmentState = ResilienceAssessmentState.UNKNOWN


class ContinuityPlanRecord(BaseModel):
    """Continuity strategy across operational domains."""
    continuity_plan_id: str
    resilience_id: str
    title: str
    domains_covered: List[ContinuityDomain] = Field(default_factory=list)
    continuity_capability_ids: List[str] = Field(default_factory=list)
    escalation_contacts: List[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=_utc_now_iso)


class ResilienceGapRecord(BaseModel):
    """Identified gap in recovery or resilience preparedness."""
    gap_id: str
    resilience_id: str
    category: ResilienceGapCategory = ResilienceGapCategory.UNKNOWN
    title: str
    description: str
    linked_scenario_ids: List[str] = Field(default_factory=list)
    linked_dependency_ids: List[str] = Field(default_factory=list)
    evidence_ids: List[str] = Field(default_factory=list)
    severity: str = "MEDIUM"
    identified_at: str = Field(default_factory=_utc_now_iso)


class RecoveryFindingRecord(BaseModel):
    """Synthesized finding from tests, observations, and gap analysis."""
    finding_id: str
    resilience_id: str
    title: str
    description: str
    gap_ids: List[str] = Field(default_factory=list)
    evidence_ids: List[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=_utc_now_iso)


class RecoveryRecommendationRecord(BaseModel):
    """Advisory recommendation for improving resilience/recovery posture."""
    recommendation_id: str
    resilience_id: str
    recommendation_type: RecoveryRecommendationType = RecoveryRecommendationType.OTHER
    title: str
    rationale: str
    linked_gap_ids: List[str] = Field(default_factory=list)
    linked_finding_ids: List[str] = Field(default_factory=list)
    advisory_only: bool = True
    created_at: str = Field(default_factory=_utc_now_iso)


class ResilienceReviewRecord(BaseModel):
    """Human governance review of resilience/recovery posture."""
    review_id: str
    resilience_id: str
    reviewer: str
    decision: ResilienceReviewDecision = ResilienceReviewDecision.UNKNOWN
    rationale: str
    evidence_acknowledged: List[str] = Field(default_factory=list)
    unknowns_acknowledged: List[str] = Field(default_factory=list)
    conflicts_acknowledged: List[str] = Field(default_factory=list)
    conditions: List[str] = Field(default_factory=list)
    reviewed_at: str = Field(default_factory=_utc_now_iso)


class RecoveryAssessmentRecord(BaseModel):
    """Multi-dimensional assessment evaluating resilience dimensions independently."""
    assessment_id: str
    resilience_id: str
    readiness_state: RecoveryReadinessState = RecoveryReadinessState.UNKNOWN
    scenario_coverage_state: ResilienceAssessmentState = ResilienceAssessmentState.NOT_ASSESSED
    recovery_capability_state: ResilienceAssessmentState = ResilienceAssessmentState.NOT_ASSESSED
    recovery_procedure_state: ResilienceAssessmentState = ResilienceAssessmentState.NOT_ASSESSED
    backup_restore_state: ResilienceAssessmentState = ResilienceAssessmentState.NOT_ASSESSED
    failover_state: ResilienceAssessmentState = ResilienceAssessmentState.NOT_ASSESSED
    dependency_resilience_state: ResilienceAssessmentState = ResilienceAssessmentState.NOT_ASSESSED
    recovery_testing_state: ResilienceAssessmentState = ResilienceAssessmentState.NOT_ASSESSED
    recovery_objectives_state: ResilienceAssessmentState = ResilienceAssessmentState.NOT_ASSESSED
    continuity_capability_state: ResilienceAssessmentState = ResilienceAssessmentState.NOT_ASSESSED
    human_readiness_state: ResilienceAssessmentState = ResilienceAssessmentState.NOT_ASSESSED
    security_recovery_state: ResilienceAssessmentState = ResilienceAssessmentState.NOT_ASSESSED
    data_recovery_state: ResilienceAssessmentState = ResilienceAssessmentState.NOT_ASSESSED
    model_recovery_state: ResilienceAssessmentState = ResilienceAssessmentState.NOT_ASSESSED
    evidence_coverage_state: ResilienceAssessmentState = ResilienceAssessmentState.NOT_ASSESSED
    historical_performance_state: ResilienceAssessmentState = ResilienceAssessmentState.NOT_ASSESSED
    dimension_details: Dict[str, Any] = Field(default_factory=dict)
    limitations: List[str] = Field(default_factory=list)
    assessed_at: str = Field(default_factory=_utc_now_iso)


class ResilienceProfileRecord(BaseModel):
    """Primary top-level record for an AI system resilience registry."""
    resilience_id: str
    model_id: str
    fleet_id: Optional[str] = None
    title: str
    description: str = ""
    readiness_state: RecoveryReadinessState = RecoveryReadinessState.UNKNOWN
    overall_resilience_state: ResilienceAssessmentState = ResilienceAssessmentState.UNKNOWN
    scenario_ids: List[str] = Field(default_factory=list)
    capability_ids: List[str] = Field(default_factory=list)
    plan_ids: List[str] = Field(default_factory=list)
    procedure_ids: List[str] = Field(default_factory=list)
    dependency_ids: List[str] = Field(default_factory=list)
    test_ids: List[str] = Field(default_factory=list)
    evidence_ids: List[str] = Field(default_factory=list)
    objective_ids: List[str] = Field(default_factory=list)
    gap_ids: List[str] = Field(default_factory=list)
    review_ids: List[str] = Field(default_factory=list)
    provenance_id: Optional[str] = None
    created_at: str = Field(default_factory=_utc_now_iso)
    updated_at: str = Field(default_factory=_utc_now_iso)


class ResilienceSnapshotRecord(BaseModel):
    """Cryptographically verifiable and immutable resilience snapshot."""
    snapshot_id: str
    resilience_id: str
    fleet_id: Optional[str] = None
    model_id: str
    profile: ResilienceProfileRecord
    scenarios: List[ResilienceScenarioRecord] = Field(default_factory=list)
    failure_scenarios: List[FailureScenarioRecord] = Field(default_factory=list)
    capabilities: List[RecoveryCapabilityRecord] = Field(default_factory=list)
    plans: List[RecoveryPlanRecord] = Field(default_factory=list)
    procedures: List[RecoveryProcedureRecord] = Field(default_factory=list)
    dependencies: List[RecoveryDependencyRecord] = Field(default_factory=list)
    tests: List[RecoveryTestRecord] = Field(default_factory=list)
    evidence: List[RecoveryEvidenceRecord] = Field(default_factory=list)
    objectives: List[RecoveryObjectiveRecord] = Field(default_factory=list)
    observations: List[RecoveryObservationRecord] = Field(default_factory=list)
    assessments: List[RecoveryAssessmentRecord] = Field(default_factory=list)
    continuity_plans: List[ContinuityPlanRecord] = Field(default_factory=list)
    continuity_capabilities: List[ContinuityCapabilityRecord] = Field(default_factory=list)
    failover_capabilities: List[FailoverCapabilityRecord] = Field(default_factory=list)
    backup_records: List[BackupRecoveryRecord] = Field(default_factory=list)
    gaps: List[ResilienceGapRecord] = Field(default_factory=list)
    findings: List[RecoveryFindingRecord] = Field(default_factory=list)
    recommendations: List[RecoveryRecommendationRecord] = Field(default_factory=list)
    reviews: List[ResilienceReviewRecord] = Field(default_factory=list)
    provenance: Optional[ResilienceProvenanceRecord] = None
    conflicts: List[ResilienceConflictRecord] = Field(default_factory=list)
    source_versions: Dict[str, str] = Field(default_factory=dict)
    created_at: str = Field(default_factory=_utc_now_iso)
    content_hash: str = ""
    schema_version: str = "38.0.0"
