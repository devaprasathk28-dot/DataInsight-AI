"""Phase 35: AI Governance, Compliance & Audit Intelligence Data Schemas.

Pydantic schemas for governance requirements, controls, assessments, compliance obligations,
evidence records, audit findings, human reviews, audit packages, policies, snapshots,
provenance, conflicts, and multidimensional coverage metrics.
"""

from typing import Dict, List, Optional, Any
from datetime import datetime, timezone
from pydantic import BaseModel, Field
import uuid

from src.ml.governance.governance_enums import (
    GovernanceStatus,
    RequirementCategory,
    RequirementScope,
    RequirementApplicability,
    ControlType,
    ControlImplementationStatus,
    ControlVerificationStatus,
    AssessmentStatus,
    ObligationApplicability,
    ObligationAssessmentStatus,
    EvidenceType,
    EvidenceStrength,
    EvidenceFreshness,
    FindingCategory,
    FindingSeverity,
    FindingStatus,
    ConflictResolutionStatus,
    ReviewDecision,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class GovernanceEvidenceRecord(BaseModel):
    """First-class evidence record supporting a control or requirement assessment."""
    evidence_id: str = Field(default_factory=lambda: f"evi-{uuid.uuid4().hex[:8]}")
    subject_id: str
    source: str
    source_type: EvidenceType = EvidenceType.UNKNOWN
    source_reference: Optional[str] = None
    observed_value: Any = None
    normalized_value: Optional[str] = None
    retrieved_at: str = Field(default_factory=_utc_now)
    effective_at: Optional[str] = None
    expiration_at: Optional[str] = None
    verification_method: Optional[str] = None
    strength: EvidenceStrength = EvidenceStrength.UNKNOWN
    freshness: EvidenceFreshness = EvidenceFreshness.UNKNOWN
    provenance: Dict[str, Any] = Field(default_factory=dict)
    notes: Optional[str] = None


class GovernanceRequirementRecord(BaseModel):
    """Explicit governance, compliance, or accountability requirement."""
    requirement_id: str = Field(default_factory=lambda: f"req-{uuid.uuid4().hex[:8]}")
    requirement_name: str
    description: str
    category: RequirementCategory = RequirementCategory.UNKNOWN
    scope: RequirementScope = RequirementScope.MODEL_SPECIFIC
    applicability: RequirementApplicability = RequirementApplicability.UNKNOWN
    mandatory: bool = True
    source: str = "ORGANIZATIONAL_POLICY"
    source_reference: Optional[str] = None
    version: str = "1.0.0"
    effective_from: Optional[str] = None
    effective_until: Optional[str] = None
    jurisdiction: Optional[str] = None
    business_context: Optional[str] = None
    required_evidence_types: List[EvidenceType] = Field(default_factory=list)
    required_controls: List[str] = Field(default_factory=list)
    owner: Optional[str] = None
    status: GovernanceStatus = GovernanceStatus.ACTIVE
    evidence_ids: List[str] = Field(default_factory=list)
    provenance: Dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=_utc_now)
    updated_at: str = Field(default_factory=_utc_now)


class GovernanceControlRecord(BaseModel):
    """Concrete control satisfying or contributing to a governance requirement."""
    control_id: str = Field(default_factory=lambda: f"ctrl-{uuid.uuid4().hex[:8]}")
    control_name: str
    description: str
    requirement_id: Optional[str] = None
    control_type: ControlType = ControlType.TECHNICAL
    implementation_status: ControlImplementationStatus = ControlImplementationStatus.UNKNOWN
    owner: Optional[str] = None
    scope: RequirementScope = RequirementScope.MODEL_SPECIFIC
    is_shared: bool = False
    applicable_model_ids: List[str] = Field(default_factory=list)
    evidence_ids: List[str] = Field(default_factory=list)
    verification_status: ControlVerificationStatus = ControlVerificationStatus.UNKNOWN
    last_verified_at: Optional[str] = None
    next_review_at: Optional[str] = None
    source: Optional[str] = None
    provenance: Dict[str, Any] = Field(default_factory=dict)
    conflicts: List[str] = Field(default_factory=list)


class GovernanceAssessmentRecord(BaseModel):
    """Evidence-backed assessment of a subject against a requirement or control."""
    assessment_id: str = Field(default_factory=lambda: f"asmt-{uuid.uuid4().hex[:8]}")
    subject_id: str
    requirement_id: str
    control_id: Optional[str] = None
    status: AssessmentStatus = AssessmentStatus.UNKNOWN
    evidence_ids: List[str] = Field(default_factory=list)
    rationales: List[str] = Field(default_factory=list)
    assessed_by: str = "GOVERNANCE_ENGINE"
    assessed_at: str = Field(default_factory=_utc_now)
    conflicts_detected: bool = False
    provenance: Dict[str, Any] = Field(default_factory=dict)


class ComplianceObligationRecord(BaseModel):
    """Compliance or regulatory obligation intelligence (never an automated legal opinion)."""
    obligation_id: str = Field(default_factory=lambda: f"oblg-{uuid.uuid4().hex[:8]}")
    name: str
    description: str
    source: str
    source_reference: Optional[str] = None
    jurisdiction: Optional[str] = None
    version: str = "1.0.0"
    effective_date: Optional[str] = None
    applicable_scope: RequirementScope = RequirementScope.ORGANIZATIONAL
    applicability_status: ObligationApplicability = ObligationApplicability.UNKNOWN
    required_controls: List[str] = Field(default_factory=list)
    required_evidence: List[str] = Field(default_factory=list)
    assessment_status: ObligationAssessmentStatus = ObligationAssessmentStatus.UNKNOWN
    evidence_ids: List[str] = Field(default_factory=list)
    conflicts: List[str] = Field(default_factory=list)
    provenance: Dict[str, Any] = Field(default_factory=dict)


class AuditFindingRecord(BaseModel):
    """Advisory finding highlighting a governance gap, conflict, or stale evidence."""
    finding_id: str = Field(default_factory=lambda: f"fnd-{uuid.uuid4().hex[:8]}")
    subject_id: str
    finding_category: FindingCategory = FindingCategory.UNKNOWN
    severity: FindingSeverity = FindingSeverity.MEDIUM
    title: str
    description: str
    requirement_id: Optional[str] = None
    control_id: Optional[str] = None
    evidence_ids: List[str] = Field(default_factory=list)
    status: FindingStatus = FindingStatus.OPEN
    recommended_review_action: str = "HUMAN_GOVERNANCE_REVIEW_REQUIRED"
    identified_at: str = Field(default_factory=_utc_now)
    acknowledged_by: Optional[str] = None
    acknowledged_at: Optional[str] = None
    mitigation_plan: Optional[str] = None
    provenance: Dict[str, Any] = Field(default_factory=dict)


class GovernanceReviewRecord(BaseModel):
    """Explicit human governance reviewer decision and attested rationale."""
    review_id: str = Field(default_factory=lambda: f"rev-{uuid.uuid4().hex[:8]}")
    subject_id: str
    review_type: str = "PERIODIC_GOVERNANCE_REVIEW"
    reviewer: str
    reviewer_role: str = "GOVERNANCE_OFFICER"
    reviewed_at: str = Field(default_factory=_utc_now)
    decision: ReviewDecision = ReviewDecision.UNKNOWN
    reason: str
    evidence_acknowledged: List[str] = Field(default_factory=list)
    unknowns_acknowledged: List[str] = Field(default_factory=list)
    conflicts_acknowledged: List[str] = Field(default_factory=list)
    conditions: List[str] = Field(default_factory=list)
    follow_up_required: bool = False
    next_review_due: Optional[str] = None
    provenance: Dict[str, Any] = Field(default_factory=dict)


class GovernanceConflictRecord(BaseModel):
    """Contradictory governance evidence or claims preserved without silent resolution."""
    conflict_id: str = Field(default_factory=lambda: f"cnf-{uuid.uuid4().hex[:8]}")
    subject_id: str
    field_name: str
    source_a: str
    value_a: Any
    source_b: str
    value_b: Any
    detected_at: str = Field(default_factory=_utc_now)
    resolution_status: ConflictResolutionStatus = ConflictResolutionStatus.UNRESOLVED
    resolution_owner: Optional[str] = None
    resolution_evidence: Optional[str] = None
    resolution_notes: Optional[str] = None


class GovernancePolicyRecord(BaseModel):
    """Explicit organization governance policy specifying applicability and freshness rules."""
    policy_id: str = Field(default_factory=lambda: f"pol-{uuid.uuid4().hex[:8]}")
    policy_name: str
    version: str = "1.0.0"
    effective_from: Optional[str] = None
    effective_until: Optional[str] = None
    freshness_max_days: Optional[int] = None
    require_confirmed_owner: bool = True
    require_validation_signoff: bool = True
    require_monitoring_coverage: bool = True
    require_change_auditability: bool = True
    require_human_oversight: bool = True
    custom_rules: Dict[str, Any] = Field(default_factory=dict)


class GovernanceProvenanceRecord(BaseModel):
    """Lineage tracking tracing derived governance assessments back to upstream records."""
    provenance_id: str = Field(default_factory=lambda: f"prv-{uuid.uuid4().hex[:8]}")
    subject_id: str
    upstream_phase: str  # e.g., 'P30', 'P31', 'P32', 'P33', 'P34'
    upstream_reference_id: str
    transformation_applied: str
    derived_at: str = Field(default_factory=_utc_now)
    engine_version: str = "1.0.0"
    policy_version: Optional[str] = None


class GovernanceCoverageRecord(BaseModel):
    """Independent multidimensional governance coverage indicators without composite score."""
    subject_id: str
    requirement_coverage: Dict[str, int] = Field(default_factory=dict)
    control_coverage: Dict[str, int] = Field(default_factory=dict)
    evidence_coverage: Dict[str, int] = Field(default_factory=dict)
    ownership_coverage: Dict[str, int] = Field(default_factory=dict)
    documentation_coverage: Dict[str, int] = Field(default_factory=dict)
    approval_coverage: Dict[str, int] = Field(default_factory=dict)
    validation_coverage: Dict[str, int] = Field(default_factory=dict)
    monitoring_coverage: Dict[str, int] = Field(default_factory=dict)
    incident_coverage: Dict[str, int] = Field(default_factory=dict)
    change_coverage: Dict[str, int] = Field(default_factory=dict)
    security_coverage: Dict[str, int] = Field(default_factory=dict)
    privacy_coverage: Dict[str, int] = Field(default_factory=dict)
    auditability_coverage: Dict[str, int] = Field(default_factory=dict)
    human_oversight_coverage: Dict[str, int] = Field(default_factory=dict)
    evaluated_at: str = Field(default_factory=_utc_now)


class AuditPackageRecord(BaseModel):
    """Reproducible, evidence-linked governance audit package."""
    audit_package_id: str = Field(default_factory=lambda: f"pkg-{uuid.uuid4().hex[:8]}")
    package_name: str
    scope: RequirementScope = RequirementScope.MODEL_SPECIFIC
    subject_ids: List[str] = Field(default_factory=list)
    fleet_id: Optional[str] = None
    requirements: List[GovernanceRequirementRecord] = Field(default_factory=list)
    controls: List[GovernanceControlRecord] = Field(default_factory=list)
    assessments: List[GovernanceAssessmentRecord] = Field(default_factory=list)
    findings: List[AuditFindingRecord] = Field(default_factory=list)
    evidence_records: List[GovernanceEvidenceRecord] = Field(default_factory=list)
    conflicts: List[GovernanceConflictRecord] = Field(default_factory=list)
    human_reviews: List[GovernanceReviewRecord] = Field(default_factory=list)
    coverage: Optional[GovernanceCoverageRecord] = None
    source_versions: Dict[str, str] = Field(default_factory=dict)
    generated_at: str = Field(default_factory=_utc_now)
    snapshot_id: Optional[str] = None
    digest_sha256: Optional[str] = None
    provenance: Dict[str, Any] = Field(default_factory=dict)


class GovernanceSnapshotRecord(BaseModel):
    """Immutable content-hashed governance snapshot."""
    snapshot_id: str = Field(default_factory=lambda: f"snap-{uuid.uuid4().hex[:8]}")
    governance_id: str
    requirement_registry_version: str = "1.0.0"
    control_registry_version: str = "1.0.0"
    evidence_snapshot: List[Dict[str, Any]] = Field(default_factory=list)
    assessment_snapshot: List[Dict[str, Any]] = Field(default_factory=list)
    finding_snapshot: List[Dict[str, Any]] = Field(default_factory=list)
    review_snapshot: List[Dict[str, Any]] = Field(default_factory=list)
    source_versions: Dict[str, str] = Field(default_factory=dict)
    created_at: str = Field(default_factory=_utc_now)
    content_hash: str
    schema_version: str = "1.0.0"


class GovernanceRegistryRecord(BaseModel):
    """Root container record for model-level or fleet-level governance."""
    governance_id: str = Field(default_factory=lambda: f"gov-{uuid.uuid4().hex[:8]}")
    governance_name: str
    description: Optional[str] = None
    scope: RequirementScope = RequirementScope.MODEL_SPECIFIC
    model_id: Optional[str] = None
    fleet_id: Optional[str] = None
    policy: GovernancePolicyRecord = Field(default_factory=lambda: GovernancePolicyRecord(policy_name="Standard AI Governance Policy"))
    requirements: List[GovernanceRequirementRecord] = Field(default_factory=list)
    controls: List[GovernanceControlRecord] = Field(default_factory=list)
    evidence_records: List[GovernanceEvidenceRecord] = Field(default_factory=list)
    assessments: List[GovernanceAssessmentRecord] = Field(default_factory=list)
    obligations: List[ComplianceObligationRecord] = Field(default_factory=list)
    findings: List[AuditFindingRecord] = Field(default_factory=list)
    reviews: List[GovernanceReviewRecord] = Field(default_factory=list)
    conflicts: List[GovernanceConflictRecord] = Field(default_factory=list)
    status: GovernanceStatus = GovernanceStatus.ACTIVE
    created_at: str = Field(default_factory=_utc_now)
    updated_at: str = Field(default_factory=_utc_now)
