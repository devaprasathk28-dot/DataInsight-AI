"""
Phase 24: Dataset Bundle & Compatibility Intelligence Schemas.
Defines canonical Pydantic v2 models and enums for multi-dataset bundle evaluation,
pairwise relationships, join key analysis, alignment dimensions, governance interactions,
and non-executing compatibility plans.
CRITICAL RULES:
- NO ranking or "best bundle" recommendations.
- NO single opaque composite score.
- Purely metadata and evidence driven; NO automated joins or transformations.
"""

from typing import List, Dict, Any, Optional
from enum import Enum
from datetime import datetime, timezone
from pydantic import BaseModel, Field, field_validator


# -----------------------------------------------------------------------------
# Enums
# -----------------------------------------------------------------------------

class BundleStatus(str, Enum):
    """Deterministic bundle compatibility status."""
    BUNDLE_COMPATIBLE = "BUNDLE_COMPATIBLE"
    BUNDLE_PARTIALLY_COMPATIBLE = "BUNDLE_PARTIALLY_COMPATIBLE"
    BUNDLE_INCOMPATIBLE = "BUNDLE_INCOMPATIBLE"
    BUNDLE_INSUFFICIENT_EVIDENCE = "BUNDLE_INSUFFICIENT_EVIDENCE"
    BUNDLE_CONDITIONAL = "BUNDLE_CONDITIONAL"


class BundleMemberRole(str, Enum):
    """Explicit or evidence-backed role of a candidate in the bundle."""
    PRIMARY = "PRIMARY"
    SUPPLEMENTARY = "SUPPLEMENTARY"
    REFERENCE = "REFERENCE"
    LABEL_SOURCE = "LABEL_SOURCE"
    FEATURE_SOURCE = "FEATURE_SOURCE"
    LOOKUP_SOURCE = "LOOKUP_SOURCE"
    TEMPORAL_SOURCE = "TEMPORAL_SOURCE"
    SPATIAL_SOURCE = "SPATIAL_SOURCE"
    UNKNOWN = "UNKNOWN"


class RelationshipType(str, Enum):
    """Semantic classification of pairwise candidate relationship."""
    JOINABLE = "JOINABLE"
    COMPLEMENTARY = "COMPLEMENTARY"
    OVERLAPPING = "OVERLAPPING"
    DUPLICATIVE = "DUPLICATIVE"
    REFERENCE_LOOKUP = "REFERENCE_LOOKUP"
    TEMPORALLY_ADJACENT = "TEMPORALLY_ADJACENT"
    SPATIALLY_ALIGNED = "SPATIALLY_ALIGNED"
    UNKNOWN = "UNKNOWN"


class JoinKeyMatchType(str, Enum):
    """Evidence strength for pairwise join keys."""
    EXACT_KEY_MATCH = "EXACT_KEY_MATCH"
    DOCUMENTED_RELATIONSHIP = "DOCUMENTED_RELATIONSHIP"
    SEMANTIC_KEY_MATCH = "SEMANTIC_KEY_MATCH"
    POSSIBLE_KEY = "POSSIBLE_KEY"
    NO_KEY = "NO_KEY"
    UNKNOWN = "UNKNOWN"


class JoinCardinality(str, Enum):
    """Expected cardinality of key matching."""
    ONE_TO_ONE = "ONE_TO_ONE"
    ONE_TO_MANY = "ONE_TO_MANY"
    MANY_TO_ONE = "MANY_TO_ONE"
    MANY_TO_MANY = "MANY_TO_MANY"
    UNKNOWN = "UNKNOWN"


class JoinRiskType(str, Enum):
    """Identified risks during join key evaluation."""
    DUPLICATE_KEY_RISK = "DUPLICATE_KEY_RISK"
    MANY_TO_MANY_RISK = "MANY_TO_MANY_RISK"
    MANY_TO_MANY_EXPLOSION = "MANY_TO_MANY_RISK"
    NULL_KEY_RISK = "NULL_KEY_RISK"
    TYPE_MISMATCH = "TYPE_MISMATCH"
    SEMANTIC_KEY_UNCERTAIN = "SEMANTIC_KEY_UNCERTAIN"
    TEMPORAL_MISMATCH = "TEMPORAL_MISMATCH"
    SPATIAL_MISMATCH = "SPATIAL_MISMATCH"
    GRANULARITY_MISMATCH = "GRANULARITY_MISMATCH"
    UNVERIFIED_RELATIONSHIP = "UNVERIFIED_RELATIONSHIP"


class EntityAlignmentStatus(str, Enum):
    """Semantic alignment of base observational entities."""
    ALIGNED = "ALIGNED"
    HIERARCHICALLY_COMPATIBLE = "HIERARCHICALLY_COMPATIBLE"
    GRANULARITY_MISMATCH = "GRANULARITY_MISMATCH"
    INCOMPATIBLE_ENTITIES = "INCOMPATIBLE_ENTITIES"
    UNKNOWN = "UNKNOWN"


class TemporalAlignmentStatus(str, Enum):
    """Alignment across time coverage windows."""
    EXACT_ALIGNMENT = "EXACT_ALIGNMENT"
    OVERLAPPING_PERIOD = "OVERLAPPING_PERIOD"
    PARTIAL_ALIGNMENT = "PARTIAL_ALIGNMENT"
    NON_OVERLAPPING = "NON_OVERLAPPING"
    UNKNOWN = "UNKNOWN"


class SpatialAlignmentStatus(str, Enum):
    """Alignment across spatial scopes and coordinate reference systems."""
    ALIGNED = "ALIGNED"
    OVERLAPPING_REGION = "OVERLAPPING_REGION"
    HIERARCHICAL_SPATIAL = "HIERARCHICAL_SPATIAL"
    CRS_MISMATCH = "CRS_MISMATCH"
    NON_OVERLAPPING = "NON_OVERLAPPING"
    UNKNOWN = "UNKNOWN"


class SchemaCompatibilityStatus(str, Enum):
    """Schema and representation compatibility."""
    COMPATIBLE = "COMPATIBLE"
    PARTIALLY_COMPATIBLE = "PARTIALLY_COMPATIBLE"
    CONFLICTING = "CONFLICTING"
    UNKNOWN = "UNKNOWN"


class GovernanceCompatibilityStatus(str, Enum):
    """Collective license and accessibility compatibility."""
    LICENSE_COMPATIBLE = "LICENSE_COMPATIBLE"
    LICENSE_RESTRICTION = "LICENSE_RESTRICTION"
    LICENSE_CONFLICT = "LICENSE_CONFLICT"
    LICENSE_UNKNOWN = "LICENSE_UNKNOWN"


class DuplicationStatus(str, Enum):
    """Potential record / entity duplication across datasets."""
    NO_DUPLICATION_EVIDENCE = "NO_DUPLICATION_EVIDENCE"
    POSSIBLE_DUPLICATION = "POSSIBLE_DUPLICATION"
    DOCUMENTED_DUPLICATION = "DOCUMENTED_DUPLICATION"
    UNKNOWN = "UNKNOWN"


class BundleEvaluationStatus(str, Enum):
    """Evaluation status for collective requirement satisfaction."""
    SATISFIED = "SATISFIED"
    PARTIALLY_SATISFIED = "PARTIALLY_SATISFIED"
    NOT_SATISFIED = "NOT_SATISFIED"
    UNKNOWN = "UNKNOWN"
    CONFLICTING = "CONFLICTING"
    NOT_APPLICABLE = "NOT_APPLICABLE"


# Aliases for compatibility
MemberRole = BundleMemberRole
BundleRole = BundleMemberRole
JoinRisk = JoinRiskType
LicenseCompatibilityStatus = GovernanceCompatibilityStatus


# -----------------------------------------------------------------------------
# Detailed Data Models
# -----------------------------------------------------------------------------

class BundleMember(BaseModel):
    """A verified candidate dataset participating in a bundle."""
    member_id: str
    candidate_id: str
    verification_id: str
    match_id: str
    dataset_name: str
    role: str = BundleMemberRole.UNKNOWN.value
    provider: str = "UNKNOWN"
    canonical_url: str = ""
    evidence_references: List[str] = Field(default_factory=list)

    @field_validator("role", mode="before")
    @classmethod
    def normalize_role(cls, v: Any) -> str:
        if isinstance(v, str):
            val_upper = v.upper().strip()
            if val_upper == "TARGET_SOURCE":
                return BundleMemberRole.LABEL_SOURCE.value
            valid_roles = {r.value for r in BundleMemberRole}
            if val_upper in valid_roles:
                return val_upper
        return BundleMemberRole.UNKNOWN.value


class JoinKeyEvaluation(BaseModel):
    """Granular evaluation of a potential join key pair."""
    source_column: str
    target_column: str
    match_type: str = JoinKeyMatchType.UNKNOWN.value
    source_datatype: Optional[str] = None
    target_datatype: Optional[str] = None
    datatypes_compatible: bool = False
    cardinality: str = JoinCardinality.UNKNOWN.value
    confidence: float = 1.0
    rationale: str = ""
    evidence_ids: List[str] = Field(default_factory=list)
    risks: List[str] = Field(default_factory=list)


class DatasetRelationship(BaseModel):
    """Pairwise relationship between two member candidates in the bundle graph."""
    relationship_id: str
    source_candidate_id: str
    target_candidate_id: str
    relationship_types: List[str] = Field(default_factory=list)
    join_keys: List[JoinKeyEvaluation] = Field(default_factory=list)
    entity_alignment: str = EntityAlignmentStatus.UNKNOWN.value
    temporal_alignment: str = TemporalAlignmentStatus.UNKNOWN.value
    spatial_alignment: str = SpatialAlignmentStatus.UNKNOWN.value
    relationship_status: str = "EVALUATED"
    risks: List[str] = Field(default_factory=list)
    conflicts: List[Dict[str, Any]] = Field(default_factory=list)
    evidence_ids: List[str] = Field(default_factory=list)
    explanation: str = ""


class BundleRequirementEvaluation(BaseModel):
    """Evaluates problem DRS requirements against the collective bundle."""
    evaluation_id: str
    requirement_key: str
    requirement_category: str
    requirement_value: Any = None
    evaluation_status: str = BundleEvaluationStatus.UNKNOWN.value
    is_blocking: bool = False
    satisfied_by_members: List[str] = Field(default_factory=list)
    confidence: float = 1.0
    rationale: str = ""
    evidence_ids: List[str] = Field(default_factory=list)
    unknown_reason: Optional[str] = None


class BundleCompatibilityPlan(BaseModel):
    """Descriptive blueprint of operations, normalizations, and risks. NOT EXECUTED."""
    required_operations: List[str] = Field(default_factory=list)
    join_operations: List[str] = Field(default_factory=list)
    normalization_requirements: List[str] = Field(default_factory=list)
    alignment_requirements: List[str] = Field(default_factory=list)
    risk_flags: List[str] = Field(default_factory=list)
    unresolved_questions: List[str] = Field(default_factory=list)


class BundleCoverageMetrics(BaseModel):
    """Descriptive metrics summarizing collective bundle requirement coverage."""
    member_count: int = 0
    total_requirements: int = 0
    evaluated_count: int = 0
    satisfied_count: int = 0
    partially_satisfied_count: int = 0
    not_satisfied_count: int = 0
    unknown_count: int = 0
    conflicting_count: int = 0
    not_applicable_count: int = 0
    blocking_failures_count: int = 0
    coverage_percentage: float = 0.0
    relationships_verified_count: int = 0
    relationships_unknown_count: int = 0
    schema_conflicts_count: int = 0
    governance_conflicts_count: int = 0


class DatasetBundleRecord(BaseModel):
    """Root canonical artifact for Phase 24 Dataset Bundle & Compatibility Intelligence."""
    bundle_schema_version: str = "1.0"
    bundle_id: str
    problem_id: str
    requirement_id: str
    version_index: int = 1
    bundle_status: str = BundleStatus.BUNDLE_INSUFFICIENT_EVIDENCE.value
    members: List[BundleMember] = Field(default_factory=list)
    relationships: List[DatasetRelationship] = Field(default_factory=list)
    compatibility_plan: BundleCompatibilityPlan = Field(default_factory=BundleCompatibilityPlan)
    requirement_evaluations: List[BundleRequirementEvaluation] = Field(default_factory=list)
    coverage_summary: BundleCoverageMetrics = Field(
        default_factory=lambda: BundleCoverageMetrics(
            member_count=0, total_requirements=0, evaluated_count=0, satisfied_count=0,
            partially_satisfied_count=0, not_satisfied_count=0, unknown_count=0,
            conflicting_count=0, not_applicable_count=0, blocking_failures_count=0
        )
    )
    schema_compatibility: str = SchemaCompatibilityStatus.UNKNOWN.value
    entity_compatibility: str = EntityAlignmentStatus.UNKNOWN.value
    temporal_compatibility: str = TemporalAlignmentStatus.UNKNOWN.value
    spatial_compatibility: str = SpatialAlignmentStatus.UNKNOWN.value
    granularity_compatibility: str = "EVALUATED"
    governance_compatibility: str = GovernanceCompatibilityStatus.LICENSE_UNKNOWN.value
    duplication_conflicts: List[Dict[str, Any]] = Field(default_factory=list)
    unresolved_questions: List[str] = Field(default_factory=list)
    blocking_issues: List[str] = Field(default_factory=list)
    conditional_requirements: List[str] = Field(default_factory=list)
    evidence_summary: Dict[str, Any] = Field(default_factory=dict)
    explanation: str = ""
    generated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    provenance_chain: Dict[str, Any] = Field(default_factory=dict)

    @property
    def coverage_metrics(self) -> BundleCoverageMetrics:
        return self.coverage_summary


# -----------------------------------------------------------------------------
# Request Schemas
# -----------------------------------------------------------------------------

class BundleEvaluationRequest(BaseModel):
    """Request to evaluate multi-dataset bundle compatibility."""
    problem_id: str
    requirement_id: str
    candidate_ids: List[str]
    verification_ids: Optional[List[str]] = None
    match_ids: Optional[List[str]] = None
    custom_options: Optional[Dict[str, Any]] = None
