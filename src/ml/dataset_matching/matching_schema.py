"""
Phase 23: Problem–Dataset Matching Intelligence Schemas & Data Models.
Defines canonical Enums, Pydantic models, and constants for DatasetMatchRecord (v1.0).
Strictly decoupled from algorithm recommendation (Phase 25) and dataset bundling (Phase 24).
"""

from enum import Enum
from typing import Optional, List, Dict, Any
from datetime import datetime, timezone
from pydantic import BaseModel, Field
from src.ml.dataset_verification.verification_schema import ConflictRecord


# -----------------------------------------------------------------------------
# 1. Enums & Core Matching Semantics
# -----------------------------------------------------------------------------

class MatchStatus(str, Enum):
    """Deterministic match outcome for a single problem-dataset evaluation."""
    COMPATIBLE = "COMPATIBLE"
    PARTIALLY_COMPATIBLE = "PARTIALLY_COMPATIBLE"
    INCOMPATIBLE = "INCOMPATIBLE"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    CONDITIONAL = "CONDITIONAL"


class EvaluationStatus(str, Enum):
    """Status of an individual requirement check against verified dataset evidence."""
    SATISFIED = "SATISFIED"
    PARTIALLY_SATISFIED = "PARTIALLY_SATISFIED"
    NOT_SATISFIED = "NOT_SATISFIED"
    UNKNOWN = "UNKNOWN"
    CONFLICTING = "CONFLICTING"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class RequirementCategory(str, Enum):
    """Categorization of evaluated requirements, inheriting from Phase 20 DRS taxonomy."""
    IDENTITY = "IDENTITY"
    TASK = "TASK"
    PARADIGM = "PARADIGM"
    ENTITY = "ENTITY"
    FEATURES = "FEATURES"
    TARGET = "TARGET"
    LABEL = "LABEL"
    TEMPORAL = "TEMPORAL"
    SPATIAL = "SPATIAL"
    MODALITY = "MODALITY"
    GRANULARITY = "GRANULARITY"
    SAMPLE_SIZE = "SAMPLE_SIZE"
    QUALITY = "QUALITY"
    FRESHNESS = "FRESHNESS"
    PROVENANCE = "PROVENANCE"
    LICENSE = "LICENSE"
    ACCESSIBILITY = "ACCESSIBILITY"
    FORMAT = "FORMAT"
    SCHEMA = "SCHEMA"
    JOIN_REQUIREMENTS = "JOIN_REQUIREMENTS"
    ACQUISITION = "ACQUISITION"
    OTHER = "OTHER"


class FeatureMatchType(str, Enum):
    """Conservative feature matching categories."""
    EXACT_MATCH = "EXACT_MATCH"
    SEMANTIC_MATCH = "SEMANTIC_MATCH"
    PARTIAL_MATCH = "PARTIAL_MATCH"
    NO_MATCH = "NO_MATCH"
    UNKNOWN = "UNKNOWN"


class SemanticMatchMethod(str, Enum):
    """Justification method for semantic equivalence (no unconstrained LLM guessing)."""
    CONTROLLED_SYNONYM = "CONTROLLED_SYNONYM"
    EXPLICIT_DOCUMENTATION = "EXPLICIT_DOCUMENTATION"
    SCHEMA_METADATA = "SCHEMA_METADATA"
    PROVIDER_TASK_METADATA = "PROVIDER_TASK_METADATA"
    NONE = "NONE"


class TargetMatchType(str, Enum):
    """Target/label matching category."""
    EXACT_TARGET_MATCH = "EXACT_TARGET_MATCH"
    SEMANTIC_TARGET_MATCH = "SEMANTIC_TARGET_MATCH"
    PARTIAL_TARGET_MATCH = "PARTIAL_TARGET_MATCH"
    TARGET_MISSING = "TARGET_MISSING"
    TARGET_UNKNOWN = "TARGET_UNKNOWN"
    TARGET_CONFLICTING = "TARGET_CONFLICTING"
    TARGET_NOT_APPLICABLE = "TARGET_NOT_APPLICABLE"


# -----------------------------------------------------------------------------
# 2. Detailed Requirement Evaluation Models
# -----------------------------------------------------------------------------

class RequirementEvaluation(BaseModel):
    """
    Atomic evaluation of one specific DRS requirement against verified evidence.
    Every decision is explicitly backed by evidence IDs or documented rationale.
    """
    evaluation_id: str
    requirement_key: str
    requirement_category: str
    requirement_value: Any = None
    dataset_value: Any = None
    evaluation_status: str = EvaluationStatus.UNKNOWN.value
    is_blocking: bool = False
    requiredness: str = "REQUIRED"  # REQUIRED, USEFUL, OPTIONAL
    confidence: float = 1.0
    rationale: str = ""
    evidence_ids: List[str] = Field(default_factory=list)
    conflict_present: bool = False
    conflict_ids: List[str] = Field(default_factory=list)
    unknown_reason: Optional[str] = None

    @property
    def is_satisfied(self) -> bool:
        return self.evaluation_status == EvaluationStatus.SATISFIED.value

    @property
    def is_failed(self) -> bool:
        return self.evaluation_status == EvaluationStatus.NOT_SATISFIED.value


class FeatureEvaluationItem(BaseModel):
    """Evaluation of a conceptual feature requirement against verified dataset schema."""
    feature_id: str
    requirement_concept: str
    dataset_column_matched: Optional[str] = None
    match_type: str = FeatureMatchType.UNKNOWN.value
    semantic_match_method: str = SemanticMatchMethod.NONE.value
    confidence: float = 1.0
    rationale: str = ""
    evidence_ids: List[str] = Field(default_factory=list)


class CoverageMetrics(BaseModel):
    """
    Descriptive, transparent aggregate metrics of requirement satisfaction.
    CRITICAL: These are strictly counts and coverage ratios; NEVER opaque ranking scores.
    """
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
    evidence_coverage_percentage: float = 0.0

    @property
    def requirement_coverage_pct(self) -> float:
        return self.coverage_percentage


# -----------------------------------------------------------------------------
# 3. Canonical Dataset Match Record (Phase 23 Primary Artifact)
# -----------------------------------------------------------------------------

class DatasetMatchRecord(BaseModel):
    """
    Canonical, auditable match record linking Problem -> DRS -> Candidate -> Verification -> Match.
    Schema version: match_schema_version = "1.0".
    """
    match_schema_version: str = "1.0"
    match_id: str
    problem_id: str
    requirement_id: str
    candidate_id: str
    verification_id: str
    version_index: int = 1

    match_status: str = MatchStatus.INSUFFICIENT_EVIDENCE.value
    requirement_evaluations: List[RequirementEvaluation] = Field(default_factory=list)
    feature_evaluations: List[FeatureEvaluationItem] = Field(default_factory=list)
    coverage_summary: CoverageMetrics = Field(default_factory=CoverageMetrics)

    # Granular requirement partitions
    hard_constraints: List[RequirementEvaluation] = Field(default_factory=list)
    soft_requirements: List[RequirementEvaluation] = Field(default_factory=list)
    unknown_requirements: List[RequirementEvaluation] = Field(default_factory=list)

    # Diagnostic & Audit Traceability
    blocking_issues: List[str] = Field(default_factory=list)
    missing_information: List[str] = Field(default_factory=list)
    conditional_requirements: List[str] = Field(default_factory=list)
    conflicts_affecting_match: List[ConflictRecord] = Field(default_factory=list)
    evidence_summary: Dict[str, Any] = Field(default_factory=dict)
    explanation: str = ""

    generated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    provenance_chain: Dict[str, Any] = Field(default_factory=dict)

    @property
    def is_compatible(self) -> bool:
        return self.match_status in (MatchStatus.COMPATIBLE.value, MatchStatus.PARTIALLY_COMPATIBLE.value)

    @property
    def has_blocking_failures(self) -> bool:
        return len(self.blocking_issues) > 0

    @property
    def conflict_summary(self) -> List[Dict[str, Any]]:
        return [c.model_dump() if hasattr(c, "model_dump") else c for c in self.conflicts_affecting_match]


# -----------------------------------------------------------------------------
# 4. Request & Response Payload Models
# -----------------------------------------------------------------------------

class DatasetMatchRequest(BaseModel):
    """Request to compute match between a Problem DRS and a verified dataset candidate."""
    problem_id: str
    requirement_id: str
    candidate_id: str
    verification_id: str
    custom_problem: Optional[Any] = None
    custom_requirement: Optional[Any] = None
    custom_candidate: Optional[Any] = None
    custom_verification: Optional[Any] = None


class BatchMatchCandidateItem(BaseModel):
    candidate_id: str
    verification_id: str


class BatchMatchRequest(BaseModel):
    """Request to independently evaluate multiple candidates against a problem DRS."""
    problem_id: str
    requirement_id: str
    candidate_ids: List[str] = Field(default_factory=list)
    candidate_verification_pairs: List[BatchMatchCandidateItem] = Field(default_factory=list)
