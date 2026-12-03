"""
Phase 26: Problem–Dataset–Algorithm Intelligence - Core Canonical Schemas.
Defines Pydantic models for three-way compatibility analysis, requirement evaluations,
feature evaluations, target evaluations, capability evaluations, conflict records,
unresolved questions, immutable snapshots, and root analysis records.

CRITICAL INVARIANTS:
- Descriptive knowledge & compatibility layer only.
- NO model training, benchmarking, ranking, recommendations, or suitability scores.
- UNKNOWN and CONFLICT states preserved as first-class citizens.
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, ConfigDict
from datetime import datetime, timezone

from src.ml.problem_dataset_algorithm.pda_enums import (
    PDACompatibilityStatus,
    PDARequirementType,
    ConflictSeverity,
    ConflictResolutionStatus,
)


class ProblemDatasetAlgorithmAnalysisInput(BaseModel):
    """
    Strongly-typed input contract for requesting a Problem–Dataset–Algorithm compatibility analysis.
    Requires validated upstream references across Phases 19–25.
    """
    model_config = ConfigDict(extra="forbid")

    problem_specification_id: str = Field(..., description="ID of ProblemSpecification from Phase 19")
    dataset_requirement_specification_id: str = Field(..., description="ID of DatasetRequirementSpecification from Phase 20")
    dataset_candidate_id: str = Field(..., description="ID of DatasetCandidate from Phase 21")
    dataset_verification_id: str = Field(..., description="ID of DatasetVerificationRecord from Phase 22")
    dataset_match_id: str = Field(..., description="ID of DatasetMatchRecord from Phase 23")
    algorithm_id: str = Field(..., description="ID of AlgorithmCapabilityRecord from Phase 25")
    algorithm_registry_snapshot_id: str = Field(..., description="ID of AlgorithmRegistrySnapshot from Phase 25")

    dataset_bundle_id: Optional[str] = Field(default=None, description="Optional ID of DatasetBundleRecord from Phase 24")
    implementation_id: Optional[str] = Field(default=None, description="Optional library-specific implementation ID")


class ProblemDatasetAlgorithmRequirementEvaluation(BaseModel):
    """
    Granular evaluation of a single requirement/capability dimension across Problem, Dataset, and Algorithm.
    """
    model_config = ConfigDict(extra="forbid")

    evaluation_id: str = Field(..., description="Unique ID for evaluation, e.g. EVAL-REQ-001")
    analysis_id: str = Field(..., description="Parent analysis ID")
    requirement_type: PDARequirementType = Field(..., description="Evaluated requirement or capability dimension")

    problem_value: Any = Field(default=None, description="Value/claim required by Problem / DRS")
    dataset_value: Any = Field(default=None, description="Value/evidence observed on Dataset / Match / Bundle")
    algorithm_value: Any = Field(default=None, description="Value/capability documented on Algorithm / Registry")

    compatibility_state: PDACompatibilityStatus = Field(..., description="Compatibility state for this dimension")
    blocking: bool = Field(default=True, description="True if incompatibility in this dimension blocks overall compatibility")

    evidence_ids: List[str] = Field(default_factory=list, description="Referenced evidence citations")
    provenance_ids: List[str] = Field(default_factory=list, description="Referenced provenance records")

    explanation: str = Field(..., max_length=1000, description="Structured factual explanation of evaluation outcome")
    unresolved_questions: List[str] = Field(default_factory=list, description="Remaining unknown questions")
    prerequisites: List[str] = Field(default_factory=list, description="Operational or preprocessing prerequisites if CONDITIONAL")

    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Timestamp of evaluation"
    )


class PDAFeatureEvaluation(BaseModel):
    """
    Granular evaluation of an individual feature or feature family.
    Includes explicit guards against identifier pseudo-features.
    """
    model_config = ConfigDict(extra="forbid")

    feature_name: str = Field(..., description="Name of the required or candidate feature")
    problem_feature_type: str = Field(..., description="Feature type required upstream")
    dataset_feature_type: str = Field(..., description="Verified dataset feature type")
    algorithm_feature_support: str = Field(..., description="Algorithm support for this feature type")
    feature_match_type: str = Field(..., description="Match category from Phase 23, e.g. EXACT_MATCH, NO_MATCH")

    compatibility_state: PDACompatibilityStatus = Field(..., description="Compatibility outcome for feature")
    is_identifier_risk: bool = Field(default=False, description="True if feature is an identifier attempting to satisfy conceptual feature")

    evidence_ids: List[str] = Field(default_factory=list, description="Evidence references")
    explanation: str = Field(..., max_length=500, description="Explanation of feature evaluation")


class PDATargetEvaluation(BaseModel):
    """
    Granular evaluation of target column requirement, presence, type compatibility, and multi-target support.
    """
    model_config = ConfigDict(extra="forbid")

    target_name: Optional[str] = Field(default=None, description="Verified target column name if present")
    problem_target_type: str = Field(..., description="Target type required by problem specification")
    dataset_target_type: str = Field(..., description="Verified target type in dataset")
    algorithm_target_requirement: str = Field(..., description="Algorithm target requirement from Phase 25")
    target_present: bool = Field(..., description="Whether target is verified present in dataset")

    compatibility_state: PDACompatibilityStatus = Field(..., description="Target compatibility state")
    evidence_ids: List[str] = Field(default_factory=list, description="Evidence references")
    explanation: str = Field(..., max_length=500, description="Explanation of target evaluation")


class PDACapabilityEvaluation(BaseModel):
    """
    Granular evaluation of an algorithmic capability dimension (e.g., missing values, scaling, interpretability).
    """
    model_config = ConfigDict(extra="forbid")

    dimension: str = Field(..., description="Capability dimension, e.g. MISSING_VALUES, SCALING, INTERPRETABILITY")
    required_capability: str = Field(..., description="Problem / data requirement")
    observed_dataset_property: str = Field(..., description="Observed dataset characteristic")
    algorithm_capability_state: str = Field(..., description="Algorithm capability state from Phase 25")

    compatibility_state: PDACompatibilityStatus = Field(..., description="Dimension compatibility state")
    evidence_ids: List[str] = Field(default_factory=list, description="Evidence references")
    explanation: str = Field(..., max_length=500, description="Explanation of capability evaluation")


class PDAConflictRecord(BaseModel):
    """
    Captures explicit conflicting facts or evidence between upstream sources without silent resolution.
    """
    model_config = ConfigDict(extra="forbid")

    conflict_id: str = Field(..., description="Unique conflict ID, e.g. PDA-CONF-001")
    analysis_id: str = Field(..., description="Parent analysis ID")
    property_name: str = Field(..., description="Name of disputed property or capability")
    conflicting_sources: List[str] = Field(default_factory=list, description="Sources or entities that disagree")
    conflicting_values: List[str] = Field(default_factory=list, description="Conflicting reported values")
    severity: ConflictSeverity = Field(default=ConflictSeverity.WARNING, description="Conflict severity")
    resolution_status: ConflictResolutionStatus = Field(
        default=ConflictResolutionStatus.UNRESOLVED,
        description="Resolution status"
    )
    resolution_notes: Optional[str] = Field(default=None, max_length=500, description="Notes on conflict")
    evidence_ids: List[str] = Field(default_factory=list, description="Referenced evidence records")
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Timestamp when conflict was recorded"
    )


class PDAUnresolvedQuestion(BaseModel):
    """
    Documents unknown, missing, or unverified information requiring user investigation or evidence.
    """
    model_config = ConfigDict(extra="forbid")

    question_id: str = Field(..., description="Unique question ID, e.g. PDA-Q-001")
    analysis_id: str = Field(..., description="Parent analysis ID")
    domain: str = Field(..., description="Area of inquiry, e.g. TEMPORAL, MODALITY, TARGET")
    question: str = Field(..., max_length=500, description="The specific unresolved question")
    potential_impact: str = Field(..., max_length=500, description="Impact of this unknown on downstream readiness")


class PDAAnalysisSnapshot(BaseModel):
    """
    Immutable historical snapshot of an analysis with frozen versions of all inputs.
    Guarantees strict auditability and reproducibility.
    """
    model_config = ConfigDict(extra="forbid")

    snapshot_id: str = Field(..., description="Unique snapshot identifier, e.g. PDA-SNAP-000001")
    analysis_id: str = Field(..., description="Associated analysis record ID")
    problem_specification_version: str = Field(default="1.0.0", description="Version of ProblemSpecification")
    dataset_requirement_version: str = Field(default="1.0.0", description="Version of DatasetRequirementSpecification")
    dataset_verification_version: str = Field(default="1.0.0", description="Version of DatasetVerificationRecord")
    dataset_match_version: str = Field(default="1.0.0", description="Version of DatasetMatchRecord")
    bundle_version: Optional[str] = Field(default=None, description="Version of DatasetBundleRecord if used")
    algorithm_registry_snapshot_id: str = Field(..., description="AlgorithmRegistrySnapshot ID from Phase 25")
    implementation_version: Optional[str] = Field(default=None, description="Version of implementation record")

    overall_status: PDACompatibilityStatus = Field(..., description="Frozen aggregate compatibility status")
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Timestamp of snapshot creation"
    )
    frozen_summary: Dict[str, Any] = Field(default_factory=dict, description="Frozen analysis summary data")


class ProblemDatasetAlgorithmAnalysisRecord(BaseModel):
    """
    Canonical, schema-versioned root analysis record for Phase 26.
    Represents the evidence-backed three-way compatibility analysis between Problem, Dataset, and Algorithm.
    Contains NO ranking, scoring, or selection fields.
    """
    model_config = ConfigDict(extra="forbid")

    analysis_id: str = Field(..., description="Canonical analysis identifier, e.g. PDA-000001")
    record_version: str = Field(default="1.0.0", description="Schema version")

    # Upstream entity references
    problem_id: str = Field(..., description="Referenced ProblemSpecification ID")
    requirement_id: str = Field(..., description="Referenced DatasetRequirementSpecification ID")
    dataset_id: str = Field(..., description="Referenced DatasetCandidate ID")
    verification_id: str = Field(..., description="Referenced DatasetVerificationRecord ID")
    match_id: str = Field(..., description="Referenced DatasetMatchRecord ID")
    bundle_id: Optional[str] = Field(default=None, description="Referenced DatasetBundleRecord ID if multi-dataset")
    algorithm_id: str = Field(..., description="Referenced AlgorithmCapabilityRecord ID")
    implementation_id: Optional[str] = Field(default=None, description="Optional implementation ID")
    algorithm_registry_snapshot_id: str = Field(..., description="Referenced AlgorithmRegistrySnapshot ID")

    # Status and summary
    overall_status: PDACompatibilityStatus = Field(
        ...,
        description="Deterministic aggregate compatibility status resolved via strict precedence"
    )
    evidence_state: str = Field(
        default="DIRECT_EVIDENCE",
        description="Descriptive summary of evidence completeness, e.g. DIRECT_POSITIVE_EVIDENCE, INSUFFICIENT_EVIDENCE"
    )

    # Detailed evaluation components
    requirement_evaluations: List[ProblemDatasetAlgorithmRequirementEvaluation] = Field(
        default_factory=list,
        description="All individual dimension evaluations"
    )
    feature_evaluations: List[PDAFeatureEvaluation] = Field(
        default_factory=list,
        description="Feature-level compatibility evaluations"
    )
    target_evaluations: List[PDATargetEvaluation] = Field(
        default_factory=list,
        description="Target-level compatibility evaluations"
    )
    capability_evaluations: List[PDACapabilityEvaluation] = Field(
        default_factory=list,
        description="Algorithm capability evaluations"
    )

    # Conflicts & questions
    conflicts: List[PDAConflictRecord] = Field(
        default_factory=list,
        description="Documented evidence contradictions"
    )
    unresolved_questions: List[PDAUnresolvedQuestion] = Field(
        default_factory=list,
        description="Unresolved epistemic questions and unknowns"
    )

    # Prerequisites & limitations
    conditions_and_prerequisites: List[str] = Field(
        default_factory=list,
        description="Operational, preprocessing, or configuration prerequisites"
    )
    limitations_and_caveats: List[str] = Field(
        default_factory=list,
        description="Documented algorithm limitations and data caveats"
    )

    # Traceability
    all_evidence_ids: List[str] = Field(
        default_factory=list,
        description="All aggregated evidence citations referenced in this analysis"
    )
    all_provenance_ids: List[str] = Field(
        default_factory=list,
        description="All aggregated provenance citations referenced in this analysis"
    )

    explanation_summary: str = Field(
        ...,
        max_length=2000,
        description="Comprehensive, factual, deterministic summary explanation"
    )

    snapshot: Optional[PDAAnalysisSnapshot] = Field(
        default=None,
        description="Immutable snapshot metadata"
    )

    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Creation timestamp"
    )
    updated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Last update timestamp"
    )
