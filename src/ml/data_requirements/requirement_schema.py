"""
Phase 20: Data Requirement Intelligence Schemas & Data Models.
Defines canonical Enums, Pydantic models, and constants for DatasetRequirementSpecification (DRS v1.0).
Strictly decoupled from dataset discovery (Phase 21) and algorithm selection.
"""

from enum import Enum
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field


# -----------------------------------------------------------------------------
# 1. Enums & Core Semantics
# -----------------------------------------------------------------------------

class RequirementReadiness(str, Enum):
    """Overall readiness state of data requirements for downstream discovery."""
    COMPLETE = "COMPLETE"
    PARTIALLY_SPECIFIED = "PARTIALLY_SPECIFIED"
    NEEDS_CLARIFICATION = "NEEDS_CLARIFICATION"
    INSUFFICIENT_INFORMATION = "INSUFFICIENT_INFORMATION"


class Requiredness(str, Enum):
    """Categorical necessity level for features, entities, constraints, and data components."""
    REQUIRED = "REQUIRED"
    USEFUL = "USEFUL"
    OPTIONAL = "OPTIONAL"
    NOT_REQUIRED = "NOT_REQUIRED"
    UNKNOWN = "UNKNOWN"


class RequirementPriority(str, Enum):
    """Priority rank for requirements."""
    REQUIRED = "REQUIRED"
    PREFERRED = "PREFERRED"
    OPTIONAL = "OPTIONAL"
    UNKNOWN = "UNKNOWN"


class ExpectedRole(str, Enum):
    """Expected role of a feature/concept in the ML modeling process."""
    PREDICTOR = "PREDICTOR"
    TARGET = "TARGET"
    IDENTIFIER = "IDENTIFIER"
    GROUPING_KEY = "GROUPING_KEY"
    TIMESTAMP = "TIMESTAMP"
    SPATIAL_KEY = "SPATIAL_KEY"
    METADATA = "METADATA"
    CONTEXT = "CONTEXT"
    TREATMENT = "TREATMENT"
    REWARD = "REWARD"
    ACTION = "ACTION"
    STATE = "STATE"
    NEXT_STATE = "NEXT_STATE"
    UNKNOWN = "UNKNOWN"


class SemanticType(str, Enum):
    """Semantic data category."""
    NUMERIC = "NUMERIC"
    CATEGORICAL = "CATEGORICAL"
    TEXT = "TEXT"
    DATETIME = "DATETIME"
    BOOLEAN = "BOOLEAN"
    IMAGE_DATA = "IMAGE_DATA"
    AUDIO_DATA = "AUDIO_DATA"
    VIDEO_DATA = "VIDEO_DATA"
    GEOSPATIAL = "GEOSPATIAL"
    EMBEDDING = "EMBEDDING"
    IDENTIFIER = "IDENTIFIER"
    UNKNOWN = "UNKNOWN"


class TargetCardinality(str, Enum):
    """Target cardinality for classification / prediction."""
    BINARY = "BINARY"
    MULTICLASS = "MULTICLASS"
    MULTILABEL = "MULTILABEL"
    CONTINUOUS = "CONTINUOUS"
    ORDINAL = "ORDINAL"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    UNKNOWN = "UNKNOWN"


class SampleSizeBasis(str, Enum):
    """Defensible scientific basis for sample size guidance."""
    HEURISTIC = "HEURISTIC"
    HEURISTIC_PLANNING_GUIDANCE = "HEURISTIC_PLANNING_GUIDANCE"
    USER_SPECIFIED = "USER_SPECIFIED"
    DOMAIN_CONSTRAINT = "DOMAIN_CONSTRAINT"
    STATISTICAL_ESTIMATE = "STATISTICAL_ESTIMATE"
    UNKNOWN = "UNKNOWN"


class SeverityLevel(str, Enum):
    """Severity level for quality requirements and conflicts."""
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    INFO = "INFO"


class ConflictResolutionStatus(str, Enum):
    """Status of conflict detection."""
    UNRESOLVED = "UNRESOLVED"
    RESOLVED = "RESOLVED"
    REQUIRES_USER_CLARIFICATION = "REQUIRES_USER_CLARIFICATION"


# -----------------------------------------------------------------------------
# 2. Sub-Models & Evidence Components
# -----------------------------------------------------------------------------

class RequirementEvidence(BaseModel):
    """Provenance tracing the requirement back to the ProblemSpecification."""
    source: str = "problem_specification"
    field: str
    span: str = ""
    reasoning: str = ""


class EntityRequirement(BaseModel):
    """Required entity to be represented in candidate datasets."""
    entity_id: str
    entity_name: str
    entity_type: str = "PRIMARY"  # PRIMARY, SECONDARY, CONTEXTUAL
    required: str = Requiredness.REQUIRED.value
    description: str = ""
    identifier_required: bool = True
    identifier_type: str = "UNIQUE_KEY"  # UNIQUE_KEY, SURROGATE, ANONYMIZED, UNKNOWN
    confidence: float = 1.0
    evidence: List[RequirementEvidence] = Field(default_factory=list)


class FeatureRequirement(BaseModel):
    """Structured feature concept required or useful for the task."""
    feature_id: str
    feature_name: str
    concept: str
    semantic_type: str = SemanticType.UNKNOWN.value
    data_type: str = "UNKNOWN"
    entity: Optional[str] = None
    requiredness: str = Requiredness.USEFUL.value
    expected_role: str = ExpectedRole.PREDICTOR.value
    temporal_role: Optional[str] = None
    spatial_role: Optional[str] = None
    acceptable_representation: str = "SCALAR_OR_TABULAR"
    acceptable_representations: List[str] = Field(default_factory=list)
    derivable: bool = False
    derivation_notes: str = ""
    confidence: float = 1.0
    evidence: List[RequirementEvidence] = Field(default_factory=list)
    rationale: str = ""


class TargetRequirement(BaseModel):
    """Requirements for target variable/objective (for supervised or target-oriented tasks)."""
    target_required: str = Requiredness.REQUIRED.value  # REQUIRED, NOT_REQUIRED, UNKNOWN
    target_name: Optional[str] = None
    target_type: str = "UNKNOWN"
    target_semantics: str = ""
    target_data_type: str = "UNKNOWN"
    target_cardinality: str = TargetCardinality.UNKNOWN.value
    expected_label_domain: List[str] = Field(default_factory=list)
    target_availability: str = "UNKNOWN"  # AVAILABLE, TO_BE_COLLECTED, UNKNOWN
    target_generation_logic: Optional[str] = None
    target_observation_window: Optional[str] = None
    prediction_horizon: Optional[str] = None
    censoring_required: bool = False
    target_balance_requirement: str = "BALANCED_OR_RESAMPLED_ACCEPTABLE"
    target_confidence: float = 1.0
    evidence: List[RequirementEvidence] = Field(default_factory=list)


class RLRequirement(BaseModel):
    """Reinforcement learning environment and interaction requirements."""
    is_rl_task: bool = False
    state_description: str = ""
    action_description: str = ""
    reward_description: str = ""
    transition_dynamics: str = "UNKNOWN"
    episode_structure: str = "UNKNOWN"  # EPISODIC, CONTINUING, UNKNOWN
    terminal_state_definition: Optional[str] = None
    interaction_mode: str = "OFFLINE_BATCH"  # OFFLINE_BATCH, SIMULATION, ONLINE_INTERACTION
    evidence: List[RequirementEvidence] = Field(default_factory=list)


class LabelRequirementSpec(BaseModel):
    """Ground truth label requirements and annotation constraints."""
    labels_required: str = Requiredness.REQUIRED.value  # REQUIRED, NOT_REQUIRED, PARTIAL, UNKNOWN
    label_type: str = "GROUND_TRUTH"  # GROUND_TRUTH, WEAK_LABEL, PSEUDO_LABEL, NOT_APPLICABLE
    label_source: str = "HISTORICAL_RECORDS_OR_HUMAN_ANNOTATION"
    label_availability: str = "UNKNOWN"
    label_completeness: str = "UNKNOWN"
    label_quality_expectation: str = "HIGH"
    annotation_required: bool = False
    annotation_method: Optional[str] = None
    annotation_cost_tier: str = "UNKNOWN"
    inter_annotator_agreement_required: bool = False
    weak_label_possible: bool = False
    pseudo_label_possible: bool = False
    confidence: float = 1.0
    evidence: List[RequirementEvidence] = Field(default_factory=list)


class TemporalRequirementSpec(BaseModel):
    """Temporal constraints strictly decoupled from data modality."""
    has_temporal_component: bool = False
    temporal_type: str = "STATIC"
    historical_window: Optional[str] = None
    prediction_horizon: Optional[str] = None
    sampling_frequency: Optional[str] = None
    timestamp_requirement: bool = False
    time_order_required: bool = False
    time_series_ready: Optional[bool] = None
    temporal_granularity: Optional[str] = None
    temporal_coverage: Optional[str] = None
    sequence_length_requirement: Optional[str] = None
    future_information_constraint: str = "STRICT_NO_DATA_LEAKAGE"
    confidence: float = 1.0
    evidence: List[RequirementEvidence] = Field(default_factory=list)


class SpatialRequirementSpec(BaseModel):
    """Spatial and geographic requirements."""
    spatial_component: bool = False
    has_spatial_component: Optional[bool] = None
    geographic_entity: Optional[str] = None
    spatial_level: str = "UNKNOWN"
    coordinates_required: bool = False
    administrative_region: Optional[str] = None
    spatial_resolution: Optional[str] = None
    spatial_coverage: Optional[str] = None
    spatial_join_required: bool = False
    spatial_temporal_join: bool = False
    confidence: float = 1.0
    evidence: List[RequirementEvidence] = Field(default_factory=list)


class ModalityRequirementSpec(BaseModel):
    """Data modality requirements."""
    primary_modality: str = "TABULAR"
    acceptable_modalities: List[str] = Field(default_factory=lambda: ["TABULAR"])
    is_multimodal: bool = False
    multimodal_components: List[str] = Field(default_factory=list)
    alignment_required: bool = False
    alignment_mechanism: Optional[str] = None
    confidence: float = 1.0
    evidence: List[RequirementEvidence] = Field(default_factory=list)


class GranularityRequirementSpec(BaseModel):
    """Observation unit and aggregation level."""
    row_entity: str = "UNKNOWN"
    observation_unit: str = "UNKNOWN"
    aggregation_level: str = "RECORD_LEVEL"
    required_granularity: str = "UNKNOWN"
    acceptable_granularity_range: List[str] = Field(default_factory=list)
    granularity_constraints: List[str] = Field(default_factory=list)
    evidence: List[RequirementEvidence] = Field(default_factory=list)


class SampleSizeGuidance(BaseModel):
    """Task-aware sample-size guidance with strict scientific caveats (no universal guarantees)."""
    minimum_samples: Optional[int] = None
    preferred_samples: Optional[int] = None
    sample_size_basis: str = SampleSizeBasis.UNKNOWN.value
    sample_size_confidence: float = 0.5
    class_count: Optional[int] = None
    expected_positive_cases: Optional[int] = None
    expected_minority_cases: Optional[int] = None
    sequence_count: Optional[int] = None
    episode_count: Optional[int] = None
    sample_size_assumptions: List[str] = Field(default_factory=list)
    sample_size_status: str = "UNKNOWN"
    rationale: str = ""
    scientific_caveat: str = (
        "Sample size requirements depend on signal-to-noise ratio, feature dimensionality, "
        "class imbalance, and model capacity. No universal minimum can guarantee empirical convergence."
    )


class QualityRequirementItem(BaseModel):
    """A specific data hygiene or quality requirement."""
    requirement_name: str
    severity: str = SeverityLevel.MEDIUM.value
    tolerance: str = "UNKNOWN"
    rationale: str = ""
    confidence: float = 1.0
    evidence: List[RequirementEvidence] = Field(default_factory=list)


class DataQualityRequirements(BaseModel):
    """Aggregated dataset quality expectations."""
    missingness_tolerance: str = "LOW_TO_MODERATE (<10%)"
    duplicate_tolerance: str = "ZERO_TOLERANCE_ON_PRIMARY_KEYS"
    invalid_record_tolerance: str = "LOW (<1%)"
    outlier_expectation: str = "EXPECTED_ROBUST_HANDLING"
    label_noise_tolerance: str = "VERY_LOW (<3%)"
    class_imbalance_tolerance: str = "MODERATE (RESAMPLING_FEASIBLE)"
    schema_consistency: str = "STRICT"
    timestamp_validity: str = "STRICT_CHRONOLOGICAL"
    categorical_consistency: str = "STRICT_DOMAIN_VALUES"
    numerical_validity: str = "FINITE_WITHIN_PHYSICAL_BOUNDS"
    items: List[QualityRequirementItem] = Field(default_factory=list)


class DataFreshnessRequirement(BaseModel):
    """Temporal freshness and recency expectations."""
    freshness_required: str = Requiredness.USEFUL.value
    maximum_age: Optional[str] = None
    update_frequency: Optional[str] = None
    snapshot_vs_stream: str = "STATIC_SNAPSHOT"
    cutoff_date: Optional[str] = None
    recency_requirement: str = "REPRESENTATIVE_OF_CURRENT_REGIME"
    historical_depth: Optional[str] = None
    evidence: List[RequirementEvidence] = Field(default_factory=list)


class ProvenanceRequirement(BaseModel):
    """Traceability, collection transparency, and auditability requirements."""
    provenance_required: str = RequirementPriority.PREFERRED.value
    source_transparency: str = "PUBLIC_OR_VERIFIED_INTERNAL"
    collection_method: Optional[str] = None
    data_generation_method: str = "OBSERVATIONAL_OR_EXPERIMENTAL"
    versioning_required: bool = True
    reproducibility_required: bool = True
    documentation_required: bool = True
    citation_required: bool = False
    lineage_required: bool = True


class LicenseRequirement(BaseModel):
    """License compatibility expressions (Phase 20 specifies requirements, does NOT certify datasets)."""
    license_required: str = RequirementPriority.PREFERRED.value
    commercial_use_allowed: Optional[bool] = None
    research_use_allowed: bool = True
    redistribution_allowed: Optional[bool] = None
    attribution_required: Optional[bool] = None
    access_restrictions: str = "PUBLIC_OR_COMMERCIAL_PERMITTED"
    authentication_required: Optional[bool] = None
    unknown_license_policy: str = "REJECT_UNVERIFIED_LICENSES_FOR_PRODUCTION"


class CompatibilityRequirement(BaseModel):
    """Multi-table join and schema alignment criteria."""
    join_required: bool = False
    required_keys: List[str] = Field(default_factory=list)
    candidate_join_entities: List[str] = Field(default_factory=list)
    key_stability: str = "IMMUTABLE"
    one_to_one_expected: bool = True
    one_to_many_expected: bool = False
    many_to_many_expected: bool = False
    temporal_join_required: bool = False
    spatial_join_required: bool = False
    compatible_granularity: str = "EXACT_OR_AGGREGABLE"
    compatibility_constraints: List[str] = Field(default_factory=list)


class AcquisitionConstraints(BaseModel):
    """Data sourcing and operational boundaries."""
    public_only: bool = False
    private_data_allowed: bool = True
    synthetic_data_allowed: bool = True
    proprietary_data_allowed: bool = True
    authentication_allowed: bool = True
    api_access_allowed: bool = True
    download_allowed: bool = True
    streaming_allowed: bool = False
    geographic_access_constraints: Optional[str] = None
    budget_constraints: Optional[str] = None
    infrastructure_constraints: Optional[str] = None


class DiscoveryConstraints(BaseModel):
    """Machine-readable filtering contract ready for Phase 21 consumption."""
    source_types_allowed: List[str] = Field(default_factory=lambda: ["OPEN_DATA", "PROPRIETARY", "SYNTHETIC"])
    source_types_preferred: List[str] = Field(default_factory=lambda: ["OPEN_DATA"])
    modality_constraints: List[str] = Field(default_factory=list)
    domain_constraints: List[str] = Field(default_factory=list)
    task_constraints: List[str] = Field(default_factory=list)
    license_constraints: List[str] = Field(default_factory=list)
    temporal_constraints: Dict[str, Any] = Field(default_factory=dict)
    spatial_constraints: Dict[str, Any] = Field(default_factory=dict)
    size_constraints: Dict[str, Any] = Field(default_factory=dict)
    quality_constraints: Dict[str, Any] = Field(default_factory=dict)


class RequirementConflict(BaseModel):
    """Contradiction or incompatibility detected across requirements."""
    conflict_id: str
    conflicting_requirements: List[str]
    explanation: str
    severity: str = SeverityLevel.HIGH.value
    resolution_status: str = ConflictResolutionStatus.UNRESOLVED.value


class RefinementAuditStep(BaseModel):
    """Audit trail for iterative DRS refinements."""
    timestamp: str
    refinement_input: str
    affected_fields: List[str]
    previous_values: Dict[str, Any]
    new_values: Dict[str, Any]
    reasoning: str = ""


# -----------------------------------------------------------------------------
# 3. Canonical DatasetRequirementSpecification (DRS v1.0)
# -----------------------------------------------------------------------------

class DatasetRequirementSpecification(BaseModel):
    """
    Canonical DatasetRequirementSpecification (DRS v1.0) contract.
    Formulates what data characteristics are required to address a ProblemSpecification.
    Acts as the direct input contract for Phase 21 (Dataset Discovery).
    """
    schema_version: str = "1.0"
    requirement_id: str
    problem_id: str
    source_problem_schema_version: str = "1.0"
    created_at: str
    updated_at: str

    # Summary & Readiness
    requirement_summary: str = ""
    data_acquisition_objective: str = ""
    requirement_readiness: str = RequirementReadiness.PARTIALLY_SPECIFIED.value
    overall_confidence: float = 0.0

    # Task & Paradigm
    ml_paradigm: str = "UNKNOWN"
    task_type: str = "UNKNOWN"
    task_family: str = "UNKNOWN"
    domain: str = "General / Unknown"
    subdomain: Optional[str] = None

    # Entities & Features
    entities: List[EntityRequirement] = Field(default_factory=list)
    features: List[FeatureRequirement] = Field(default_factory=list)
    target_requirements: TargetRequirement = Field(default_factory=TargetRequirement)
    rl_requirements: Optional[RLRequirement] = None
    label_requirements: LabelRequirementSpec = Field(default_factory=LabelRequirementSpec)

    # Spatio-Temporal & Modality
    temporal_requirements: TemporalRequirementSpec = Field(default_factory=TemporalRequirementSpec)
    spatial_requirements: SpatialRequirementSpec = Field(default_factory=SpatialRequirementSpec)
    modality_requirements: ModalityRequirementSpec = Field(default_factory=ModalityRequirementSpec)
    granularity_requirements: GranularityRequirementSpec = Field(default_factory=GranularityRequirementSpec)

    # Sample Size & Hygiene
    sample_size_guidance: SampleSizeGuidance = Field(default_factory=SampleSizeGuidance)
    quality_requirements: DataQualityRequirements = Field(default_factory=DataQualityRequirements)
    freshness_requirements: DataFreshnessRequirement = Field(default_factory=DataFreshnessRequirement)

    # Governance & Compatibility
    provenance_requirements: ProvenanceRequirement = Field(default_factory=ProvenanceRequirement)
    license_requirements: LicenseRequirement = Field(default_factory=LicenseRequirement)
    compatibility_requirements: CompatibilityRequirement = Field(default_factory=CompatibilityRequirement)
    acquisition_constraints: AcquisitionConstraints = Field(default_factory=AcquisitionConstraints)
    discovery_constraints: DiscoveryConstraints = Field(default_factory=DiscoveryConstraints)

    # Categorized Requirements
    required_data_items: List[str] = Field(default_factory=list)
    useful_data_items: List[str] = Field(default_factory=list)
    optional_data_items: List[str] = Field(default_factory=list)
    unknown_data_items: List[str] = Field(default_factory=list)

    # Unknowns, Conflicts & Clarification
    identified_unknowns: List[str] = Field(default_factory=list)
    conflicts: List[RequirementConflict] = Field(default_factory=list)
    clarification_questions: List[Dict[str, Any]] = Field(default_factory=list)

    # Audit & Scientific Limitations
    refinement_history: List[RefinementAuditStep] = Field(default_factory=list)
    scientific_limitations: List[str] = Field(default_factory=lambda: [
        "DRS expresses requirements, not dataset suitability certification or benchmark results.",
        "Sample size guidance uses heuristic task rules; no universal minimum guarantees empirical convergence.",
        "Feature requirements define semantic concepts, not required exact column nomenclature.",
        "Temporal requirements specify analytical time constraints, strictly decoupled from data modality.",
        "License requirements represent organizational policy expressions, not legal counsel."
    ])
