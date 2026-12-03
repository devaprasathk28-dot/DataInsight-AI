"""
Phase 19: Problem Intelligence Engine Schemas & Data Models.
Defines canonical Enums, Pydantic models, and constants for structured ML problem formulation.
"""

from enum import Enum
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field


class MLParadigm(str, Enum):
    SUPERVISED_LEARNING = "SUPERVISED_LEARNING"
    UNSUPERVISED_LEARNING = "UNSUPERVISED_LEARNING"
    SEMI_SUPERVISED_LEARNING = "SEMI_SUPERVISED_LEARNING"
    REINFORCEMENT_LEARNING = "REINFORCEMENT_LEARNING"
    SELF_SUPERVISED_LEARNING = "SELF_SUPERVISED_LEARNING"
    MULTIMODAL = "MULTIMODAL"
    HYBRID = "HYBRID"
    UNKNOWN = "UNKNOWN"


class TaskType(str, Enum):
    # Supervised
    BINARY_CLASSIFICATION = "BINARY_CLASSIFICATION"
    MULTICLASS_CLASSIFICATION = "MULTICLASS_CLASSIFICATION"
    MULTILABEL_CLASSIFICATION = "MULTILABEL_CLASSIFICATION"
    REGRESSION = "REGRESSION"
    TIME_SERIES_FORECASTING = "TIME_SERIES_FORECASTING"
    RANKING = "RANKING"
    SURVIVAL_ANALYSIS = "SURVIVAL_ANALYSIS"
    SEQUENCE_PREDICTION = "SEQUENCE_PREDICTION"

    # Unsupervised
    CLUSTERING = "CLUSTERING"
    DIMENSIONALITY_REDUCTION = "DIMENSIONALITY_REDUCTION"
    ANOMALY_DETECTION = "ANOMALY_DETECTION"
    ASSOCIATION_ANALYSIS = "ASSOCIATION_ANALYSIS"
    REPRESENTATION_LEARNING = "REPRESENTATION_LEARNING"

    # Semi-Supervised
    SEMI_SUPERVISED_CLASSIFICATION = "SEMI_SUPERVISED_CLASSIFICATION"
    SEMI_SUPERVISED_REGRESSION = "SEMI_SUPERVISED_REGRESSION"
    LABEL_PROPAGATION = "LABEL_PROPAGATION"
    PSEUDO_LABELING = "PSEUDO_LABELING"

    # Reinforcement Learning
    CONTROL = "CONTROL"
    SEQUENTIAL_DECISION_MAKING = "SEQUENTIAL_DECISION_MAKING"
    POLICY_LEARNING = "POLICY_LEARNING"
    OFFLINE_REINFORCEMENT_LEARNING = "OFFLINE_REINFORCEMENT_LEARNING"
    ONLINE_REINFORCEMENT_LEARNING = "ONLINE_REINFORCEMENT_LEARNING"

    # Self-Supervised
    CONTRASTIVE_LEARNING = "CONTRASTIVE_LEARNING"
    MASKED_PREDICTION = "MASKED_PREDICTION"

    UNKNOWN = "UNKNOWN"


class TargetStatus(str, Enum):
    TARGET_EXPLICIT = "TARGET_EXPLICIT"
    TARGET_INFERRED = "TARGET_INFERRED"
    TARGET_UNKNOWN = "TARGET_UNKNOWN"
    TARGET_NOT_APPLICABLE = "TARGET_NOT_APPLICABLE"


class TargetType(str, Enum):
    CONTINUOUS = "CONTINUOUS"
    BINARY = "BINARY"
    CATEGORICAL = "CATEGORICAL"
    MULTILABEL = "MULTILABEL"
    ORDINAL = "ORDINAL"
    TIME_SERIES = "TIME_SERIES"
    SURVIVAL_TIME = "SURVIVAL_TIME"
    UNKNOWN = "UNKNOWN"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class DataModality(str, Enum):
    TABULAR = "TABULAR"
    TEXT = "TEXT"
    IMAGE = "IMAGE"
    AUDIO = "AUDIO"
    VIDEO = "VIDEO"
    TIME_SERIES = "TIME_SERIES"
    GRAPH = "GRAPH"
    GEOSPATIAL = "GEOSPATIAL"
    MULTIMODAL = "MULTIMODAL"
    RL_TRANSITION_DATA = "RL_TRANSITION_DATA"
    UNKNOWN = "UNKNOWN"


class LabelRequirement(str, Enum):
    REQUIRED = "REQUIRED"
    NOT_REQUIRED = "NOT_REQUIRED"
    PARTIAL = "PARTIAL"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    GENERATED_OR_INTRINSIC = "GENERATED_OR_INTRINSIC"
    UNKNOWN = "UNKNOWN"


class LabelAvailability(str, Enum):
    LABELED_AVAILABLE = "LABELED_AVAILABLE"
    PARTIALLY_LABELED = "PARTIALLY_LABELED"
    UNLABELED = "UNLABELED"
    UNKNOWN = "UNKNOWN"


class TemporalType(str, Enum):
    STATIC = "STATIC"
    HISTORICAL = "HISTORICAL"
    TIME_SERIES = "TIME_SERIES"
    SEQUENTIAL = "SEQUENTIAL"
    EVENT_TIME = "EVENT_TIME"
    FORECASTING = "FORECASTING"
    REAL_TIME = "REAL_TIME"
    UNKNOWN = "UNKNOWN"


class SpatialLevel(str, Enum):
    GLOBAL = "GLOBAL"
    COUNTRY = "COUNTRY"
    STATE = "STATE"
    DISTRICT = "DISTRICT"
    CITY = "CITY"
    LOCATION = "LOCATION"
    GPS = "GPS"
    GRID = "GRID"
    REGION = "REGION"
    UNKNOWN = "UNKNOWN"


class DeploymentContext(str, Enum):
    BATCH = "BATCH"
    REAL_TIME = "REAL_TIME"
    EDGE = "EDGE"
    CLOUD = "CLOUD"
    ON_DEVICE = "ON_DEVICE"
    RESEARCH = "RESEARCH"
    ANALYTICAL = "ANALYTICAL"
    UNKNOWN = "UNKNOWN"


class RiskContext(str, Enum):
    HIGH = "HIGH"
    MODERATE = "MODERATE"
    LOW = "LOW"
    UNKNOWN = "UNKNOWN"


class InterpretationStatus(str, Enum):
    COMPLETE = "COMPLETE"
    PARTIALLY_SPECIFIED = "PARTIALLY_SPECIFIED"
    AMBIGUOUS = "AMBIGUOUS"
    INSUFFICIENT_INFORMATION = "INSUFFICIENT_INFORMATION"


class EvidenceLevel(str, Enum):
    EXPLICIT = "EXPLICIT"
    STRONGLY_INFERRED = "STRONGLY_INFERRED"
    WEAKLY_INFERRED = "WEAKLY_INFERRED"
    UNKNOWN = "UNKNOWN"


SUPPORTED_DOMAINS = [
    "Finance",
    "Healthcare",
    "Education",
    "Retail",
    "Manufacturing",
    "Transportation",
    "Energy",
    "Agriculture",
    "Telecommunications",
    "Cybersecurity",
    "Climate",
    "Environment",
    "Marketing",
    "E-commerce",
    "Supply Chain",
    "Sports",
    "Social Media",
    "Government",
    "Real Estate",
    "Industrial IoT",
    "General / Unknown",
    "OTHER_DOMAIN"
]


class EvidenceSpan(BaseModel):
    """Traces inference back to exact substrings in user prompt."""
    field: str
    span_text: str
    start_char: int = -1
    end_char: int = -1
    reasoning: str = ""


class FieldConfidence(BaseModel):
    """Confidence and evidence category for an inferred field."""
    field_name: str
    value: Any
    confidence: float = 1.0
    evidence_level: str = EvidenceLevel.EXPLICIT.value
    reasoning: str = ""


class InputConcept(BaseModel):
    """Candidate input feature/concept parsed from prompt."""
    name: str
    description: str = ""
    source_span: str = ""
    confidence: float = 1.0
    explicit_or_inferred: str = "EXPLICIT"  # EXPLICIT or INFERRED


class EntityConcept(BaseModel):
    """Primary or secondary entity being modeled."""
    name: str
    source_span: str = ""
    confidence: float = 1.0
    is_primary: bool = True


class TemporalRequirement(BaseModel):
    """Temporal and sequential parameters."""
    has_temporal_component: bool = False
    temporal_type: str = TemporalType.STATIC.value
    historical_window: Optional[str] = None
    forecast_horizon: Optional[str] = None
    sampling_frequency: Optional[str] = None
    timestamp_requirement: bool = False
    time_order_required: bool = False


class SpatialRequirement(BaseModel):
    """Geographic and spatial scope."""
    requires_spatial_data: bool = False
    spatial_level: str = SpatialLevel.UNKNOWN.value
    spatial_entity: Optional[str] = None


class ConstraintItem(BaseModel):
    """Operational or business constraint."""
    constraint_type: str  # LATENCY, DEPLOYMENT, LICENSE, DATA_SIZE, PRIVACY, INTERPRETABILITY
    description: str
    source_span: str = ""
    is_hard_constraint: bool = False


class SuccessCriterion(BaseModel):
    """Explicit evaluation preference or goal."""
    metric: str
    direction: str = "MAXIMIZE"  # MAXIMIZE, MINIMIZE
    threshold: Optional[str] = None
    priority: str = "HIGH"
    source_span: str = ""


class ClarificationQuestion(BaseModel):
    """Targeted high-information-gain question to resolve ambiguity/unknowns."""
    question_id: str
    question: str
    field_affected: str
    priority: str = "HIGH"  # HIGH, MEDIUM, LOW
    options: List[str] = Field(default_factory=list)
    reasoning: str = ""


class RefinementStep(BaseModel):
    """Audit trail of iterative problem refinement."""
    timestamp: str
    user_input: str
    updated_fields: List[str] = Field(default_factory=list)
    previous_status: str = ""
    new_status: str = ""


class ProblemSpecification(BaseModel):
    """Canonical machine-readable problem specification contract for Phase 19 -> Phase 20."""
    schema_version: str = "1.0"
    problem_id: str
    created_at: str
    original_user_prompt: str
    domain: str = "General / Unknown"
    subdomain: Optional[str] = None
    objective: str = ""
    problem_statement: str = ""
    ml_paradigm: str = MLParadigm.UNKNOWN.value
    task_type: str = TaskType.UNKNOWN.value
    target_concept: Optional[str] = None
    target_status: str = TargetStatus.TARGET_UNKNOWN.value
    target_type: str = TargetType.UNKNOWN.value
    output_description: str = ""
    input_concepts: List[InputConcept] = Field(default_factory=list)
    entity_concepts: List[EntityConcept] = Field(default_factory=list)
    temporal_requirements: TemporalRequirement = Field(default_factory=TemporalRequirement)
    spatial_requirements: SpatialRequirement = Field(default_factory=SpatialRequirement)
    data_modality: str = DataModality.UNKNOWN.value
    label_requirements: str = LabelRequirement.UNKNOWN.value
    label_availability: str = LabelAvailability.UNKNOWN.value
    expected_prediction_horizon: Optional[str] = None
    granularity: Optional[str] = None
    constraints: List[ConstraintItem] = Field(default_factory=list)
    success_criteria: List[SuccessCriterion] = Field(default_factory=list)
    evaluation_preferences: List[str] = Field(default_factory=list)
    deployment_context: str = DeploymentContext.UNKNOWN.value
    risk_sensitivity: bool = False
    risk_context: str = RiskContext.UNKNOWN.value
    known_assumptions: List[str] = Field(default_factory=list)
    unknowns: List[str] = Field(default_factory=list)
    ambiguities: List[str] = Field(default_factory=list)
    clarification_questions: List[ClarificationQuestion] = Field(default_factory=list)
    field_confidence: Dict[str, FieldConfidence] = Field(default_factory=dict)
    evidence_spans: List[EvidenceSpan] = Field(default_factory=list)
    overall_confidence: float = 0.0
    interpretation_status: str = InterpretationStatus.INSUFFICIENT_INFORMATION.value
    refinement_history: List[RefinementStep] = Field(default_factory=list)


SCIENTIFIC_LIMITATIONS = [
    "Natural-language problem interpretation is probabilistic and dependent on input clarity.",
    "Domain classification does not establish regulatory suitability or real-world safety.",
    "Target inference is descriptive and reflects stated intent rather than dataset availability.",
    "Confidence scores represent heuristic model certainty, not mathematical probability guarantees.",
    "Evidence spans attribute inference rationale but cannot verify unstated real-world intentions.",
    "Problem formulation is structurally distinct from dataset validation, discovery, or algorithm selection.",
    "Identified constraints reflect user claims and require empirical testing in downstream phases."
]
