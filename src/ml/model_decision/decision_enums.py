"""
Phase 29: Empirical Evidence Synthesis & Model Decision Intelligence - Canonical Enums.

Defines all standardized categorical states and dimensions for Phase 29.
CRITICAL INVARIANTS:
- No hidden weights or implicit scoring.
- Empirical Evidence Synthesis != Automatic Selection.
- No 'BEST', 'WINNER', 'RECOMMENDED', or 'OPTIMAL' states.
- UNKNOWN and CONFLICTING states are first-class citizens.
"""

from enum import Enum


class AnalysisStatus(str, Enum):
    """Lifecycle status of a Phase 29 Empirical Decision Analysis."""
    PLANNED = "PLANNED"
    VALIDATING = "VALIDATING"
    READY = "READY"
    ANALYZING = "ANALYZING"
    COMPLETED = "COMPLETED"
    PARTIALLY_COMPLETED = "PARTIALLY_COMPLETED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    CONFLICTING = "CONFLICTING"
    INVALID = "INVALID"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    SUPERSEDED = "SUPERSEDED"


class EligibilityStatus(str, Enum):
    """Eligibility status of an experiment for decision synthesis."""
    PASS = "PASS"
    PARTIAL = "PARTIAL"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"
    CONFLICTING = "CONFLICTING"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class EligibilityDimension(str, Enum):
    """The 11 mandatory dimensions for experiment eligibility verification."""
    EXPERIMENT_COMPLETENESS = "EXPERIMENT_COMPLETENESS"
    PROTOCOL_VALIDITY = "PROTOCOL_VALIDITY"
    LEAKAGE_STATUS = "LEAKAGE_STATUS"
    METRIC_APPLICABILITY = "METRIC_APPLICABILITY"
    DATASET_VERSION_MATCH = "DATASET_VERSION_MATCH"
    PROBLEM_MATCH = "PROBLEM_MATCH"
    TARGET_MATCH = "TARGET_MATCH"
    FEATURE_POLICY_MATCH = "FEATURE_POLICY_MATCH"
    SPLIT_VALIDITY = "SPLIT_VALIDITY"
    REPRODUCIBILITY_STATUS = "REPRODUCIBILITY_STATUS"
    FAILURE_STATUS = "FAILURE_STATUS"


class ComparabilityStatus(str, Enum):
    """Status indicating whether two or more experiments can be directly compared."""
    DIRECTLY_COMPARABLE = "DIRECTLY_COMPARABLE"
    CONDITIONALLY_COMPARABLE = "CONDITIONALLY_COMPARABLE"
    NOT_COMPARABLE = "NOT_COMPARABLE"
    UNKNOWN = "UNKNOWN"
    CONFLICTING = "CONFLICTING"


class ComparabilityDimension(str, Enum):
    """Dimensions evaluated when assessing experimental comparability."""
    PROBLEM = "PROBLEM"
    DATASET = "DATASET"
    DATASET_VERSION = "DATASET_VERSION"
    TARGET = "TARGET"
    FEATURE_POLICY = "FEATURE_POLICY"
    PREPROCESSING = "PREPROCESSING"
    SPLIT_STRATEGY = "SPLIT_STRATEGY"
    CV_CONFIGURATION = "CV_CONFIGURATION"
    RANDOM_SEED_POLICY = "RANDOM_SEED_POLICY"
    METRIC_DEFINITION = "METRIC_DEFINITION"
    EVALUATION_PROTOCOL = "EVALUATION_PROTOCOL"


class CriterionEvaluationStatus(str, Enum):
    """Outcome status for empirical criterion evaluation against measured evidence."""
    SATISFIED = "SATISFIED"
    PARTIALLY_SATISFIED = "PARTIALLY_SATISFIED"
    NOT_SATISFIED = "NOT_SATISFIED"
    UNKNOWN = "UNKNOWN"
    CONFLICTING = "CONFLICTING"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class ParetoStatus(str, Enum):
    """Pareto frontier classification (mathematical relationship only, not a recommendation)."""
    PARETO_EFFICIENT = "PARETO_EFFICIENT"
    DOMINATED = "DOMINATED"
    UNKNOWN = "UNKNOWN"


class TradeoffStatus(str, Enum):
    """Status of trade-off identification between candidate alternatives."""
    TRADEOFF_PRESENT = "TRADEOFF_PRESENT"
    NO_TRADEOFF = "NO_TRADEOFF"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    CONFLICTING = "CONFLICTING"


class DifferenceStatus(str, Enum):
    """Distinction between measured numerical difference and empirical significance."""
    OBSERVED_DIFFERENCE = "OBSERVED_DIFFERENCE"
    UNCERTAINTY_OVERLAP = "UNCERTAINTY_OVERLAP"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    CONFLICTING_EVIDENCE = "CONFLICTING_EVIDENCE"


class MetricDirection(str, Enum):
    """Directionality for comparison metrics."""
    HIGHER_IS_BETTER = "HIGHER_IS_BETTER"
    LOWER_IS_BETTER = "LOWER_IS_BETTER"
    TARGET_RANGE = "TARGET_RANGE"
    NON_DIRECTIONAL = "NON_DIRECTIONAL"


class RobustnessDimension(str, Enum):
    """Dimensions of empirical robustness evidence."""
    SEED_STABILITY = "SEED_STABILITY"
    FOLD_STABILITY = "FOLD_STABILITY"
    RUN_STABILITY = "RUN_STABILITY"
    DISTRIBUTION_SHIFT = "DISTRIBUTION_SHIFT"
    PERTURBATION = "PERTURBATION"
    MISSINGNESS_SENSITIVITY = "MISSINGNESS_SENSITIVITY"
    NOISE_SENSITIVITY = "NOISE_SENSITIVITY"
    FAILURE_RATE = "FAILURE_RATE"


class ResourceDimension(str, Enum):
    """Dimensions of measured computational resources."""
    TRAINING_TIME = "TRAINING_TIME"
    INFERENCE_TIME = "INFERENCE_TIME"
    PEAK_MEMORY = "PEAK_MEMORY"
    CPU_TIME = "CPU_TIME"
    GPU_TIME = "GPU_TIME"
    DISK_USAGE = "DISK_USAGE"
    PARAMETER_COUNT = "PARAMETER_COUNT"
    MODEL_SIZE = "MODEL_SIZE"


class EvidenceSourceType(str, Enum):
    """Origin type for decision evidence nodes."""
    PHASE_25_CAPABILITY = "PHASE_25_CAPABILITY"
    PHASE_26_COMPATIBILITY = "PHASE_26_COMPATIBILITY"
    PHASE_27_SUITABILITY = "PHASE_27_SUITABILITY"
    PHASE_28_EXPERIMENT = "PHASE_28_EXPERIMENT"
    PHASE_28_FOLD = "PHASE_28_FOLD"
    PHASE_28_RESOURCE = "PHASE_28_RESOURCE"
    PHASE_28_FAILURE = "PHASE_28_FAILURE"
    PHASE_28_UNCERTAINTY = "PHASE_28_UNCERTAINTY"
    EXTERNAL_BENCHMARK = "EXTERNAL_BENCHMARK"
    DERIVED_SYNTHESIS = "DERIVED_SYNTHESIS"
