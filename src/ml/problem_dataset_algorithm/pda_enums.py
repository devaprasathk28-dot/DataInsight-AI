"""
Phase 26: Problem–Dataset–Algorithm Intelligence - Core Enums & Controlled Vocabulary.
Defines canonical statuses, requirement types, conflict types, and precedence rules.
Strictly decoupled from algorithm ranking, scoring, recommendation, or model fitting.
"""

from enum import Enum
from typing import List


class PDACompatibilityStatus(str, Enum):
    """
    Deterministic compatibility status for a Problem–Dataset–Algorithm combination.
    Preserves fine-grained epistemic states without collapsing into binary or numeric scores.
    """
    COMPATIBLE = "COMPATIBLE"
    PARTIALLY_COMPATIBLE = "PARTIALLY_COMPATIBLE"
    CONDITIONAL = "CONDITIONAL"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    INCOMPATIBLE = "INCOMPATIBLE"
    CONFLICTING = "CONFLICTING"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class PDARequirementType(str, Enum):
    """
    Controlled vocabulary of requirement and capability dimensions evaluated across
    Problem, Dataset, and Algorithm layers.
    """
    TASK_COMPATIBILITY = "TASK_COMPATIBILITY"
    PARADIGM_COMPATIBILITY = "PARADIGM_COMPATIBILITY"
    MODALITY_COMPATIBILITY = "MODALITY_COMPATIBILITY"
    FEATURE_TYPE_COMPATIBILITY = "FEATURE_TYPE_COMPATIBILITY"
    TARGET_COMPATIBILITY = "TARGET_COMPATIBILITY"
    MISSING_VALUES_COMPATIBILITY = "MISSING_VALUES_COMPATIBILITY"
    SCALING_COMPATIBILITY = "SCALING_COMPATIBILITY"
    ENCODING_COMPATIBILITY = "ENCODING_COMPATIBILITY"
    MULTICLASS_COMPATIBILITY = "MULTICLASS_COMPATIBILITY"
    MULTILABEL_COMPATIBILITY = "MULTILABEL_COMPATIBILITY"
    MULTIOUTPUT_COMPATIBILITY = "MULTIOUTPUT_COMPATIBILITY"
    TEMPORAL_COMPATIBILITY = "TEMPORAL_COMPATIBILITY"
    SPATIAL_COMPATIBILITY = "SPATIAL_COMPATIBILITY"
    SAMPLE_SIZE_COMPATIBILITY = "SAMPLE_SIZE_COMPATIBILITY"
    COMPUTATIONAL_COMPATIBILITY = "COMPUTATIONAL_COMPATIBILITY"
    DEPLOYMENT_COMPATIBILITY = "DEPLOYMENT_COMPATIBILITY"
    BUNDLE_RELATIONSHIP_COMPATIBILITY = "BUNDLE_RELATIONSHIP_COMPATIBILITY"
    BUNDLE_GRANULARITY_COMPATIBILITY = "BUNDLE_GRANULARITY_COMPATIBILITY"
    BUNDLE_TEMPORAL_COMPATIBILITY = "BUNDLE_TEMPORAL_COMPATIBILITY"
    BUNDLE_SPATIAL_COMPATIBILITY = "BUNDLE_SPATIAL_COMPATIBILITY"
    BUNDLE_GOVERNANCE_COMPATIBILITY = "BUNDLE_GOVERNANCE_COMPATIBILITY"
    IMPLEMENTATION_COMPATIBILITY = "IMPLEMENTATION_COMPATIBILITY"
    INTERPRETABILITY_COMPATIBILITY = "INTERPRETABILITY_COMPATIBILITY"
    EXPLAINABILITY_COMPATIBILITY = "EXPLAINABILITY_COMPATIBILITY"
    DATA_QUALITY_COMPATIBILITY = "DATA_QUALITY_COMPATIBILITY"
    ROBUSTNESS_COMPATIBILITY = "ROBUSTNESS_COMPATIBILITY"


class ConflictSeverity(str, Enum):
    """Severity classification for conflicting evidence."""
    CRITICAL = "CRITICAL"
    WARNING = "WARNING"
    INFORMATIONAL = "INFORMATIONAL"


class ConflictResolutionStatus(str, Enum):
    """Resolution status of conflicting evidence."""
    UNRESOLVED = "UNRESOLVED"
    RESOLVED = "RESOLVED"
    FLAGGED = "FLAGGED"


# Deterministic precedence order for resolving aggregate compatibility status
# Precedence: CONFLICTING > INCOMPATIBLE > INSUFFICIENT_EVIDENCE > CONDITIONAL > PARTIALLY_COMPATIBLE > COMPATIBLE > NOT_APPLICABLE
STATUS_PRECEDENCE_ORDER: List[PDACompatibilityStatus] = [
    PDACompatibilityStatus.CONFLICTING,
    PDACompatibilityStatus.INCOMPATIBLE,
    PDACompatibilityStatus.INSUFFICIENT_EVIDENCE,
    PDACompatibilityStatus.CONDITIONAL,
    PDACompatibilityStatus.PARTIALLY_COMPATIBLE,
    PDACompatibilityStatus.COMPATIBLE,
    PDACompatibilityStatus.NOT_APPLICABLE,
]


def resolve_aggregate_status(statuses: List[PDACompatibilityStatus]) -> PDACompatibilityStatus:
    """
    Computes deterministic aggregate compatibility status based on strict precedence.
    Does not drop individual evaluations or erase nuanced evidence.
    """
    if not statuses:
        return PDACompatibilityStatus.INSUFFICIENT_EVIDENCE
    
    # Filter out NOT_APPLICABLE if other statuses exist
    applicable_statuses = [s for s in statuses if s != PDACompatibilityStatus.NOT_APPLICABLE]
    if not applicable_statuses:
        return PDACompatibilityStatus.NOT_APPLICABLE

    for priority_status in STATUS_PRECEDENCE_ORDER:
        if priority_status in applicable_statuses:
            return priority_status

    return PDACompatibilityStatus.INSUFFICIENT_EVIDENCE
