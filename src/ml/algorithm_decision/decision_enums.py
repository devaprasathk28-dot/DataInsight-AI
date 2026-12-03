"""
Phase 27: Algorithm Suitability & Decision Intelligence - Core Enums & Controlled Vocabulary.
Defines canonical suitability states, criterion alignment states, criteria categories,
priorities, directions, and deterministic precedence logic.

CRITICAL INVARIANTS:
- Suitability != Predicted Performance
- No hidden weights, no automatic ranking, no AutoML, no model training.
- Epistemic UNKNOWN and CONFLICT states preserved.
"""

from enum import Enum
from typing import List


class SuitabilityState(str, Enum):
    """
    Deterministic alignment state between an algorithm's documented properties
    and the user's explicit decision criteria.
    NOT a performance prediction score.
    """
    HIGH_ALIGNMENT = "HIGH_ALIGNMENT"
    MODERATE_ALIGNMENT = "MODERATE_ALIGNMENT"
    LOW_ALIGNMENT = "LOW_ALIGNMENT"
    CONDITIONAL_ALIGNMENT = "CONDITIONAL_ALIGNMENT"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    INCOMPATIBLE = "INCOMPATIBLE"
    CONFLICTING = "CONFLICTING"
    NOT_EVALUATED = "NOT_EVALUATED"


class CriterionAlignmentState(str, Enum):
    """
    Fine-grained alignment state for an individual decision criterion.
    """
    SATISFIED = "SATISFIED"
    PARTIALLY_SATISFIED = "PARTIALLY_SATISFIED"
    NOT_SATISFIED = "NOT_SATISFIED"
    UNKNOWN = "UNKNOWN"
    CONFLICTING = "CONFLICTING"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class CriterionPriority(str, Enum):
    """Priority level explicitly assigned by user."""
    REQUIRED = "REQUIRED"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    NOT_SPECIFIED = "NOT_SPECIFIED"


class CriterionDirection(str, Enum):
    """User preference direction for a criterion."""
    REQUIRED = "REQUIRED"
    PREFERRED = "PREFERRED"
    AVOID = "AVOID"
    NEUTRAL = "NEUTRAL"


class CriterionCategory(str, Enum):
    """Category classification for decision criteria."""
    INTERPRETABILITY = "INTERPRETABILITY"
    COMPUTATIONAL_COST = "COMPUTATIONAL_COST"
    DEPLOYMENT = "DEPLOYMENT"
    DATA_HANDLING = "DATA_HANDLING"
    OUTPUT_CAPABILITIES = "OUTPUT_CAPABILITIES"
    ROBUSTNESS = "ROBUSTNESS"
    GOVERNANCE_LICENSING = "GOVERNANCE_LICENSING"
    OPERATIONAL_CONSTRAINTS = "OPERATIONAL_CONSTRAINTS"
    CUSTOM = "CUSTOM"


class InterpretabilitySupportLevel(str, Enum):
    """Documented interpretability characteristics."""
    DIRECTLY_SUPPORTED = "DIRECTLY_SUPPORTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    IMPLEMENTATION_DEPENDENT = "IMPLEMENTATION_DEPENDENT"
    UNKNOWN = "UNKNOWN"
    NOT_SUPPORTED = "NOT_SUPPORTED"


class ComputationalLevel(str, Enum):
    """Descriptive computational overhead level."""
    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    UNKNOWN = "UNKNOWN"


# Deterministic precedence order for resolving composite suitability status
# Precedence: INCOMPATIBLE > CONFLICTING > INSUFFICIENT_EVIDENCE > CONDITIONAL_ALIGNMENT > LOW_ALIGNMENT > MODERATE_ALIGNMENT > HIGH_ALIGNMENT > NOT_EVALUATED
SUITABILITY_PRECEDENCE_ORDER: List[SuitabilityState] = [
    SuitabilityState.INCOMPATIBLE,
    SuitabilityState.CONFLICTING,
    SuitabilityState.INSUFFICIENT_EVIDENCE,
    SuitabilityState.CONDITIONAL_ALIGNMENT,
    SuitabilityState.LOW_ALIGNMENT,
    SuitabilityState.MODERATE_ALIGNMENT,
    SuitabilityState.HIGH_ALIGNMENT,
    SuitabilityState.NOT_EVALUATED,
]


def resolve_aggregate_suitability_state(
    evaluations_alignments: List[CriterionAlignmentState],
    has_unmet_hard_constraint: bool,
    is_upstream_incompatible: bool,
    has_conflicts: bool,
    has_required_unknown: bool,
    has_conditionals: bool,
    satisfied_ratio: float,
) -> SuitabilityState:
    """
    Deterministic rule-based composite suitability computation.
    Completely transparent with NO hidden weights.
    
    Rules:
    1. Upstream INCOMPATIBLE or unmet hard constraint -> INCOMPATIBLE
    2. Unresolved conflicts in criteria -> CONFLICTING
    3. Required criterion is UNKNOWN -> INSUFFICIENT_EVIDENCE
    4. Has unresolved conditional prerequisites -> CONDITIONAL_ALIGNMENT
    5. High ratio (>= 0.75) of satisfied preferred/high criteria -> HIGH_ALIGNMENT
    6. Moderate ratio (>= 0.40) -> MODERATE_ALIGNMENT
    7. Low ratio (< 0.40) -> LOW_ALIGNMENT
    8. No evaluations -> NOT_EVALUATED
    """
    if is_upstream_incompatible or has_unmet_hard_constraint:
        return SuitabilityState.INCOMPATIBLE
    
    if has_conflicts:
        return SuitabilityState.CONFLICTING
        
    if has_required_unknown:
        return SuitabilityState.INSUFFICIENT_EVIDENCE
        
    if has_conditionals:
        return SuitabilityState.CONDITIONAL_ALIGNMENT
        
    if not evaluations_alignments:
        return SuitabilityState.NOT_EVALUATED
        
    if satisfied_ratio >= 0.75:
        return SuitabilityState.HIGH_ALIGNMENT
    elif satisfied_ratio >= 0.40:
        return SuitabilityState.MODERATE_ALIGNMENT
    else:
        return SuitabilityState.LOW_ALIGNMENT
