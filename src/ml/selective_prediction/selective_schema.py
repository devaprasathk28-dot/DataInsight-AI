"""
Phase 18: Prediction Risk, Selective Prediction & Abstention Intelligence Schema.
Defines enums, prototype thresholds, metrics, and mandatory scientific caveats
for empirical selective prediction and abstention analysis.
"""

from enum import Enum
from typing import Dict, List, Any, Optional
from pydantic import BaseModel, Field


class SelectiveStatus(str, Enum):
    READY = "READY"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    PROBABILITY_UNAVAILABLE = "PROBABILITY_UNAVAILABLE"
    SELECTIVE_PREDICTION_NOT_APPLICABLE = "SELECTIVE_PREDICTION_NOT_APPLICABLE"
    LOW_SUPPORT = "LOW_SUPPORT"
    PARTIAL_ANALYSIS = "PARTIAL_ANALYSIS"
    CALIBRATION_UNAVAILABLE = "CALIBRATION_UNAVAILABLE"


class PredictionRiskCategory(str, Enum):
    VERY_HIGH_CONFIDENCE = "VERY_HIGH_CONFIDENCE"  # >= 0.90
    HIGH_CONFIDENCE = "HIGH_CONFIDENCE"            # 0.80 - 0.90
    MODERATE_CONFIDENCE = "MODERATE_CONFIDENCE"    # 0.60 - 0.80
    LOW_CONFIDENCE = "LOW_CONFIDENCE"              # < 0.60


class ReviewFlagReason(str, Enum):
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    HIGH_CONFIDENCE_ERROR = "HIGH_CONFIDENCE_ERROR"
    ABSTAINED = "ABSTAINED"
    CLASS_SPECIFIC_HIGH_RISK = "CLASS_SPECIFIC_HIGH_RISK"
    OUT_OF_DISTRIBUTION = "OUT_OF_DISTRIBUTION"


class MultilabelAggregationRule(str, Enum):
    MIN_LABEL_CONFIDENCE = "MIN_LABEL_CONFIDENCE"
    MEAN_LABEL_CONFIDENCE = "MEAN_LABEL_CONFIDENCE"


# -------------------------------------------------------------------------
# CONSTANTS & CONFIGURABLE THRESHOLDS
# -------------------------------------------------------------------------

# Sample size safety guard (evaluations below this return INSUFFICIENT_EVIDENCE)
MINIMUM_SELECTIVE_SAMPLES: int = 30

# Accepted subset support guards
MINIMUM_ACCEPTED_SAMPLE_SUPPORT: int = 30    # Below this: marked LOW_SUPPORT
MINIMUM_ACCEPTED_SAMPLE_CRITICAL: int = 10   # Below this: marked INSUFFICIENT_ACCEPTED_SAMPLE

# Default coverage evaluation grid (0.10 to 1.00)
DEFAULT_COVERAGE_GRID: List[float] = [
    0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00
]

# Key coverage evaluation checkpoints
KEY_COVERAGE_CHECKPOINTS: List[float] = [1.00, 0.90, 0.80, 0.70, 0.50, 0.30]

# Default confidence-based abstention rejection thresholds
DEFAULT_CONFIDENCE_THRESHOLDS: List[float] = [
    0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95
]

# Confidence buckets for histogram / calibration distribution
DEFAULT_CONFIDENCE_BUCKETS: List[Dict[str, Any]] = [
    {"name": "0.0-0.1", "lower": 0.0, "upper": 0.1},
    {"name": "0.1-0.2", "lower": 0.1, "upper": 0.2},
    {"name": "0.2-0.3", "lower": 0.2, "upper": 0.3},
    {"name": "0.3-0.4", "lower": 0.3, "upper": 0.4},
    {"name": "0.4-0.5", "lower": 0.4, "upper": 0.5},
    {"name": "0.5-0.6", "lower": 0.5, "upper": 0.6},
    {"name": "0.6-0.7", "lower": 0.6, "upper": 0.7},
    {"name": "0.7-0.8", "lower": 0.7, "upper": 0.8},
    {"name": "0.8-0.9", "lower": 0.8, "upper": 0.9},
    {"name": "0.9-1.0", "lower": 0.9, "upper": 1.0},
]

# High-confidence error checkpoints
HIGH_CONFIDENCE_THRESHOLDS: List[float] = [0.80, 0.90, 0.95]

# Configurable risk-target grid
DEFAULT_RISK_TARGETS: List[float] = [0.05, 0.10, 0.20]
DEFAULT_MIN_COVERAGE_TARGETS: List[float] = [0.50, 0.70, 0.80]

# Mandatory non-causal scientific caveats
MANDATORY_SELECTIVE_CAVEATS: List[str] = [
    "Selective prediction and abstention results represent empirical benchmark observations under the specified evaluation protocol. They do not guarantee future or production correctness.",
    "Abstention rate and selective risk describe an empirical trade-off: rejecting low-confidence predictions reduces observed risk only among the retained subset.",
    "Observed benchmark operating points identify empirical combinations of coverage and risk on the evaluated split. They do not constitute an automatic or recommended production policy.",
    "A lower AURC indicates lower empirical selective risk across evaluated coverage levels, but does not prove real-world model safety or robustness under distribution shift.",
    "Correlation between dataset drift or perturbation and selective-risk degradation does not establish causation."
]
