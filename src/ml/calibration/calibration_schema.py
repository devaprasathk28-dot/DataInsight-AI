"""
Phase 17: Model Calibration & Decision Reliability Schema.
Defines enums, prototype thresholds, metrics, and mandatory scientific caveats
for empirical probability calibration and decision reliability evaluation.
"""

from enum import Enum
from typing import Dict, List, Any


class CalibrationStatus(str, Enum):
    WELL_CALIBRATED = "WELL_CALIBRATED"
    MODERATE_CALIBRATION_ERROR = "MODERATE_CALIBRATION_ERROR"
    HIGH_CALIBRATION_ERROR = "HIGH_CALIBRATION_ERROR"
    SEVERE_CALIBRATION_ERROR = "SEVERE_CALIBRATION_ERROR"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    PROBABILITY_UNAVAILABLE = "PROBABILITY_UNAVAILABLE"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class CalibrationMethod(str, Enum):
    NONE = "none"
    SIGMOID = "sigmoid"       # Platt scaling
    ISOTONIC = "isotonic"     # Non-parametric isotonic regression


class ProbabilityType(str, Enum):
    PREDICT_PROBA = "predict_proba"
    DECISION_FUNCTION = "decision_function"
    UNAVAILABLE = "unavailable"


# -------------------------------------------------------------------------
# CONSTANTS & CONFIGURABLE INTERPRETATION THRESHOLDS
# -------------------------------------------------------------------------

# Prototype Expected Calibration Error (ECE) interpretation thresholds
ECE_THRESHOLD_WELL_CALIBRATED: float = 0.05
ECE_THRESHOLD_MODERATE: float = 0.10
ECE_THRESHOLD_HIGH: float = 0.20

# Sample size safety guard (evaluations below this return INSUFFICIENT_EVIDENCE)
MINIMUM_CALIBRATION_SAMPLES: int = 30
MINIMUM_CALIBRATION_BIN_SAMPLES: int = 3

# Default number of probability bins for ECE and reliability diagrams
DEFAULT_CALIBRATION_BINS: int = 10

# Default binary decision threshold evaluation points
DEFAULT_THRESHOLD_SWEEP: List[float] = [
    0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90
]

# Confidence buckets for error analysis
CONFIDENCE_BUCKETS: List[Dict[str, Any]] = [
    {"name": "0-20%", "lower": 0.0, "upper": 0.2},
    {"name": "20-40%", "lower": 0.2, "upper": 0.4},
    {"name": "40-60%", "lower": 0.4, "upper": 0.6},
    {"name": "60-80%", "lower": 0.6, "upper": 0.8},
    {"name": "80-100%", "lower": 0.8, "upper": 1.0},
]

# High-Confidence Error trigger: confidence >= 80% with error rate > 15% (min 3 samples)
HIGH_CONFIDENCE_THRESHOLD: float = 0.80
HIGH_CONFIDENCE_ERROR_RATE_THRESHOLD: float = 0.15
MIN_SAMPLES_FOR_ERROR_ALERT: int = 3

# Mandatory non-causal scientific caveats
MANDATORY_CALIBRATION_CAVEATS: List[str] = [
    "Calibration describes empirical agreement between predicted probabilities and observed outcomes under the specified evaluation protocol. It does not establish future or production reliability.",
    "Empirical calibration is distinct from discrimination and accuracy. A model can have high accuracy with poor probability calibration or lower accuracy with close probability alignment.",
    "Optimal observed threshold maximizes the specified metric on the evaluation benchmark and does not represent an unconditioned production recommendation without operational cost modeling.",
    "Evaluations with small sample sizes or empty bins carry elevated uncertainty; reported metrics are specific to the observed split."
]
