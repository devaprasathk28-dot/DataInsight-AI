"""
Phase 13: Dataset Drift & Monitoring Schema, Enums, and Constants.
"""

from typing import Dict, List, Any, Optional

# Feature drift statuses
STATUS_NO_DRIFT = "NO_DRIFT"
STATUS_LOW = "LOW"
STATUS_MODERATE = "MODERATE"
STATUS_HIGH = "HIGH"
STATUS_CRITICAL = "CRITICAL"
STATUS_INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
STATUS_NOT_TESTABLE = "NOT_TESTABLE"

ALL_FEATURE_STATUSES = [
    STATUS_NO_DRIFT,
    STATUS_LOW,
    STATUS_MODERATE,
    STATUS_HIGH,
    STATUS_CRITICAL,
    STATUS_INSUFFICIENT_DATA,
    STATUS_NOT_TESTABLE
]

# Overall report severity levels
SEVERITY_LOW = "LOW"
SEVERITY_MODERATE = "MODERATE"
SEVERITY_HIGH = "HIGH"
SEVERITY_CRITICAL = "CRITICAL"

# Internal alert states
ALERT_NO_ALERT = "NO_ALERT"
ALERT_INFO = "INFO"
ALERT_WARNING = "WARNING"
ALERT_CRITICAL = "CRITICAL"

# Default Sample Size Thresholds
DEFAULT_MIN_REFERENCE_SAMPLES = 30
DEFAULT_MIN_CURRENT_SAMPLES = 30

# Statistical significance threshold
DEFAULT_ALPHA = 0.05

# PSI (Population Stability Index) standard monitoring boundaries
PSI_THRESHOLD_MINIMAL = 0.10
PSI_THRESHOLD_MODERATE = 0.25

# Component weights in overall 0-100 Drift Score
DEFAULT_DRIFT_WEIGHTS = {
    "numeric_distribution": 0.25,
    "categorical_distribution": 0.20,
    "schema": 0.20,
    "correlation": 0.10,
    "missingness": 0.10,
    "target": 0.10,
    "cardinality": 0.05
}

# Mandatory statistical caveats and limitations
MANDATORY_STATISTICAL_LIMITATIONS = [
    "Statistical significance does not equate to practical or operational significance.",
    "Large sample sizes can yield statistically significant differences for negligible real-world distribution shifts.",
    "Small sample sizes (< 30 observations) lack statistical power to reliably detect distribution changes.",
    "Dataset drift does not prove model performance degradation; empirical model evaluation is required to measure task impact.",
    "Drift detection identifies associational shifts, not causal mechanisms.",
    "Multiple hypothesis comparisons across many features require False Discovery Rate (FDR) adjustments.",
    "Observed drift may represent expected seasonal, temporal, or business population evolution.",
    "Thresholds (e.g., PSI boundaries, alpha levels) are monitoring heuristics rather than universal laws."
]
