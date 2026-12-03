"""
Phase 14: Empirical Model Performance Monitoring & Drift Impact Engine.
Schemas, Enums, Constants, and Non-Causal Monitoring Policies.
"""

from typing import Dict, List, Any, Optional
from enum import Enum


# Performance statuses
class PerformanceStatus(str, Enum):
    STABLE = "STABLE"
    IMPROVED = "IMPROVED"
    DEGRADED = "DEGRADED"
    CRITICALLY_DEGRADED = "CRITICALLY_DEGRADED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


# Empirical impact severity categories
class ImpactLevel(str, Enum):
    NO_EVIDENCE = "NO_EVIDENCE"
    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


# Metric optimization direction
class MetricDirection(str, Enum):
    HIGHER_IS_BETTER = "HIGHER_IS_BETTER"
    LOWER_IS_BETTER = "LOWER_IS_BETTER"


# Task types supported
TASK_REGRESSION = "regression"
TASK_BINARY = "binary"
TASK_MULTICLASS = "multiclass"
TASK_MULTILABEL = "multilabel"

# Primary metrics by task
PRIMARY_METRICS_BY_TASK = {
    TASK_REGRESSION: "R2",
    TASK_BINARY: "F1",
    TASK_MULTICLASS: "Macro F1",
    TASK_MULTILABEL: "Micro F1"
}

# Metric direction mapping
METRIC_DIRECTIONS = {
    # Regression
    "MAE": MetricDirection.LOWER_IS_BETTER,
    "RMSE": MetricDirection.LOWER_IS_BETTER,
    "R2": MetricDirection.HIGHER_IS_BETTER,
    "MAPE": MetricDirection.LOWER_IS_BETTER,
    # Binary Classification
    "Accuracy": MetricDirection.HIGHER_IS_BETTER,
    "Precision": MetricDirection.HIGHER_IS_BETTER,
    "Recall": MetricDirection.HIGHER_IS_BETTER,
    "F1": MetricDirection.HIGHER_IS_BETTER,
    "ROC-AUC": MetricDirection.HIGHER_IS_BETTER,
    "PR-AUC": MetricDirection.HIGHER_IS_BETTER,
    # Multiclass Classification
    "Macro F1": MetricDirection.HIGHER_IS_BETTER,
    "Weighted F1": MetricDirection.HIGHER_IS_BETTER,
    "Macro Precision": MetricDirection.HIGHER_IS_BETTER,
    "Macro Recall": MetricDirection.HIGHER_IS_BETTER,
    # Multilabel Classification
    "Micro F1": MetricDirection.HIGHER_IS_BETTER,
    "Hamming Loss": MetricDirection.LOWER_IS_BETTER,
    "Jaccard Score": MetricDirection.HIGHER_IS_BETTER,
    "Subset Accuracy": MetricDirection.HIGHER_IS_BETTER
}

# Default sample size safeguard
MINIMUM_EVALUATION_SAMPLES = 30

# Prototype scoring policy weights (sum = 1.0)
DEFAULT_IMPACT_WEIGHTS = {
    "performance_change": 0.50,
    "drift_evidence": 0.20,
    "target_drift": 0.10,
    "feature_importance_breadth": 0.10,
    "statistical_confidence": 0.10
}

# Degradation thresholds
DEGRADATION_THRESHOLD_MODERATE = 0.05       # absolute drop > 0.05 or relative > 5%
DEGRADATION_THRESHOLD_CRITICAL = 0.20       # absolute drop > 0.20 or relative > 25%

# Mandatory statistical caveats for non-causal reporting
MANDATORY_MONITORING_LIMITATIONS = [
    "Statistical dataset drift does NOT automatically cause model performance degradation.",
    "Empirical performance changes are observational associations under a dataset transition, not causal proof.",
    "A model may degrade despite low drift if shifts occur in key non-linear boundary regions.",
    "A model may remain stable despite high drift if features with distribution changes are non-predictive.",
    "Bootstrap confidence intervals reflect sample uncertainty, not ground truth over time.",
    "Small sample sizes (< 30 observations) lack adequate statistical power for reliable performance evaluation.",
    "Performance comparisons must hold task type, target semantics, and preprocessing protocols constant.",
    "Do not automatically retrain models without investigating root cause, data quality, and label integrity."
]
