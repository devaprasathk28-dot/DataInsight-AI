"""
Phase 16: Model Benchmarking & Selection Intelligence.
Schemas, Enums, Constants, and Non-Causal Evidence Policies.
"""

from typing import Dict, List, Any, Optional
from enum import Enum


# Evidence Quality levels
class EvidenceQuality(str, Enum):
    STRONG_EVIDENCE = "STRONG_EVIDENCE"
    MODERATE_EVIDENCE = "MODERATE_EVIDENCE"
    LIMITED_EVIDENCE = "LIMITED_EVIDENCE"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


# Benchmark Execution Statuses
class BenchmarkStatus(str, Enum):
    COMPLETED = "COMPLETED"
    PARTIAL_SUCCESS = "PARTIAL_SUCCESS"
    FAILED = "FAILED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


# Candidate Model Recommendation Status
class RecommendationStatus(str, Enum):
    BENCHMARK_WINNER = "BENCHMARK_WINNER"
    RECOMMENDED = "RECOMMENDED"
    PRACTICAL_TIE = "STATISTICAL / PRACTICAL TIE"
    RUNNER_UP = "RUNNER_UP"
    EVALUATED = "EVALUATED"
    DOMINATED = "DOMINATED"
    EVALUATION_FAILURE = "EVALUATION_FAILURE"


# Task Types
TASK_REGRESSION = "regression"
TASK_BINARY = "binary"
TASK_MULTICLASS = "multiclass"
TASK_MULTILABEL = "multilabel"

# Primary metrics by task family
PRIMARY_METRICS_BY_TASK = {
    TASK_REGRESSION: "R2",
    TASK_BINARY: "F1",
    TASK_MULTICLASS: "Macro F1",
    TASK_MULTILABEL: "Micro F1"
}

# Metric optimization direction mapping
METRIC_DIRECTIONS = {
    # Regression
    "MAE": "LOWER_IS_BETTER",
    "RMSE": "LOWER_IS_BETTER",
    "R2": "HIGHER_IS_BETTER",
    "MAPE": "LOWER_IS_BETTER",
    # Binary Classification
    "Accuracy": "HIGHER_IS_BETTER",
    "Precision": "HIGHER_IS_BETTER",
    "Recall": "HIGHER_IS_BETTER",
    "F1": "HIGHER_IS_BETTER",
    "ROC-AUC": "HIGHER_IS_BETTER",
    "PR-AUC": "HIGHER_IS_BETTER",
    # Multiclass Classification
    "Macro F1": "HIGHER_IS_BETTER",
    "Weighted F1": "HIGHER_IS_BETTER",
    "Macro Precision": "HIGHER_IS_BETTER",
    "Macro Recall": "HIGHER_IS_BETTER",
    # Multilabel Classification
    "Micro F1": "HIGHER_IS_BETTER",
    "Hamming Loss": "LOWER_IS_BETTER",
    "Jaccard Score": "HIGHER_IS_BETTER",
    "Subset Accuracy": "HIGHER_IS_BETTER"
}

# Policy Thresholds
MINIMUM_EVALUATION_SAMPLES = 30
PRACTICAL_TIE_TOLERANCE = 0.005  # Delta <= 0.005 on primary metric considered practical tie
DEFAULT_CV_FOLDS = 5
DEFAULT_RANDOM_SEED = 42

# Mandatory Scientific Caveats
MANDATORY_BENCHMARK_CAVEATS = [
    "The benchmark identifies the best-performing candidate under the configured evaluation protocol. It does not establish universal, causal, or guaranteed production superiority.",
    "Cross-validation stability reflects metric consistency across held-out training folds and must not be confused with empirical robustness against external data perturbations.",
    "Empirical robustness scores represent model resilience under simulated synthetic stress and do not guarantee immunity to real-world pipeline corruption.",
    "Feature contributions extracted via explainability engines reflect associative model reliance, not causal domain relationships.",
    "Sample sizes below 30 observations provide insufficient statistical power for reliable model selection."
]
