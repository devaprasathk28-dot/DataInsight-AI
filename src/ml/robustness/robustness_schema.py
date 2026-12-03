"""
Phase 15: Model Robustness & Resilience Benchmark.
Schemas, Enums, Constants, Intensity Definitions, and Scientific Caveats.
"""

from typing import Dict, List, Any, Optional
from enum import Enum


class RobustnessStatus(str, Enum):
    ROBUST = "ROBUST"
    SLIGHT_DEGRADATION = "SLIGHT_DEGRADATION"
    MODERATE_DEGRADATION = "MODERATE_DEGRADATION"
    HIGH_DEGRADATION = "HIGH_DEGRADATION"
    SEVERE_DEGRADATION = "SEVERE_DEGRADATION"
    IMPROVED = "IMPROVED"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    EVALUATION_FAILURE = "EVALUATION_FAILURE"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class PerturbationCategory(str, Enum):
    MISSINGNESS = "missingness"
    OUTLIERS = "outliers"
    DISTRIBUTION_SHIFT = "distribution_shift"
    CATEGORY_SHIFT = "category_shift"
    NOISE = "noise"
    CLASS_IMBALANCE = "class_imbalance"


# Task types
TASK_REGRESSION = "regression"
TASK_BINARY = "binary"
TASK_MULTICLASS = "multiclass"
TASK_MULTILABEL = "multilabel"

# Primary metrics by task (consistent with Phase 14)
PRIMARY_METRICS_BY_TASK = {
    TASK_REGRESSION: "R2",
    TASK_BINARY: "F1",
    TASK_MULTICLASS: "Macro F1",
    TASK_MULTILABEL: "Micro F1"
}

# Standard intensity levels for each scenario
DEFAULT_INTENSITIES: Dict[str, List[float]] = {
    PerturbationCategory.MISSINGNESS.value: [0.0, 0.05, 0.10, 0.20, 0.30, 0.50],
    PerturbationCategory.OUTLIERS.value: [0.0, 0.01, 0.02, 0.05, 0.10],
    PerturbationCategory.DISTRIBUTION_SHIFT.value: [0.0, 0.10, 0.25, 0.50, 1.00],
    PerturbationCategory.CATEGORY_SHIFT.value: [0.0, 0.05, 0.10, 0.20, 0.30],
    PerturbationCategory.NOISE.value: [0.0, 0.10, 0.25, 0.50, 1.00],
    PerturbationCategory.CLASS_IMBALANCE.value: [1.0, 0.80, 0.50, 0.30, 0.10]
}

# Human-readable labels for intensity levels
INTENSITY_LABELS: Dict[str, Dict[float, str]] = {
    PerturbationCategory.MISSINGNESS.value: {
        0.0: "0% (Baseline)", 0.05: "5%", 0.10: "10%", 0.20: "20%", 0.30: "30%", 0.50: "50%"
    },
    PerturbationCategory.OUTLIERS.value: {
        0.0: "0% (Baseline)", 0.01: "1%", 0.02: "2%", 0.05: "5%", 0.10: "10%"
    },
    PerturbationCategory.DISTRIBUTION_SHIFT.value: {
        0.0: "0.0 sigma (Baseline)", 0.10: "0.10 sigma", 0.25: "0.25 sigma", 0.50: "0.50 sigma", 1.00: "1.00 sigma"
    },
    PerturbationCategory.CATEGORY_SHIFT.value: {
        0.0: "0% (Baseline)", 0.05: "5%", 0.10: "10%", 0.20: "20%", 0.30: "30%"
    },
    PerturbationCategory.NOISE.value: {
        0.0: "0.0 sigma (Baseline)", 0.10: "0.10 sigma", 0.25: "0.25 sigma", 0.50: "0.50 sigma", 1.00: "1.00 sigma"
    },
    PerturbationCategory.CLASS_IMBALANCE.value: {
        1.0: "100% (Baseline)", 0.80: "80% minority", 0.50: "50% minority", 0.30: "30% minority", 0.10: "10% minority"
    }
}

# Degradation threshold boundaries (percentages)
THRESHOLD_ROBUST_MAX = 5.0            # 0-5%
THRESHOLD_SLIGHT_MAX = 15.0           # >5-15%
THRESHOLD_MODERATE_MAX = 30.0         # >15-30%
THRESHOLD_HIGH_MAX = 50.0             # >30-50%
# >50% is SEVERE_DEGRADATION

MINIMUM_EVALUATION_SAMPLES = 30

MANDATORY_ROBUSTNESS_CAVEATS: List[str] = [
    "Robustness benchmark results are empirical stress-test observations under simulated perturbations and do not guarantee real-world or production reliability.",
    "Observed degradation under perturbation reflects sensitivity of the specific evaluated pipeline, not causal proof of real-world failure mechanisms.",
    "Perturbation scenarios are applied strictly to copies of evaluation data without modifying the reference training baseline.",
    "Fixed-model evaluation tests the resilience of the currently fitted model without refitting preprocessing or retraining.",
    "Small sample sizes (< 30 observations) lack adequate statistical power for reliable robustness conclusions.",
    "Synthetic missingness, noise, and outlier perturbations provide controlled benchmarks rather than exact simulations of complex operational data corruption."
]
