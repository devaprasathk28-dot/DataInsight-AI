"""Phase 28 — Uncertainty Engine.

Calculates uncertainty metrics:
- Fold variability (mean, std, median, IQR, min, max)
- Non-parametric Bootstrap confidence intervals
- Repeated cross-validation variability
- Paired fold difference estimation
"""

from typing import Dict, List, Optional, Tuple
import numpy as np

from src.ml.algorithm_evaluation.evaluation_enums import UncertaintyMethod
from src.ml.algorithm_evaluation.evaluation_schemas import UncertaintyResult


class UncertaintyEngine:
    """Computes empirical uncertainty quantification across validation folds and bootstrap runs."""

    @staticmethod
    def calculate_fold_statistics(values: List[float]) -> Dict[str, float]:
        """Calculates descriptive summary statistics across folds."""
        if not values:
            return {
                "mean": 0.0,
                "std": 0.0,
                "median": 0.0,
                "min": 0.0,
                "max": 0.0,
                "iqr": 0.0,
                "sample_count": 0,
            }
        arr = np.asarray(values, dtype=float)
        q75, q25 = np.percentile(arr, [75, 25]) if len(arr) > 1 else (arr[0], arr[0])
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            "median": float(np.median(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "iqr": float(q75 - q25),
            "sample_count": len(arr),
        }

    @staticmethod
    def compute_bootstrap_ci(
        values: List[float],
        metric_name: str,
        confidence_level: float = 0.95,
        n_bootstraps: int = 1000,
        random_seed: int = 42,
    ) -> UncertaintyResult:
        """Computes a non-parametric bootstrap confidence interval for a metric."""
        if not values:
            return UncertaintyResult(
                metric_name=metric_name,
                estimate=0.0,
                lower_bound=0.0,
                upper_bound=0.0,
                confidence_level=confidence_level,
                method=UncertaintyMethod.BOOTSTRAP_CI,
                sample_count=0,
            )

        arr = np.asarray(values, dtype=float)
        n = len(arr)
        if n == 1:
            return UncertaintyResult(
                metric_name=metric_name,
                estimate=float(arr[0]),
                lower_bound=float(arr[0]),
                upper_bound=float(arr[0]),
                confidence_level=confidence_level,
                method=UncertaintyMethod.BOOTSTRAP_CI,
                sample_count=1,
            )

        rng = np.random.RandomState(random_seed)
        boot_means = np.empty(n_bootstraps)
        for i in range(n_bootstraps):
            sample = rng.choice(arr, size=n, replace=True)
            boot_means[i] = np.mean(sample)

        alpha = 1.0 - confidence_level
        lower = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
        upper = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
        point_est = float(np.mean(arr))

        return UncertaintyResult(
            metric_name=metric_name,
            estimate=point_est,
            lower_bound=lower,
            upper_bound=upper,
            confidence_level=confidence_level,
            method=UncertaintyMethod.BOOTSTRAP_CI,
            sample_count=n,
        )

    @staticmethod
    def compute_fold_uncertainty(
        values: List[float],
        metric_name: str,
        confidence_level: float = 0.95,
    ) -> UncertaintyResult:
        """Computes student-t or normal based confidence interval from fold measurements."""
        if not values:
            return UncertaintyResult(
                metric_name=metric_name,
                estimate=0.0,
                lower_bound=0.0,
                upper_bound=0.0,
                confidence_level=confidence_level,
                method=UncertaintyMethod.FOLD_VARIABILITY,
                sample_count=0,
            )

        arr = np.asarray(values, dtype=float)
        n = len(arr)
        mean = float(np.mean(arr))
        if n < 2:
            return UncertaintyResult(
                metric_name=metric_name,
                estimate=mean,
                lower_bound=mean,
                upper_bound=mean,
                confidence_level=confidence_level,
                method=UncertaintyMethod.FOLD_VARIABILITY,
                sample_count=n,
            )

        std_err = float(np.std(arr, ddof=1) / np.sqrt(n))
        try:
            from scipy import stats
            t_crit = stats.t.ppf((1.0 + confidence_level) / 2.0, df=n - 1)
        except Exception:
            # Normal approximation fallback
            t_crit = 1.96 if confidence_level == 0.95 else 2.576

        margin = t_crit * std_err
        return UncertaintyResult(
            metric_name=metric_name,
            estimate=mean,
            lower_bound=mean - margin,
            upper_bound=mean + margin,
            confidence_level=confidence_level,
            method=UncertaintyMethod.FOLD_VARIABILITY,
            sample_count=n,
        )
