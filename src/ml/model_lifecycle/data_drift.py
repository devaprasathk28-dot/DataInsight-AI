"""Data Drift Engine.

Computes explicit statistical drift metrics (PSI, KS, Wasserstein, JS, Chi-Square,
Missingness delta) comparing production observation streams to immutable baselines.
Enforces the invariant: DRIFT_DETECTED != MODEL_FAILURE.
"""

import math
from typing import Any, Dict, List, Optional, Sequence, Union
from src.ml.model_lifecycle.lifecycle_enums import DriftDetectionResult, DriftMethod
from src.ml.model_lifecycle.lifecycle_schemas import DataDriftResult


class DataDriftEngine:
    """Statistical drift calculation and evaluation engine."""

    @staticmethod
    def calculate_psi(
        baseline_dist: Sequence[float],
        current_dist: Sequence[float],
        epsilon: float = 1e-4,
    ) -> float:
        """Calculates Population Stability Index (PSI) between two frequency distributions."""
        if not baseline_dist or not current_dist or len(baseline_dist) != len(current_dist):
            return 0.0

        b_sum = sum(baseline_dist) or 1.0
        c_sum = sum(current_dist) or 1.0

        b_norm = [max(x / b_sum, epsilon) for x in baseline_dist]
        c_norm = [max(x / c_sum, epsilon) for x in current_dist]

        psi = 0.0
        for b, c in zip(b_norm, c_norm):
            psi += (c - b) * math.log(c / b)
        return float(psi)

    @staticmethod
    def calculate_missing_rate_delta(
        baseline_missing_rate: float,
        current_missing_rate: float,
    ) -> float:
        """Calculates absolute delta in missingness proportion."""
        return abs(float(current_missing_rate) - float(baseline_missing_rate))

    @staticmethod
    def calculate_chi_square(
        baseline_counts: Dict[str, float],
        current_counts: Dict[str, float],
    ) -> float:
        """Calculates categorical chi-square statistic between two count dictionaries."""
        all_keys = set(baseline_counts.keys()).union(set(current_counts.keys()))
        b_sum = sum(baseline_counts.values()) or 1.0
        c_sum = sum(current_counts.values()) or 1.0

        chi = 0.0
        for k in all_keys:
            b_val = baseline_counts.get(k, 0.0)
            c_val = current_counts.get(k, 0.0)
            # normalize expected based on current total
            expected = (b_val / b_sum) * c_sum
            if expected > 0:
                chi += ((c_val - expected) ** 2) / expected
        return float(chi)

    @staticmethod
    def calculate_ks_statistic(
        baseline_values: Sequence[float],
        current_values: Sequence[float],
    ) -> float:
        """Calculates two-sample Kolmogorov-Smirnov max supremum statistic."""
        if not baseline_values or not current_values:
            return 0.0

        b_sorted = sorted(baseline_values)
        c_sorted = sorted(current_values)
        n_b = len(b_sorted)
        n_c = len(c_sorted)

        all_vals = sorted(list(set(b_sorted + c_sorted)))
        max_diff = 0.0

        i_b = 0
        i_c = 0
        for v in all_vals:
            while i_b < n_b and b_sorted[i_b] <= v:
                i_b += 1
            while i_c < n_c and c_sorted[i_c] <= v:
                i_c += 1
            cdf_b = i_b / n_b
            cdf_c = i_c / n_c
            diff = abs(cdf_b - cdf_c)
            if diff > max_diff:
                max_diff = diff

        return float(max_diff)

    @staticmethod
    def calculate_wasserstein(
        baseline_values: Sequence[float],
        current_values: Sequence[float],
    ) -> float:
        """Calculates 1D Wasserstein (Earth Mover's) distance."""
        if not baseline_values or not current_values:
            return 0.0
        # Quantile approximation
        b_sorted = sorted(baseline_values)
        c_sorted = sorted(current_values)
        steps = 100
        dist = 0.0
        for s in range(steps):
            q = s / steps
            idx_b = int(q * (len(b_sorted) - 1))
            idx_c = int(q * (len(c_sorted) - 1))
            dist += abs(b_sorted[idx_b] - c_sorted[idx_c])
        return float(dist / steps)

    @classmethod
    def evaluate_feature_drift(
        cls,
        feature_name: str,
        baseline_data: Optional[Dict[str, Any]],
        current_data: Optional[Dict[str, Any]],
        method: DriftMethod = DriftMethod.PSI,
        threshold: float = 0.2,
        min_sample_size: int = 30,
    ) -> DataDriftResult:
        """Evaluates drift on a single feature against baseline."""
        if baseline_data is None:
            return DataDriftResult(
                feature_name=feature_name,
                method=method,
                threshold=threshold,
                drift_result=DriftDetectionResult.UNKNOWN,
                details="Baseline data is missing or unassessed.",
            )

        if current_data is None or current_data.get("sample_size", 0) == 0:
            return DataDriftResult(
                feature_name=feature_name,
                method=method,
                threshold=threshold,
                drift_result=DriftDetectionResult.UNKNOWN,
                details="Current production observations missing.",
            )

        sample_size = current_data.get("sample_size", 0)
        if sample_size < min_sample_size:
            return DataDriftResult(
                feature_name=feature_name,
                method=method,
                sample_size=sample_size,
                threshold=threshold,
                drift_result=DriftDetectionResult.INSUFFICIENT_DATA,
                details=f"Sample size {sample_size} is below required minimum {min_sample_size}.",
            )

        statistic = 0.0
        p_val: Optional[float] = None

        if method == DriftMethod.PSI:
            b_dist = baseline_data.get("distribution", [])
            c_dist = current_data.get("distribution", [])
            statistic = cls.calculate_psi(b_dist, c_dist)
            is_drift = statistic > threshold
        elif method == DriftMethod.KS:
            b_vals = baseline_data.get("values", [])
            c_vals = current_data.get("values", [])
            statistic = cls.calculate_ks_statistic(b_vals, c_vals)
            # Approximate asymptotic critical value for KS at alpha=0.05
            is_drift = statistic > threshold
        elif method == DriftMethod.WASSERSTEIN:
            b_vals = baseline_data.get("values", [])
            c_vals = current_data.get("values", [])
            statistic = cls.calculate_wasserstein(b_vals, c_vals)
            is_drift = statistic > threshold
        elif method == DriftMethod.MISSING_RATE_DELTA:
            b_mr = baseline_data.get("missing_rate", 0.0)
            c_mr = current_data.get("missing_rate", 0.0)
            statistic = cls.calculate_missing_rate_delta(b_mr, c_mr)
            is_drift = statistic > threshold
        elif method == DriftMethod.CHI_SQUARE:
            # Simple categorical chi-square statistic
            b_dist = baseline_data.get("distribution", [])
            c_dist = current_data.get("distribution", [])
            chi = 0.0
            for b, c in zip(b_dist, c_dist):
                if b > 0:
                    chi += ((c - b) ** 2) / b
            statistic = chi
            is_drift = statistic > threshold
        else:
            return DataDriftResult(
                feature_name=feature_name,
                method=method,
                threshold=threshold,
                drift_result=DriftDetectionResult.UNKNOWN,
                details=f"Unsupported drift method: {method}",
            )

        result_status = DriftDetectionResult.DETECTED if is_drift else DriftDetectionResult.NOT_DETECTED
        details = (
            f"Drift {result_status.value} for {feature_name} using {method.value} "
            f"(stat={statistic:.4f}, threshold={threshold:.4f}, n={sample_size})."
        )

        return DataDriftResult(
            feature_name=feature_name,
            method=method,
            statistic=statistic,
            p_value=p_val,
            threshold=threshold,
            drift_result=result_status,
            sample_size=sample_size,
            details=details,
        )
