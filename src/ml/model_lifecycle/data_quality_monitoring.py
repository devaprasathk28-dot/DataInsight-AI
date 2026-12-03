"""Data Quality Monitoring Engine.

Monitors production data stream quality including missingness rates, duplicates,
schema violations, range violations, and outlier spikes.
"""

from typing import Any, Dict, List, Optional
from src.ml.model_lifecycle.lifecycle_enums import DataQualityStatus
from src.ml.model_lifecycle.lifecycle_schemas import DataQualityMonitoringResult


class DataQualityMonitoringEngine:
    """Monitors live data streams for data-quality degradation."""

    @staticmethod
    def evaluate_quality_dimension(
        dimension: str,
        observed_value: Optional[float],
        warning_threshold: float,
        critical_threshold: float,
        target_feature: Optional[str] = None,
        sample_size: int = 0,
        min_sample_size: int = 20,
    ) -> DataQualityMonitoringResult:
        """Evaluates a single data quality dimension against thresholds."""
        if observed_value is None:
            return DataQualityMonitoringResult(
                dimension=dimension,
                target_feature=target_feature,
                status=DataQualityStatus.UNKNOWN,
                sample_size=sample_size,
                details=f"No observations available for quality dimension {dimension}.",
            )

        if sample_size < min_sample_size and sample_size > 0:
            return DataQualityMonitoringResult(
                dimension=dimension,
                target_feature=target_feature,
                status=DataQualityStatus.WARNING,
                observed_value=observed_value,
                sample_size=sample_size,
                details=f"Sample size {sample_size} is low for reliable quality estimation.",
            )

        if observed_value >= critical_threshold:
            status = DataQualityStatus.CRITICAL
        elif observed_value >= warning_threshold:
            status = DataQualityStatus.DEGRADED if observed_value > (warning_threshold + critical_threshold)/2 else DataQualityStatus.WARNING
        else:
            status = DataQualityStatus.NORMAL

        details = (
            f"Quality dimension {dimension} evaluated as {status.value} "
            f"(observed={observed_value:.4f}, warn_thresh={warning_threshold}, crit_thresh={critical_threshold})."
        )

        return DataQualityMonitoringResult(
            dimension=dimension,
            target_feature=target_feature,
            status=status,
            observed_value=observed_value,
            threshold=warning_threshold,
            sample_size=sample_size,
            details=details,
        )

    @classmethod
    def evaluate_batch_quality(
        cls,
        observations: Dict[str, Any],
        min_sample_size: int = 20,
    ) -> List[DataQualityMonitoringResult]:
        """Evaluates standard suite of data quality checks."""
        results: List[DataQualityMonitoringResult] = []
        sample_size = observations.get("sample_size", 0)

        # 1. Null rate
        null_rate = observations.get("null_rate")
        results.append(
            cls.evaluate_quality_dimension(
                dimension="NULL_SPIKE",
                observed_value=null_rate,
                warning_threshold=0.10,
                critical_threshold=0.25,
                sample_size=sample_size,
                min_sample_size=min_sample_size,
            )
        )

        # 2. Duplicate rate
        dup_rate = observations.get("duplicate_rate")
        results.append(
            cls.evaluate_quality_dimension(
                dimension="DUPLICATES",
                observed_value=dup_rate,
                warning_threshold=0.05,
                critical_threshold=0.20,
                sample_size=sample_size,
                min_sample_size=min_sample_size,
            )
        )

        # 3. Schema violations
        schema_violation_rate = observations.get("schema_violation_rate")
        results.append(
            cls.evaluate_quality_dimension(
                dimension="SCHEMA_VIOLATION",
                observed_value=schema_violation_rate,
                warning_threshold=0.01,
                critical_threshold=0.05,
                sample_size=sample_size,
                min_sample_size=min_sample_size,
            )
        )

        # 4. Outlier rate
        outlier_rate = observations.get("outlier_rate")
        results.append(
            cls.evaluate_quality_dimension(
                dimension="OUTLIERS",
                observed_value=outlier_rate,
                warning_threshold=0.08,
                critical_threshold=0.25,
                sample_size=sample_size,
                min_sample_size=min_sample_size,
            )
        )

        return results
