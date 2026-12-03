"""Monitoring Baseline Engine.

Manages reference performance metrics and feature distributions for production
monitoring. Enforces baseline immutability and versioning (e.g. v1 -> v2).
"""

from typing import Any, Dict, List, Optional
from src.ml.model_lifecycle.lifecycle_enums import BaselineSource
from src.ml.model_lifecycle.lifecycle_schemas import MonitoringBaseline


class MonitoringBaselineEngine:
    """Creates, validates, and manages immutable monitoring baselines."""

    @staticmethod
    def create_baseline(
        model_version: str,
        dataset_version: str,
        metric_definitions: Dict[str, float],
        distribution_definitions: Dict[str, Dict[str, Any]],
        source_type: BaselineSource = BaselineSource.P30_APPROVED_DEPLOYMENT,
        source_snapshot_id: Optional[str] = None,
        feature_schema_version: str = "1.0.0",
        population_definition: str = "REFERENCE_TEST_SPLIT",
        version: str = "1.0.0",
    ) -> MonitoringBaseline:
        """Constructs a validated, immutable baseline record."""
        return MonitoringBaseline(
            version=version,
            source_type=source_type,
            source_snapshot_id=source_snapshot_id,
            dataset_version=dataset_version,
            feature_schema_version=feature_schema_version,
            model_version=model_version,
            population_definition=population_definition,
            metric_definitions=metric_definitions,
            distribution_definitions=distribution_definitions,
            is_immutable=True,
        )

    @staticmethod
    def validate_baseline(baseline: MonitoringBaseline) -> Dict[str, Any]:
        """Validates that a baseline is structurally sound."""
        errors: List[str] = []
        if not baseline.baseline_id or not baseline.baseline_id.strip():
            errors.append("Baseline ID is required.")
        if not baseline.model_version or not baseline.model_version.strip():
            errors.append("Model version is required.")
        if not baseline.dataset_version or not baseline.dataset_version.strip():
            errors.append("Dataset version is required.")

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "metric_count": len(baseline.metric_definitions),
            "distribution_count": len(baseline.distribution_definitions),
        }

    @staticmethod
    def supersede_baseline(
        old_baseline: MonitoringBaseline,
        updated_metrics: Dict[str, float],
        updated_distributions: Dict[str, Dict[str, Any]],
        new_version: str = "2.0.0",
        source_snapshot_id: Optional[str] = None,
    ) -> MonitoringBaseline:
        """Creates a new baseline version, leaving old baseline immutable."""
        if not old_baseline.is_immutable:
            old_baseline.is_immutable = True

        return MonitoringBaseline(
            version=new_version,
            source_type=BaselineSource.POST_DEPLOYMENT_REFERENCE,
            source_snapshot_id=source_snapshot_id or old_baseline.source_snapshot_id,
            dataset_version=old_baseline.dataset_version,
            feature_schema_version=old_baseline.feature_schema_version,
            model_version=old_baseline.model_version,
            population_definition="UPDATED_POST_DEPLOYMENT_REFERENCE",
            metric_definitions=updated_metrics,
            distribution_definitions=updated_distributions,
            is_immutable=True,
        )

    @staticmethod
    def check_compatibility(
        baseline: MonitoringBaseline,
        target_model_version: str,
        target_schema_version: str,
    ) -> Dict[str, Any]:
        """Checks if a baseline is compatible with a target deployment."""
        compatible = (
            baseline.model_version == target_model_version and
            baseline.feature_schema_version == target_schema_version
        )
        reasons = []
        if baseline.model_version != target_model_version:
            reasons.append(f"Model version mismatch: {baseline.model_version} vs {target_model_version}")
        if baseline.feature_schema_version != target_schema_version:
            reasons.append(f"Feature schema mismatch: {baseline.feature_schema_version} vs {target_schema_version}")

        return {
            "compatible": compatible,
            "reasons": reasons,
        }
