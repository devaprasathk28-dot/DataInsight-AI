"""Monitoring Policy Engine.

Provides explicit, versioned, immutable monitoring policy configuration,
validation, and default policy generation.
"""

from typing import Any, Dict, List
from src.ml.model_lifecycle.lifecycle_schemas import MonitoringPolicy, MonitorConfigItem


class MonitoringPolicyEngine:
    """Manages monitoring policy definitions and enforces immutability."""

    @staticmethod
    def create_default_policy(name: str = "Standard Monitoring Policy") -> MonitoringPolicy:
        """Constructs a standard default monitoring policy covering all 5 dimensions."""
        feature_monitors = [
            MonitorConfigItem(target_name="numeric_features", monitor_type="NUMERIC_DRIFT", method="PSI", threshold=0.2),
            MonitorConfigItem(target_name="categorical_features", monitor_type="CATEGORICAL_DRIFT", method="CHI_SQUARE", threshold=0.05),
            MonitorConfigItem(target_name="missingness", monitor_type="MISSINGNESS", method="MISSING_RATE_DELTA", threshold=0.1),
        ]
        prediction_monitors = [
            MonitorConfigItem(target_name="prediction_distribution", monitor_type="PREDICTION_DRIFT", method="PSI", threshold=0.2),
        ]
        performance_monitors = [
            MonitorConfigItem(target_name="primary_metric", monitor_type="PERFORMANCE_DEGRADATION", method="RELATIVE_DELTA", threshold=0.05),
        ]
        data_quality_monitors = [
            MonitorConfigItem(target_name="schema_validity", monitor_type="SCHEMA_VIOLATION", method="EXACT_MATCH", threshold=0.0),
            MonitorConfigItem(target_name="null_rate", monitor_type="NULL_SPIKE", method="THRESHOLD", threshold=0.15),
            MonitorConfigItem(target_name="duplicate_rate", monitor_type="DUPLICATE_SPIKE", method="THRESHOLD", threshold=0.05),
        ]
        operational_monitors = [
            MonitorConfigItem(target_name="latency_p99", monitor_type="LATENCY", method="UPPER_BOUND", threshold=100.0),
            MonitorConfigItem(target_name="error_rate", monitor_type="ERROR_RATE", method="UPPER_BOUND", threshold=0.01),
        ]

        return MonitoringPolicy(
            name=name,
            version="1.0.0",
            feature_monitors=feature_monitors,
            prediction_monitors=prediction_monitors,
            performance_monitors=performance_monitors,
            data_quality_monitors=data_quality_monitors,
            operational_monitors=operational_monitors,
            sampling_policy="ALL_OBSERVATIONS",
            aggregation_window="1h",
            evaluation_frequency="1h",
            is_immutable=True,
        )

    @staticmethod
    def validate_policy(policy: MonitoringPolicy) -> Dict[str, Any]:
        """Validates policy completeness and structural validity."""
        errors: List[str] = []
        if not policy.policy_id or not policy.policy_id.strip():
            errors.append("Policy ID must not be empty.")
        if not policy.name or not policy.name.strip():
            errors.append("Policy name must not be empty.")
        if not policy.version or not policy.version.strip():
            errors.append("Policy version must not be empty.")

        for m in (
            policy.feature_monitors +
            policy.prediction_monitors +
            policy.performance_monitors +
            policy.data_quality_monitors +
            policy.operational_monitors
        ):
            if not m.target_name or not m.target_name.strip():
                errors.append(f"Monitor target name is required for {m.monitor_type}.")
            if m.threshold < 0:
                errors.append(f"Monitor threshold cannot be negative: {m.threshold} for {m.target_name}.")

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "monitor_count": (
                len(policy.feature_monitors) +
                len(policy.prediction_monitors) +
                len(policy.performance_monitors) +
                len(policy.data_quality_monitors) +
                len(policy.operational_monitors)
            ),
        }
