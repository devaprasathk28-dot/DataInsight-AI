"""Model Health Engine.

Synthesizes production model health across 5 explicit dimensions:
1. Data Quality
2. Data & Feature Drift
3. Performance Degradation
4. Operational Telemetry
5. Active Incidents

Enforces the invariant: NO opaque weighted health score.
"""

from typing import Any, Dict, List, Optional
from src.ml.model_lifecycle.lifecycle_enums import (
    ModelHealthStatus,
    DataQualityStatus,
    DriftDetectionResult,
    PerformanceDegradationStatus,
    OperationalHealthStatus,
    IncidentStatus,
)
from src.ml.model_lifecycle.lifecycle_schemas import ModelHealthEvaluation


class ModelHealthEngine:
    """Evaluates multi-dimensional health without opaque score masking."""

    @classmethod
    def evaluate_health(
        cls,
        lifecycle_id: str,
        data_quality_status: DataQualityStatus = DataQualityStatus.UNKNOWN,
        drift_status: DriftDetectionResult = DriftDetectionResult.UNKNOWN,
        performance_status: PerformanceDegradationStatus = PerformanceDegradationStatus.UNKNOWN,
        operational_status: OperationalHealthStatus = OperationalHealthStatus.UNKNOWN,
        incident_status: IncidentStatus = IncidentStatus.CLOSED,
        active_alert_count: int = 0,
        open_incident_count: int = 0,
    ) -> ModelHealthEvaluation:
        """Determines multi-dimensional health status."""
        findings: List[str] = []

        # Check for critical conditions
        is_critical = (
            data_quality_status == DataQualityStatus.CRITICAL or
            operational_status == OperationalHealthStatus.CRITICAL or
            open_incident_count > 0
        )

        # Check for degradation
        is_degraded = (
            data_quality_status == DataQualityStatus.DEGRADED or
            performance_status == PerformanceDegradationStatus.DETECTED or
            operational_status == OperationalHealthStatus.DEGRADED
        )

        # Check for warnings (e.g. drift detected or minor telemetry warning)
        is_warning = (
            drift_status == DriftDetectionResult.DETECTED or
            data_quality_status == DataQualityStatus.WARNING or
            operational_status == OperationalHealthStatus.WARNING or
            active_alert_count > 0
        )

        # Check for unknowns across all 5 independent dimensions
        all_unknown = (
            data_quality_status == DataQualityStatus.UNKNOWN and
            drift_status == DriftDetectionResult.UNKNOWN and
            performance_status == PerformanceDegradationStatus.UNKNOWN and
            operational_status == OperationalHealthStatus.UNKNOWN and
            incident_status in (IncidentStatus.UNKNOWN, IncidentStatus.CLOSED) and
            open_incident_count == 0
        )

        if is_critical:
            overall = ModelHealthStatus.CRITICAL
            findings.append("Critical alerts, operational saturation, or open incidents detected.")
        elif is_degraded:
            overall = ModelHealthStatus.DEGRADED
            findings.append("Performance degradation or severe telemetry degradation identified.")
        elif is_warning:
            overall = ModelHealthStatus.HEALTHY_WITH_WARNINGS
            if drift_status == DriftDetectionResult.DETECTED:
                findings.append("Distribution drift detected while model performance remains stable.")
            if active_alert_count > 0:
                findings.append(f"{active_alert_count} active monitoring alerts logged.")
        elif all_unknown:
            overall = ModelHealthStatus.UNKNOWN
            findings.append("No active monitoring telemetry or observations available.")
        else:
            overall = ModelHealthStatus.HEALTHY
            findings.append("All monitoring dimensions within specified policy thresholds.")

        return ModelHealthEvaluation(
            lifecycle_id=lifecycle_id,
            overall_status=overall,
            data_quality_status=data_quality_status,
            drift_status=drift_status,
            performance_status=performance_status,
            operational_status=operational_status,
            incident_status=incident_status,
            active_alert_count=active_alert_count,
            open_incident_count=open_incident_count,
            findings=findings,
        )
