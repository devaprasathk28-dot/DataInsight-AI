"""Operational Monitoring Engine.

Monitors system and infrastructure telemetry: latency, throughput, error rates,
timeouts, memory, CPU, GPU utilization, and endpoint availability.
"""

from typing import Any, Dict, List, Optional
from src.ml.model_lifecycle.lifecycle_enums import OperationalHealthStatus
from src.ml.model_lifecycle.lifecycle_schemas import OperationalMonitoringResult


class OperationalMonitoringEngine:
    """Monitors live operational health and resource saturation."""

    @staticmethod
    def evaluate_operational_metric(
        dimension: str,
        measured_value: Optional[float],
        warning_threshold: float,
        critical_threshold: float,
        required_value: Optional[float] = None,
        unit: str = "ms",
        higher_is_worse: bool = True,
        source: str = "telemetry_collector",
    ) -> OperationalMonitoringResult:
        """Evaluates an operational telemetry metric against SLAs."""
        if measured_value is None:
            return OperationalMonitoringResult(
                dimension=dimension,
                measured_value=None,
                required_value=required_value,
                unit=unit,
                status=OperationalHealthStatus.UNKNOWN,
                source=source,
                details=f"Operational telemetry missing for {dimension}.",
            )

        if higher_is_worse:
            if measured_value >= critical_threshold:
                status = OperationalHealthStatus.CRITICAL
            elif measured_value >= warning_threshold:
                status = OperationalHealthStatus.DEGRADED if measured_value > (warning_threshold + critical_threshold)/2 else OperationalHealthStatus.WARNING
            else:
                status = OperationalHealthStatus.HEALTHY
        else:
            # e.g. Availability, Throughput
            if measured_value <= critical_threshold:
                status = OperationalHealthStatus.CRITICAL
            elif measured_value <= warning_threshold:
                status = OperationalHealthStatus.WARNING
            else:
                status = OperationalHealthStatus.HEALTHY

        details = (
            f"Operational dimension {dimension}: measured={measured_value:.2f}{unit}, "
            f"status={status.value} (warn={warning_threshold}, crit={critical_threshold})."
        )

        return OperationalMonitoringResult(
            dimension=dimension,
            measured_value=measured_value,
            required_value=required_value,
            unit=unit,
            status=status,
            source=source,
            details=details,
        )

    @classmethod
    def evaluate_operational_telemetry(
        cls,
        telemetry: Dict[str, Any],
    ) -> List[OperationalMonitoringResult]:
        """Runs standard suite of operational telemetry checks."""
        results: List[OperationalMonitoringResult] = []

        # 1. Latency (p99 ms)
        lat = telemetry.get("latency_p99")
        results.append(
            cls.evaluate_operational_metric(
                dimension="LATENCY",
                measured_value=lat,
                warning_threshold=80.0,
                critical_threshold=200.0,
                required_value=100.0,
                unit="ms",
                higher_is_worse=True,
            )
        )

        # 2. Error Rate (percentage)
        err = telemetry.get("error_rate")
        results.append(
            cls.evaluate_operational_metric(
                dimension="ERROR_RATE",
                measured_value=err,
                warning_threshold=0.01,
                critical_threshold=0.05,
                required_value=0.005,
                unit="ratio",
                higher_is_worse=True,
            )
        )

        # 3. Memory (MB)
        mem = telemetry.get("memory_mb")
        results.append(
            cls.evaluate_operational_metric(
                dimension="MEMORY",
                measured_value=mem,
                warning_threshold=3000.0,
                critical_threshold=4000.0,
                required_value=4096.0,
                unit="MB",
                higher_is_worse=True,
            )
        )

        # 4. Availability (percentage)
        avail = telemetry.get("availability")
        results.append(
            cls.evaluate_operational_metric(
                dimension="AVAILABILITY",
                measured_value=avail,
                warning_threshold=0.99,
                critical_threshold=0.95,
                required_value=0.999,
                unit="ratio",
                higher_is_worse=False,
            )
        )

        return results
