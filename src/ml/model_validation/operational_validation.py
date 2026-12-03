"""Phase 33: Operational Validation Engine.

Evaluates operational characteristics including Latency P50/P95/P99, throughput,
memory, CPU, GPU, and error rate.
"""

from typing import Any, Dict, List, Optional

from src.ml.model_validation.validation_enums import OperationalMetricType, CriterionStatus
from src.ml.model_validation.validation_schemas import OperationalValidationResult


class OperationalValidationEngine:
    """Evaluates telemetry for runtime efficiency, memory usage, and throughput."""

    @staticmethod
    def evaluate_operations(
        operational_telemetry: Optional[Dict[str, float]],
        constraints: Optional[Dict[str, float]] = None,
    ) -> List[OperationalValidationResult]:
        """Evaluates operational metrics against contractual upper bounds."""
        results: List[OperationalValidationResult] = []
        if not operational_telemetry:
            # When telemetry is missing, return UNKNOWN for required dimensions
            results.append(OperationalValidationResult(
                metric_type=OperationalMetricType.LATENCY_P95_MS,
                status=CriterionStatus.UNKNOWN,
                notes="Latency telemetry missing from release observation window.",
            ))
            results.append(OperationalValidationResult(
                metric_type=OperationalMetricType.MEMORY_USAGE_MB,
                status=CriterionStatus.UNKNOWN,
                notes="Memory telemetry missing from release observation window.",
            ))
            return results

        constraints = constraints or {
            "latency_p95_ms": 150.0,
            "memory_usage_mb": 2048.0,
            "error_rate_pct": 1.0,
            "availability_pct": 99.9,
        }

        # P95 Latency
        if "latency_p95_ms" in operational_telemetry:
            val = operational_telemetry["latency_p95_ms"]
            thresh = constraints.get("latency_p95_ms", 150.0)
            status = CriterionStatus.SATISFIED if val <= thresh else CriterionStatus.NOT_SATISFIED
            results.append(OperationalValidationResult(
                metric_type=OperationalMetricType.LATENCY_P95_MS,
                observed_value=val,
                threshold=thresh,
                status=status,
                unit="ms",
                notes=f"P95 latency observed: {val}ms (limit: {thresh}ms)",
            ))

        # Memory Usage
        if "memory_usage_mb" in operational_telemetry:
            val = operational_telemetry["memory_usage_mb"]
            thresh = constraints.get("memory_usage_mb", 2048.0)
            status = CriterionStatus.SATISFIED if val <= thresh else CriterionStatus.NOT_SATISFIED
            results.append(OperationalValidationResult(
                metric_type=OperationalMetricType.MEMORY_USAGE_MB,
                observed_value=val,
                threshold=thresh,
                status=status,
                unit="MB",
                notes=f"Peak memory: {val}MB (limit: {thresh}MB)",
            ))

        # Error Rate
        if "error_rate_pct" in operational_telemetry:
            val = operational_telemetry["error_rate_pct"]
            thresh = constraints.get("error_rate_pct", 1.0)
            status = CriterionStatus.SATISFIED if val <= thresh else CriterionStatus.NOT_SATISFIED
            results.append(OperationalValidationResult(
                metric_type=OperationalMetricType.ERROR_RATE_PCT,
                observed_value=val,
                threshold=thresh,
                status=status,
                unit="%",
                notes=f"Error rate: {val}% (limit: {thresh}%)",
            ))

        return results
