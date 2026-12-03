"""
Phase 30: Operational Readiness Engine.

Evaluates measured latency, memory, throughput, and system resource requirements.
CRITICAL INVARIANTS:
- Missing resource values remain UNKNOWN (never coerced to PASS or 0.0).
- Only measured empirical evidence supports a PASS.
- Hard resource constraint violations produce FAIL.
"""

from typing import Dict, Any, List, Optional

from src.ml.model_selection.selection_enums import (
    ReadinessEvaluation,
    ReadinessDimension,
)
from src.ml.model_selection.selection_schemas import (
    OperationalReadiness,
    OperationalReadinessItem,
    DeploymentReadinessCheck,
)


class OperationalReadinessEngine:
    """
    Evaluates operational and computational readiness metrics.
    """

    @staticmethod
    def evaluate_operational_metrics(
        measured_resources: Optional[Dict[str, Any]],
        latency_constraint_ms: Optional[float] = None,
        memory_constraint_mb: Optional[float] = None,
    ) -> List[DeploymentReadinessCheck]:
        """
        Evaluates latency and memory dimensions against explicit operational requirements.
        """
        checks: List[DeploymentReadinessCheck] = []

        # 1. Latency Evaluation
        latency_val = None
        if measured_resources:
            latency_val = measured_resources.get("inference_latency_ms") or measured_resources.get("latency")

        if latency_val is None:
            checks.append(
                DeploymentReadinessCheck(
                    dimension=ReadinessDimension.LATENCY,
                    evaluation=ReadinessEvaluation.UNKNOWN,
                    details="Inference latency measurement is UNKNOWN.",
                    blockers=["UNKNOWN_LATENCY: No empirical inference latency evidence provided."],
                )
            )
        elif latency_constraint_ms is not None and latency_val > latency_constraint_ms:
            checks.append(
                DeploymentReadinessCheck(
                    dimension=ReadinessDimension.LATENCY,
                    evaluation=ReadinessEvaluation.FAIL,
                    details=f"Measured latency {latency_val:.2f}ms exceeds constraint {latency_constraint_ms:.2f}ms.",
                    blockers=[f"LATENCY_EXCEEDED: {latency_val:.2f}ms > {latency_constraint_ms:.2f}ms"],
                )
            )
        else:
            checks.append(
                DeploymentReadinessCheck(
                    dimension=ReadinessDimension.LATENCY,
                    evaluation=ReadinessEvaluation.PASS,
                    details=f"Inference latency measured at {latency_val:.2f}ms.",
                    blockers=[],
                )
            )

        # 2. Memory Evaluation
        memory_val = None
        if measured_resources:
            memory_val = measured_resources.get("peak_memory_mb") or measured_resources.get("memory")

        if memory_val is None:
            checks.append(
                DeploymentReadinessCheck(
                    dimension=ReadinessDimension.MEMORY,
                    evaluation=ReadinessEvaluation.UNKNOWN,
                    details="Peak memory telemetry is UNKNOWN.",
                    blockers=["UNKNOWN_MEMORY: No empirical memory evidence provided."],
                )
            )
        elif memory_constraint_mb is not None and memory_val > memory_constraint_mb:
            checks.append(
                DeploymentReadinessCheck(
                    dimension=ReadinessDimension.MEMORY,
                    evaluation=ReadinessEvaluation.FAIL,
                    details=f"Measured peak memory {memory_val:.2f}MB exceeds constraint {memory_constraint_mb:.2f}MB.",
                    blockers=[f"MEMORY_EXCEEDED: {memory_val:.2f}MB > {memory_constraint_mb:.2f}MB"],
                )
            )
        else:
            checks.append(
                DeploymentReadinessCheck(
                    dimension=ReadinessDimension.MEMORY,
                    evaluation=ReadinessEvaluation.PASS,
                    details=f"Peak memory measured at {memory_val:.2f}MB.",
                    blockers=[],
                )
            )

        return checks
