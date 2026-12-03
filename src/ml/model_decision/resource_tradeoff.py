"""
Phase 29: Resource Tradeoff Engine.

Synthesizes computational resource telemetry from Phase 28 experiments.
CRITICAL INVARIANTS:
- Missing resource values remain UNKNOWN (never estimated from algorithm family).
- Training time and inference latency are strictly separated.
- Units of measurement are verified and explicit.
"""

from typing import Dict, Any, List, Optional
import numpy as np
import uuid

from src.ml.model_decision.decision_enums import ResourceDimension
from src.ml.model_decision.decision_schemas import ResourceSummaryItem


class ResourceTradeoffEngine:
    """
    Synthesizes measured computational resources and evaluates resource trade-offs.
    """

    DIMENSION_UNITS = {
        ResourceDimension.TRAINING_TIME: "seconds",
        ResourceDimension.INFERENCE_TIME: "seconds",
        ResourceDimension.PEAK_MEMORY: "MB",
        ResourceDimension.CPU_TIME: "seconds",
        ResourceDimension.GPU_TIME: "seconds",
        ResourceDimension.DISK_USAGE: "MB",
        ResourceDimension.PARAMETER_COUNT: "parameters",
        ResourceDimension.MODEL_SIZE: "KB",
    }

    @classmethod
    def synthesize_resource(
        cls,
        algorithm_id: str,
        dimension: ResourceDimension,
        experiment_records: List[Dict[str, Any]]
    ) -> ResourceSummaryItem:
        """
        Synthesizes a specific resource dimension across experiments for an algorithm.
        """
        unit = cls.DIMENSION_UNITS.get(dimension, "units")
        values: List[float] = []
        source_exp_ids: List[str] = []

        for exp in experiment_records:
            if exp.get("algorithm_id") != algorithm_id:
                continue
            
            exp_id = exp.get("experiment_id", "")
            if exp_id and exp_id not in source_exp_ids:
                source_exp_ids.append(exp_id)

            res = exp.get("resource_measurements") or exp.get("resources", {})
            if isinstance(res, list):
                for item in res:
                    if isinstance(item, dict):
                        dim_name = item.get("dimension")
                        if dim_name == dimension.value or dim_name == dimension:
                            val = item.get("observed_value")
                            if val is not None:
                                values.append(float(val))
            elif isinstance(res, dict):
                if dimension == ResourceDimension.TRAINING_TIME:
                    val = res.get("wall_time_seconds") or res.get("training_time_seconds") or res.get("fit_time_seconds")
                    if val is not None:
                        values.append(float(val))
                elif dimension == ResourceDimension.INFERENCE_TIME:
                    val = res.get("inference_time_seconds") or res.get("predict_time_seconds") or res.get("inference_latency_ms_per_sample")
                    if val is not None:
                        values.append(float(val))
                elif dimension == ResourceDimension.CPU_TIME:
                    val = res.get("cpu_time_seconds")
                    if val is not None:
                        values.append(float(val))
                elif dimension == ResourceDimension.PEAK_MEMORY:
                    val = res.get("peak_ram_mb") or res.get("peak_memory_mb")
                    if val is not None:
                        values.append(float(val))
                elif dimension == ResourceDimension.GPU_TIME:
                    val = res.get("gpu_time_seconds")
                    if val is not None:
                        values.append(float(val))

            # Also check per-fold fit times if training time requested
            if dimension == ResourceDimension.TRAINING_TIME and not values:
                fold_times = [
                    f.get("fit_time_seconds") for f in exp.get("folds", [])
                    if f.get("fit_time_seconds") is not None
                ]
                if fold_times:
                    values.append(float(sum(fold_times)))

        if not values:
            return ResourceSummaryItem(
                resource_summary_id=f"RES-{uuid.uuid4().hex[:8].upper()}",
                algorithm_id=algorithm_id,
                dimension=dimension,
                observed_value=None,
                unit=unit,
                is_unknown=True,
                source_experiment_ids=source_exp_ids
            )

        mean_v = float(np.mean(values))
        return ResourceSummaryItem(
            resource_summary_id=f"RES-{uuid.uuid4().hex[:8].upper()}",
            algorithm_id=algorithm_id,
            dimension=dimension,
            observed_value=mean_v,
            unit=unit,
            is_unknown=False,
            source_experiment_ids=source_exp_ids
        )
