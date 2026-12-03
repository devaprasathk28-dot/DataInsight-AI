"""Phase 28 — Resource Measurement and Environment Telemetry Engine.

Measures:
- Wall time, CPU time, predict time
- Peak memory usage
- Hardware and software execution environment
- Explicit invariant: Never infer latency or resources from docs. Missing is UNKNOWN.
"""

import os
import platform
import sys
import time
from typing import Any, Dict, Optional
import uuid

from src.ml.algorithm_evaluation.evaluation_schemas import ExperimentResourceMeasurement


class ResourceEngine:
    """Captures empirical resource usage and system environment safely."""

    @staticmethod
    def capture_environment() -> Dict[str, str]:
        """Captures host execution environment details safely without secrets."""
        env = {
            "python_version": sys.version.split()[0],
            "os_name": platform.system(),
            "os_release": platform.release(),
            "os_version": platform.version(),
            "machine_architecture": platform.machine(),
            "processor": platform.processor() or "UNKNOWN",
        }
        # Capture key library versions if installed
        for lib in ["numpy", "pandas", "scipy", "sklearn", "torch", "lightgbm", "xgboost"]:
            try:
                mod = __import__(lib)
                env[f"{lib}_version"] = getattr(mod, "__version__", "UNKNOWN")
            except ImportError:
                env[f"{lib}_version"] = "NOT_INSTALLED"
        return env

    @classmethod
    def create_measurement(
        cls,
        experiment_id: str,
        cpu_time_seconds: Optional[float] = None,
        wall_time_seconds: Optional[float] = None,
        peak_memory_mb: Optional[float] = None,
        gpu_time_seconds: Optional[float] = None,
        gpu_memory_mb: Optional[float] = None,
        hardware_identifier: Optional[str] = None,
    ) -> ExperimentResourceMeasurement:
        """Instantiates an empirical resource measurement object."""
        return ExperimentResourceMeasurement(
            measurement_id=f"RES-{uuid.uuid4().hex[:8].upper()}",
            experiment_id=experiment_id,
            cpu_time_seconds=cpu_time_seconds,
            wall_time_seconds=wall_time_seconds,
            peak_memory_mb=peak_memory_mb,
            gpu_time_seconds=gpu_time_seconds,
            gpu_memory_mb=gpu_memory_mb,
            measurement_method="EMPIRICAL_EXECUTION_MONITOR",
            hardware_identifier=hardware_identifier or platform.processor() or "UNKNOWN",
            software_environment=cls.capture_environment(),
        )
