"""Monitoring Window Engine.

Defines time horizons, sample aggregations, and data windows for monitoring.
"""

from typing import Any, Dict, List, Optional
from datetime import datetime, timezone


class MonitoringWindowEngine:
    """Manages monitoring window definitions and sample requirements."""

    @staticmethod
    def create_sliding_window(
        window_size_seconds: int = 86400,
        aggregation_interval_seconds: int = 3600,
        min_sample_size: int = 30,
    ) -> Dict[str, Any]:
        """Creates a sliding window configuration descriptor."""
        return {
            "window_size_seconds": window_size_seconds,
            "aggregation_interval_seconds": aggregation_interval_seconds,
            "min_sample_size": min_sample_size,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

    @staticmethod
    def create_window(
        window_id: str,
        start_time: str,
        end_time: str,
        sample_count: int,
        window_type: str = "SLIDING_1H",
    ) -> Dict[str, Any]:
        """Creates a structured monitoring window descriptor."""
        return {
            "window_id": window_id,
            "start_time": start_time,
            "end_time": end_time,
            "sample_count": sample_count,
            "window_type": window_type,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

    @staticmethod
    def validate_sample_sufficiency(
        sample_count: int,
        min_required: int = 30,
    ) -> Dict[str, Any]:
        """Checks whether sample size is sufficient for statistical tests."""
        is_sufficient = sample_count >= min_required
        return {
            "is_sufficient": is_sufficient,
            "sample_count": sample_count,
            "min_required": min_required,
            "status": "SUFFICIENT" if is_sufficient else "INSUFFICIENT_DATA",
        }
