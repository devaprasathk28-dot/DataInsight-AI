"""
Phase 21: Rate Limit Manager.
Enforces per-provider rate limits, delays, and exponential backoff retry policies.
"""

import time
import random
from typing import Dict, Any, Callable, TypeVar, Optional

T = TypeVar("T")


class RateLimitManager:
    """Manages request rate pacing and exponential backoff retries across dataset providers."""

    def __init__(self):
        self._last_call_timestamps: Dict[str, float] = {}
        # Min interval in seconds between consecutive requests per provider
        self.provider_intervals: Dict[str, float] = {
            "huggingface": 0.2,
            "kaggle": 0.5,
            "openml": 0.3,
            "uci": 0.1
        }

    def pace_request(self, provider_id: str) -> None:
        """Enforces minimum interval delay before querying provider."""
        pid = provider_id.lower()
        min_interval = self.provider_intervals.get(pid, 0.2)
        last_time = self._last_call_timestamps.get(pid, 0.0)
        elapsed = time.time() - last_time

        if elapsed < min_interval:
            time.sleep(min_interval - elapsed)

        self._last_call_timestamps[pid] = time.time()

    @classmethod
    def execute_with_retry(
        cls,
        func: Callable[[], T],
        max_retries: int = 2,
        initial_backoff: float = 0.5,
        backoff_multiplier: float = 2.0
    ) -> T:
        """Executes a provider call with exponential backoff for transient errors."""
        last_exception: Optional[Exception] = None
        current_backoff = initial_backoff

        for attempt in range(max_retries + 1):
            try:
                return func()
            except Exception as e:
                last_exception = e
                # Do not retry on explicit auth/permission errors
                err_msg = str(e).lower()
                if "401" in err_msg or "403" in err_msg or "auth_required" in err_msg or "unauthorized" in err_msg:
                    raise e

                if attempt < max_retries:
                    jitter = random.uniform(0.05, 0.15)
                    time.sleep(current_backoff + jitter)
                    current_backoff *= backoff_multiplier

        if last_exception:
            raise last_exception
        raise RuntimeError("Retry loop exited unexpectedly.")
