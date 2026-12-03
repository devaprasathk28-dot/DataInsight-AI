"""
Phase 21: Discovery Cache Manager.
Provides TTL-based metadata caching for provider search queries to reduce latency and rate limits.
"""

from typing import Dict, Any, Optional, List
import time
import hashlib
import json
from src.ml.dataset_discovery.discovery_schema import DatasetDiscoveryCandidate


class DiscoveryCacheManager:
    """In-memory and file-compatible TTL metadata cache for discovery queries."""

    def __init__(self, default_ttl_seconds: int = 21600):  # 6 hours default TTL
        self.default_ttl = default_ttl_seconds
        self._cache: Dict[str, Dict[str, Any]] = {}

    def _make_key(self, provider: str, query_text: str, filters: Optional[Dict[str, Any]] = None) -> str:
        raw = f"{provider.lower()}::{query_text.strip().lower()}::{json.dumps(filters or {}, sort_keys=True)}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, provider: str, query_text: str, filters: Optional[Dict[str, Any]] = None) -> Optional[List[DatasetDiscoveryCandidate]]:
        key = self._make_key(provider, query_text, filters)
        entry = self._cache.get(key)
        if not entry:
            return None

        if time.time() > entry["expires_at"]:
            del self._cache[key]
            return None

        return entry["candidates"]

    def set(
        self,
        provider: str,
        query_text: str,
        candidates: List[DatasetDiscoveryCandidate],
        filters: Optional[Dict[str, Any]] = None,
        ttl_seconds: Optional[int] = None
    ) -> None:
        key = self._make_key(provider, query_text, filters)
        ttl = ttl_seconds if ttl_seconds is not None else self.default_ttl
        self._cache[key] = {
            "expires_at": time.time() + ttl,
            "created_at": time.time(),
            "candidates": candidates
        }

    def clear(self) -> None:
        self._cache.clear()
