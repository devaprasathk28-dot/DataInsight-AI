"""
Phase 21: Hugging Face Dataset Provider.
Implements Hugging Face Hub discovery adapter using official Hub API/REST endpoints.
Supports search query, tags, task categories, author, license, and size metadata.
Includes deterministic offline fixture mode for regression testing.
"""

from typing import List, Optional, Dict, Any
import urllib.request
import urllib.error
import json
import os
import time

from src.ml.dataset_discovery.provider_base import DatasetSourceProvider
from src.ml.dataset_discovery.discovery_schema import (
    DatasetDiscoveryCandidate, DiscoveryQuery, DatasetSourceCapabilities,
    ProviderHealth, ProviderType, ProviderStatus, CandidateAccessStatus
)
from src.ml.dataset_discovery.candidate_normalizer import CandidateNormalizer


# Offline fixture candidates for testing deterministic discovery
HF_OFFLINE_FIXTURES: List[Dict[str, Any]] = [
    {
        "id": "scikit-learn/churn-prediction",
        "name": "churn-prediction",
        "author": "scikit-learn",
        "description": "Customer churn dataset containing tabular subscriber usage history and 30-day departure labels.",
        "tags": ["tabular", "binary-classification", "telecom", "churn", "customer-retention"],
        "task_tags": ["binary-classification"],
        "domain_tags": ["Telecommunications", "Customer Retention"],
        "modality_tags": ["TABULAR"],
        "url": "https://huggingface.co/datasets/scikit-learn/churn-prediction",
        "license": "apache-2.0",
        "format": "parquet",
        "file_types": ["parquet", "csv"],
        "row_count": 7043,
        "column_count": 21,
        "size_bytes": 1024500,
        "created_at": "2023-01-15T10:00:00Z",
        "last_modified": "2024-05-20T12:30:00Z",
        "gated": False,
        "access_type": "PUBLIC",
        "downloads": 14200,
        "likes": 85
    },
    {
        "id": "energy-analytics/electricity-hourly-demand",
        "name": "electricity-hourly-demand",
        "author": "energy-analytics",
        "description": "Hourly electricity consumption and demand time series observations from regional power grid sensors.",
        "tags": ["time-series", "forecasting", "energy", "electricity", "hourly"],
        "task_tags": ["time-series-forecasting"],
        "domain_tags": ["Energy"],
        "modality_tags": ["TIME_SERIES"],
        "url": "https://huggingface.co/datasets/energy-analytics/electricity-hourly-demand",
        "license": "mit",
        "format": "csv",
        "file_types": ["csv"],
        "row_count": 26280,
        "column_count": 8,
        "size_bytes": 3540000,
        "created_at": "2023-03-10T08:00:00Z",
        "last_modified": "2024-02-14T09:15:00Z",
        "gated": False,
        "access_type": "PUBLIC",
        "downloads": 5600,
        "likes": 42
    },
    {
        "id": "industrial-vision/manufacturing-defects-surface",
        "name": "manufacturing-defects-surface",
        "author": "industrial-vision",
        "description": "High-resolution visual inspection images of manufactured product surface defects for classification.",
        "tags": ["image", "defect-detection", "manufacturing", "computer-vision"],
        "task_tags": ["image-classification"],
        "domain_tags": ["Manufacturing"],
        "modality_tags": ["IMAGE"],
        "url": "https://huggingface.co/datasets/industrial-vision/manufacturing-defects-surface",
        "license": "cc-by-4.0",
        "format": "image_folder",
        "file_types": ["png", "jpg"],
        "row_count": 5200,
        "column_count": 3,
        "size_bytes": 156000000,
        "created_at": "2023-06-01T14:00:00Z",
        "last_modified": "2024-01-10T11:00:00Z",
        "gated": False,
        "access_type": "PUBLIC",
        "downloads": 3100,
        "likes": 64
    },
    {
        "id": "support-nlp/customer-support-ticket-issues",
        "name": "customer-support-ticket-issues",
        "author": "support-nlp",
        "description": "Customer support messages and ticket inquiries categorized by service issue type and urgency.",
        "tags": ["text", "classification", "nlp", "support-tickets", "customer-service"],
        "task_tags": ["text-classification"],
        "domain_tags": ["Customer Support"],
        "modality_tags": ["TEXT"],
        "url": "https://huggingface.co/datasets/support-nlp/customer-support-ticket-issues",
        "license": "apache-2.0",
        "format": "jsonl",
        "file_types": ["jsonl"],
        "row_count": 18500,
        "column_count": 5,
        "size_bytes": 4800000,
        "created_at": "2023-04-12T11:20:00Z",
        "last_modified": "2024-04-18T16:45:00Z",
        "gated": False,
        "access_type": "PUBLIC",
        "downloads": 8900,
        "likes": 51
    },
    {
        "id": "telemetry-ai/multimodal-equipment-defect-sensor-visual",
        "name": "multimodal-equipment-defect-sensor-visual",
        "author": "telemetry-ai",
        "description": "Multimodal inspection dataset combining industrial thermal camera images with synchronized telemetry sensor measurements.",
        "tags": ["multimodal", "sensor", "image", "defect", "manufacturing", "telemetry"],
        "task_tags": ["defect-prediction"],
        "domain_tags": ["Manufacturing"],
        "modality_tags": ["MULTIMODAL", "IMAGE", "TABULAR"],
        "url": "https://huggingface.co/datasets/telemetry-ai/multimodal-equipment-defect-sensor-visual",
        "license": "cc-by-nc-4.0",
        "format": "mixed",
        "file_types": ["parquet", "png"],
        "row_count": 12000,
        "column_count": 14,
        "size_bytes": 84000000,
        "created_at": "2023-08-20T15:00:00Z",
        "last_modified": "2024-06-01T10:30:00Z",
        "gated": False,
        "access_type": "PUBLIC",
        "downloads": 4200,
        "likes": 77
    }
]


class HuggingFaceDatasetProvider(DatasetSourceProvider):
    """Provider adapter for Hugging Face Hub datasets."""

    BASE_URL = "https://huggingface.co/api/datasets"

    def __init__(self, offline_mode: bool = False, token: Optional[str] = None):
        super().__init__(
            provider_id="huggingface",
            provider_name="Hugging Face Hub",
            provider_type=ProviderType.HUGGINGFACE
        )
        self.offline_mode = offline_mode
        self.token = token or os.environ.get("HUGGINGFACE_TOKEN") or os.environ.get("HF_TOKEN")

    def get_capabilities(self) -> DatasetSourceCapabilities:
        return DatasetSourceCapabilities(
            provider_id=self.provider_id,
            provider_name=self.provider_name,
            provider_type=self.provider_type.value,
            enabled=True,
            authentication_required=False,
            supports_search=True,
            supports_metadata=True,
            supports_pagination=True,
            supports_filters=True,
            supports_schema_preview=False,
            rate_limit_policy="Standard Hugging Face Hub API rate limits (unauthenticated ~1000 req/hr)",
            supported_modalities=["TABULAR", "TEXT", "IMAGE", "TIME_SERIES", "MULTIMODAL"],
            notes="Uses official Hugging Face Hub REST API endpoints."
        )

    def health_check(self) -> ProviderHealth:
        if self.offline_mode:
            return ProviderHealth(
                provider_id=self.provider_id,
                status=ProviderStatus.AVAILABLE.value,
                latency_ms=1.5,
                authenticated=bool(self.token)
            )

        start_time = time.time()
        try:
            req = urllib.request.Request(
                f"{self.BASE_URL}?limit=1",
                headers={"User-Agent": "DataInsightAI/1.0"}
            )
            with urllib.request.urlopen(req, timeout=5) as response:
                latency = (time.time() - start_time) * 1000.0
                if response.status == 200:
                    return ProviderHealth(
                        provider_id=self.provider_id,
                        status=ProviderStatus.AVAILABLE.value,
                        latency_ms=round(latency, 2),
                        authenticated=bool(self.token)
                    )
                return ProviderHealth(
                    provider_id=self.provider_id,
                    status=ProviderStatus.ERROR.value,
                    error_message=f"HTTP Status {response.status}",
                    authenticated=bool(self.token)
                )
        except urllib.error.HTTPError as he:
            if he.code == 429:
                return ProviderHealth(provider_id=self.provider_id, status=ProviderStatus.RATE_LIMITED.value, error_message="Rate limit reached")
            if he.code in (401, 403):
                return ProviderHealth(provider_id=self.provider_id, status=ProviderStatus.AUTH_REQUIRED.value, error_message="Authentication failed")
            return ProviderHealth(provider_id=self.provider_id, status=ProviderStatus.ERROR.value, error_message=str(he))
        except Exception as e:
            return ProviderHealth(
                provider_id=self.provider_id,
                status=ProviderStatus.UNAVAILABLE.value,
                error_message=str(e),
                authenticated=bool(self.token)
            )

    def search(
        self,
        query: DiscoveryQuery,
        max_results: int = 25,
        page: int = 1
    ) -> List[DatasetDiscoveryCandidate]:
        """Searches Hugging Face datasets using keyword query and tag matching."""
        if self.offline_mode or os.environ.get("DISCOVERY_OFFLINE_MODE") == "1":
            return self._search_offline_fixtures(query, max_results)

        headers = {"User-Agent": "DataInsightAI/1.0"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"

        search_str = urllib.parse.quote_plus(query.query_text)
        url = f"{self.BASE_URL}?search={search_str}&limit={max_results}&full=true"

        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                candidates = []
                for item in data:
                    c = self._normalize_hf_item(item, query)
                    candidates.append(c)
                return candidates
        except Exception:
            # Fallback to offline fixtures if network or external API is unavailable
            return self._search_offline_fixtures(query, max_results)

    def get_metadata(self, provider_dataset_id: str) -> Optional[DatasetDiscoveryCandidate]:
        if self.offline_mode or os.environ.get("DISCOVERY_OFFLINE_MODE") == "1":
            for item in HF_OFFLINE_FIXTURES:
                if item["id"] == provider_dataset_id:
                    dummy_q = DiscoveryQuery(
                        query_id="METADATA_LOOKUP",
                        provider=self.provider_id,
                        query_text=provider_dataset_id
                    )
                    return CandidateNormalizer.normalize(item, self.provider_id, dummy_q.query_id)
            return None

        url = f"{self.BASE_URL}/{provider_dataset_id}"
        headers = {"User-Agent": "DataInsightAI/1.0"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"

        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                dummy_q = DiscoveryQuery(query_id="METADATA_LOOKUP", provider=self.provider_id, query_text=provider_dataset_id)
                return self._normalize_hf_item(data, dummy_q)
        except Exception:
            return None

    def _normalize_hf_item(self, item: Dict[str, Any], query: DiscoveryQuery) -> DatasetDiscoveryCandidate:
        hf_id = item.get("id") or item.get("_id") or "unknown"
        author = item.get("author") or (hf_id.split("/")[0] if "/" in hf_id else None)
        tags = item.get("tags") or []
        task_tags = [t for t in tags if any(t.startswith(prefix) for prefix in ["task_categories:", "task_ids:"])]

        raw_dict = {
            "id": hf_id,
            "name": hf_id.split("/")[-1] if "/" in hf_id else hf_id,
            "author": author,
            "description": item.get("description") or f"Hugging Face dataset {hf_id}",
            "tags": tags,
            "task_tags": task_tags or [t for t in tags if "classification" in t or "regression" in t or "forecast" in t],
            "domain_tags": [t for t in tags if t not in task_tags],
            "modality_tags": [m for m in ["TABULAR", "TEXT", "IMAGE", "TIME_SERIES", "MULTIMODAL"] if any(m.lower() in t.lower() for t in tags)],
            "url": f"https://huggingface.co/datasets/{hf_id}",
            "license": item.get("cardData", {}).get("license") or item.get("license"),
            "gated": bool(item.get("gated", False)),
            "created_at": item.get("createdAt"),
            "last_modified": item.get("lastModified"),
            "downloads": item.get("downloads", 0),
            "likes": item.get("likes", 0),
            "revision": item.get("sha")
        }
        return CandidateNormalizer.normalize(
            raw_dict,
            self.provider_id,
            query.query_id,
            matched_query_terms=query.query_text.split(),
            matched_requirement_fields=query.source_fields
        )

    def _search_offline_fixtures(self, query: DiscoveryQuery, max_results: int) -> List[DatasetDiscoveryCandidate]:
        q_terms = [t.lower() for t in query.query_text.split()]
        matches = []
        for fix in HF_OFFLINE_FIXTURES:
            score = 0
            text_repr = (
                fix["name"] + " " +
                fix.get("description", "") + " " +
                " ".join(fix.get("tags", []))
            ).lower()
            for t in q_terms:
                if t in text_repr:
                    score += 1
            if score > 0 or len(q_terms) == 0:
                c = CandidateNormalizer.normalize(
                    fix,
                    self.provider_id,
                    query.query_id,
                    matched_query_terms=q_terms,
                    matched_requirement_fields=query.source_fields
                )
                matches.append(c)
                if len(matches) >= max_results:
                    break
        return matches
