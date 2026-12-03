"""
Phase 21: Candidate Normalizer.
Normalizes heterogeneous provider responses into canonical DatasetDiscoveryCandidate records.
Computes descriptive metadata completeness without scoring or ranking datasets.
"""

from typing import Dict, Any, Optional, List
import hashlib
import json
from src.ml.dataset_discovery.discovery_schema import (
    DatasetDiscoveryCandidate, CandidateAccessStatus, DuplicateMatchLevel
)


class CandidateNormalizer:
    """Normalizes raw provider metadata dictionaries into DatasetDiscoveryCandidate models."""

    # Standard fields tracked for descriptive metadata completeness (12 key fields)
    STANDARD_DESCRIPTIVE_FIELDS = [
        "description", "license", "format", "row_count", "column_count",
        "size_bytes", "task_tags", "domain_tags", "modality_tags",
        "author_or_owner", "created_at", "schema_hint"
    ]

    @classmethod
    def calculate_metadata_completeness(cls, candidate_dict: Dict[str, Any]) -> float:
        """
        Calculates a descriptive 0.0 to 1.0 ratio of populated metadata fields.
        CRITICAL: This represents metadata availability only, NOT dataset quality or suitability.
        """
        populated = 0
        total = len(cls.STANDARD_DESCRIPTIVE_FIELDS)

        if candidate_dict.get("description"):
            populated += 1
        if candidate_dict.get("license"):
            populated += 1
        if candidate_dict.get("format") or candidate_dict.get("file_types"):
            populated += 1
        if candidate_dict.get("row_count") is not None:
            populated += 1
        if candidate_dict.get("column_count") is not None:
            populated += 1
        if candidate_dict.get("size_bytes") is not None:
            populated += 1
        if candidate_dict.get("task_tags"):
            populated += 1
        if candidate_dict.get("domain_tags"):
            populated += 1
        if candidate_dict.get("modality_tags"):
            populated += 1
        if candidate_dict.get("owner"):
            populated += 1
        if candidate_dict.get("created_at") or candidate_dict.get("last_modified"):
            populated += 1
        if candidate_dict.get("schema_hint"):
            populated += 1

        return round(populated / total, 3)

    BOUNDED_SOURCE_METADATA_FIELDS = [
        "provider_dataset_id", "provider_name", "owner", "author", "creator",
        "title", "name", "description", "tags", "task_tags", "domain_tags",
        "modality_tags", "license", "format", "file_types", "size_bytes",
        "row_count", "column_count", "created_at", "last_modified", "updated_at",
        "downloads", "likes", "votes", "revision", "sha", "canonical_url", "source_url"
    ]

    @classmethod
    def extract_bounded_source_metadata(cls, raw_dict: Dict[str, Any], provider: str) -> Dict[str, Any]:
        """
        Extracts a bounded, sanitized metadata snapshot containing only necessary
        fields for provenance, reproducibility, and debugging.
        Guarantees no unbounded API response blobs or secrets are stored.
        """
        snapshot: Dict[str, Any] = {
            "provider": provider.upper(),
            "provider_dataset_id": str(raw_dict.get("id") or raw_dict.get("dataset_id") or raw_dict.get("name") or "unknown")
        }
        for field in cls.BOUNDED_SOURCE_METADATA_FIELDS:
            if field in raw_dict and raw_dict[field] is not None:
                val = raw_dict[field]
                if isinstance(val, (str, int, float, bool)):
                    if isinstance(val, str) and len(val) > 2000:
                        snapshot[field] = val[:2000] + "... [TRUNCATED]"
                    else:
                        snapshot[field] = val
                elif isinstance(val, list):
                    snapshot[field] = [str(item) for item in val[:50]]
                elif isinstance(val, dict):
                    snapshot[field] = {str(k): str(v) for k, v in list(val.items())[:20]}
        return snapshot

    @classmethod
    def normalize(
        cls,
        raw_dict: Dict[str, Any],
        provider: str,
        query_id: str,
        matched_query_terms: Optional[List[str]] = None,
        matched_requirement_fields: Optional[List[str]] = None
    ) -> DatasetDiscoveryCandidate:
        """
        Converts raw provider dictionary into canonical DatasetDiscoveryCandidate.
        """
        provider_dataset_id = str(raw_dict.get("id") or raw_dict.get("dataset_id") or raw_dict.get("name") or "unknown")
        owner = raw_dict.get("owner") or raw_dict.get("author") or raw_dict.get("creator")
        name = raw_dict.get("name") or raw_dict.get("title") or provider_dataset_id
        title = raw_dict.get("title") or name

        canonical_id = f"{provider.lower()}::{provider_dataset_id}"
        candidate_hash = hashlib.sha256(canonical_id.encode("utf-8")).hexdigest()[:12]
        candidate_id = f"CAND-{candidate_hash}"

        canonical_url = raw_dict.get("url") or raw_dict.get("canonical_url") or f"https://{provider.lower()}.com/datasets/{provider_dataset_id}"

        # Bounded metadata snapshot for reproducibility & provenance tracking
        bounded_metadata = cls.extract_bounded_source_metadata(raw_dict, provider)
        metadata_str = json.dumps(bounded_metadata, sort_keys=True, default=str)
        record_hash = hashlib.sha256(metadata_str.encode("utf-8")).hexdigest()[:16]

        completeness = cls.calculate_metadata_completeness({
            "description": raw_dict.get("description"),
            "license": raw_dict.get("license"),
            "format": raw_dict.get("format"),
            "file_types": raw_dict.get("file_types"),
            "row_count": raw_dict.get("row_count") or raw_dict.get("num_rows"),
            "column_count": raw_dict.get("column_count") or raw_dict.get("num_columns"),
            "size_bytes": raw_dict.get("size_bytes") or raw_dict.get("size"),
            "task_tags": raw_dict.get("task_tags") or raw_dict.get("tags"),
            "domain_tags": raw_dict.get("domain_tags"),
            "modality_tags": raw_dict.get("modality_tags"),
            "owner": owner,
            "created_at": raw_dict.get("created_at"),
            "last_modified": raw_dict.get("last_modified") or raw_dict.get("updated_at"),
            "schema_hint": raw_dict.get("schema_hint")
        })

        return DatasetDiscoveryCandidate(
            candidate_id=candidate_id,
            canonical_dataset_id=canonical_id,
            provider=provider.upper(),
            provider_dataset_id=provider_dataset_id,
            owner=owner,
            name=str(name),
            title=str(title),
            description=raw_dict.get("description"),
            task_tags=raw_dict.get("task_tags") or [],
            domain_tags=raw_dict.get("domain_tags") or [],
            modality_tags=raw_dict.get("modality_tags") or [],
            canonical_url=canonical_url,
            source_url=raw_dict.get("source_url") or canonical_url,
            repository_url=raw_dict.get("repository_url"),
            access_url=raw_dict.get("access_url") or canonical_url,
            format=raw_dict.get("format"),
            file_types=raw_dict.get("file_types") or [],
            size_bytes=raw_dict.get("size_bytes"),
            row_count=raw_dict.get("row_count"),
            column_count=raw_dict.get("column_count"),
            split_information=raw_dict.get("split_information"),
            target_hint=raw_dict.get("target_hint"),
            schema_hint=raw_dict.get("schema_hint"),
            license=raw_dict.get("license"),
            license_url=raw_dict.get("license_url"),
            access_type=raw_dict.get("access_type") or "PUBLIC",
            gated=bool(raw_dict.get("gated", False)),
            authentication_required=bool(raw_dict.get("authentication_required", False)),
            created_at=raw_dict.get("created_at"),
            updated_at=raw_dict.get("updated_at"),
            last_modified=raw_dict.get("last_modified") or raw_dict.get("updated_at"),
            source_query_id=query_id,
            provider_record_url=raw_dict.get("provider_record_url"),
            provider_record_hash=record_hash,
            revision=raw_dict.get("revision") or raw_dict.get("sha"),
            matched_query_terms=matched_query_terms or [],
            matched_requirement_fields=matched_requirement_fields or [],
            discovery_method=raw_dict.get("discovery_method", "KEYWORD_SEARCH"),
            status=raw_dict.get("status") or CandidateAccessStatus.AVAILABLE.value,
            metadata_completeness=completeness,
            source_metadata=bounded_metadata,
            duplicate_status=DuplicateMatchLevel.DISTINCT.value
        )
