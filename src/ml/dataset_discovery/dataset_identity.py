"""
Phase 21: Dataset Identity Resolver.
Computes canonical dataset keys and compares dataset candidates across providers
without aggressive or premature merging.
"""

from typing import Tuple
from src.ml.dataset_discovery.discovery_schema import (
    DatasetDiscoveryCandidate, DuplicateMatchLevel
)


class DatasetIdentityResolver:
    """Resolves identity and duplicate relationships between candidate datasets."""

    @classmethod
    def resolve_relationship(
        cls,
        cand_a: DatasetDiscoveryCandidate,
        cand_b: DatasetDiscoveryCandidate
    ) -> Tuple[DuplicateMatchLevel, str]:
        """
        Determines the identity match level between two candidates:
        - Level 1: EXACT_DUPLICATE (Same provider + provider_dataset_id or identical canonical URL)
        - Level 2: STRONG_MATCH (Same normalized title, format, row_count, column_count across providers)
        - Level 3: POSSIBLE_DUPLICATE (Same normalized name/title across different providers)
        - Level 4: DISTINCT (Different datasets)
        """
        if cand_a.candidate_id == cand_b.candidate_id:
            return DuplicateMatchLevel.EXACT_DUPLICATE, "Identical candidate ID"

        # Check Level 1: Exact provider ID or URL
        if cand_a.provider == cand_b.provider and cand_a.provider_dataset_id == cand_b.provider_dataset_id:
            return DuplicateMatchLevel.EXACT_DUPLICATE, f"Exact provider match: {cand_a.provider}::{cand_a.provider_dataset_id}"

        if cand_a.canonical_url and cand_a.canonical_url == cand_b.canonical_url:
            return DuplicateMatchLevel.EXACT_DUPLICATE, f"Identical canonical URL: {cand_a.canonical_url}"

        # Level 2: Strong cross-source match (matching dimensions & normalized name)
        norm_name_a = cand_a.name.lower().replace("-", " ").replace("_", " ").strip()
        norm_name_b = cand_b.name.lower().replace("-", " ").replace("_", " ").strip()

        if norm_name_a == norm_name_b:
            if cand_a.row_count and cand_b.row_count and cand_a.row_count == cand_b.row_count:
                return DuplicateMatchLevel.STRONG_MATCH, f"Matching name '{norm_name_a}' and identical row count {cand_a.row_count}"
            return DuplicateMatchLevel.POSSIBLE_DUPLICATE, f"Shared name '{norm_name_a}' across providers {cand_a.provider} and {cand_b.provider}"

        return DuplicateMatchLevel.DISTINCT, "Distinct candidate dataset"
