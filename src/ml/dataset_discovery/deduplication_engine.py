"""
Phase 21: Deduplication Engine.
Performs conservative deduplication across multi-source discovery results.
Keeps candidates distinct when identity is uncertain while assigning duplicate groups for Phase 22.
"""

from typing import List, Dict, Tuple
from src.ml.dataset_discovery.discovery_schema import (
    DatasetDiscoveryCandidate, DuplicateMatchLevel
)
from src.ml.dataset_discovery.dataset_identity import DatasetIdentityResolver


class DeduplicationEngine:
    """Deduplicates and groups discovery candidates conservatively."""

    @classmethod
    def deduplicate(
        cls,
        candidates: List[DatasetDiscoveryCandidate]
    ) -> Tuple[List[DatasetDiscoveryCandidate], int]:
        """
        Deduplicates candidate list:
        1. Exact duplicate candidates (same provider + provider_dataset_id) are merged into one candidate
           with preserved query provenance.
        2. Cross-provider possible/strong matches are grouped via possible_duplicate_group without deleting either record.
        Returns: (unique_candidates, duplicate_count)
        """
        exact_map: Dict[str, DatasetDiscoveryCandidate] = {}
        duplicates_found = 0

        # Step 1: Merge exact provider duplicates
        for cand in candidates:
            key = f"{cand.provider.lower()}::{cand.provider_dataset_id.lower()}"
            if key in exact_map:
                duplicates_found += 1
                existing = exact_map[key]
                # Combine matched query terms and requirement fields
                for t in cand.matched_query_terms:
                    if t not in existing.matched_query_terms:
                        existing.matched_query_terms.append(t)
                for f in cand.matched_requirement_fields:
                    if f not in existing.matched_requirement_fields:
                        existing.matched_requirement_fields.append(f)
                if cand.source_query_id not in existing.source_variants:
                    existing.source_variants.append(cand.source_query_id)
            else:
                cand.source_variants = [cand.source_query_id]
                exact_map[key] = cand

        unique_list = list(exact_map.values())

        # Step 2: Detect and link cross-source duplicate groups
        group_counter = 1
        for i in range(len(unique_list)):
            for j in range(i + 1, len(unique_list)):
                c1 = unique_list[i]
                c2 = unique_list[j]
                match_level, reason = DatasetIdentityResolver.resolve_relationship(c1, c2)

                if match_level in (DuplicateMatchLevel.EXACT_DUPLICATE, DuplicateMatchLevel.STRONG_MATCH, DuplicateMatchLevel.POSSIBLE_DUPLICATE):
                    grp_id = c1.possible_duplicate_group or c2.possible_duplicate_group or f"DUP-GRP-{group_counter:03d}"
                    if not c1.possible_duplicate_group and not c2.possible_duplicate_group:
                        group_counter += 1

                    c1.possible_duplicate_group = grp_id
                    c2.possible_duplicate_group = grp_id
                    c1.duplicate_status = match_level.value
                    c2.duplicate_status = match_level.value

        return unique_list, duplicates_found
