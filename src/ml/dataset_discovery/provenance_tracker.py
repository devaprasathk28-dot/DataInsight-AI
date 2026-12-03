"""
Phase 21: Provenance Tracker.
Maintains end-to-end lineage from ProblemSpecification -> DatasetRequirementSpecification -> DiscoverySession -> DatasetDiscoveryCandidate.
"""

from typing import Dict, Any, List
from src.ml.dataset_discovery.discovery_schema import DatasetDiscoveryCandidate, DiscoverySession


class ProvenanceTracker:
    """Attaches and audits discovery provenance for candidate datasets."""

    @classmethod
    def get_candidate_lineage(cls, candidate: DatasetDiscoveryCandidate, session: DiscoverySession) -> Dict[str, Any]:
        return {
            "candidate_id": candidate.candidate_id,
            "canonical_dataset_id": candidate.canonical_dataset_id,
            "discovery_id": session.discovery_id,
            "requirement_id": session.requirement_id,
            "provider": candidate.provider,
            "provider_dataset_id": candidate.provider_dataset_id,
            "canonical_url": candidate.canonical_url,
            "source_query_id": candidate.source_query_id,
            "source_variants": candidate.source_variants,
            "matched_requirement_fields": candidate.matched_requirement_fields,
            "retrieved_at": candidate.retrieved_at,
            "provider_record_hash": candidate.provider_record_hash,
            "possible_duplicate_group": candidate.possible_duplicate_group
        }
