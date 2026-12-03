"""
Phase 20: Compatibility & Join Requirement Analyzer.
Extracts multi-table join criteria, candidate join keys, and schema compatibility rules.
"""

from typing import Any
from src.ml.data_requirements.requirement_schema import CompatibilityRequirement


class CompatibilityAnalyzer:
    """Analyzes compatibility and join requirements across required entities and temporal features."""

    @classmethod
    def analyze_compatibility(cls, spec_obj: Any) -> CompatibilityRequirement:
        entities = getattr(spec_obj, "entity_concepts", []) or []
        p19_temp = getattr(spec_obj, "temporal_requirements", None)
        p19_spatial = getattr(spec_obj, "spatial_requirements", None)

        has_temporal = getattr(p19_temp, "has_temporal_component", False) if p19_temp else False
        has_spatial = getattr(p19_spatial, "requires_spatial_data", False) if p19_spatial else False

        entity_names = [getattr(e, "name", "").lower() for e in entities if getattr(e, "name", "")]
        join_needed = len(entity_names) > 1

        req_keys = []
        if entity_names:
            req_keys.append(f"{entity_names[0]}_id")

        return CompatibilityRequirement(
            join_required=join_needed,
            required_keys=req_keys,
            candidate_join_entities=entity_names,
            key_stability="IMMUTABLE",
            one_to_one_expected=not join_needed,
            one_to_many_expected=join_needed,
            temporal_join_required=has_temporal and join_needed,
            spatial_join_required=has_spatial and join_needed,
            compatible_granularity="EXACT_OR_AGGREGABLE",
            compatibility_constraints=[
                "Joined tables must share a consistent primary/foreign entity identifier.",
                "Temporal features must join strictly on prior or concurrent timestamps to prevent leakage."
            ] if join_needed else []
        )
