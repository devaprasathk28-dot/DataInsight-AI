"""
Phase 20: Granularity Analyzer.
Identifies observation unit, row entity, and aggregation levels without assuming row-level meaning.
"""

from typing import Any
from src.ml.data_requirements.requirement_schema import (
    GranularityRequirementSpec, RequirementEvidence
)


class GranularityAnalyzer:
    """Analyzes observation unit and required aggregation levels from ProblemSpecification."""

    @classmethod
    def analyze_granularity(cls, spec_obj: Any) -> GranularityRequirementSpec:
        p19_gran = getattr(spec_obj, "granularity", None)
        entities = getattr(spec_obj, "entity_concepts", []) or []
        primary_entity = getattr(entities[0], "name", None) if entities else None
        p19_temp = getattr(spec_obj, "temporal_requirements", None)
        sampling_freq = getattr(p19_temp, "sampling_frequency", None) if p19_temp else None

        row_entity = (primary_entity or "observation_unit").lower()
        obs_unit = f"{row_entity}_level"

        if sampling_freq:
            obs_unit = f"{row_entity}_{sampling_freq}_level"

        evidence = []
        if p19_gran:
            evidence.append(
                RequirementEvidence(
                    source="problem_specification",
                    field="granularity",
                    span=p19_gran,
                    reasoning=f"Granularity specified as: {p19_gran}"
                )
            )
        elif primary_entity:
            evidence.append(
                RequirementEvidence(
                    source="problem_specification",
                    field="entity_concepts",
                    span=primary_entity,
                    reasoning=f"Observation unit derived from modeled entity: {primary_entity}"
                )
            )

        return GranularityRequirementSpec(
            row_entity=row_entity,
            observation_unit=obs_unit,
            aggregation_level="RECORD_LEVEL" if not sampling_freq else "TIME_AGGREGATED",
            required_granularity=p19_gran or obs_unit,
            acceptable_granularity_range=[obs_unit, "PRE_AGGREGATED_INSTANCE"],
            granularity_constraints=[
                f"Each record must uniquely represent a single {row_entity} observation.",
                "Avoid mixed levels of aggregation within candidate feature sets."
            ],
            evidence=evidence
        )
