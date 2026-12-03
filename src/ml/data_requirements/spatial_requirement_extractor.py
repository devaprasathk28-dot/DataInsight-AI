"""
Phase 20: Spatial Requirement Extractor.
Extracts geographic and spatial boundaries without fabricating geographic constraints.
"""

from typing import Any
from src.ml.data_requirements.requirement_schema import (
    SpatialRequirementSpec, RequirementEvidence
)


class SpatialRequirementExtractor:
    """Extracts spatial requirements from ProblemSpecification."""

    @classmethod
    def extract_spatial_requirements(cls, spec_obj: Any) -> SpatialRequirementSpec:
        p19_spatial = getattr(spec_obj, "spatial_requirements", None)
        if not p19_spatial:
            return SpatialRequirementSpec(
                spatial_component=False,
                confidence=1.0,
                evidence=[
                    RequirementEvidence(
                        source="problem_specification",
                        field="spatial_requirements",
                        span="",
                        reasoning="No spatial requirement specified in problem formulation"
                    )
                ]
            )

        requires_spatial = getattr(p19_spatial, "requires_spatial_data", False)
        spatial_lvl = getattr(p19_spatial, "spatial_level", "UNKNOWN")
        spatial_ent = getattr(p19_spatial, "spatial_entity", None)

        coords_needed = (spatial_lvl in ["GPS", "GRID", "LOCATION"])

        return SpatialRequirementSpec(
            spatial_component=requires_spatial,
            geographic_entity=spatial_ent,
            spatial_level=spatial_lvl if requires_spatial else "NOT_APPLICABLE",
            coordinates_required=coords_needed,
            administrative_region=spatial_ent if spatial_lvl in ["COUNTRY", "STATE", "CITY", "DISTRICT"] else None,
            spatial_coverage=spatial_ent if requires_spatial else "GLOBAL_OR_LOCAL",
            spatial_join_required=requires_spatial and coords_needed,
            confidence=0.85 if requires_spatial else 1.0,
            evidence=[
                RequirementEvidence(
                    source="problem_specification",
                    field="spatial_requirements.requires_spatial_data",
                    span=str(requires_spatial),
                    reasoning=f"Spatial requirement: {requires_spatial} (Level: {spatial_lvl})"
                )
            ]
        )
