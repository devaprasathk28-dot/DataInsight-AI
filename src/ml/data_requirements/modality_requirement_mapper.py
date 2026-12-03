"""
Phase 20: Modality Requirement Mapper.
Carries forward corrected Phase 19 modality semantics.
Enforces the mandatory rule: historical records, prediction horizons, and dates do NOT imply TIME_SERIES.
Supports TABULAR, TIME_SERIES, TEXT, IMAGE, AUDIO, VIDEO, GRAPH, GEOSPATIAL, and MULTIMODAL.
"""

from typing import Any, List
from src.ml.data_requirements.requirement_schema import (
    ModalityRequirementSpec, RequirementEvidence
)


class ModalityRequirementMapper:
    """Maps ProblemSpecification modality to dataset requirements without false time-series conversions."""

    @classmethod
    def map_modality(cls, spec_obj: Any) -> ModalityRequirementSpec:
        p19_mod = (getattr(spec_obj, "data_modality", "TABULAR") or "TABULAR").upper()
        p19_paradigm = (getattr(spec_obj, "ml_paradigm", "") or "").upper()
        prompt = (getattr(spec_obj, "original_user_prompt", "") or "").lower()

        # Check multimodal
        is_multimodal = (p19_mod == "MULTIMODAL" or p19_paradigm == "MULTIMODAL")
        components: List[str] = []

        if is_multimodal:
            # Detect sub-modalities mentioned
            if "image" in prompt or "photo" in prompt:
                components.append("IMAGE")
            if "sensor" in prompt or "measurement" in prompt or "tabular" in prompt:
                components.append("TABULAR")
            if "text" in prompt or "document" in prompt:
                components.append("TEXT")
            if not components:
                components = ["TABULAR", "IMAGE"]

            return ModalityRequirementSpec(
                primary_modality="MULTIMODAL",
                acceptable_modalities=["MULTIMODAL", "HYBRID_FUSION"],
                is_multimodal=True,
                multimodal_components=components,
                alignment_required=True,
                alignment_mechanism="SAMPLE_OR_TIMESTAMP_ALIGNMENT",
                confidence=0.9,
                evidence=[
                    RequirementEvidence(
                        source="problem_specification",
                        field="data_modality",
                        span=p19_mod,
                        reasoning=f"Multimodal dataset required with aligned components: {', '.join(components)}"
                    )
                ]
            )

        # Standard modalities
        primary = p19_mod if p19_mod in [
            "TABULAR", "TIME_SERIES", "TEXT", "IMAGE", "AUDIO", "VIDEO", "GRAPH", "GEOSPATIAL", "RL_TRANSITION_DATA"
        ] else "TABULAR"

        acceptable = [primary]
        if primary == "TABULAR":
            acceptable.append("FLAT_RECORDS")
        elif primary == "TIME_SERIES":
            acceptable.append("CHRONOLOGICAL_STREAM")

        return ModalityRequirementSpec(
            primary_modality=primary,
            acceptable_modalities=acceptable,
            is_multimodal=False,
            multimodal_components=[],
            alignment_required=False,
            confidence=0.95,
            evidence=[
                RequirementEvidence(
                    source="problem_specification",
                    field="data_modality",
                    span=p19_mod,
                    reasoning=f"Dataset must conform to primary modality: {primary}"
                )
            ]
        )
