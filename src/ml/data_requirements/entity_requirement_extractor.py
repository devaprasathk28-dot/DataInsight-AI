"""
Phase 20: Entity Requirement Extractor.
Extracts required entities from ProblemSpecification without hallucinating unsupported entities.
"""

from typing import List, Any
from src.ml.data_requirements.requirement_schema import (
    EntityRequirement, RequirementEvidence, Requiredness
)


class EntityRequirementExtractor:
    """Transforms ProblemSpecification entity concepts into structured dataset entity requirements."""

    @classmethod
    def extract_entities(cls, spec_obj: Any) -> List[EntityRequirement]:
        entities: List[EntityRequirement] = []
        raw_entities = getattr(spec_obj, "entity_concepts", []) or []

        for idx, ent in enumerate(raw_entities):
            name = getattr(ent, "name", "")
            if not name:
                continue

            is_primary = getattr(ent, "is_primary", True)
            src_span = getattr(ent, "source_span", "")
            confidence = getattr(ent, "confidence", 1.0)

            ent_type = "PRIMARY" if is_primary else "SECONDARY"
            ent_req = EntityRequirement(
                entity_id=f"ENT-{idx + 1:03d}",
                entity_name=name.lower(),
                entity_type=ent_type,
                required=Requiredness.REQUIRED.value if is_primary else Requiredness.USEFUL.value,
                description=f"Primary modeled entity: {name}" if is_primary else f"Associated entity: {name}",
                identifier_required=True,
                identifier_type="UNIQUE_KEY" if is_primary else "FOREIGN_KEY",
                confidence=float(confidence),
                evidence=[
                    RequirementEvidence(
                        source="problem_specification",
                        field="entity_concepts",
                        span=src_span or name,
                        reasoning=f"Extracted from problem specification modeled entity '{name}'"
                    )
                ]
            )
            entities.append(ent_req)

        # Fallback if no entity was detected in problem specification
        if not entities:
            # Check domain or prompt fallback
            entities.append(
                EntityRequirement(
                    entity_id="ENT-001",
                    entity_name="observation_unit",
                    entity_type="PRIMARY",
                    required=Requiredness.REQUIRED.value,
                    description="Generic observation unit or record instance",
                    identifier_required=False,
                    identifier_type="SURROGATE",
                    confidence=0.5,
                    evidence=[
                        RequirementEvidence(
                            source="problem_specification",
                            field="entity_concepts",
                            span="",
                            reasoning="Default observation entity inferred from problem statement"
                        )
                    ]
                )
            )

        return entities
