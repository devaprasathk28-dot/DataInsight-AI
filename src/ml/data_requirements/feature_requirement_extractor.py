"""
Phase 20: Feature Requirement Extractor.
Extracts structured feature concepts from ProblemSpecification without hallucinating
specific downstream column names. Identifiers and targets are kept distinct from predictors.

CRITICAL AUDIT RULE:
- Feature concept != feature concrete datatype.
- "usage history" does not establish NUMERIC datatype (defaults to UNKNOWN).
- Concrete datatypes (NUMERIC, CATEGORICAL, DATETIME) are inferred ONLY when supported
  by explicit source evidence.
"""

from typing import List, Any
import re
from src.ml.data_requirements.requirement_schema import (
    FeatureRequirement, RequirementEvidence, Requiredness, ExpectedRole, SemanticType
)


class FeatureRequirementExtractor:
    """Transforms ProblemSpecification input concepts into structured FeatureRequirements."""

    # Explicit evidence keywords for concrete datatypes.
    # Generic concepts like 'usage', 'history', 'activity' are excluded so they default to UNKNOWN.
    SEMANTIC_KEYWORDS = {
        SemanticType.NUMERIC.value: [
            "numeric", "totals", "total", "amount", "price", "revenue", "cost",
            "salary", "balance", "dollar", "quantity", "percentage", "ratio", "score", "count"
        ],
        SemanticType.CATEGORICAL.value: [
            "type", "category", "status", "tier", "plan", "segment", "country",
            "city", "state", "region", "device", "channel", "subscription", "class"
        ],
        SemanticType.TEXT.value: [
            "text", "document", "comment", "feedback", "review", "description",
            "note", "article", "message"
        ],
        SemanticType.DATETIME.value: [
            "timestamp", "date", "datetime", "signup date"
        ],
        SemanticType.GEOSPATIAL.value: [
            "gps", "coordinate", "coordinates", "lat", "lon", "latitude", "longitude"
        ],
        SemanticType.IMAGE_DATA.value: [
            "image", "photo", "picture", "scan", "frame"
        ]
    }

    @classmethod
    def infer_semantic_type(cls, concept_name: str) -> str:
        name_lower = concept_name.lower()
        # Event concepts should never be forced into numeric
        if "event" in name_lower:
            return SemanticType.UNKNOWN.value

        for st, keywords in cls.SEMANTIC_KEYWORDS.items():
            if any(re.search(rf"\b{re.escape(kw)}\b", name_lower) for kw in keywords):
                return st
        return SemanticType.UNKNOWN.value

    @classmethod
    def extract_features(cls, spec_obj: Any) -> List[FeatureRequirement]:
        features: List[FeatureRequirement] = []
        raw_inputs = getattr(spec_obj, "input_concepts", []) or []
        primary_entity = None
        entities = getattr(spec_obj, "entity_concepts", []) or []
        if entities:
            primary_entity = getattr(entities[0], "name", None)

        for idx, item in enumerate(raw_inputs):
            name = getattr(item, "name", "")
            if not name:
                continue

            desc = getattr(item, "description", "")
            src_span = getattr(item, "source_span", "")
            conf = getattr(item, "confidence", 1.0)
            exp_or_inf = getattr(item, "explicit_or_inferred", "EXPLICIT")

            sem_type = cls.infer_semantic_type(name)

            # Map semantic type to concrete data_type only if supported by evidence
            if sem_type == SemanticType.NUMERIC.value:
                data_type = "NUMERIC"
            elif sem_type == SemanticType.CATEGORICAL.value:
                data_type = "CATEGORICAL"
            elif sem_type == SemanticType.DATETIME.value:
                data_type = "DATETIME"
            elif sem_type == SemanticType.TEXT.value:
                data_type = "TEXT"
            elif sem_type == SemanticType.GEOSPATIAL.value:
                data_type = "GEOSPATIAL"
            elif sem_type == SemanticType.IMAGE_DATA.value:
                data_type = "IMAGE"
            else:
                data_type = "UNKNOWN"

            # Derive candidate representation options
            name_lower = name.lower()
            if "usage" in name_lower or "history" in name_lower or "activity" in name_lower:
                acceptable_reps = ["aggregated_features", "event_history", "temporal_features"]
            elif "event" in name_lower:
                acceptable_reps = ["event_stream", "event_log", "sequential_features"]
            elif data_type == "NUMERIC":
                acceptable_reps = ["numeric_scalar", "continuous_feature"]
            elif data_type == "CATEGORICAL":
                acceptable_reps = ["categorical_encoded", "one_hot", "string_category"]
            elif data_type == "DATETIME":
                acceptable_reps = ["datetime_timestamp", "date_component"]
            elif data_type == "TEXT":
                acceptable_reps = ["raw_text", "embeddings", "tokens"]
            else:
                acceptable_reps = ["unstructured_or_structured_unknown"]

            # Requiredness for predictive inputs defaults to USEFUL candidate unless mandated
            is_mandated = any(kw in (desc or "").lower() or kw in name_lower for kw in ["must", "mandatory", "required"])
            req_level = Requiredness.REQUIRED.value if is_mandated else Requiredness.USEFUL.value

            feat = FeatureRequirement(
                feature_id=f"FEAT-{idx + 1:03d}",
                feature_name=name.lower().replace(" ", "_"),
                concept=name,
                semantic_type=sem_type,
                data_type=data_type,
                entity=primary_entity,
                requiredness=req_level,
                expected_role=ExpectedRole.PREDICTOR.value,
                acceptable_representations=acceptable_reps,
                derivable=False,
                derivation_notes="Direct feature concept from problem specification",
                confidence=float(conf),
                evidence=[
                    RequirementEvidence(
                        source="problem_specification",
                        field="input_concepts",
                        span=src_span or name,
                        reasoning=f"Extracted from problem specification input concept '{name}' ({exp_or_inf})"
                    )
                ],
                rationale=desc or f"Predictive feature concept representing {name}"
            )
            features.append(feat)

        return features
