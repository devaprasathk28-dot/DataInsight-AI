"""
Phase 19: Concept Extractor.
Extracts target concepts, input features/concepts, primary entities, and data modalities
with explicit source spans, confidence metrics, and type categorizations.
"""

import re
from typing import Tuple, List, Optional
from src.ml.problem_intelligence.problem_schema import (
    TargetStatus, TargetType, DataModality, InputConcept, EntityConcept,
    EvidenceSpan, EvidenceLevel, MLParadigm, TaskType
)


ENTITY_PATTERNS = [
    (r"\b(customer|subscriber|client|buyer|user)(s)?\b", "Customer"),
    (r"\b(transaction|payment|transfer|charge)(s)?\b", "Transaction"),
    (r"\b(patient|clinical subject|hospital patient)(s)?\b", "Patient"),
    (r"\b(house|home|property|apartment|building)(s)?\b", "Property / House"),
    (r"\b(vehicle|car|fleet|truck)(s)?\b", "Vehicle"),
    (r"\b(student|learner|candidate)(s)?\b", "Student"),
    (r"\b(product|item|good|merchandise)(s)?\b", "Product"),
    (r"\b(machine|equipment|sensor|turbine|tool|device)(s)?\b", "Machinery / Equipment"),
    (r"\b(traffic signal|traffic light|intersection|junction)(s)?\b", "Traffic Intersection"),
    (r"\b(document|review|tweet|post|email|text)(s)?\b", "Document / Text"),
    (r"\b(image|x-ray|mri|photo)(s)?\b", "Image"),
    (r"\b(district|city|state|region)(s)?\b", "Geographic Area")
]


MODALITY_PATTERNS = [
    (r"\b(x-ray|mri|ct scan|photo|image|picture)\b", DataModality.IMAGE.value),
    (r"\b(audio|speech|voice|sound|acoustic)\b", DataModality.AUDIO.value),
    (r"\b(video|cctv|camera footage|stream)\b", DataModality.VIDEO.value),
    (r"\b(review|text|comment|tweet|document|article)\b", DataModality.TEXT.value),
    (r"\b(time-series|time series|sensor stream|sensor telemetry|hourly time series)\b", DataModality.TIME_SERIES.value),
    (r"\b(graph|network topology|node|edge|social graph)\b", DataModality.GRAPH.value),
    (r"\b(gis|geospatial|satellite|shapefile|gps coordinates)\b", DataModality.GEOSPATIAL.value),
    (r"\b(state|action|transition|reward|environment)\b", DataModality.RL_TRANSITION_DATA.value)
]


class ConceptExtractor:
    """Extracts target, inputs, entity, and modality concepts from text."""

    @classmethod
    def extract_target(
        cls, text: str, paradigm: str, task_type: str
    ) -> Tuple[Optional[str], str, str, str, List[EvidenceSpan]]:
        """
        Returns (target_concept, target_status, target_type, output_description, evidence_spans).
        """
        low_text = text.lower()
        spans = []

        # Unsupervised & RL have no traditional supervised target
        if paradigm in [MLParadigm.UNSUPERVISED_LEARNING.value, MLParadigm.REINFORCEMENT_LEARNING.value]:
            return None, TargetStatus.TARGET_NOT_APPLICABLE.value, TargetType.NOT_APPLICABLE.value, "No target variable (Unsupervised or RL formulation)", spans

        # Detect specific known targets
        if re.search(r"\b(churn|leave the company|customers?\s+will\s+leave|will\s+leave|customer\s+departure|cancel.*subscription|customer cancellation)\b", low_text):
            m = re.search(r"\b(churn|leave the company|customers?\s+will\s+leave|will\s+leave|customer\s+departure|cancel.*subscription|customer cancellation)\b", low_text)
            spans.append(EvidenceSpan(
                field="target_concept",
                span_text=text[m.start():m.end()],
                start_char=m.start(),
                end_char=m.end(),
                reasoning="Explicit customer departure / churn target"
            ))
            return "Customer Churn", TargetStatus.TARGET_EXPLICIT.value, TargetType.BINARY.value, "Binary indicator of whether customer will churn", spans

        if re.search(r"\b(fraud|fraudulent transactions?)\b", low_text):
            m = re.search(r"\b(fraud|fraudulent transactions?)\b", low_text)
            spans.append(EvidenceSpan(
                field="target_concept",
                span_text=text[m.start():m.end()],
                start_char=m.start(),
                end_char=m.end(),
                reasoning="Fraud detection target"
            ))
            return "Fraud Status", TargetStatus.TARGET_EXPLICIT.value, TargetType.BINARY.value, "Binary flag of fraudulent vs legitimate transaction", spans

        if re.search(r"\b(house\s+price(s)?|home\s+values?|property\s+price(s)?)\b", low_text):
            m = re.search(r"\b(house\s+price(s)?|home\s+values?|property\s+price(s)?)\b", low_text)
            spans.append(EvidenceSpan(
                field="target_concept",
                span_text=text[m.start():m.end()],
                start_char=m.start(),
                end_char=m.end(),
                reasoning="Continuous housing valuation target"
            ))
            return "House Price", TargetStatus.TARGET_EXPLICIT.value, TargetType.CONTINUOUS.value, "Continuous sale or valuation price of the property", spans

        if re.search(r"\b(traffic\s+congestion|traffic\s+volume|traffic\s+flow)\b", low_text):
            m = re.search(r"\b(traffic\s+congestion|traffic\s+volume|traffic\s+flow)\b", low_text)
            spans.append(EvidenceSpan(
                field="target_concept",
                span_text=text[m.start():m.end()],
                start_char=m.start(),
                end_char=m.end(),
                reasoning="Traffic state or congestion level target"
            ))
            t_type = TargetType.TIME_SERIES.value if task_type == TaskType.TIME_SERIES_FORECASTING.value else TargetType.CONTINUOUS.value
            return "Traffic Congestion", TargetStatus.TARGET_INFERRED.value, t_type, "Observed traffic congestion level over time", spans

        if re.search(r"\b(electricity|energy)\s+(consumption|demand|load)\b", low_text):
            m = re.search(r"\b(electricity|energy)\s+(consumption|demand|load)\b", low_text)
            spans.append(EvidenceSpan(
                field="target_concept",
                span_text=text[m.start():m.end()],
                start_char=m.start(),
                end_char=m.end(),
                reasoning="Energy consumption target"
            ))
            return "Energy Consumption", TargetStatus.TARGET_EXPLICIT.value, TargetType.CONTINUOUS.value, "Continuous energy load or consumption value", spans

        # Generic pattern matching "predict <X>"
        pred_match = re.search(r"\bpredict\s+(whether\s+)?([a-z0-9\s\-]+?)\s+(based\s+on|using|from|with|at|in|over|within|$)", low_text)
        if pred_match:
            candidate = pred_match.group(2).strip()
            # filter out stop phrases
            if candidate and len(candidate) > 2 and candidate not in ["the", "a", "an", "it", "this"]:
                spans.append(EvidenceSpan(
                    field="target_concept",
                    span_text=candidate,
                    start_char=pred_match.start(2),
                    end_char=pred_match.end(2),
                    reasoning=f"Extracted direct grammatical target after 'predict': '{candidate}'"
                ))
                t_type = TargetType.BINARY.value if task_type == TaskType.BINARY_CLASSIFICATION.value else (
                    TargetType.CONTINUOUS.value if task_type == TaskType.REGRESSION.value else TargetType.UNKNOWN.value
                )
                return candidate.title(), TargetStatus.TARGET_INFERRED.value, t_type, f"Target derived from user phrasing: {candidate}", spans

        return None, TargetStatus.TARGET_UNKNOWN.value, TargetType.UNKNOWN.value, "Target concept unresolved from user prompt", spans

    @classmethod
    def extract_inputs(cls, text: str) -> List[InputConcept]:
        """Extracts candidate input concepts from phrases like 'based on X, Y and Z'."""
        low_text = text.lower()
        concepts = []

        patterns = [
            r"\b(?:based on|using|from|with|given|utilizing)\s+([^\.\;]+)",
            r"\bfeatures? (?:like|such as|including)\s+([^\.\;]+)"
        ]

        found_phrases = []
        for pat in patterns:
            for match in re.finditer(pat, low_text):
                phrase = match.group(1).strip()
                # Remove trailing conditions like "where..." or "within..."
                phrase = re.split(r"\b(?:where|within|so that|in order to|when)\b", phrase)[0].strip()
                found_phrases.append((phrase, match.start(1), match.end(1)))

        if not found_phrases:
            # Fallback scan for common input concepts
            common_inputs = [
                ("usage history", "Historical usage patterns"),
                ("billing history", "Past billing and payment records"),
                ("demographics", "Customer or subject demographic attributes"),
                ("weather", "Meteorological observations"),
                ("historical traffic", "Historical traffic volume and speed"),
                ("tenure", "Length of time customer has been active"),
                ("location", "Geographic location attributes"),
                ("bedrooms", "Number of bedrooms"),
                ("area", "Square footage or area"),
                ("property age", "Age of the building/property")
            ]
            for kw, desc in common_inputs:
                if re.search(r"\b" + re.escape(kw) + r"\b", low_text):
                    concepts.append(
                        InputConcept(
                            name=kw.title(),
                            description=desc,
                            source_span=kw,
                            confidence=0.85,
                            explicit_or_inferred="INFERRED"
                        )
                    )
            return concepts

        for phrase, s_idx, e_idx in found_phrases:
            # Split on commas, 'and', 'as well as'
            chunks = re.split(r",|\band\b|\bas well as\b", phrase)
            for c in chunks:
                cleaned = c.strip()
                # filter out small noise words
                if len(cleaned) >= 3 and cleaned not in ["their", "historical", "various", "past", "different", "all"]:
                    # Clean leading words like "their", "its", "the"
                    cleaned_name = re.sub(r"^(their|its|the|a|an)\s+", "", cleaned).strip()
                    if cleaned_name:
                        concepts.append(
                            InputConcept(
                                name=cleaned_name.title(),
                                description=f"Input concept extracted from context: '{cleaned}'",
                                source_span=cleaned,
                                confidence=0.92,
                                explicit_or_inferred="EXPLICIT"
                            )
                        )

        # Deduplicate by name
        seen = set()
        unique_concepts = []
        for c in concepts:
            if c.name.lower() not in seen:
                seen.add(c.name.lower())
                unique_concepts.append(c)

        return unique_concepts

    @classmethod
    def extract_entity(cls, text: str) -> Tuple[Optional[str], float, List[EntityConcept]]:
        """Identifies the primary entity being modeled."""
        low_text = text.lower()
        entities = []

        for pat, ent_name in ENTITY_PATTERNS:
            m = re.search(pat, low_text)
            if m:
                entities.append(
                    EntityConcept(
                        name=ent_name,
                        source_span=text[m.start():m.end()],
                        confidence=0.92,
                        is_primary=(len(entities) == 0)
                    )
                )

        if not entities:
            return "UNKNOWN", 0.30, []

        primary = entities[0].name
        return primary, 0.90, entities

    @classmethod
    def extract_modality(cls, text: str, task_type: str = "") -> Tuple[str, float]:
        """
        Detects the primary data modality independently of temporal requirements.
        Temporal requirements (e.g. forecast horizons, historical windows) do not
        automatically imply TIME_SERIES modality. Tabular customer datasets
        frequently contain historical/aggregated usage features.
        """
        low_text = text.lower()

        for pat, mod in MODALITY_PATTERNS:
            if re.search(pat, low_text):
                return mod, 0.92

        # Explicit recurring sequential forecast expressions
        if re.search(r"\bforecast.*?\b(every \d+\s*(minutes?|hours?|seconds?)|per (minute|second|hour))\b", low_text):
            return DataModality.TIME_SERIES.value, 0.92

        if re.search(r"\b(sequential observations|repeated temporal measurements|timestamped observations over time)\b", low_text):
            return DataModality.TIME_SERIES.value, 0.90

        # Tabular features (records, attributes, billing/usage history, cross-sectional entities)
        if re.search(r"\b(customer|patient|subscriber|records|attributes|history|billing|usage|table|tabular|features|columns|rows)\b", low_text):
            return DataModality.TABULAR.value, 0.90

        # General default
        return DataModality.TABULAR.value, 0.70
