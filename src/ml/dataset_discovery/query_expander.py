"""
Phase 21: Query Expander.
Provides controlled, deterministic query expansion using validated synonym dictionaries.
Does NOT hallucinate ungrounded columns or arbitrary search terms.
Every expanded term is strictly traceable to a source concept and expansion rule.
"""

from typing import List, Dict, Tuple


class QueryExpander:
    """Expands core ML problem concepts into related dataset search terms."""

    # Controlled, domain-safe synonym expansions
    SYNONYM_RULES: Dict[str, List[Tuple[str, str]]] = {
        "churn": [
            ("customer retention", "SYNONYM_DOMAIN_EQUIVALENT"),
            ("customer departure", "SYNONYM_BEHAVIORAL_OUTCOME"),
            ("churn prediction", "SYNONYM_TASK_NAME")
        ],
        "electricity": [
            ("power consumption", "SYNONYM_DOMAIN_EQUIVALENT"),
            ("energy load", "SYNONYM_DOMAIN_EQUIVALENT"),
            ("electricity demand", "SYNONYM_METRIC_CONCEPT")
        ],
        "defect": [
            ("anomaly inspection", "SYNONYM_TASK_EQUIVALENT"),
            ("quality inspection", "SYNONYM_DOMAIN_EQUIVALENT"),
            ("fault detection", "SYNONYM_TASK_NAME")
        ],
        "fraud": [
            ("fraudulent transactions", "SYNONYM_ENTITY_TARGET"),
            ("anomaly detection", "SYNONYM_TASK_EQUIVALENT"),
            ("financial fraud", "SYNONYM_DOMAIN_EQUIVALENT")
        ],
        "support": [
            ("customer tickets", "SYNONYM_ENTITY_CONCEPT"),
            ("service inquiry", "SYNONYM_DOMAIN_EQUIVALENT"),
            ("ticket routing", "SYNONYM_TASK_NAME")
        ]
    }

    @classmethod
    def expand_concept(cls, term: str) -> List[Tuple[str, str]]:
        """
        Returns list of (expanded_term, rule_reason) for a given concept term.
        """
        term_lower = term.lower().strip()
        results: List[Tuple[str, str]] = []

        for key, expansions in cls.SYNONYM_RULES.items():
            if key in term_lower:
                results.extend(expansions)

        return results
