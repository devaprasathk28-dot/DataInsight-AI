"""
Phase 21: Provider Query Translator.
Translates provider-neutral discovery query objects into provider-specific search arguments.
"""

from typing import Dict, Any
from src.ml.dataset_discovery.discovery_schema import DiscoveryQuery


class ProviderQueryTranslator:
    """Translates neutral DiscoveryQuery objects into provider-specific parameter dictionaries."""

    @classmethod
    def translate(cls, query: DiscoveryQuery) -> Dict[str, Any]:
        provider = query.provider.lower()
        text = query.query_text.strip()
        filters = query.filters or {}

        if provider == "huggingface":
            params: Dict[str, Any] = {"search": text}
            if filters.get("modality"):
                mod = filters["modality"].lower()
                if mod == "image":
                    params["filter"] = "task_categories:image-classification"
                elif mod == "text":
                    params["filter"] = "task_categories:text-classification"
            return params

        elif provider == "kaggle":
            return {"search": text, "sort_by": "relevance"}

        elif provider == "openml":
            return {"data_name": text}

        elif provider == "uci":
            return {"query": text}

        return {"query": text}
