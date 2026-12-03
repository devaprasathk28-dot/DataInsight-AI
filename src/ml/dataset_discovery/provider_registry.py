"""
Phase 21: Dataset Source Provider Registry.
Manages registration, discovery, configuration, and health checking of dataset source providers.
"""

from typing import Dict, List, Optional
from src.ml.dataset_discovery.provider_base import DatasetSourceProvider
from src.ml.dataset_discovery.discovery_schema import ProviderHealth, DatasetSourceCapabilities
from src.ml.dataset_discovery.providers.huggingface_provider import HuggingFaceDatasetProvider
from src.ml.dataset_discovery.providers.kaggle_provider import KaggleDatasetProvider
from src.ml.dataset_discovery.providers.openml_provider import OpenMLDatasetProvider
from src.ml.dataset_discovery.providers.uci_provider import UCIDatasetProvider


class DatasetSourceRegistry:
    """Central registry of dataset source providers."""

    def __init__(self, offline_mode: bool = False):
        self.offline_mode = offline_mode
        self._providers: Dict[str, DatasetSourceProvider] = {}
        self._register_default_providers()

    def _register_default_providers(self) -> None:
        """Initializes standard provider adapters."""
        self.register_provider(HuggingFaceDatasetProvider(offline_mode=self.offline_mode))
        self.register_provider(KaggleDatasetProvider(offline_mode=self.offline_mode))
        self.register_provider(OpenMLDatasetProvider(offline_mode=self.offline_mode))
        self.register_provider(UCIDatasetProvider(offline_mode=self.offline_mode))

    def register_provider(self, provider: DatasetSourceProvider) -> None:
        """Registers a new dataset source provider."""
        self._providers[provider.provider_id.lower()] = provider

    def get_provider(self, provider_id: str) -> Optional[DatasetSourceProvider]:
        """Retrieves a provider adapter by ID."""
        return self._providers.get(provider_id.lower())

    def list_providers(self) -> List[DatasetSourceCapabilities]:
        """Returns capabilities of all registered providers."""
        return [p.get_capabilities() for p in self._providers.values()]

    def list_enabled_providers(self, requested_ids: Optional[List[str]] = None) -> List[DatasetSourceProvider]:
        """Returns active providers, optionally filtered by requested IDs."""
        if not requested_ids:
            return list(self._providers.values())
        norm_ids = [pid.lower().strip() for pid in requested_ids]
        return [p for pid, p in self._providers.items() if pid in norm_ids]

    def check_all_health(self) -> List[ProviderHealth]:
        """Checks real-time health across all registered providers."""
        results = []
        for p in self._providers.values():
            try:
                results.append(p.health_check())
            except Exception as e:
                results.append(
                    ProviderHealth(
                        provider_id=p.provider_id,
                        status="ERROR",
                        error_message=str(e)
                    )
                )
        return results

    def check_provider_health(self, provider_id: str) -> ProviderHealth:
        """Checks health for a specific provider."""
        p = self.get_provider(provider_id)
        if not p:
            raise KeyError(f"Provider '{provider_id}' not found in registry.")
        return p.health_check()
