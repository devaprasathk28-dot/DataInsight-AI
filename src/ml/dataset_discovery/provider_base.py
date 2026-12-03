"""
Phase 21: Dataset Source Provider Base Interface.
Defines the standard adapter contract that every external data source provider must implement.
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any
from src.ml.dataset_discovery.discovery_schema import (
    DatasetDiscoveryCandidate, DiscoveryQuery, DatasetSourceCapabilities,
    ProviderHealth, ProviderType
)


class DatasetSourceProvider(ABC):
    """Abstract base class for dataset source adapters."""

    def __init__(self, provider_id: str, provider_name: str, provider_type: ProviderType):
        self.provider_id = provider_id
        self.provider_name = provider_name
        self.provider_type = provider_type

    @abstractmethod
    def search(
        self,
        query: DiscoveryQuery,
        max_results: int = 25,
        page: int = 1
    ) -> List[DatasetDiscoveryCandidate]:
        """
        Executes a search query against the provider and returns normalized dataset candidates.
        """
        pass

    @abstractmethod
    def get_metadata(self, provider_dataset_id: str) -> Optional[DatasetDiscoveryCandidate]:
        """
        Retrieves detailed metadata for a specific dataset from the provider.
        """
        pass

    @abstractmethod
    def get_capabilities(self) -> DatasetSourceCapabilities:
        """
        Returns declared capabilities, supported filters, and rate-limiting policy.
        """
        pass

    @abstractmethod
    def health_check(self) -> ProviderHealth:
        """
        Verifies connectivity and operational status with the provider API.
        """
        pass
