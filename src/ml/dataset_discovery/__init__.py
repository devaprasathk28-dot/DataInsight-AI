"""
Phase 21: Dataset Discovery & Source Aggregation Engine.
"""

from src.ml.dataset_discovery.discovery_schema import (
    DiscoveryStatus, ProviderType, ProviderStatus, CandidateAccessStatus,
    DuplicateMatchLevel, DatasetSourceCapabilities, ProviderHealth, ProviderError,
    DiscoveryQuery, DiscoveryQueryPlan, DatasetDiscoveryCandidate, DiscoverySession,
    DiscoverySearchRequest
)
from src.ml.dataset_discovery.provider_base import DatasetSourceProvider
from src.ml.dataset_discovery.provider_registry import DatasetSourceRegistry
from src.ml.dataset_discovery.discovery_query_planner import DiscoveryQueryPlanner
from src.ml.dataset_discovery.query_expander import QueryExpander
from src.ml.dataset_discovery.provider_query_translator import ProviderQueryTranslator
from src.ml.dataset_discovery.candidate_normalizer import CandidateNormalizer
from src.ml.dataset_discovery.dataset_identity import DatasetIdentityResolver
from src.ml.dataset_discovery.deduplication_engine import DeduplicationEngine
from src.ml.dataset_discovery.provenance_tracker import ProvenanceTracker
from src.ml.dataset_discovery.cache_manager import DiscoveryCacheManager
from src.ml.dataset_discovery.rate_limit_manager import RateLimitManager
from src.ml.dataset_discovery.error_handler import ErrorHandler
from src.ml.dataset_discovery.discovery_executor import DiscoveryExecutor

__all__ = [
    "DiscoveryStatus",
    "ProviderType",
    "ProviderStatus",
    "CandidateAccessStatus",
    "DuplicateMatchLevel",
    "DatasetSourceCapabilities",
    "ProviderHealth",
    "ProviderError",
    "DiscoveryQuery",
    "DiscoveryQueryPlan",
    "DatasetDiscoveryCandidate",
    "DiscoverySession",
    "DiscoverySearchRequest",
    "DatasetSourceProvider",
    "DatasetSourceRegistry",
    "DiscoveryQueryPlanner",
    "QueryExpander",
    "ProviderQueryTranslator",
    "CandidateNormalizer",
    "DatasetIdentityResolver",
    "DeduplicationEngine",
    "ProvenanceTracker",
    "DiscoveryCacheManager",
    "RateLimitManager",
    "ErrorHandler",
    "DiscoveryExecutor"
]
