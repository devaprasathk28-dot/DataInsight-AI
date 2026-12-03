"""
Phase 21: Dataset Discovery & Source Aggregation Schema.
Defines canonical Pydantic v2 schemas for discovery sessions, provider queries,
normalized dataset candidates, provenance, capabilities, and health states.

CRITICAL BOUNDARY RULE:
- Phase 21 performs discovery and multi-source aggregation ONLY.
- It does NOT calculate match scores, suitability ratings, rankings, or algorithm recommendations.
- Missing metadata fields remain None / UNKNOWN.
- Metadata completeness is a descriptive property (0.0 to 1.0), NOT a suitability score.
"""

from typing import List, Dict, Any, Optional
from enum import Enum
from datetime import datetime, timezone
from pydantic import BaseModel, Field


# -----------------------------------------------------------------------------
# 1. Enums & Status Constants
# -----------------------------------------------------------------------------

class DiscoveryStatus(str, Enum):
    """Aggregate execution status of a discovery session."""
    SUCCESS = "SUCCESS"
    PARTIAL_SUCCESS = "PARTIAL_SUCCESS"
    NO_RESULTS = "NO_RESULTS"
    PROVIDER_UNAVAILABLE = "PROVIDER_UNAVAILABLE"
    AUTH_REQUIRED = "AUTH_REQUIRED"
    RATE_LIMITED = "RATE_LIMITED"
    TIMEOUT = "TIMEOUT"
    INVALID_REQUIREMENTS = "INVALID_REQUIREMENTS"
    FAILED = "FAILED"


class ProviderType(str, Enum):
    """Supported dataset provider types."""
    HUGGINGFACE = "HUGGINGFACE"
    KAGGLE = "KAGGLE"
    OPENML = "OPENML"
    UCI = "UCI"
    CUSTOM = "CUSTOM"


class ProviderStatus(str, Enum):
    """Operational health state of an external dataset provider."""
    AVAILABLE = "AVAILABLE"
    AUTH_REQUIRED = "AUTH_REQUIRED"
    RATE_LIMITED = "RATE_LIMITED"
    UNAVAILABLE = "UNAVAILABLE"
    ERROR = "ERROR"
    NOT_SUPPORTED = "NOT_SUPPORTED"


class CandidateAccessStatus(str, Enum):
    """Access availability of a discovered dataset candidate."""
    AVAILABLE = "AVAILABLE"
    INACCESSIBLE = "INACCESSIBLE"
    GATED = "GATED"
    AUTH_REQUIRED = "AUTH_REQUIRED"
    METADATA_ONLY = "METADATA_ONLY"
    UNKNOWN = "UNKNOWN"


class DuplicateMatchLevel(str, Enum):
    """Deduplication resolution status across providers."""
    EXACT_DUPLICATE = "EXACT_DUPLICATE"
    STRONG_MATCH = "STRONG_MATCH"
    POSSIBLE_DUPLICATE = "POSSIBLE_DUPLICATE"
    DISTINCT = "DISTINCT"
    UNKNOWN = "UNKNOWN"


# -----------------------------------------------------------------------------
# 2. Provider Capabilities & Health
# -----------------------------------------------------------------------------

class DatasetSourceCapabilities(BaseModel):
    """Capabilities declared by a dataset source provider."""
    provider_id: str
    provider_name: str
    provider_type: str
    enabled: bool = True
    authentication_required: bool = False
    supports_search: bool = True
    supports_metadata: bool = True
    supports_pagination: bool = True
    supports_filters: bool = False
    supports_schema_preview: bool = False
    rate_limit_policy: str = "Standard REST rate limits apply"
    supported_modalities: List[str] = Field(default_factory=lambda: ["TABULAR", "TEXT", "IMAGE", "TIME_SERIES", "MULTIMODAL"])
    notes: str = ""


class ProviderHealth(BaseModel):
    """Real-time health check status of a provider."""
    provider_id: str
    status: str = ProviderStatus.AVAILABLE.value
    latency_ms: Optional[float] = None
    last_checked: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    error_message: Optional[str] = None
    authenticated: bool = False


class ProviderError(BaseModel):
    """Normalized error record for provider queries."""
    provider: str
    error_type: str  # TIMEOUT, AUTH_REQUIRED, RATE_LIMIT, NETWORK, INVALID_REQUEST, SERVER_ERROR, NOT_SUPPORTED
    status_code: Optional[int] = None
    message: str
    retryable: bool = False
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    query_id: Optional[str] = None


# -----------------------------------------------------------------------------
# 3. Discovery Queries & Planning
# -----------------------------------------------------------------------------

class DiscoveryQuery(BaseModel):
    """A specific search query generated for a provider."""
    query_id: str
    provider: str
    query_text: str
    query_variant: str = "PROBLEM_CONCEPT"  # PROBLEM_CONCEPT, DOMAIN_TASK, ENTITY_TARGET, FEATURE_CONCEPT, TASK_VARIANT
    generated_from_requirement: str = "domain_task"
    source_fields: List[str] = Field(default_factory=list)
    transformation_reason: str = ""
    filters: Dict[str, Any] = Field(default_factory=dict)
    executed: bool = False
    result_count: int = 0
    execution_duration_ms: Optional[float] = None
    error: Optional[str] = None


class DiscoveryQueryPlan(BaseModel):
    """Overall query plan for a discovery session derived from a DRS."""
    plan_id: str
    requirement_id: str
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    neutral_concepts: List[str] = Field(default_factory=list)
    queries: List[DiscoveryQuery] = Field(default_factory=list)
    max_queries_per_provider: int = 5
    max_results_per_provider: int = 25


# -----------------------------------------------------------------------------
# 4. Normalized Dataset Discovery Candidate
# -----------------------------------------------------------------------------

class DatasetDiscoveryCandidate(BaseModel):
    """
    Canonical normalized dataset candidate record aggregated across sources.
    Contains discovery metadata and provenance for Phase 22 investigation.
    """
    # Identity
    candidate_id: str
    canonical_dataset_id: str
    provider: str
    provider_dataset_id: str
    owner: Optional[str] = None
    name: str
    title: Optional[str] = None

    # Description & Tags
    description: Optional[str] = None
    task_tags: List[str] = Field(default_factory=list)
    domain_tags: List[str] = Field(default_factory=list)
    modality_tags: List[str] = Field(default_factory=list)

    # Location & URLs
    canonical_url: str
    source_url: Optional[str] = None
    repository_url: Optional[str] = None
    access_url: Optional[str] = None

    # Data Characteristics (populated if provided by source; None if unknown)
    format: Optional[str] = None
    file_types: List[str] = Field(default_factory=list)
    size_bytes: Optional[int] = None
    row_count: Optional[int] = None
    column_count: Optional[int] = None
    split_information: Optional[str] = None
    target_hint: Optional[str] = None
    schema_hint: Optional[Dict[str, str]] = None

    # Governance & Licensing
    license: Optional[str] = None
    license_url: Optional[str] = None
    access_type: str = "PUBLIC"  # PUBLIC, GATED, AUTH_REQUIRED, PROPRIETARY, UNKNOWN
    gated: bool = False
    authentication_required: bool = False

    # Temporal Metadata
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    last_modified: Optional[str] = None

    # Provenance
    source_query_id: str
    retrieved_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    provider_record_url: Optional[str] = None
    provider_record_hash: Optional[str] = None
    revision: Optional[str] = None

    # Discovery Context
    matched_query_terms: List[str] = Field(default_factory=list)
    matched_requirement_fields: List[str] = Field(default_factory=list)
    discovery_method: str = "KEYWORD_SEARCH"

    # Status & Completeness
    status: str = CandidateAccessStatus.AVAILABLE.value
    metadata_completeness: float = 0.0  # Descriptive 0.0-1.0 ratio of populated standard fields

    # Raw Source Metadata preserved for Phase 22 verification
    source_metadata: Dict[str, Any] = Field(default_factory=dict)

    # Deduplication & Variant Grouping
    duplicate_status: str = DuplicateMatchLevel.DISTINCT.value
    possible_duplicate_group: Optional[str] = None
    source_variants: List[str] = Field(default_factory=list)


# -----------------------------------------------------------------------------
# 5. Discovery Session & Aggregate Results
# -----------------------------------------------------------------------------

class DiscoverySession(BaseModel):
    """Complete record of a discovery session execution and its aggregated candidates."""
    schema_version: str = "1.0"
    discovery_id: str
    requirement_id: str
    started_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    completed_at: Optional[str] = None
    status: str = DiscoveryStatus.SUCCESS.value
    message: str = ""

    # Execution Coverage
    providers_requested: List[str] = Field(default_factory=list)
    providers_succeeded: List[str] = Field(default_factory=list)
    providers_failed: List[str] = Field(default_factory=list)
    provider_statuses: Dict[str, str] = Field(default_factory=dict)

    # Search Metrics
    query_count: int = 0
    candidate_count: int = 0
    unique_candidate_count: int = 0
    duplicate_count: int = 0

    # Errors & Configuration Snapshot
    errors: List[ProviderError] = Field(default_factory=list)
    configuration_snapshot: Dict[str, Any] = Field(default_factory=dict)

    # Candidates & Queries
    candidates: List[DatasetDiscoveryCandidate] = Field(default_factory=list)
    queries: List[DiscoveryQuery] = Field(default_factory=list)


# -----------------------------------------------------------------------------
# 6. Request & Filter Models
# -----------------------------------------------------------------------------

class DiscoverySearchRequest(BaseModel):
    """Request payload to initiate a dataset discovery session."""
    requirement_id: str
    providers: Optional[List[str]] = None
    max_results_per_provider: int = 25
    max_queries_per_provider: int = 5
    timeout_seconds: float = 15.0
    use_cache: bool = True
