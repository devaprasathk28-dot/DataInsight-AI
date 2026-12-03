"""
Phase 22: Dataset Verification & Evidence Schemas.
Defines canonical Pydantic v2 data models for factual dataset verification,
first-class evidence tracking, conflict detection, and auditable verification records.

CRITICAL BOUNDARY RULE:
- Phase 22 verifies factual claims and evidence ONLY.
- It does NOT calculate match scores, suitability scores, rankings, or algorithm recommendations.
- Missing evidence remains UNKNOWN.
- Public access != license permission.
- Historical data != time-series modality.
- Conflicting evidence remains CONFLICTING (never silently overwritten).
"""

from typing import List, Dict, Any, Optional
from enum import Enum
from datetime import datetime, timezone
from pydantic import BaseModel, Field


# -----------------------------------------------------------------------------
# 1. Enums & Status Constants
# -----------------------------------------------------------------------------

class VerificationStatus(str, Enum):
    """Aggregate factual verification status of a dataset candidate."""
    NOT_VERIFIED = "NOT_VERIFIED"
    PARTIALLY_VERIFIED = "PARTIALLY_VERIFIED"
    VERIFIED = "VERIFIED"
    VERIFICATION_BLOCKED = "VERIFICATION_BLOCKED"
    CONFLICTING_EVIDENCE = "CONFLICTING_EVIDENCE"
    SOURCE_UNAVAILABLE = "SOURCE_UNAVAILABLE"


class EvidenceStrength(str, Enum):
    """Factual strength and reliability of an evidence item."""
    DIRECT = "DIRECT"              # The source explicitly provides and confirms the claim
    CORROBORATED = "CORROBORATED"  # Multiple independent sources agree
    INDIRECT = "INDIRECT"          # Supported by contextual metadata but not explicitly declared
    UNVERIFIED = "UNVERIFIED"      # No reliable supporting evidence obtained
    CONFLICTING = "CONFLICTING"    # Reliable sources disagree on the observed value


class EvidenceMethod(str, Enum):
    """Method used to gather a piece of verification evidence."""
    PROVIDER_METADATA = "PROVIDER_METADATA"
    PROVIDER_API = "PROVIDER_API"
    SOURCE_PAGE = "SOURCE_PAGE"
    DOCUMENTATION = "DOCUMENTATION"
    SCHEMA_INSPECTION = "SCHEMA_INSPECTION"
    FILE_METADATA = "FILE_METADATA"
    CHECKSUM = "CHECKSUM"
    HTTP_HEAD = "HTTP_HEAD"
    HTTP_GET = "HTTP_GET"
    REPOSITORY_METADATA = "REPOSITORY_METADATA"
    CATALOG_METADATA = "CATALOG_METADATA"
    OFFLINE_FIXTURE = "OFFLINE_FIXTURE"


class ClaimType(str, Enum):
    """Types of verifiable dataset factual claims."""
    IDENTITY = "IDENTITY"
    ACCESSIBILITY = "ACCESSIBILITY"
    LICENSE = "LICENSE"
    PROVENANCE = "PROVENANCE"
    VERSION = "VERSION"
    FRESHNESS = "FRESHNESS"
    FORMAT = "FORMAT"
    SIZE = "SIZE"
    SCHEMA = "SCHEMA"
    TARGET = "TARGET"
    MODALITY = "MODALITY"
    TEMPORAL = "TEMPORAL"
    SPATIAL = "SPATIAL"
    DOCUMENTATION = "DOCUMENTATION"


class AccessVerificationState(str, Enum):
    """Observable accessibility state of the candidate dataset."""
    PUBLIC = "PUBLIC"
    AUTH_REQUIRED = "AUTH_REQUIRED"
    NOT_FOUND = "NOT_FOUND"
    RATE_LIMITED = "RATE_LIMITED"
    SERVER_ERROR = "SERVER_ERROR"
    BLOCKED = "BLOCKED"
    UNAVAILABLE = "UNAVAILABLE"
    UNKNOWN = "UNKNOWN"


class ConflictSeverity(str, Enum):
    """Severity of a detected conflict between evidence sources."""
    CRITICAL = "CRITICAL"    # e.g., license or format contradiction
    MAJOR = "MAJOR"          # e.g., row count or modality divergence
    MINOR = "MINOR"          # e.g., slightly different timestamp or tag casing
    INFORMATIONAL = "INFORMATIONAL"


class ConflictResolution(str, Enum):
    """Resolution status of an evidence conflict."""
    UNRESOLVED = "UNRESOLVED"
    RESOLVED_BY_RULE = "RESOLVED_BY_RULE"
    MANUALLY_OVERRIDDEN = "MANUALLY_OVERRIDDEN"


# -----------------------------------------------------------------------------
# 2. First-Class Evidence Item Model
# -----------------------------------------------------------------------------

class EvidenceItem(BaseModel):
    """
    First-class, auditable record of an observed fact or claim about a dataset.
    """
    evidence_id: str
    candidate_id: str
    verification_id: str

    claim_type: str  # ClaimType enum string
    claim_key: str   # Specific attribute: license, row_count, format, target_variable, etc.

    observed_value: Any = None
    normalized_value: Any = None

    source_provider: str
    source_url: Optional[str] = None

    evidence_method: str  # EvidenceMethod enum string
    evidence_strength: str  # EvidenceStrength enum string

    retrieved_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    provider_revision: Optional[str] = None
    content_hash: Optional[str] = None

    supports_claim: bool = True
    confidence: float = 1.0  # Claim-specific evidence confidence (0.0 to 1.0)
    notes: Optional[str] = None


# -----------------------------------------------------------------------------
# 3. Conflict Record Model
# -----------------------------------------------------------------------------

class ConflictRecord(BaseModel):
    """
    Record of contradictory facts observed across multiple sources or methods.
    Conflicts remain visible and are NEVER silently resolved or hidden.
    """
    conflict_id: str
    verification_id: str
    candidate_id: str
    claim_type: str
    field_name: str

    source_a: str
    value_a: Any
    evidence_id_a: Optional[str] = None

    source_b: str
    value_b: Any
    evidence_id_b: Optional[str] = None

    severity: str = ConflictSeverity.MAJOR.value
    resolution_status: str = ConflictResolution.UNRESOLVED.value
    resolution_notes: Optional[str] = None
    detected_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


# -----------------------------------------------------------------------------
# 4. Detailed Claim Verification Sub-Records
# -----------------------------------------------------------------------------

class IdentityEvidence(BaseModel):
    status: str = "UNVERIFIED"
    provider: str
    provider_dataset_id: str
    canonical_dataset_id: Optional[str] = None
    canonical_url: str
    name_matched: bool = False
    owner_matched: bool = False
    evidence_strength: str = EvidenceStrength.UNVERIFIED.value
    evidence_ids: List[str] = Field(default_factory=list)

    @property
    def identity_status(self) -> str:
        return self.status

    @property
    def dataset_title(self) -> str:
        return self.provider_dataset_id

    @property
    def source_url(self) -> str:
        return self.canonical_url


class AccessibilityEvidence(BaseModel):
    status: str = AccessVerificationState.UNKNOWN.value
    canonical_url_reachable: Optional[bool] = None
    http_status_code: Optional[int] = None
    final_url: Optional[str] = None
    access_type: str = "UNKNOWN"
    authentication_required: bool = False
    download_link_available: bool = False
    checked_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    evidence_strength: str = EvidenceStrength.UNVERIFIED.value
    evidence_ids: List[str] = Field(default_factory=list)
    failure_reason: Optional[str] = None

    @property
    def access_state(self) -> str:
        return self.status

    @property
    def http_status(self) -> Optional[int]:
        return self.http_status_code


class LicenseEvidence(BaseModel):
    status: str = "UNVERIFIED"
    raw_license_text: Optional[str] = None
    normalized_license: Optional[str] = None
    license_url: Optional[str] = None
    commercial_use_allowed: Optional[bool] = None  # None if unknown; never inferred without direct license text
    is_public_domain_or_open: Optional[bool] = None
    evidence_strength: str = EvidenceStrength.UNVERIFIED.value
    evidence_ids: List[str] = Field(default_factory=list)
    notes: Optional[str] = None

    @property
    def license_status(self) -> str:
        return self.status

    @property
    def commercial_use_permitted(self) -> Optional[bool]:
        return self.commercial_use_allowed

    @property
    def license_source(self) -> str:
        return "PROVIDER_METADATA"


class ProvenanceEvidence(BaseModel):
    status: str = "UNVERIFIED"
    owner: Optional[str] = None
    author: Optional[str] = None
    organization: Optional[str] = None
    citation: Optional[str] = None
    original_source_url: Optional[str] = None
    repository_url: Optional[str] = None
    evidence_strength: str = EvidenceStrength.UNVERIFIED.value
    evidence_ids: List[str] = Field(default_factory=list)

    @property
    def provenance_status(self) -> str:
        return self.status

    @property
    def author_or_owner(self) -> Optional[str]:
        return self.owner or self.author


class VersionFreshnessEvidence(BaseModel):
    status: str = "UNVERIFIED"
    version_tag: Optional[str] = None
    revision_hash: Optional[str] = None
    created_at: Optional[str] = None
    last_modified: Optional[str] = None
    published_at: Optional[str] = None
    evidence_strength: str = EvidenceStrength.UNVERIFIED.value
    evidence_ids: List[str] = Field(default_factory=list)

    @property
    def dataset_version(self) -> str:
        return self.version_tag or "UNKNOWN"


class FormatSizeEvidence(BaseModel):
    status: str = "UNVERIFIED"
    declared_format: Optional[str] = None
    observed_format: Optional[str] = None
    declared_size_bytes: Optional[int] = None
    observed_size_bytes: Optional[int] = None
    row_count: Optional[int] = None
    column_count: Optional[int] = None
    file_count: Optional[int] = None
    size_basis: str = "DECLARED"  # DECLARED, OBSERVED, ESTIMATED, UNKNOWN
    has_missing_values: Optional[bool] = None
    missing_value_percentage: Optional[float] = None
    evidence_strength: str = EvidenceStrength.UNVERIFIED.value
    evidence_ids: List[str] = Field(default_factory=list)

    @property
    def declared_row_count(self) -> Optional[int]:
        return self.row_count

    @property
    def declared_column_count(self) -> Optional[int]:
        return self.column_count

    @property
    def file_types(self) -> List[str]:
        return [self.declared_format.lower()] if self.declared_format else []


class SchemaColumnItem(BaseModel):
    name: str
    data_type: str = "UNKNOWN"
    nullable: Optional[bool] = None
    unique_count: Optional[int] = None
    is_target_candidate: bool = False
    evidence_source: Optional[str] = None


class SchemaEvidence(BaseModel):
    status: str = "UNVERIFIED"  # VERIFIED, PARTIAL, UNAVAILABLE, CONFLICTING
    columns: List[SchemaColumnItem] = Field(default_factory=list)
    column_count_observed: Optional[int] = None
    schema_source_type: Optional[str] = None  # PROVIDER_API, DATASET_VIEWER, DOCUMENTATION, FILE_HEADER, UNKNOWN
    evidence_strength: str = EvidenceStrength.UNVERIFIED.value
    evidence_ids: List[str] = Field(default_factory=list)

    @property
    def schema_status(self) -> str:
        return self.status

    @property
    def column_count(self) -> int:
        return self.column_count_observed if self.column_count_observed is not None else len(self.columns)


class TargetEvidence(BaseModel):
    status: str = "UNVERIFIED"  # VERIFIED, UNVERIFIED, CONFLICTING
    target_name: Optional[str] = None
    target_type: Optional[str] = None
    target_role_confirmed: bool = False
    declaration_source: Optional[str] = None  # e.g., DOCUMENTATION, PROVIDER_TASK_METADATA, NONE
    evidence_strength: str = EvidenceStrength.UNVERIFIED.value
    evidence_ids: List[str] = Field(default_factory=list)

    @property
    def confirmed_target_column(self) -> Optional[str]:
        return self.target_name if self.target_role_confirmed else None

    @property
    def target_column_name(self) -> Optional[str]:
        return self.target_name

    @property
    def target_status(self) -> str:
        return self.status


class ModalityEvidence(BaseModel):
    status: str = "UNVERIFIED"
    declared_modality: Optional[str] = None
    observed_modality: Optional[str] = None
    is_multimodal: bool = False
    modality_components: List[str] = Field(default_factory=list)
    evidence_strength: str = EvidenceStrength.UNVERIFIED.value
    evidence_ids: List[str] = Field(default_factory=list)

    @property
    def primary_modality(self) -> Optional[str]:
        return self.observed_modality

    @property
    def modality_status(self) -> str:
        return self.status


class TemporalEvidence(BaseModel):
    status: str = "UNVERIFIED"
    has_temporal_component: bool = False
    timestamp_columns: List[str] = Field(default_factory=list)
    time_column: Optional[str] = None
    sampling_frequency: Optional[str] = None
    time_ordered: Optional[bool] = None
    time_order_verified: Optional[bool] = None
    timezone: Optional[str] = None
    min_timestamp: Optional[str] = None
    max_timestamp: Optional[str] = None
    evidence_strength: str = EvidenceStrength.UNVERIFIED.value
    evidence_ids: List[str] = Field(default_factory=list)

    @property
    def temporal_status(self) -> str:
        return self.status


class SpatialEvidence(BaseModel):
    status: str = "UNVERIFIED"
    has_spatial_component: bool = False
    coordinate_columns: List[str] = Field(default_factory=list)
    spatial_level: Optional[str] = None
    geographic_granularity: Optional[str] = None
    coordinate_system: Optional[str] = None
    crs_verified: Optional[bool] = None
    geometry_column: Optional[str] = None
    spatial_column: Optional[str] = None
    evidence_strength: str = EvidenceStrength.UNVERIFIED.value
    evidence_ids: List[str] = Field(default_factory=list)

    @property
    def spatial_status(self) -> str:
        return self.status

    @property
    def spatial_columns(self) -> List[str]:
        return self.coordinate_columns


class DocumentationEvidence(BaseModel):
    status: str = "UNVERIFIED"
    documentation_available: bool = False
    documentation_url: Optional[str] = None
    readme_present: bool = False
    data_dictionary_present: bool = False
    citation_present: bool = False
    excerpt_bounded: Optional[str] = None  # strictly bounded summary excerpt
    evidence_strength: str = EvidenceStrength.UNVERIFIED.value
    evidence_ids: List[str] = Field(default_factory=list)

    @property
    def doc_status(self) -> str:
        return self.status

    @property
    def bounded_excerpt(self) -> str:
        return self.excerpt_bounded or ""


# -----------------------------------------------------------------------------
# 5. Canonical Dataset Verification Record
# -----------------------------------------------------------------------------

class DatasetVerificationRecord(BaseModel):
    """
    Canonical, versioned, auditable record of verified dataset facts and evidence.
    Represents Phase 22 artifact: DatasetVerificationRecord v1.0.
    """
    schema_version: str = "1.0"
    verification_id: str
    candidate_id: str
    discovery_id: str
    version_index: int = 1  # Increments upon refresh

    verification_status: str = VerificationStatus.NOT_VERIFIED.value
    verification_summary: str = ""

    # Factual Evidence Domains
    identity: Optional[IdentityEvidence] = None
    accessibility: Optional[AccessibilityEvidence] = None
    license: Optional[LicenseEvidence] = None
    provenance: Optional[ProvenanceEvidence] = None
    version_freshness: Optional[VersionFreshnessEvidence] = None
    format_size: Optional[FormatSizeEvidence] = None
    schema_evidence: Optional[SchemaEvidence] = None
    target_evidence: Optional[TargetEvidence] = None
    modality_evidence: Optional[ModalityEvidence] = None
    temporal_evidence: Optional[TemporalEvidence] = None
    spatial_evidence: Optional[SpatialEvidence] = None
    documentation_evidence: Optional[DocumentationEvidence] = None

    # Supporting Evidence & Diagnostics
    evidence_items: List[EvidenceItem] = Field(default_factory=list)
    conflicts: List[ConflictRecord] = Field(default_factory=list)
    unresolved_questions: List[str] = Field(default_factory=list)

    # Verification Metadata & Provenance Chain
    verified_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    verification_methods: List[str] = Field(default_factory=list)
    provenance_chain: Dict[str, Any] = Field(default_factory=dict)
    sanitized_metadata_snapshot: Dict[str, Any] = Field(default_factory=dict)

    @property
    def verification_schema_version(self) -> str:
        return self.schema_version

    @property
    def canonical_dataset_id(self) -> str:
        if self.provenance_chain and self.provenance_chain.get("canonical_dataset_id"):
            return self.provenance_chain["canonical_dataset_id"]
        if self.identity and getattr(self.identity, "canonical_dataset_id", None):
            return self.identity.canonical_dataset_id
        return self.identity.canonical_url if (self.identity and hasattr(self.identity, "canonical_url")) else ""

    @property
    def provider(self) -> str:
        return self.identity.provider if self.identity else ""

    @property
    def provider_dataset_id(self) -> str:
        return self.identity.provider_dataset_id if self.identity else ""

    @property
    def license_info(self) -> Optional[LicenseEvidence]:
        return self.license

    @property
    def schema_info(self) -> Optional[SchemaEvidence]:
        return self.schema_evidence

    @property
    def target_info(self) -> Optional[TargetEvidence]:
        return self.target_evidence

    @property
    def modality_info(self) -> Optional[ModalityEvidence]:
        return self.modality_evidence

    @property
    def temporal_info(self) -> Optional[TemporalEvidence]:
        return self.temporal_evidence

    @property
    def spatial_info(self) -> Optional[SpatialEvidence]:
        return self.spatial_evidence

    @property
    def documentation(self) -> Optional[DocumentationEvidence]:
        return self.documentation_evidence

    @property
    def freshness(self) -> Optional[VersionFreshnessEvidence]:
        return self.version_freshness


# -----------------------------------------------------------------------------
# 6. Verification Request & Scope Models
# -----------------------------------------------------------------------------

class VerificationScope(str, Enum):
    """Configurable scope categories for verification execution."""
    ALL = "ALL"
    IDENTITY = "IDENTITY"
    ACCESSIBILITY = "ACCESSIBILITY"
    LICENSE = "LICENSE"
    PROVENANCE = "PROVENANCE"
    FORMAT_SIZE = "FORMAT_SIZE"
    SCHEMA = "SCHEMA"
    TARGET = "TARGET"
    MODALITY = "MODALITY"
    TEMPORAL = "TEMPORAL"
    DOCUMENTATION = "DOCUMENTATION"


class DatasetVerificationRequest(BaseModel):
    """Request payload to initiate verification of a candidate dataset."""
    candidate_id: str
    verification_scope: Optional[List[str]] = None  # None implies ALL supported
    offline_mode: bool = False
    timeout_seconds: float = 10.0
    use_cache: bool = True
    allow_bounded_network: bool = True


class ProviderCapabilityDeclaration(BaseModel):
    """Declaration of verification operations supported by a specific provider adapter."""
    provider: str
    live_verification_supported: bool
    capabilities: Dict[str, bool] = Field(default_factory=dict)
    notes: Optional[str] = None
