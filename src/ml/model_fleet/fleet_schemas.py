"""Phase 34: Model Fleet & Portfolio Intelligence Schemas.

Pydantic v2 schemas defining fleet entities, model asset inventory,
ownership, dependencies, shared resources, governance coverage,
multidimensional fleet health, portfolio risks, findings, policies,
snapshots, and lineage.
"""

from typing import Dict, List, Optional, Any
from datetime import datetime, timezone
import uuid
from pydantic import BaseModel, Field

from src.ml.model_fleet.fleet_enums import (
    FleetStatus,
    FleetLifecycleState,
    OwnershipStatus,
    OwnershipRole,
    ModelCriticality,
    DependencyType,
    RelationshipStatus,
    DependencyImpactStatus,
    ModelInventoryHealth,
    LifecycleHealth,
    GovernanceHealth,
    CoverageStatus,
    EvidenceHealth,
    LayerCoverageStatus,
    PortfolioRiskCategory,
    FindingType,
    FindingSeverity,
    ReviewActionType,
)


class OwnershipRecord(BaseModel):
    """Ownership assignment for a specific role with evidence backing."""
    role: OwnershipRole
    owner_id: str
    owner_name: str
    team: Optional[str] = None
    status: OwnershipStatus = OwnershipStatus.UNVERIFIED
    evidence_source: Optional[str] = None
    notes: Optional[str] = None


class BusinessContextRecord(BaseModel):
    """Business, product, operational, and impact context for a model."""
    business_domain: Optional[str] = None
    product: Optional[str] = None
    service: Optional[str] = None
    application: Optional[str] = None
    workflow: Optional[str] = None
    business_process: Optional[str] = None
    customer_process: Optional[str] = None
    internal_process: Optional[str] = None
    business_impact: Optional[str] = None
    status: OwnershipStatus = OwnershipStatus.UNKNOWN
    evidence_source: Optional[str] = None



class ModelAssetRecord(BaseModel):
    """Explicit asset record for a single model in the fleet inventory."""
    model_id: str
    model_name: str
    model_version: str = "1.0.0"
    fleet_id: Optional[str] = None

    # Algorithm & Artifact Specs
    algorithm_id: Optional[str] = None
    algorithm_version: Optional[str] = None
    artifact_id: Optional[str] = None
    artifact_hash: Optional[str] = None

    # Dataset & Preprocessing
    dataset_id: Optional[str] = None
    dataset_version: Optional[str] = None
    feature_schema_id: Optional[str] = None
    preprocessing_version: Optional[str] = None

    # Deployment & Environment
    environment: Optional[str] = "PRODUCTION"
    deployment_context: Optional[str] = None

    # Ownership & Business Context
    owners: List[OwnershipRecord] = Field(default_factory=list)
    business_context: Optional[BusinessContextRecord] = None

    # States
    lifecycle_state: FleetLifecycleState = FleetLifecycleState.REGISTERED
    criticality_state: ModelCriticality = ModelCriticality.UNKNOWN
    is_orphaned: bool = False
    is_stale: bool = False

    # Upstream References
    approval_reference: Optional[str] = None
    monitoring_reference: Optional[str] = None
    change_reference: Optional[str] = None
    validation_reference: Optional[str] = None

    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ModelDependencyRecord(BaseModel):
    """Explicit dependency link between a model and another asset or system."""
    dependency_id: str = Field(default_factory=lambda: f"dep-{uuid.uuid4().hex[:8]}")
    source_model_id: str
    target_asset_id: str
    target_asset_name: str
    dependency_type: DependencyType
    relationship_status: RelationshipStatus = RelationshipStatus.POSSIBLE
    evidence_source: Optional[str] = None
    notes: Optional[str] = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class SharedResourceRecord(BaseModel):
    """Aggregated representation of a shared dataset, feature pipeline, or infrastructure."""
    resource_id: str
    resource_name: str
    resource_type: str  # e.g., "DATASET", "FEATURE_PIPELINE", "INFRASTRUCTURE", "SERVICE"
    dependent_model_ids: List[str] = Field(default_factory=list)
    concentration_severity: FindingSeverity = FindingSeverity.LOW
    has_reported_issue: bool = False
    impact_status: DependencyImpactStatus = DependencyImpactStatus.UNAFFECTED
    notes: Optional[str] = None


class LifecycleCoverageMatrix(BaseModel):
    """Audit of upstream lifecycle layer artifact availability for a model."""
    model_id: str
    capability_layer: LayerCoverageStatus = LayerCoverageStatus.UNKNOWN
    compatibility_layer: LayerCoverageStatus = LayerCoverageStatus.UNKNOWN
    suitability_layer: LayerCoverageStatus = LayerCoverageStatus.UNKNOWN
    empirical_evaluation_layer: LayerCoverageStatus = LayerCoverageStatus.UNKNOWN
    evidence_synthesis_layer: LayerCoverageStatus = LayerCoverageStatus.UNKNOWN
    approval_layer: LayerCoverageStatus = LayerCoverageStatus.UNKNOWN
    monitoring_layer: LayerCoverageStatus = LayerCoverageStatus.UNKNOWN
    change_governance_layer: LayerCoverageStatus = LayerCoverageStatus.UNKNOWN
    change_validation_layer: LayerCoverageStatus = LayerCoverageStatus.UNKNOWN
    has_governance_gaps: bool = False
    missing_layers: List[str] = Field(default_factory=list)


class FleetHealthDimensions(BaseModel):
    """Transparent, multidimensional fleet health breakdown without opaque scoring."""
    fleet_id: str
    total_models: int = 0
    deployed_models: int = 0
    inventory_health: ModelInventoryHealth = ModelInventoryHealth.REGISTERED
    lifecycle_health: LifecycleHealth = LifecycleHealth.CURRENT
    governance_health: GovernanceHealth = GovernanceHealth.COMPLETE
    monitoring_coverage: CoverageStatus = CoverageStatus.COVERED
    ownership_coverage: CoverageStatus = CoverageStatus.COMPLETE
    dependency_coverage: CoverageStatus = CoverageStatus.COMPLETE
    evidence_health: EvidenceHealth = EvidenceHealth.SUFFICIENT
    models_with_gaps: int = 0
    models_with_active_incidents: int = 0
    models_with_unknown_ownership: int = 0
    evaluated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class PortfolioRiskRecord(BaseModel):
    """Discrete, unweighted portfolio risk observation."""
    risk_id: str = Field(default_factory=lambda: f"risk-{uuid.uuid4().hex[:8]}")
    fleet_id: str
    risk_category: PortfolioRiskCategory
    severity: FindingSeverity = FindingSeverity.LOW
    affected_model_ids: List[str] = Field(default_factory=list)
    scope: str = "FLEET"
    claim: str
    evidence_source: Optional[str] = None
    has_conflicts: bool = False
    has_unknowns: bool = False
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class CrossModelIncidentRecord(BaseModel):
    """Representation of incidents across models with temporal/dependency correlation."""
    incident_id: str = Field(default_factory=lambda: f"inc-{uuid.uuid4().hex[:8]}")
    fleet_id: str
    affected_model_ids: List[str] = Field(default_factory=list)
    shared_resource_ids: List[str] = Field(default_factory=list)
    title: str
    description: str
    is_temporally_correlated: bool = False
    is_shared_dependency_correlated: bool = False
    cause_confirmed: bool = False  # Strict rule: correlation != causation
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class PortfolioGovernanceFinding(BaseModel):
    """Actionable portfolio finding with clear evidence, unknowns, and review action."""
    finding_id: str = Field(default_factory=lambda: f"fnd-{uuid.uuid4().hex[:8]}")
    fleet_id: str
    model_id: Optional[str] = None
    finding_type: FindingType
    severity: FindingSeverity
    claim: str
    evidence: str
    unknowns: Optional[str] = None
    conflicts: Optional[str] = None
    affected_dependencies: List[str] = Field(default_factory=list)
    recommended_review_action: ReviewActionType = ReviewActionType.REVIEW_REQUIRED
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    snapshot_id: Optional[str] = None


class PortfolioGovernancePolicy(BaseModel):
    """Explicit policy configuration defining required portfolio governance standards."""
    policy_id: str = Field(default_factory=lambda: f"pol-{uuid.uuid4().hex[:8]}")
    policy_name: str = "Standard Enterprise Fleet Policy"
    version: str = "1.0.0"
    require_owner: bool = True
    require_monitoring: bool = True
    require_approval: bool = True
    require_validation: bool = True
    require_security_review: bool = True
    require_documentation: bool = True
    require_dependency_inventory: bool = True
    require_incident_process: bool = True
    require_rollback_plan: bool = True


class FleetEvidenceLink(BaseModel):
    """Traceable evidence link supporting a fleet finding or relationship."""
    evidence_id: str = Field(default_factory=lambda: f"evi-{uuid.uuid4().hex[:8]}")
    fleet_id: str
    target_entity_type: str  # "MODEL", "DEPENDENCY", "RISK", "FINDING", "INCIDENT"
    target_entity_id: str
    source_phase: str  # e.g. "P28", "P30", "P31", "P32", "P33"
    measurement_claim: str
    observed_data: Optional[Dict[str, Any]] = None
    strength: str = "CORROBORATED"
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class FleetLineageRecord(BaseModel):
    """End-to-end lineage mapping across upstream phases into the fleet."""
    lineage_id: str = Field(default_factory=lambda: f"lin-{uuid.uuid4().hex[:8]}")
    fleet_id: str
    model_id: str
    p25_capability_ref: Optional[str] = None
    p28_experiment_ref: Optional[str] = None
    p29_synthesis_ref: Optional[str] = None
    p30_approval_ref: Optional[str] = None
    p31_monitoring_ref: Optional[str] = None
    p32_change_ref: Optional[str] = None
    p33_validation_ref: Optional[str] = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ModelFleetSnapshot(BaseModel):
    """Immutable, cryptographically verifiable snapshot of an entire Model Fleet."""
    snapshot_id: str = Field(default_factory=lambda: f"fltsnap-{uuid.uuid4().hex[:8]}")
    fleet_id: str
    digest_sha256: str
    policy_version: str = "1.0.0"
    software_version: str = "3.14.0"
    schema_version: str = "p34.v1"
    serialized_payload: str
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class FleetProvenanceRecord(BaseModel):
    """Audit provenance record for fleet snapshots and governance events."""
    provenance_id: str = Field(default_factory=lambda: f"prov-{uuid.uuid4().hex[:8]}")
    fleet_id: str
    snapshot_id: str
    digest_sha256: str
    initiator: str = "SYSTEM_GOVERNANCE"
    reason: str = "Fleet state snapshot computation"
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ModelFleetRecord(BaseModel):
    """Canonical Model Fleet entity managing portfolio inventory, risks, and findings."""
    fleet_id: str = Field(default_factory=lambda: f"fleet-{uuid.uuid4().hex[:8]}")
    fleet_name: str
    description: Optional[str] = None
    status: FleetStatus = FleetStatus.ACTIVE

    models: List[ModelAssetRecord] = Field(default_factory=list)
    owners: List[OwnershipRecord] = Field(default_factory=list)
    business_domains: List[str] = Field(default_factory=list)
    products: List[str] = Field(default_factory=list)
    environments: List[str] = Field(default_factory=list)

    dependencies: List[ModelDependencyRecord] = Field(default_factory=list)
    shared_resources: List[SharedResourceRecord] = Field(default_factory=list)

    fleet_findings: List[PortfolioGovernanceFinding] = Field(default_factory=list)
    fleet_risks: List[PortfolioRiskRecord] = Field(default_factory=list)
    fleet_incidents: List[CrossModelIncidentRecord] = Field(default_factory=list)

    health_dimensions: Optional[FleetHealthDimensions] = None
    policy: Optional[PortfolioGovernancePolicy] = None
    coverage_matrices: List[LifecycleCoverageMatrix] = Field(default_factory=list)
    evidence_links: List[FleetEvidenceLink] = Field(default_factory=list)
    lineage_records: List[FleetLineageRecord] = Field(default_factory=list)
    snapshot: Optional[ModelFleetSnapshot] = None

    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
