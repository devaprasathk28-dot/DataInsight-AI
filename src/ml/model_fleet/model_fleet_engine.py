"""Phase 34: Master Model Fleet Engine.

Coordinates fleet registration, inventory aggregation, dependency mapping,
shared resource analysis, governance auditing, multidimensional health computation,
risk identification, finding formulation, and snapshot creation.
"""

from typing import Dict, List, Optional, Any
from datetime import datetime, timezone
import uuid

from src.ml.model_fleet.fleet_enums import (
    FleetLifecycleState,
    FleetStatus,
    ModelCriticality,
    OwnershipStatus,
    DependencyType,
    RelationshipStatus,
)
from src.ml.model_fleet.fleet_schemas import (
    BusinessContextRecord,
    FleetEvidenceLink,
    FleetHealthDimensions,
    LifecycleCoverageMatrix,
    ModelAssetRecord,
    ModelDependencyRecord,
    ModelFleetRecord,
    ModelFleetSnapshot,
    OwnershipRecord,
    PortfolioGovernanceFinding,
    PortfolioGovernancePolicy,
    PortfolioRiskRecord,
    SharedResourceRecord,
)
from src.ml.model_fleet.fleet_registry import FleetRegistryEngine
from src.ml.model_fleet.model_inventory import ModelInventoryEngine
from src.ml.model_fleet.ownership_engine import OwnershipEngine
from src.ml.model_fleet.business_context import BusinessContextEngine
from src.ml.model_fleet.lifecycle_aggregation import LifecycleAggregationEngine
from src.ml.model_fleet.dependency_graph import DependencyGraphEngine
from src.ml.model_fleet.shared_resources import SharedResourceEngine
from src.ml.model_fleet.governance_coverage import GovernanceCoverageEngine
from src.ml.model_fleet.fleet_health import FleetHealthEngine
from src.ml.model_fleet.fleet_risk import FleetRiskEngine
from src.ml.model_fleet.portfolio_finding import PortfolioFindingEngine
from src.ml.model_fleet.evidence_engine import EvidenceEngine
from src.ml.model_fleet.snapshot import SnapshotEngine, ProvenanceEngine
from src.ml.model_fleet.fleet_store import FleetStore


class ModelFleetEngine:
    """Master orchestrator for Model Fleet & Portfolio Intelligence."""

    def __init__(self, store: Optional[FleetStore] = None):
        self.store = store or FleetStore()

    def create_fleet(
        self,
        fleet_name: str,
        description: Optional[str] = None,
        fleet_id: Optional[str] = None,
        policy: Optional[PortfolioGovernancePolicy] = None,
    ) -> ModelFleetRecord:
        """Creates and persists a new model fleet."""
        fleet = FleetRegistryEngine.create_fleet(
            fleet_name=fleet_name,
            description=description,
            fleet_id=fleet_id,
            policy=policy,
        )
        # Compute initial health & snapshot
        fleet = self.evaluate_and_refresh_fleet(fleet)
        self.store.save_fleet(fleet)
        return fleet

    def add_model_to_fleet(
        self,
        fleet_id: str,
        model_id: str,
        model_name: str,
        model_version: str = "1.0.0",
        algorithm_id: Optional[str] = None,
        artifact_hash: Optional[str] = None,
        dataset_id: Optional[str] = None,
        feature_schema_id: Optional[str] = None,
        environment: str = "PRODUCTION",
        owners: Optional[List[OwnershipRecord]] = None,
        business_context: Optional[BusinessContextRecord] = None,
        lifecycle_state: FleetLifecycleState = FleetLifecycleState.REGISTERED,
        criticality_state: ModelCriticality = ModelCriticality.UNKNOWN,
        approval_reference: Optional[str] = None,
        monitoring_reference: Optional[str] = None,
        change_reference: Optional[str] = None,
        validation_reference: Optional[str] = None,
    ) -> ModelFleetRecord:
        """Adds a model asset to a fleet and re-evaluates fleet intelligence."""
        fleet = self.store.get_fleet(fleet_id)
        if not fleet:
            raise ValueError(f"Fleet '{fleet_id}' not found.")

        # Remove existing model with same ID if present
        fleet.models = [m for m in fleet.models if m.model_id != model_id]

        model = ModelInventoryEngine.register_model_asset(
            model_id=model_id,
            model_name=model_name,
            model_version=model_version,
            fleet_id=fleet_id,
            algorithm_id=algorithm_id,
            artifact_hash=artifact_hash,
            dataset_id=dataset_id,
            feature_schema_id=feature_schema_id,
            environment=environment,
            owners=owners,
            business_context=business_context,
            lifecycle_state=lifecycle_state,
            criticality_state=criticality_state,
            approval_reference=approval_reference,
            monitoring_reference=monitoring_reference,
            change_reference=change_reference,
            validation_reference=validation_reference,
        )
        fleet.models.append(model)

        # Update fleet metadata sets
        if business_context and business_context.business_domain:
            if business_context.business_domain not in fleet.business_domains:
                fleet.business_domains.append(business_context.business_domain)
        if business_context and business_context.product:
            if business_context.product not in fleet.products:
                fleet.products.append(business_context.product)
        if environment not in fleet.environments:
            fleet.environments.append(environment)

        for o in model.owners:
            if not any(fo.owner_id == o.owner_id and fo.role == o.role for fo in fleet.owners):
                fleet.owners.append(o)

        fleet = self.evaluate_and_refresh_fleet(fleet)
        self.store.save_fleet(fleet)
        return fleet

    def add_dependency(
        self,
        fleet_id: str,
        source_model_id: str,
        target_asset_id: str,
        target_asset_name: str,
        dependency_type: DependencyType,
        relationship_status: RelationshipStatus = RelationshipStatus.POSSIBLE,
        evidence_source: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> ModelFleetRecord:
        """Adds an explicit dependency relationship to the fleet."""
        fleet = self.store.get_fleet(fleet_id)
        if not fleet:
            raise ValueError(f"Fleet '{fleet_id}' not found.")

        dep = DependencyGraphEngine.create_dependency(
            source_model_id=source_model_id,
            target_asset_id=target_asset_id,
            target_asset_name=target_asset_name,
            dependency_type=dependency_type,
            relationship_status=relationship_status,
            evidence_source=evidence_source,
            notes=notes,
        )
        fleet.dependencies.append(dep)

        fleet = self.evaluate_and_refresh_fleet(fleet)
        self.store.save_fleet(fleet)
        return fleet

    def evaluate_and_refresh_fleet(self, fleet: ModelFleetRecord) -> ModelFleetRecord:
        """Re-evaluates all cross-model intelligence without mutating external states."""
        # 1. Governance coverage
        coverage_matrices = [
            GovernanceCoverageEngine.audit_model_governance(m, fleet.policy)
            for m in fleet.models
        ]
        fleet.coverage_matrices = coverage_matrices

        # 2. Shared resources
        shared_resources = SharedResourceEngine.identify_shared_resources(fleet.dependencies)
        fleet.shared_resources = shared_resources

        # 3. Fleet Health
        fleet.health_dimensions = FleetHealthEngine.evaluate_fleet_health(
            fleet_id=fleet.fleet_id,
            models=fleet.models,
            dependencies=fleet.dependencies,
            coverage_matrices=coverage_matrices,
        )

        # 4. Fleet Risks
        fleet.fleet_risks = FleetRiskEngine.identify_fleet_risks(
            fleet_id=fleet.fleet_id,
            models=fleet.models,
            shared_resources=shared_resources,
            coverage_matrices=coverage_matrices,
        )

        # 5. Portfolio Findings
        fleet.fleet_findings = PortfolioFindingEngine.generate_findings(
            fleet_id=fleet.fleet_id,
            models=fleet.models,
            shared_resources=shared_resources,
            coverage_matrices=coverage_matrices,
        )

        # 6. Snapshot & Provenance
        fleet.updated_at = datetime.now(timezone.utc).isoformat()
        snapshot = SnapshotEngine.create_snapshot(fleet)
        fleet.snapshot = snapshot

        return fleet
