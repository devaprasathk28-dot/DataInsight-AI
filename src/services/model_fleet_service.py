"""Phase 34: Model Fleet Service.

Coordinates high-level application workflows for fleet management, model inventory,
dependency mapping, governance coverage auditing, and portfolio intelligence.
"""

from typing import Dict, List, Optional, Any

from src.ml.model_fleet.fleet_enums import (
    FleetLifecycleState,
    ModelCriticality,
    OwnershipStatus,
    DependencyType,
    RelationshipStatus,
)
from src.ml.model_fleet.fleet_schemas import (
    BusinessContextRecord,
    CrossModelIncidentRecord,
    FleetEvidenceLink,
    ModelAssetRecord,
    ModelFleetRecord,
    ModelFleetSnapshot,
    OwnershipRecord,
    PortfolioGovernancePolicy,
)
from src.ml.model_fleet.model_fleet_engine import ModelFleetEngine
from src.ml.model_fleet.fleet_store import FleetStore
from src.ml.model_fleet.snapshot import SnapshotEngine, ProvenanceEngine
from src.ml.model_fleet.fleet_incident import FleetIncidentEngine
from src.ml.model_fleet.evidence_engine import EvidenceEngine


class ModelFleetService:
    """Service layer exposing model fleet and portfolio intelligence operations."""

    def __init__(self, storage_dir: Optional[str] = None):
        self.store = FleetStore(storage_dir)
        self.engine = ModelFleetEngine(self.store)

    def create_fleet(
        self,
        fleet_name: str,
        description: Optional[str] = None,
        fleet_id: Optional[str] = None,
        policy: Optional[PortfolioGovernancePolicy] = None,
    ) -> ModelFleetRecord:
        """Creates a new model fleet."""
        return self.engine.create_fleet(
            fleet_name=fleet_name,
            description=description,
            fleet_id=fleet_id,
            policy=policy,
        )

    def get_fleet(self, fleet_id: str) -> Optional[ModelFleetRecord]:
        """Retrieves a fleet record by ID."""
        return self.store.get_fleet(fleet_id)

    def list_fleets(self) -> List[ModelFleetRecord]:
        """Lists all registered model fleets."""
        return self.store.list_all()

    def add_model(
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
        """Adds or updates a model asset within a fleet."""
        return self.engine.add_model_to_fleet(
            fleet_id=fleet_id,
            model_id=model_id,
            model_name=model_name,
            model_version=model_version,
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
        """Adds a dependency mapping to the fleet."""
        return self.engine.add_dependency(
            fleet_id=fleet_id,
            source_model_id=source_model_id,
            target_asset_id=target_asset_id,
            target_asset_name=target_asset_name,
            dependency_type=dependency_type,
            relationship_status=relationship_status,
            evidence_source=evidence_source,
            notes=notes,
        )

    def record_incident(
        self,
        fleet_id: str,
        affected_model_ids: List[str],
        title: str,
        description: str,
        shared_resource_ids: Optional[List[str]] = None,
        is_temporally_correlated: bool = True,
        is_shared_dependency_correlated: bool = False,
    ) -> ModelFleetRecord:
        """Records a cross-model incident and attaches it to the fleet."""
        fleet = self.store.get_fleet(fleet_id)
        if not fleet:
            raise ValueError(f"Fleet '{fleet_id}' not found.")

        incident = FleetIncidentEngine.record_cross_model_incident(
            fleet_id=fleet_id,
            affected_model_ids=affected_model_ids,
            title=title,
            description=description,
            shared_resource_ids=shared_resource_ids,
            is_temporally_correlated=is_temporally_correlated,
            is_shared_dependency_correlated=is_shared_dependency_correlated,
        )
        fleet.fleet_incidents.append(incident)
        fleet = self.engine.evaluate_and_refresh_fleet(fleet)
        self.store.save_fleet(fleet)
        return fleet

    def add_evidence(
        self,
        fleet_id: str,
        target_entity_type: str,
        target_entity_id: str,
        source_phase: str,
        measurement_claim: str,
        observed_data: Optional[Dict[str, Any]] = None,
        strength: str = "CORROBORATED",
    ) -> ModelFleetRecord:
        """Attaches an explicit evidence link to a fleet entity."""
        fleet = self.store.get_fleet(fleet_id)
        if not fleet:
            raise ValueError(f"Fleet '{fleet_id}' not found.")

        evi = EvidenceEngine.create_evidence_link(
            fleet_id=fleet_id,
            target_entity_type=target_entity_type,
            target_entity_id=target_entity_id,
            source_phase=source_phase,
            measurement_claim=measurement_claim,
            observed_data=observed_data,
            strength=strength,
        )
        fleet.evidence_links.append(evi)
        fleet = self.engine.evaluate_and_refresh_fleet(fleet)
        self.store.save_fleet(fleet)
        return fleet

    def create_snapshot(self, fleet_id: str) -> ModelFleetSnapshot:
        """Computes and records an immutable cryptographic snapshot of the fleet."""
        fleet = self.store.get_fleet(fleet_id)
        if not fleet:
            raise ValueError(f"Fleet '{fleet_id}' not found.")

        snapshot = SnapshotEngine.create_snapshot(fleet)
        fleet.snapshot = snapshot
        self.store.save_fleet(fleet)
        return snapshot
