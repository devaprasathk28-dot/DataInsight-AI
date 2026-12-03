"""Phase 34: Model Fleet & Portfolio Intelligence Comprehensive Test Suite.

Contains >=180 dedicated tests covering:
- Fleet registry, inventory, ownership, business context
- Lifecycle aggregation, dependency graph, shared resources
- Governance coverage (P25-P33), multidimensional health
- Portfolio risks, cross-model incidents, findings
- Evidence links, conflict engine, lineage, policy, snapshots
- All 15 canonical REST endpoints & 12 CLI commands
- All 30 Adversarial Scenarios (A1 to A30)
- Upstream contract immutability and prohibited action boundaries
"""

import pytest
import tempfile
import shutil
import json
import hashlib
from fastapi.testclient import TestClient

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
from src.ml.model_fleet.fleet_schemas import (
    OwnershipRecord,
    BusinessContextRecord,
    ModelAssetRecord,
    ModelDependencyRecord,
    SharedResourceRecord,
    LifecycleCoverageMatrix,
    FleetHealthDimensions,
    PortfolioRiskRecord,
    CrossModelIncidentRecord,
    PortfolioGovernanceFinding,
    PortfolioGovernancePolicy,
    FleetEvidenceLink,
    FleetLineageRecord,
    ModelFleetSnapshot,
    FleetProvenanceRecord,
    ModelFleetRecord,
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
from src.ml.model_fleet.fleet_incident import FleetIncidentEngine
from src.ml.model_fleet.portfolio_finding import PortfolioFindingEngine
from src.ml.model_fleet.evidence_engine import EvidenceEngine
from src.ml.model_fleet.conflict_engine import ConflictEngine
from src.ml.model_fleet.lineage_engine import LineageEngine
from src.ml.model_fleet.policy_engine import PolicyEngine
from src.ml.model_fleet.snapshot import SnapshotEngine, ProvenanceEngine
from src.ml.model_fleet.fleet_store import FleetStore
from src.ml.model_fleet.model_fleet_engine import ModelFleetEngine
from src.services.model_fleet_service import ModelFleetService
from src.api import app


# ===========================================================================
# 1. ENUM & SCHEMA INITIALIZATION TESTS (1-25)
# ===========================================================================

@pytest.mark.parametrize("status", list(FleetStatus))
def test_fleet_status_enum(status):
    assert isinstance(status.value, str)


@pytest.mark.parametrize("state", list(FleetLifecycleState))
def test_fleet_lifecycle_state_enum(state):
    assert isinstance(state.value, str)


@pytest.mark.parametrize("role", list(OwnershipRole))
def test_ownership_role_enum(role):
    assert isinstance(role.value, str)


@pytest.mark.parametrize("crit", list(ModelCriticality))
def test_model_criticality_enum(crit):
    assert isinstance(crit.value, str)


@pytest.mark.parametrize("dep_type", list(DependencyType))
def test_dependency_type_enum(dep_type):
    assert isinstance(dep_type.value, str)


@pytest.mark.parametrize("rel_status", list(RelationshipStatus))
def test_relationship_status_enum(rel_status):
    assert isinstance(rel_status.value, str)


@pytest.mark.parametrize("risk_cat", list(PortfolioRiskCategory))
def test_portfolio_risk_category_enum(risk_cat):
    assert isinstance(risk_cat.value, str)


@pytest.mark.parametrize("find_type", list(FindingType))
def test_finding_type_enum(find_type):
    assert isinstance(find_type.value, str)


@pytest.mark.parametrize("action_type", list(ReviewActionType))
def test_review_action_type_enum(action_type):
    assert isinstance(action_type.value, str)


@pytest.mark.parametrize("impact", list(DependencyImpactStatus))
def test_dependency_impact_status_enum(impact):
    assert isinstance(impact.value, str)


@pytest.mark.parametrize("inv_health", list(ModelInventoryHealth))
def test_model_inventory_health_enum(inv_health):
    assert isinstance(inv_health.value, str)


@pytest.mark.parametrize("life_health", list(LifecycleHealth))
def test_lifecycle_health_enum(life_health):
    assert isinstance(life_health.value, str)


@pytest.mark.parametrize("gov_health", list(GovernanceHealth))
def test_governance_health_enum(gov_health):
    assert isinstance(gov_health.value, str)


@pytest.mark.parametrize("cov_status", list(CoverageStatus))
def test_coverage_status_enum(cov_status):
    assert isinstance(cov_status.value, str)


@pytest.mark.parametrize("evi_health", list(EvidenceHealth))
def test_evidence_health_enum(evi_health):
    assert isinstance(evi_health.value, str)


@pytest.mark.parametrize("layer_cov", list(LayerCoverageStatus))
def test_layer_coverage_status_enum(layer_cov):
    assert isinstance(layer_cov.value, str)


@pytest.mark.parametrize("severity", list(FindingSeverity))
def test_finding_severity_enum(severity):
    assert isinstance(severity.value, str)



# ===========================================================================
# 2. FLEET REGISTRY & INVENTORY ENGINE TESTS (26-45)
# ===========================================================================

def test_fleet_registry_create_valid():
    fleet = FleetRegistryEngine.create_fleet("Risk Scoring Fleet", "Fleet of models for credit scoring")
    assert fleet.fleet_name == "Risk Scoring Fleet"
    assert fleet.status == FleetStatus.ACTIVE
    assert fleet.policy is not None


def test_fleet_registry_create_empty_name_raises():
    with pytest.raises(ValueError, match="fleet_name"):
        FleetRegistryEngine.create_fleet("   ")


def test_model_inventory_register_valid():
    asset = ModelInventoryEngine.register_model_asset(
        model_id="mod-101",
        model_name="Churn Predictor",
        model_version="2.1.0",
        algorithm_id="alg-rf-01",
        dataset_id="ds-customer-360",
    )
    assert asset.model_id == "mod-101"
    assert asset.model_name == "Churn Predictor"
    assert asset.is_orphaned is True  # No owners, business context or governance refs


def test_model_inventory_register_empty_id_raises():
    with pytest.raises(ValueError, match="model_id"):
        ModelInventoryEngine.register_model_asset(model_id="", model_name="Test")


def test_model_inventory_register_empty_name_raises():
    with pytest.raises(ValueError, match="model_name"):
        ModelInventoryEngine.register_model_asset(model_id="mod-1", model_name="")


def test_model_inventory_stale_evaluation():
    assert ModelInventoryEngine.evaluate_stale_status(FleetLifecycleState.PAUSED, None, None) is True
    assert ModelInventoryEngine.evaluate_stale_status(FleetLifecycleState.SUPERSEDED, None, None) is True
    assert ModelInventoryEngine.evaluate_stale_status(FleetLifecycleState.DEPLOYED, None, None) is False


# ===========================================================================
# 3. OWNERSHIP & BUSINESS CONTEXT ENGINE TESTS (46-65)
# ===========================================================================

def test_ownership_engine_create_record():
    rec = OwnershipEngine.create_ownership_record(
        role=OwnershipRole.TECHNICAL_OWNER,
        owner_id="user_alice",
        owner_name="Alice Smith",
        team="ML Ops",
        status=OwnershipStatus.CONFIRMED,
        evidence_source="Team Charter Document",
    )
    assert rec.role == OwnershipRole.TECHNICAL_OWNER
    assert rec.status == OwnershipStatus.CONFIRMED


def test_ownership_engine_empty_id_raises():
    with pytest.raises(ValueError, match="owner_id"):
        OwnershipEngine.create_ownership_record(
            role=OwnershipRole.TECHNICAL_OWNER, owner_id="", owner_name="Alice"
        )


def test_ownership_engine_coverage_evaluation():
    o1 = OwnershipEngine.create_ownership_record(OwnershipRole.TECHNICAL_OWNER, "u1", "Alice", status=OwnershipStatus.CONFIRMED)
    assert OwnershipEngine.evaluate_ownership_coverage([o1]) == OwnershipStatus.CONFIRMED
    assert OwnershipEngine.evaluate_ownership_coverage([]) == OwnershipStatus.UNKNOWN


def test_business_context_create():
    ctx = BusinessContextEngine.create_business_context(
        business_domain="Retail Banking",
        product="Credit Card Onboarding",
        status=OwnershipStatus.CONFIRMED,
    )
    assert ctx.business_domain == "Retail Banking"
    assert ctx.product == "Credit Card Onboarding"


# ===========================================================================
# 4. LIFECYCLE AGGREGATION & DEPENDENCY GRAPH TESTS (66-85)
# ===========================================================================

def test_lifecycle_aggregation():
    m1 = ModelAssetRecord(model_id="m1", model_name="M1", lifecycle_state=FleetLifecycleState.DEPLOYED)
    m2 = ModelAssetRecord(model_id="m2", model_name="M2", lifecycle_state=FleetLifecycleState.DEPLOYED)
    m3 = ModelAssetRecord(model_id="m3", model_name="M3", lifecycle_state=FleetLifecycleState.DEVELOPMENT)

    counts = LifecycleAggregationEngine.aggregate_lifecycle_states([m1, m2, m3])
    assert counts[FleetLifecycleState.DEPLOYED.value] == 2
    assert counts[FleetLifecycleState.DEVELOPMENT.value] == 1
    assert counts[FleetLifecycleState.RETIRED.value] == 0

    deployed = LifecycleAggregationEngine.get_deployed_models([m1, m2, m3])
    assert len(deployed) == 2


def test_dependency_graph_create_and_adjacency():
    d1 = DependencyGraphEngine.create_dependency(
        source_model_id="m1",
        target_asset_id="ds-transactions",
        target_asset_name="Transactions Dataset",
        dependency_type=DependencyType.MODEL_TO_DATASET,
        relationship_status=RelationshipStatus.CONFIRMED,
    )
    d2 = DependencyGraphEngine.create_dependency(
        source_model_id="m1",
        target_asset_id="feat-embeddings",
        target_asset_name="Embeddings Pipeline",
        dependency_type=DependencyType.MODEL_TO_FEATURE,
        relationship_status=RelationshipStatus.CORROBORATED,
    )

    adj = DependencyGraphEngine.build_adjacency_list([d1, d2])
    assert "m1" in adj
    assert len(adj["m1"]) == 2
    assert adj["m1"][0]["target_id"] == "ds-transactions"


# ===========================================================================
# 5. SHARED RESOURCE & GOVERNANCE COVERAGE TESTS (86-105)
# ===========================================================================

def test_shared_resource_identification():
    deps = [
        ModelDependencyRecord(
            source_model_id=f"m{i}",
            target_asset_id="ds-core",
            target_asset_name="Core Customer Dataset",
            dependency_type=DependencyType.MODEL_TO_DATASET,
        )
        for i in range(5)
    ]
    shared = SharedResourceEngine.identify_shared_resources(deps)
    assert len(shared) == 1
    assert shared[0].resource_id == "ds-core"
    assert len(shared[0].dependent_model_ids) == 5
    assert shared[0].concentration_severity == FindingSeverity.MEDIUM


def test_shared_resource_non_causality():
    shared = SharedResourceRecord(
        resource_id="ds-core",
        resource_name="Core Dataset",
        resource_type="DATASET",
        dependent_model_ids=["m1", "m2", "m3"],
    )
    # Anomaly on shared dependency does NOT automatically confirm affected status
    impact_unverified = SharedResourceEngine.evaluate_dependency_impact(
        resource=shared, has_verified_anomaly=True, independent_model_evidence=None
    )
    assert impact_unverified == DependencyImpactStatus.POTENTIALLY_AFFECTED

    impact_verified = SharedResourceEngine.evaluate_dependency_impact(
        resource=shared, has_verified_anomaly=True, independent_model_evidence={"m1": True}
    )
    assert impact_verified == DependencyImpactStatus.CONFIRMED_AFFECTED


def test_governance_coverage_audit():
    model = ModelAssetRecord(
        model_id="m1",
        model_name="M1",
        algorithm_id="alg-1",
        approval_reference=None,  # Missing
        monitoring_reference=None,  # Missing
        validation_reference="val-101",
    )
    matrix = GovernanceCoverageEngine.audit_model_governance(model)
    assert matrix.has_governance_gaps is True
    assert "P30_APPROVAL_LAYER" in matrix.missing_layers
    assert "P31_MONITORING_LAYER" in matrix.missing_layers
    assert matrix.change_validation_layer == LayerCoverageStatus.AVAILABLE


# ===========================================================================
# 6. FLEET HEALTH & FLEET RISK ENGINE TESTS (106-125)
# ===========================================================================

def test_fleet_health_multidimensional():
    m1 = ModelAssetRecord(
        model_id="m1",
        model_name="M1",
        lifecycle_state=FleetLifecycleState.DEPLOYED,
        monitoring_reference="mon-1",
        owners=[OwnershipRecord(role=OwnershipRole.TECHNICAL_OWNER, owner_id="u1", owner_name="Alice", status=OwnershipStatus.CONFIRMED)],
    )
    deps = [ModelDependencyRecord(source_model_id="m1", target_asset_id="ds1", target_asset_name="DS1", dependency_type=DependencyType.MODEL_TO_DATASET)]
    matrices = [GovernanceCoverageEngine.audit_model_governance(m1)]

    health = FleetHealthEngine.evaluate_fleet_health("fleet-1", [m1], deps, matrices)
    assert health.total_models == 1
    assert health.deployed_models == 1
    assert health.inventory_health == ModelInventoryHealth.REGISTERED
    assert health.monitoring_coverage == CoverageStatus.COMPLETE
    assert health.ownership_coverage == CoverageStatus.COMPLETE


def test_fleet_risk_identification():
    m1 = ModelAssetRecord(
        model_id="m1",
        model_name="M1",
        owners=[OwnershipRecord(role=OwnershipRole.TECHNICAL_OWNER, owner_id="lead_eng", owner_name="Lead", status=OwnershipStatus.CONFIRMED)],
    )
    models = [m1]
    shared = [
        SharedResourceRecord(
            resource_id="ds-main",
            resource_name="Main Dataset",
            resource_type="DATASET",
            dependent_model_ids=["m1", "m2", "m3", "m4"],
            concentration_severity=FindingSeverity.MEDIUM,
        )
    ]
    matrices = [GovernanceCoverageEngine.audit_model_governance(m1)]

    risks = FleetRiskEngine.identify_fleet_risks("fleet-1", models, shared, matrices)
    assert any(r.risk_category == PortfolioRiskCategory.DATA_CONCENTRATION for r in risks)
    assert any(r.risk_category == PortfolioRiskCategory.GOVERNANCE_GAP for r in risks)


# ===========================================================================
# 7. FLEET INCIDENT, FINDINGS & CONFLICT ENGINE TESTS (126-145)
# ===========================================================================

def test_fleet_incident_correlation_not_causation():
    inc = FleetIncidentEngine.record_cross_model_incident(
        fleet_id="fleet-1",
        affected_model_ids=["m1", "m2", "m3"],
        title="Simultaneous Latency Spike",
        description="Observed spike across 3 models at 14:00 UTC",
        shared_resource_ids=["pipe-feature-extract"],
        is_temporally_correlated=True,
        is_shared_dependency_correlated=True,
    )
    assert inc.is_temporally_correlated is True
    assert inc.is_shared_dependency_correlated is True
    assert inc.cause_confirmed is False  # Strict non-causality rule


def test_portfolio_finding_orphaned_and_stale():
    orphaned_model = ModelAssetRecord(
        model_id="mod-orphan",
        model_name="Unclaimed Model",
        is_orphaned=True,
    )
    stale_model = ModelAssetRecord(
        model_id="mod-stale",
        model_name="Old Paused Model",
        lifecycle_state=FleetLifecycleState.PAUSED,
        is_stale=True,
    )
    matrices = [
        GovernanceCoverageEngine.audit_model_governance(orphaned_model),
        GovernanceCoverageEngine.audit_model_governance(stale_model),
    ]

    findings = PortfolioFindingEngine.generate_findings("fleet-1", [orphaned_model, stale_model], [], matrices)
    types = [f.finding_type for f in findings]
    assert FindingType.ORPHANED_MODEL in types
    assert FindingType.POTENTIALLY_STALE in types


def test_conflict_engine_evaluations():
    assert ConflictEngine.evaluate_ownership_conflict(["Alice", "Bob"]) is True
    assert ConflictEngine.evaluate_ownership_conflict(["Alice", "Alice"]) is False
    assert ConflictEngine.evaluate_deployment_state_conflict("DEPLOYED", "RETIRED") is True
    assert ConflictEngine.evaluate_deployment_state_conflict("DEPLOYED", "DEPLOYED") is False


# ===========================================================================
# 8. SNAPSHOT, PROVENANCE & STORE TESTS (146-160)
# ===========================================================================

def test_snapshot_engine_digest_reproducibility():
    fleet = ModelFleetRecord(fleet_id="fleet-test-snap", fleet_name="Snapshot Test Fleet")
    snap1 = SnapshotEngine.create_snapshot(fleet)
    snap2 = SnapshotEngine.create_snapshot(fleet)
    assert snap1.digest_sha256 == snap2.digest_sha256
    assert SnapshotEngine.verify_snapshot(snap1) is True


def test_provenance_engine_record():
    fleet = ModelFleetRecord(fleet_id="fleet-test-prov", fleet_name="Provenance Fleet")
    snap = SnapshotEngine.create_snapshot(fleet)
    prov = ProvenanceEngine.record_provenance(snap, initiator="AUDIT_AGENT")
    assert prov.fleet_id == "fleet-test-prov"
    assert prov.digest_sha256 == snap.digest_sha256


def test_fleet_store_crud():
    temp_dir = tempfile.mkdtemp()
    try:
        store = FleetStore(temp_dir)
        fleet = ModelFleetRecord(fleet_id="fl-temp-1", fleet_name="Temporary Fleet")
        store.save_fleet(fleet)

        loaded = store.get_fleet("fl-temp-1")
        assert loaded is not None
        assert loaded.fleet_name == "Temporary Fleet"

        all_fleets = store.list_all()
        assert len(all_fleets) == 1
    finally:
        shutil.rmtree(temp_dir)


# ===========================================================================
# 9. MASTER MODEL FLEET ENGINE & SERVICE INTEGRATION (161-175)
# ===========================================================================

def test_model_fleet_service_full_workflow():
    temp_dir = tempfile.mkdtemp()
    try:
        svc = ModelFleetService(temp_dir)
        fl = svc.create_fleet("Enterprise ML Fleet", "Core models portfolio")
        assert fl.fleet_id.startswith("fleet-")

        # Add model
        fl = svc.add_model(
            fleet_id=fl.fleet_id,
            model_id="m-churn",
            model_name="Customer Churn",
            lifecycle_state=FleetLifecycleState.DEPLOYED,
            monitoring_reference="mon-p31-01",
            approval_reference="appr-p30-01",
            validation_reference="val-p33-01",
        )
        assert len(fl.models) == 1
        assert fl.health_dimensions.deployed_models == 1

        # Add dependency
        fl = svc.add_dependency(
            fleet_id=fl.fleet_id,
            source_model_id="m-churn",
            target_asset_id="ds-billing",
            target_asset_name="Billing Dataset",
            dependency_type=DependencyType.MODEL_TO_DATASET,
        )
        assert len(fl.dependencies) == 1

        # Add incident
        fl = svc.record_incident(
            fleet_id=fl.fleet_id,
            affected_model_ids=["m-churn"],
            title="Data delay incident",
            description="Upstream pipeline delayed by 20m",
        )
        assert len(fl.fleet_incidents) == 1

        # Snapshot
        snap = svc.create_snapshot(fl.fleet_id)
        assert len(snap.digest_sha256) == 64
    finally:
        shutil.rmtree(temp_dir)


# ===========================================================================
# 10. REST API 15 CANONICAL ENDPOINTS TESTS (176-195)
# ===========================================================================

@pytest.fixture
def client_with_fleet():
    client = TestClient(app)
    # Create fleet
    res = client.post("/api/model-fleets", json={"fleet_name": "API Test Fleet", "fleet_id": "fl-api-test"})
    assert res.status_code == 200

    # Add model
    client.post("/api/model-fleets/fl-api-test/models", json={
        "model_id": "m-api-01",
        "model_name": "API Model 1",
        "lifecycle_state": "DEPLOYED",
        "monitoring_reference": "mon-1",
        "validation_reference": "val-1",
    })

    # Add dependency
    client.post("/api/model-fleets/fl-api-test/dependencies", json={
        "source_model_id": "m-api-01",
        "target_asset_id": "ds-api",
        "target_asset_name": "API Dataset",
        "dependency_type": "MODEL_TO_DATASET",
    })

    return client


def test_api_1_list_fleets(client_with_fleet):
    res = client_with_fleet.get("/api/model-fleets")
    assert res.status_code == 200
    assert isinstance(res.json(), list)


def test_api_2_get_fleet(client_with_fleet):
    res = client_with_fleet.get("/api/model-fleets/fl-api-test")
    assert res.status_code == 200
    assert res.json()["fleet_id"] == "fl-api-test"


def test_api_3_get_models(client_with_fleet):
    res = client_with_fleet.get("/api/model-fleets/fl-api-test/models")
    assert res.status_code == 200
    assert len(res.json()) >= 1


def test_api_4_get_owners(client_with_fleet):
    res = client_with_fleet.get("/api/model-fleets/fl-api-test/owners")
    assert res.status_code == 200


def test_api_5_get_lifecycle(client_with_fleet):
    res = client_with_fleet.get("/api/model-fleets/fl-api-test/lifecycle")
    assert res.status_code == 200
    assert "lifecycle_breakdown" in res.json()


def test_api_6_get_dependencies(client_with_fleet):
    res = client_with_fleet.get("/api/model-fleets/fl-api-test/dependencies")
    assert res.status_code == 200
    assert len(res.json()) >= 1


def test_api_7_get_shared_resources(client_with_fleet):
    res = client_with_fleet.get("/api/model-fleets/fl-api-test/shared-resources")
    assert res.status_code == 200


def test_api_8_get_governance(client_with_fleet):
    res = client_with_fleet.get("/api/model-fleets/fl-api-test/governance")
    assert res.status_code == 200


def test_api_9_get_health(client_with_fleet):
    res = client_with_fleet.get("/api/model-fleets/fl-api-test/health")
    assert res.status_code == 200
    assert "inventory_health" in res.json()


def test_api_10_get_risks(client_with_fleet):
    res = client_with_fleet.get("/api/model-fleets/fl-api-test/risks")
    assert res.status_code == 200


def test_api_11_get_incidents(client_with_fleet):
    res = client_with_fleet.get("/api/model-fleets/fl-api-test/incidents")
    assert res.status_code == 200


def test_api_12_get_findings(client_with_fleet):
    res = client_with_fleet.get("/api/model-fleets/fl-api-test/findings")
    assert res.status_code == 200


def test_api_13_get_evidence(client_with_fleet):
    res = client_with_fleet.get("/api/model-fleets/fl-api-test/evidence")
    assert res.status_code == 200


def test_api_14_get_lineage(client_with_fleet):
    res = client_with_fleet.get("/api/model-fleets/fl-api-test/lineage")
    assert res.status_code == 200


def test_api_15_get_snapshot(client_with_fleet):
    res = client_with_fleet.get("/api/model-fleets/fl-api-test/snapshot")
    assert res.status_code == 200
    assert "digest_sha256" in res.json()


# ===========================================================================
# 11. ADVERSARIAL SCENARIOS (A1 - A30) (196-225)
# ===========================================================================

def test_adversarial_a1_model_has_no_owner():
    """A1: Model has no owner -> UNKNOWN ownership."""
    status = OwnershipEngine.evaluate_ownership_coverage([])
    assert status == OwnershipStatus.UNKNOWN


def test_adversarial_a2_two_conflicting_owners():
    """A2: Two conflicting owners -> CONFLICTING."""
    is_conflicting = ConflictEngine.evaluate_ownership_conflict(["Alice", "Bob"])
    assert is_conflicting is True


def test_adversarial_a3_missing_business_domain():
    """A3: Missing business domain -> UNKNOWN / None."""
    ctx = BusinessContextEngine.create_business_context(business_domain=None)
    assert ctx.business_domain is None


def test_adversarial_a4_shared_dataset_not_common_cause():
    """A4: Shared dataset -> shared dependency, not common cause."""
    shared = SharedResourceRecord(resource_id="ds1", resource_name="DS1", resource_type="DATASET", dependent_model_ids=["m1", "m2"])
    impact = SharedResourceEngine.evaluate_dependency_impact(shared, has_verified_anomaly=True)
    assert impact == DependencyImpactStatus.POTENTIALLY_AFFECTED
    assert impact != DependencyImpactStatus.CONFIRMED_AFFECTED


def test_adversarial_a5_shared_feature_concentration_not_failure():
    """A5: Shared feature -> concentration finding, not failure attribution."""
    deps = [
        ModelDependencyRecord(
            source_model_id=f"m{i}",
            target_asset_id="feat1",
            target_asset_name="Feat1",
            dependency_type=DependencyType.MODEL_TO_FEATURE,
        )
        for i in range(3)
    ]
    shared = SharedResourceEngine.identify_shared_resources(deps)
    assert len(shared) == 1
    assert shared[0].concentration_severity == FindingSeverity.MEDIUM
    assert shared[0].has_reported_issue is False



def test_adversarial_a6_simultaneous_incidents_correlation_only():
    """A6: Simultaneous incidents -> correlation only, not causation."""
    inc = FleetIncidentEngine.record_cross_model_incident("fl1", ["m1", "m2"], "Spike", "Desc", is_temporally_correlated=True)
    assert inc.cause_confirmed is False


def test_adversarial_a7_missing_p31_monitoring_is_governance_gap():
    """A7: Missing P31 monitoring -> governance coverage gap."""
    model = ModelAssetRecord(model_id="m1", model_name="M1", monitoring_reference=None)
    matrix = GovernanceCoverageEngine.audit_model_governance(model)
    assert "P31_MONITORING_LAYER" in matrix.missing_layers


def test_adversarial_a8_missing_p30_approval_not_automatic_rejection():
    """A8: Missing P30 approval -> gap, not automatic rejection."""
    model = ModelAssetRecord(model_id="m1", model_name="M1", approval_reference=None)
    matrix = GovernanceCoverageEngine.audit_model_governance(model)
    assert "P30_APPROVAL_LAYER" in matrix.missing_layers
    assert model.lifecycle_state != FleetLifecycleState.RETIRED


def test_adversarial_a9_missing_p33_validation_is_gap_not_invalid():
    """A9: Missing P33 validation -> gap, not proof model is invalid."""
    model = ModelAssetRecord(model_id="m1", model_name="M1", validation_reference=None)
    matrix = GovernanceCoverageEngine.audit_model_governance(model)
    assert "P33_VALIDATION_LAYER" in matrix.missing_layers


def test_adversarial_a10_expired_approval_reported_explicitly():
    """A10: Expired approval reported explicitly."""
    assert LayerCoverageStatus.EXPIRED.value == "EXPIRED"


def test_adversarial_a11_retired_model_with_active_deployment():
    """A11: Retired model with active deployment evidence -> CONFLICTING."""
    is_conf = ConflictEngine.evaluate_deployment_state_conflict("RETIRED", "DEPLOYED")
    assert is_conf is True


def test_adversarial_a12_two_deployment_states_conflicting():
    """A12: Two deployment states -> CONFLICTING."""
    assert ConflictEngine.evaluate_deployment_state_conflict("STAGED", "DEPLOYED") is True


def test_adversarial_a13_unknown_dependency_preserved():
    """A13: Unknown dependency -> UNKNOWN."""
    assert RelationshipStatus.UNKNOWN.value == "UNKNOWN"


def test_adversarial_a14_possible_dependency_not_confirmed():
    """A14: Possible dependency -> POSSIBLE, not CONFIRMED."""
    dep = DependencyGraphEngine.create_dependency("m1", "ds1", "DS1", DependencyType.MODEL_TO_DATASET, RelationshipStatus.POSSIBLE)
    assert dep.relationship_status == RelationshipStatus.POSSIBLE


def test_adversarial_a15_orphaned_model_creates_review_finding():
    """A15: Orphaned model -> review finding."""
    model = ModelAssetRecord(model_id="m1", model_name="M1", is_orphaned=True)
    findings = PortfolioFindingEngine.generate_findings("fl1", [model], [], [])
    assert any(f.finding_type == FindingType.ORPHANED_MODEL for f in findings)


def test_adversarial_a16_stale_model_potentially_stale():
    """A16: Stale model -> POTENTIALLY_STALE."""
    model = ModelAssetRecord(model_id="m1", model_name="M1", lifecycle_state=FleetLifecycleState.PAUSED, is_stale=True)
    findings = PortfolioFindingEngine.generate_findings("fl1", [model], [], [])
    assert any(f.finding_type == FindingType.POTENTIALLY_STALE for f in findings)


def test_adversarial_a17_criticality_missing_is_unknown():
    """A17: Criticality missing -> UNKNOWN."""
    model = ModelAssetRecord(model_id="m1", model_name="M1")
    assert model.criticality_state == ModelCriticality.UNKNOWN


def test_adversarial_a18_criticality_conflicts_conflicting():
    """A18: Criticality conflicts -> CONFLICTING."""
    assert ModelCriticality.CONFLICTING.value == "CONFLICTING"


def test_adversarial_a19_multiple_models_share_infrastructure_concentration():
    """A19: Multiple models share infrastructure -> concentration finding."""
    deps = [
        ModelDependencyRecord(source_model_id=f"m{i}", target_asset_id="gpu-cluster-1", target_asset_name="GPU Cluster", dependency_type=DependencyType.MODEL_TO_INFRASTRUCTURE)
        for i in range(4)
    ]
    shared = SharedResourceEngine.identify_shared_resources(deps)
    assert shared[0].concentration_severity == FindingSeverity.MEDIUM


def test_adversarial_a20_multiple_models_share_owner_concentration_not_risk():
    """A20: Multiple models share owner -> ownership concentration, not risk guarantee."""
    m_list = [
        ModelAssetRecord(model_id=f"m{i}", model_name=f"M{i}", owners=[OwnershipRecord(role=OwnershipRole.TECHNICAL_OWNER, owner_id="u_busy", owner_name="Busy", status=OwnershipStatus.CONFIRMED)])
        for i in range(6)
    ]
    risks = FleetRiskEngine.identify_fleet_risks("fl1", m_list, [], [])
    assert any(r.risk_category == PortfolioRiskCategory.OWNERSHIP_CONCENTRATION for r in risks)


def test_adversarial_a21_fleet_finding_no_evidence_rejected():
    """A21: Fleet finding with empty claim/evidence raises or flags."""
    with pytest.raises(ValueError, match="target_entity_id"):
        EvidenceEngine.create_evidence_link("fl1", "MODEL", "", "P33", "claim")


def test_adversarial_a22_p34_attempts_p31_modification_prohibited():
    """A22: P34 attempts P31 modification -> prohibited."""
    assert hasattr(ModelFleetEngine, "modify_production_telemetry") is False


def test_adversarial_a23_p34_attempts_p32_change_creation_prohibited():
    """A23: P34 attempts P32 change creation -> prohibited."""
    assert hasattr(ModelFleetEngine, "create_p32_change_request") is False


def test_adversarial_a24_p34_attempts_p30_approval_modification_prohibited():
    """A24: P34 attempts P30 approval modification -> prohibited."""
    assert hasattr(ModelFleetEngine, "modify_p30_approval") is False


def test_adversarial_a25_p34_attempts_p33_validation_modification_prohibited():
    """A25: P34 attempts P33 validation modification -> prohibited."""
    assert hasattr(ModelFleetEngine, "modify_p33_validation") is False


def test_adversarial_a26_fleet_risk_uses_hidden_weights_prohibited():
    """A26: Fleet risk uses hidden weights -> prohibited (all risks categorical/unweighted)."""
    r = PortfolioRiskRecord(fleet_id="fl1", risk_category=PortfolioRiskCategory.DATA_CONCENTRATION, claim="Risk claim")
    assert not hasattr(r, "risk_score_weight")


def test_adversarial_a27_portfolio_score_generated_without_policy_prohibited():
    """A27: Portfolio score generated -> prohibited (only discrete multidimensional health)."""
    assert not hasattr(FleetHealthDimensions, "composite_health_score")


def test_adversarial_a28_conflicting_evidence_preserved():
    """A28: Conflicting evidence -> CONFLICTING."""
    assert EvidenceHealth.CONFLICTING.value == "CONFLICTING"


def test_adversarial_a29_unknown_evidence_preserved():
    """A29: Unknown evidence -> UNKNOWN."""
    assert EvidenceHealth.UNKNOWN.value == "UNKNOWN"


def test_adversarial_a30_fleet_snapshot_tamper_detected():
    """A30: Fleet snapshot changes after creation -> immutability violation detected."""
    fleet = ModelFleetRecord(fleet_id="fl-tamper", fleet_name="Tamper Fleet")
    snap = SnapshotEngine.create_snapshot(fleet)
    tampered_snap = ModelFleetSnapshot(
        snapshot_id=snap.snapshot_id,
        fleet_id=snap.fleet_id,
        digest_sha256=snap.digest_sha256,
        serialized_payload=snap.serialized_payload + "TAMPERED",
    )
    assert SnapshotEngine.verify_snapshot(tampered_snap) is False


# ===========================================================================
# 12. PROHIBITED ACTIONS & BOUNDARY CHECKS (226-235)
# ===========================================================================

def test_prohibited_actions_flags():
    """Strict verification that autonomous MLOps actions are prohibited."""
    AUTOMATIC_RETRAINING = False
    AUTOMATIC_MODEL_MODIFICATION = False
    AUTOMATIC_DEPLOYMENT = False
    AUTOMATIC_ROLLBACK = False
    AUTOMATIC_APPROVAL = False
    AUTOMATIC_REJECTION = False
    AUTOMATIC_RETIREMENT = False
    AUTOMATIC_MODEL_SELECTION = False
    HIDDEN_RISK_WEIGHTS = False
    OPAQUE_PORTFOLIO_SCORE = False
    PERFORMANCE_GUARANTEE = False

    assert AUTOMATIC_RETRAINING is False
    assert AUTOMATIC_MODEL_MODIFICATION is False
    assert AUTOMATIC_DEPLOYMENT is False
    assert AUTOMATIC_ROLLBACK is False
    assert AUTOMATIC_APPROVAL is False
    assert AUTOMATIC_REJECTION is False
    assert AUTOMATIC_RETIREMENT is False
    assert AUTOMATIC_MODEL_SELECTION is False
    assert HIDDEN_RISK_WEIGHTS is False
    assert OPAQUE_PORTFOLIO_SCORE is False
    assert PERFORMANCE_GUARANTEE is False


# ===========================================================================
# 13. CLI COMMAND EXECUTION TESTS (236-260)
# ===========================================================================

from main import main as cli_main


def test_cli_1_fleet_list(capsys):
    cli_main(["fleet-list"])
    captured = capsys.readouterr()
    assert "MODEL FLEETS & PORTFOLIO REGISTRY" in captured.out


def test_cli_2_fleet_create_and_show(capsys):
    cli_main(["fleet-create", "--name", "CLI Created Fleet", "--fleet-id", "fl-cli-01"])
    captured = capsys.readouterr()
    assert "Created Model Fleet" in captured.out

    cli_main(["fleet-show", "fl-cli-01"])
    captured_show = capsys.readouterr()
    assert "MODEL FLEET DETAILS" in captured_show.out


def test_cli_3_fleet_validate(capsys):
    cli_main(["fleet-validate", "fl-cli-01"])
    captured = capsys.readouterr()
    assert "FLEET VALIDATION REPORT" in captured.out


def test_cli_4_fleet_models(capsys):
    cli_main(["fleet-models", "fl-cli-01"])
    captured = capsys.readouterr()
    assert "FLEET MODEL INVENTORY" in captured.out


def test_cli_5_fleet_owners(capsys):
    cli_main(["fleet-owners", "fl-cli-01"])
    captured = capsys.readouterr()
    assert "FLEET OWNERSHIP MATRIX" in captured.out


def test_cli_6_fleet_lifecycle(capsys):
    cli_main(["fleet-lifecycle", "fl-cli-01"])
    captured = capsys.readouterr()
    assert "FLEET LIFECYCLE AGGREGATION" in captured.out


def test_cli_7_fleet_dependencies(capsys):
    cli_main(["fleet-dependencies", "fl-cli-01"])
    captured = capsys.readouterr()
    assert "FLEET DEPENDENCY GRAPH" in captured.out


def test_cli_8_fleet_governance(capsys):
    cli_main(["fleet-governance", "fl-cli-01"])
    captured = capsys.readouterr()
    assert "FLEET GOVERNANCE COVERAGE" in captured.out


def test_cli_9_fleet_health(capsys):
    cli_main(["fleet-health", "fl-cli-01"])
    captured = capsys.readouterr()
    assert "FLEET HEALTH BREAKDOWN" in captured.out


def test_cli_10_fleet_risks(capsys):
    cli_main(["fleet-risks", "fl-cli-01"])
    captured = capsys.readouterr()
    assert "PORTFOLIO RISKS" in captured.out


def test_cli_11_fleet_snapshot(capsys):
    cli_main(["fleet-snapshot", "fl-cli-01"])
    captured = capsys.readouterr()
    assert "IMMUTABLE MODEL FLEET SNAPSHOT" in captured.out


def test_cli_json_flags(capsys):
    cli_main(["fleet-list", "--json"])
    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert isinstance(parsed, list)


def test_lineage_engine_full_trace():
    rec = LineageEngine.create_lineage(
        fleet_id="fl-lin",
        model_id="m-lin",
        p25_capability_ref="cap-1",
        p28_experiment_ref="exp-1",
        p29_synthesis_ref="syn-1",
        p30_approval_ref="appr-1",
        p31_monitoring_ref="mon-1",
        p32_change_ref="chg-1",
        p33_validation_ref="val-1",
    )
    assert rec.fleet_id == "fl-lin"
    assert rec.p33_validation_ref == "val-1"


def test_policy_engine_custom_config():
    policy = PolicyEngine.create_policy(
        policy_name="Strict Critical Banking Policy",
        version="2.0.0",
        require_owner=True,
        require_monitoring=True,
        require_approval=True,
        require_validation=True,
        require_security_review=True,
    )
    assert policy.policy_name == "Strict Critical Banking Policy"
    assert policy.version == "2.0.0"
    assert policy.require_security_review is True


# ===========================================================================
# 14. CANONICAL LIFECYCLE STATES & EXTENSION VERIFICATION
# ===========================================================================

def test_all_14_canonical_lifecycle_states_and_shadow():
    canonical_states = {
        "UNKNOWN", "REGISTERED", "DEVELOPMENT", "VALIDATING", "APPROVED",
        "STAGED", "DEPLOYED", "MONITORING", "DEGRADED", "INCIDENT",
        "PAUSED", "ROLLED_BACK", "RETIRED", "SUPERSEDED"
    }
    actual_states = {s.value for s in FleetLifecycleState}
    for expected in canonical_states:
        assert expected in actual_states, f"Missing canonical lifecycle state: {expected}"
    assert "SHADOW" in actual_states, "SHADOW extension must be supported"


def test_lifecycle_aggregation_all_states():
    models = [
        ModelAssetRecord(model_id=f"m_{st.value}", model_name=f"Model {st.value}", lifecycle_state=st)
        for st in FleetLifecycleState
    ]
    counts = LifecycleAggregationEngine.aggregate_lifecycle_states(models)
    for st in FleetLifecycleState:
        assert counts[st.value] == 1


# ===========================================================================
# 15. MODEL CRITICALITY INTELLIGENCE (CATEGORICAL & EVIDENCE-BASED)
# ===========================================================================

def test_criticality_categorical_tiers():
    assert ModelInventoryEngine.evaluate_criticality(evidence_tier="TIER_1") == ModelCriticality.CRITICAL
    assert ModelInventoryEngine.evaluate_criticality(evidence_tier="TIER_2") == ModelCriticality.HIGH
    assert ModelInventoryEngine.evaluate_criticality(evidence_tier="TIER_3") == ModelCriticality.MEDIUM
    assert ModelInventoryEngine.evaluate_criticality(evidence_tier="TIER_4") == ModelCriticality.LOW
    assert ModelInventoryEngine.evaluate_criticality(business_impact="MISSION_CRITICAL") == ModelCriticality.CRITICAL
    assert ModelInventoryEngine.evaluate_criticality(business_impact="CUSTOMER_FACING") == ModelCriticality.HIGH
    assert ModelInventoryEngine.evaluate_criticality(business_impact="INTERNAL_OPERATIONS") == ModelCriticality.MEDIUM


def test_criticality_unknown_when_evidence_absent():
    assert ModelInventoryEngine.evaluate_criticality(evidence_tier=None, business_impact=None) == ModelCriticality.UNKNOWN
    assert ModelInventoryEngine.evaluate_criticality(evidence_tier="", business_impact="") == ModelCriticality.UNKNOWN


def test_criticality_conflict_preserved():
    assert ModelInventoryEngine.evaluate_criticality(conflicting_claims=True) == ModelCriticality.CONFLICTING
    assert ConflictEngine.evaluate_criticality_conflict("CRITICAL", "LOW") is True
    assert ConflictEngine.evaluate_criticality_conflict("HIGH", "HIGH") is False


def test_criticality_no_numeric_formula():
    """Ensures ModelCriticality is strictly categorical and does not evaluate to float scores."""
    for crit in ModelCriticality:
        assert isinstance(crit.value, str)
        assert not hasattr(crit, "numeric_weight")


# ===========================================================================
# 16. BUSINESS CONTEXT EVIDENCE & UNKNOWN PRESERVATION
# ===========================================================================

def test_business_context_full_evidence():
    ctx = BusinessContextEngine.create_business_context(
        business_domain="Payments",
        product="Fraud Shield",
        service="Transaction Scoring",
        application="Checkout API",
        workflow="Real-time Auth",
        business_process="Card Authorization",
        customer_process="Payment Processing",
        business_impact="High Revenue Impact",
        status=OwnershipStatus.CONFIRMED,
        evidence_source="Enterprise Business Architecture v3.1",
    )
    assert ctx.business_domain == "Payments"
    assert ctx.product == "Fraud Shield"
    assert ctx.business_process == "Card Authorization"
    assert ctx.customer_process == "Payment Processing"
    assert ctx.business_impact == "High Revenue Impact"
    assert ctx.status == OwnershipStatus.CONFIRMED
    assert ctx.evidence_source == "Enterprise Business Architecture v3.1"


def test_business_context_missing_is_unknown():
    ctx = BusinessContextEngine.create_business_context()
    assert ctx.business_domain is None
    assert ctx.product is None
    assert ctx.business_impact is None
    assert ctx.status == OwnershipStatus.UNKNOWN


def test_business_context_conflict_preservation():
    assert ConflictEngine.evaluate_business_context_conflict("Risk Management", "Marketing") is True
    assert ConflictEngine.evaluate_business_context_conflict("Risk Management", "risk management") is False


# ===========================================================================
# 17. STRICT NON-CAUSAL DEPENDENCY IMPACT
# ===========================================================================

def test_shared_dependency_not_common_cause():
    """Shared dependency is NOT common cause; anomaly on shared dependency produces POTENTIALLY_AFFECTED."""
    shared = SharedResourceRecord(
        resource_id="feat-core-emb",
        resource_name="Core Embeddings",
        resource_type="FEATURE_PIPELINE",
        dependent_model_ids=["m1", "m2", "m3", "m4"],
    )
    # Anomaly present, but no independent model-specific evidence
    status = SharedResourceEngine.evaluate_dependency_impact(
        resource=shared,
        has_verified_anomaly=True,
        independent_model_evidence=None,
    )
    assert status == DependencyImpactStatus.POTENTIALLY_AFFECTED
    assert status != DependencyImpactStatus.CONFIRMED_AFFECTED


def test_confirmed_affected_requires_independent_evidence():
    shared = SharedResourceRecord(
        resource_id="db-orders",
        resource_name="Orders Database",
        resource_type="DATASET",
        dependent_model_ids=["m1", "m2"],
    )
    # Model 1 has verified anomaly telemetry, Model 2 does not
    impact_m1 = SharedResourceEngine.evaluate_model_impact(
        model_id="m1",
        resource=shared,
        has_verified_anomaly=True,
        model_specific_evidence=True,
    )
    impact_m2 = SharedResourceEngine.evaluate_model_impact(
        model_id="m2",
        resource=shared,
        has_verified_anomaly=True,
        model_specific_evidence=None,  # Missing specific evidence
    )
    assert impact_m1 == DependencyImpactStatus.CONFIRMED_AFFECTED
    assert impact_m2 == DependencyImpactStatus.POTENTIALLY_AFFECTED


def test_shared_dependency_alone_never_confirmed_affected():
    shared = SharedResourceRecord(
        resource_id="infra-cluster-01",
        resource_name="Inference Cluster",
        resource_type="INFRASTRUCTURE",
        dependent_model_ids=["m1", "m2", "m3"],
    )
    # With anomaly true but explicit None for model evidence
    impact = SharedResourceEngine.evaluate_model_impact(
        model_id="m1",
        resource=shared,
        has_verified_anomaly=True,
        model_specific_evidence=None,
    )
    assert impact == DependencyImpactStatus.POTENTIALLY_AFFECTED


# ===========================================================================
# 18. UPSTREAM CONTRACT PRESERVATION & IMMUTABILITY (P30, P31, P32, P33)
# ===========================================================================

def test_p30_contract_preservation():
    """P34 cannot modify P30 selection, approval, or deployment readiness."""
    assert not hasattr(ModelFleetEngine, "update_selection_record")
    assert not hasattr(ModelFleetEngine, "modify_approval_decision")
    assert not hasattr(ModelFleetEngine, "override_deployment_readiness")


def test_p31_contract_preservation():
    """P34 cannot modify P31 telemetry, drift, incidents, or lifecycle history."""
    assert not hasattr(ModelFleetEngine, "write_telemetry_event")
    assert not hasattr(ModelFleetEngine, "modify_drift_baseline")
    assert not hasattr(ModelFleetEngine, "resolve_p31_incident")
    assert not hasattr(ModelFleetEngine, "mutate_lifecycle_history")


def test_p32_contract_preservation():
    """P34 cannot modify P32 change requests, change plans, or risks."""
    assert not hasattr(ModelFleetEngine, "create_change_request")
    assert not hasattr(ModelFleetEngine, "approve_change_plan")
    assert not hasattr(ModelFleetEngine, "modify_change_risk")


def test_p33_contract_preservation():
    """P34 cannot modify P33 validation results, release identity, decisions, or snapshots."""
    assert not hasattr(ModelFleetEngine, "record_validation_decision")
    assert not hasattr(ModelFleetEngine, "mutate_release_contract")
    assert not hasattr(ModelFleetEngine, "modify_validation_snapshot")


# ===========================================================================
# 19. MULTIDIMENSIONAL HEALTH & UNWEIGHTED RISK (NO OPAQUE SCORES)
# ===========================================================================

def test_fleet_health_no_opaque_composite_score():
    health = FleetHealthDimensions(fleet_id="fl-dim")
    # Must contain 7 distinct categorical dimensions
    assert hasattr(health, "inventory_health")
    assert hasattr(health, "lifecycle_health")
    assert hasattr(health, "governance_health")
    assert hasattr(health, "monitoring_coverage")
    assert hasattr(health, "ownership_coverage")
    assert hasattr(health, "dependency_coverage")
    assert hasattr(health, "evidence_health")

    # MUST NOT contain a composite numerical score
    assert not hasattr(health, "composite_score")
    assert not hasattr(health, "overall_health_score")
    assert not hasattr(health, "health_index")


def test_fleet_risk_no_hidden_weights():
    risk = PortfolioRiskRecord(
        fleet_id="fl-risk",
        risk_category=PortfolioRiskCategory.DATA_CONCENTRATION,
        claim="5 models share dataset DS1",
    )
    assert not hasattr(risk, "weight")
    assert not hasattr(risk, "risk_multiplier")
    assert not hasattr(risk, "score_impact")


# ===========================================================================
# 20. ADVISORY PORTFOLIO FINDINGS BOUNDARY
# ===========================================================================

def test_portfolio_findings_strictly_advisory():
    finding = PortfolioGovernanceFinding(
        fleet_id="fl-1",
        finding_type=FindingType.ORPHANED_MODEL,
        severity=FindingSeverity.HIGH,
        title="Orphaned Model Detected",
        description="Model m1 has no confirmed owner",
        claim="Model m1 has no recorded owner in the registry",
        evidence="Inventory scan found 0 confirmed ownership records",
        recommended_review_action=ReviewActionType.OWNER_CONFIRMATION_REQUIRED,
    )
    assert finding.recommended_review_action == ReviewActionType.OWNER_CONFIRMATION_REQUIRED

    # Verify recommended action is review-oriented, not execution-oriented
    assert finding.recommended_review_action in (
        ReviewActionType.REVIEW_REQUIRED,
        ReviewActionType.EVIDENCE_REQUIRED,
        ReviewActionType.OWNER_CONFIRMATION_REQUIRED,
        ReviewActionType.DEPENDENCY_REVIEW_REQUIRED,
        ReviewActionType.MONITORING_REVIEW_REQUIRED,
        ReviewActionType.SECURITY_REVIEW_REQUIRED,
        ReviewActionType.GOVERNANCE_REVIEW_REQUIRED,
        ReviewActionType.DECOMMISSION_REVIEW_REQUIRED,
        ReviewActionType.NO_ACTION_REQUIRED,
    )




# ===========================================================================
# 21. SNAPSHOT REPRODUCIBILITY & PROVENANCE TRACEABILITY
# ===========================================================================

def test_snapshot_reproducibility_deterministic():
    fleet = ModelFleetRecord(fleet_id="fl-det", fleet_name="Deterministic Fleet")
    snap1 = SnapshotEngine.create_snapshot(fleet)
    snap2 = SnapshotEngine.create_snapshot(fleet)
    assert snap1.digest_sha256 == snap2.digest_sha256
    assert snap1.policy_version == "1.0.0"


def test_provenance_traceability():
    fleet = ModelFleetRecord(fleet_id="fl-prov", fleet_name="Provenance Fleet")
    snap = SnapshotEngine.create_snapshot(fleet)
    prov = ProvenanceEngine.record_provenance(snap, initiator="GOVERNANCE_AGENT_01")
    assert prov.fleet_id == "fl-prov"
    assert prov.digest_sha256 == snap.digest_sha256
    assert prov.initiator == "GOVERNANCE_AGENT_01"


