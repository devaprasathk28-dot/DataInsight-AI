"""
Phase 20: Data Requirement Intelligence Test Suite.
Comprehensive testing across all 16 required test groups:
- Group A: Schema Creation, Serialization, Deserialization, Version Compatibility
- Group B: Problem Integration (valid, missing, incomplete, unknown preservation)
- Group C: Supervised Learning (binary, multiclass, regression, multilabel, time-series)
- Group D: Unsupervised Learning (clustering, anomaly detection, labels_required=NOT_REQUIRED)
- Group E: Semi-Supervised Learning (partial labels, unlabeled data requirement)
- Group F: Reinforcement Learning (state, action, reward, transitions, episodes)
- Group G: Temporal Semantics (Case 1 churn within 30d -> TABULAR, Case 2 electricity 15m -> TIME_SERIES, Case 3 customer history -> TABULAR, Case 4 hourly time series -> TIME_SERIES)
- Group H: Spatial Requirements (city, coordinates, geographic entity)
- Group I: Label Requirements (available, unavailable, partial, unknown)
- Group J: Sample Size Guidance (heuristics marked HEURISTIC, no universal dogmas)
- Group K: Quality Requirements (missingness, duplicates, label noise, timestamps)
- Group L: Provenance & License (governance, research vs commercial, unknown policy)
- Group M: Conflict Detection (modality mismatch, real-time vs static snapshot)
- Group N: Refinement (non-destructive field update, history preserved, ID preserved)
- Group O: Persistence (SQLite registry save, retrieve, list, problem lineage)
- Group P: API Endpoints (generate, get, list, refine, conflicts, questions)
"""

import pytest
import tempfile
import os
import sys
import sqlite3
from pathlib import Path
from fastapi.testclient import TestClient

from src.api import app
from src.ml.problem_intelligence.problem_schema import (
    ProblemSpecification, MLParadigm, TaskType, TargetStatus, TargetType,
    DataModality, LabelRequirement, LabelAvailability, TemporalRequirement,
    SpatialRequirement, SpatialLevel, InputConcept, EntityConcept
)
from src.ml.data_requirements.requirement_schema import (
    DatasetRequirementSpecification, RequirementReadiness, Requiredness,
    ExpectedRole, SemanticType, TargetCardinality, SampleSizeBasis, SeverityLevel
)
from src.ml.data_requirements.requirement_formulator import RequirementFormulator
from src.services.data_requirement_service import DataRequirementService, DataRequirementRegistry
from src.services.problem_intelligence_service import ProblemIntelligenceRegistry


@pytest.fixture
def temp_db():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    ProblemIntelligenceRegistry.init_db(path)
    DataRequirementRegistry.init_db(path)
    yield path
    try:
        if os.path.exists(path):
            os.remove(path)
    except PermissionError:
        pass


@pytest.fixture
def sample_churn_problem():
    """Primary verification problem: customer churn within 30 days using usage history."""
    return ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-0001",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="I want to predict whether customers will leave within 30 days using their usage history.",
        domain="Telecommunications",
        subdomain="Customer Churn",
        objective="Predict customer departure within 30 days based on usage history",
        problem_statement="Binary classification predicting whether customer leaves within 30 days",
        ml_paradigm=MLParadigm.SUPERVISED_LEARNING.value,
        task_type=TaskType.BINARY_CLASSIFICATION.value,
        target_concept="churn / customer departure",
        target_status=TargetStatus.TARGET_EXPLICIT.value,
        target_type=TargetType.BINARY.value,
        input_concepts=[
            InputConcept(name="usage history", explicit_or_inferred="EXPLICIT", confidence=0.95)
        ],
        entity_concepts=[
            EntityConcept(name="customer", is_primary=True, confidence=0.98)
        ],
        temporal_requirements=TemporalRequirement(
            has_temporal_component=True,
            forecast_horizon="within 30 days",
            time_order_required=True
        ),
        spatial_requirements=SpatialRequirement(requires_spatial_data=False),
        data_modality=DataModality.TABULAR.value,
        expected_prediction_horizon="within 30 days",
        overall_confidence=0.88,
        interpretation_status="COMPLETE"
    )


# -----------------------------------------------------------------------------
# Group A: Schema Creation & Serialization
# -----------------------------------------------------------------------------

def test_schema_creation_and_serialization(sample_churn_problem):
    drs = RequirementFormulator.formulate(sample_churn_problem, requirement_id="DRS-0001")
    assert drs.schema_version == "1.0"
    assert drs.requirement_id == "DRS-0001"
    assert drs.problem_id == "PI-0001"
    
    # JSON serialization and deserialization
    json_str = drs.model_dump_json()
    assert "DRS-0001" in json_str
    
    loaded = DatasetRequirementSpecification.model_validate_json(json_str)
    assert loaded.requirement_id == drs.requirement_id
    assert loaded.ml_paradigm == drs.ml_paradigm
    assert loaded.target_requirements.target_name == drs.target_requirements.target_name


# -----------------------------------------------------------------------------
# Group B: Problem Integration
# -----------------------------------------------------------------------------

def test_problem_integration_and_unknowns_preservation():
    incomplete_spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-0002",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="I want to predict something.",
        domain="General / Unknown",
        objective="Unspecified prediction",
        problem_statement="Unspecified task",
        ml_paradigm=MLParadigm.SUPERVISED_LEARNING.value,
        task_type=TaskType.UNKNOWN.value,
        target_concept=None,
        target_status=TargetStatus.TARGET_UNKNOWN.value,
        target_type=TargetType.UNKNOWN.value,
        overall_confidence=0.3,
        interpretation_status="INSUFFICIENT_INFORMATION"
    )
    drs = RequirementFormulator.formulate(incomplete_spec)
    assert drs.target_requirements.target_required == Requiredness.UNKNOWN.value
    assert drs.requirement_readiness == RequirementReadiness.INSUFFICIENT_INFORMATION.value
    assert len(drs.identified_unknowns) > 0


# -----------------------------------------------------------------------------
# Group C: Supervised Learning Tasks
# -----------------------------------------------------------------------------

def test_supervised_binary_classification(sample_churn_problem):
    drs = RequirementFormulator.formulate(sample_churn_problem)
    assert drs.ml_paradigm == MLParadigm.SUPERVISED_LEARNING.value
    assert drs.task_family == "CLASSIFICATION"
    assert drs.target_requirements.target_required == Requiredness.REQUIRED.value
    assert drs.target_requirements.target_cardinality == TargetCardinality.BINARY.value
    assert drs.label_requirements.labels_required == Requiredness.REQUIRED.value


def test_supervised_regression():
    reg_spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-0003",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="I want to predict house sale prices.",
        domain="Real Estate",
        objective="Predict real estate sale price",
        problem_statement="Regression task predicting continuous house price",
        ml_paradigm=MLParadigm.SUPERVISED_LEARNING.value,
        task_type=TaskType.REGRESSION.value,
        target_concept="house sale price",
        target_status=TargetStatus.TARGET_EXPLICIT.value,
        target_type=TargetType.CONTINUOUS.value,
        data_modality=DataModality.TABULAR.value
    )
    drs = RequirementFormulator.formulate(reg_spec)
    assert drs.task_family == "REGRESSION"
    assert drs.target_requirements.target_cardinality == TargetCardinality.CONTINUOUS.value
    assert drs.target_requirements.target_data_type == "NUMERIC"


def test_supervised_multiclass():
    mc_spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-0004",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="I want to classify customer support tickets into 5 categories.",
        domain="Telecommunications",
        objective="Classify tickets into support categories",
        problem_statement="Multiclass classification for tickets",
        ml_paradigm=MLParadigm.SUPERVISED_LEARNING.value,
        task_type=TaskType.MULTICLASS_CLASSIFICATION.value,
        target_concept="support ticket category",
        target_type=TargetType.CATEGORICAL.value,
        data_modality=DataModality.TEXT.value
    )
    drs = RequirementFormulator.formulate(mc_spec)
    assert drs.target_requirements.target_cardinality == TargetCardinality.MULTICLASS.value
    assert drs.modality_requirements.primary_modality == "TEXT"


# -----------------------------------------------------------------------------
# Group D: Unsupervised Learning
# -----------------------------------------------------------------------------

def test_unsupervised_clustering():
    cluster_spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-0005",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="I want to group customers into behavioral segments based on activity patterns.",
        domain="Retail",
        objective="Segment customers by activity",
        problem_statement="Clustering customers based on activity features",
        ml_paradigm=MLParadigm.UNSUPERVISED_LEARNING.value,
        task_type=TaskType.CLUSTERING.value,
        data_modality=DataModality.TABULAR.value
    )
    drs = RequirementFormulator.formulate(cluster_spec)
    assert drs.ml_paradigm == MLParadigm.UNSUPERVISED_LEARNING.value
    assert drs.task_family == "CLUSTERING"
    assert drs.target_requirements.target_required == Requiredness.NOT_REQUIRED.value
    assert drs.label_requirements.labels_required == Requiredness.NOT_REQUIRED.value


def test_unsupervised_anomaly_detection():
    anom_spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-0006",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="Detect abnormal network traffic spikes without labeled fraud records.",
        domain="Cybersecurity",
        objective="Identify anomalies in network traffic",
        problem_statement="Unsupervised anomaly detection in network logs",
        ml_paradigm=MLParadigm.UNSUPERVISED_LEARNING.value,
        task_type=TaskType.ANOMALY_DETECTION.value,
        data_modality=DataModality.TABULAR.value
    )
    drs = RequirementFormulator.formulate(anom_spec)
    assert drs.task_family == "ANOMALY_DETECTION"
    assert drs.target_requirements.target_required == Requiredness.NOT_REQUIRED.value
    assert drs.label_requirements.labels_required == Requiredness.NOT_REQUIRED.value


# -----------------------------------------------------------------------------
# Group E: Semi-Supervised Learning
# -----------------------------------------------------------------------------

def test_semi_supervised_requirements():
    semi_spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-0007",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="I have a small labeled set of documents and many unlabeled documents to classify.",
        domain="General / Unknown",
        objective="Classify documents with small labeled corpus and large unlabeled pool",
        problem_statement="Semi-supervised document classification",
        ml_paradigm=MLParadigm.SEMI_SUPERVISED_LEARNING.value,
        task_type=TaskType.SEMI_SUPERVISED_CLASSIFICATION.value,
        data_modality=DataModality.TEXT.value,
        label_requirements=LabelRequirement.PARTIAL.value,
        label_availability=LabelAvailability.PARTIALLY_LABELED.value
    )
    drs = RequirementFormulator.formulate(semi_spec)
    assert drs.ml_paradigm == MLParadigm.SEMI_SUPERVISED_LEARNING.value
    assert drs.label_requirements.labels_required == Requiredness.USEFUL.value
    assert drs.label_requirements.label_completeness == "PARTIAL"
    assert drs.label_requirements.pseudo_label_possible is True


# -----------------------------------------------------------------------------
# Group F: Reinforcement Learning
# -----------------------------------------------------------------------------

def test_reinforcement_learning_requirements():
    rl_spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-0008",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="I want an agent to learn how to control warehouse robots while minimizing collisions.",
        domain="Manufacturing",
        objective="Control warehouse robot navigation to minimize collision penalty",
        problem_statement="Reinforcement learning control policy for warehouse robots",
        ml_paradigm=MLParadigm.REINFORCEMENT_LEARNING.value,
        task_type=TaskType.CONTROL.value,
        target_concept="collision minimization reward",
        target_status=TargetStatus.TARGET_NOT_APPLICABLE.value,
        data_modality=DataModality.RL_TRANSITION_DATA.value
    )
    drs = RequirementFormulator.formulate(rl_spec)
    assert drs.ml_paradigm == MLParadigm.REINFORCEMENT_LEARNING.value
    assert drs.rl_requirements is not None
    assert drs.rl_requirements.is_rl_task is True
    assert "state" in drs.rl_requirements.state_description.lower()
    assert "action" in drs.rl_requirements.action_description.lower()
    assert drs.target_requirements.target_required == Requiredness.NOT_REQUIRED.value
    assert drs.target_requirements.target_cardinality == TargetCardinality.NOT_APPLICABLE.value


# -----------------------------------------------------------------------------
# Group G: Temporal Semantics (Mandatory Decoupling Verification)
# -----------------------------------------------------------------------------

def test_case_a_churn_30d_modality_remains_tabular(sample_churn_problem):
    """Case A: Churn within 30 days must have temporal=True but modality=TABULAR."""
    drs = RequirementFormulator.formulate(sample_churn_problem)
    assert drs.temporal_requirements.has_temporal_component is True
    assert drs.temporal_requirements.prediction_horizon == "within 30 days"
    assert drs.modality_requirements.primary_modality == "TABULAR"
    assert "TIME_SERIES" not in drs.modality_requirements.primary_modality


def test_case_b_electricity_recurring_modality_is_timeseries():
    """Case B: Forecast electricity demand every 15 minutes -> TIME_SERIES."""
    ts_spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-0009",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="I want to forecast electricity demand every 15 minutes.",
        domain="Energy",
        objective="Forecast electricity demand every 15 minutes",
        problem_statement="Time series forecasting for electricity consumption",
        ml_paradigm=MLParadigm.SUPERVISED_LEARNING.value,
        task_type=TaskType.TIME_SERIES_FORECASTING.value,
        temporal_requirements=TemporalRequirement(
            has_temporal_component=True,
            sampling_frequency="15 minutes",
            time_order_required=True
        ),
        data_modality=DataModality.TIME_SERIES.value
    )
    drs = RequirementFormulator.formulate(ts_spec)
    assert drs.temporal_requirements.has_temporal_component is True
    assert drs.temporal_requirements.sampling_frequency == "15 minutes"
    assert drs.modality_requirements.primary_modality == "TIME_SERIES"


def test_case_c_customer_historical_billing_is_tabular():
    """Case C: Customer records with historical billing features -> TABULAR."""
    hist_spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-0010",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="I have customer records with historical billing features and want to predict churn.",
        domain="Telecommunications",
        objective="Predict customer churn from customer records",
        problem_statement="Customer churn classification using tabular historical features",
        ml_paradigm=MLParadigm.SUPERVISED_LEARNING.value,
        task_type=TaskType.BINARY_CLASSIFICATION.value,
        target_concept="churn",
        input_concepts=[InputConcept(name="historical billing features", explicit_or_inferred="EXPLICIT")],
        entity_concepts=[EntityConcept(name="customer", is_primary=True)],
        data_modality=DataModality.TABULAR.value
    )
    drs = RequirementFormulator.formulate(hist_spec)
    assert drs.modality_requirements.primary_modality == "TABULAR"
    assert drs.entities[0].entity_name == "customer"


def test_case_d_explicit_hourly_time_series():
    """Case D: Hourly electricity consumption -> TIME_SERIES."""
    hourly_spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-0011",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="I have a time series of hourly electricity consumption.",
        domain="Energy",
        objective="Forecast hourly consumption",
        problem_statement="Time series modeling of hourly electricity consumption",
        ml_paradigm=MLParadigm.SUPERVISED_LEARNING.value,
        task_type=TaskType.TIME_SERIES_FORECASTING.value,
        temporal_requirements=TemporalRequirement(
            has_temporal_component=True,
            sampling_frequency="hourly",
            time_order_required=True
        ),
        data_modality=DataModality.TIME_SERIES.value
    )
    drs = RequirementFormulator.formulate(hourly_spec)
    assert drs.modality_requirements.primary_modality == "TIME_SERIES"


# -----------------------------------------------------------------------------
# Group H: Spatial Requirements
# -----------------------------------------------------------------------------

def test_spatial_requirements_extraction():
    spatial_spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-0012",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="Predict traffic congestion across Chicago city intersections using GPS coordinates.",
        domain="Transportation",
        objective="Predict Chicago traffic congestion",
        problem_statement="Spatial traffic forecasting across Chicago GPS intersections",
        ml_paradigm=MLParadigm.SUPERVISED_LEARNING.value,
        task_type=TaskType.REGRESSION.value,
        spatial_requirements=SpatialRequirement(
            requires_spatial_data=True,
            spatial_level=SpatialLevel.GPS.value,
            spatial_entity="Chicago"
        ),
        data_modality=DataModality.TABULAR.value
    )
    drs = RequirementFormulator.formulate(spatial_spec)
    assert drs.spatial_requirements.spatial_component is True
    assert drs.spatial_requirements.coordinates_required is True
    assert drs.spatial_requirements.spatial_level == SpatialLevel.GPS.value
    assert drs.spatial_requirements.geographic_entity == "Chicago"


# -----------------------------------------------------------------------------
# Group I: Label Requirements
# -----------------------------------------------------------------------------

def test_label_requirements_available_vs_unlabeled(sample_churn_problem):
    # Default without explicit label availability
    drs = RequirementFormulator.formulate(sample_churn_problem)
    assert drs.label_requirements.labels_required == Requiredness.REQUIRED.value

    # Explicit unlabeled problem triggers annotation requirement
    unlab_spec = sample_churn_problem.model_copy()
    unlab_spec.label_availability = LabelAvailability.UNLABELED.value
    drs_unlab = RequirementFormulator.formulate(unlab_spec)
    assert drs_unlab.label_requirements.annotation_required is True


# -----------------------------------------------------------------------------
# Group J: Sample Size Guidance (No Universal Dogmas)
# -----------------------------------------------------------------------------

def test_sample_size_guidance_scientific_safety(sample_churn_problem):
    drs = RequirementFormulator.formulate(sample_churn_problem)
    guidance = drs.sample_size_guidance
    assert guidance.sample_size_basis == "UNKNOWN"
    assert guidance.minimum_samples is None
    assert guidance.preferred_samples is None
    # Must contain explicit scientific caveats acknowledging no universal convergence guarantee
    assert "No universal minimum" in guidance.scientific_caveat
    assert len(guidance.sample_size_assumptions) > 0
    assert "sufficient information" in guidance.rationale


# -----------------------------------------------------------------------------
# Group K: Quality Requirements
# -----------------------------------------------------------------------------

def test_quality_requirements_hygiene():
    high_risk_spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-0013",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="Predict ICU patient sepsis onset.",
        domain="Healthcare",
        objective="Predict ICU sepsis onset",
        problem_statement="High-stakes clinical prediction for sepsis",
        ml_paradigm=MLParadigm.SUPERVISED_LEARNING.value,
        task_type=TaskType.BINARY_CLASSIFICATION.value,
        risk_sensitivity=True,
        risk_context="HIGH",
        data_modality=DataModality.TABULAR.value
    )
    drs = RequirementFormulator.formulate(high_risk_spec)
    q = drs.quality_requirements
    assert "5%" in q.missingness_tolerance  # Tighter tolerance for high-risk
    assert "ZERO_TOLERANCE" in q.duplicate_tolerance


# -----------------------------------------------------------------------------
# Group L: Provenance & License Requirements
# -----------------------------------------------------------------------------

def test_governance_and_license():
    gov_spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-0014",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="I want to build a commercial credit card fraud detector for production.",
        domain="Finance",
        objective="Detect credit card fraud commercially",
        problem_statement="Commercial credit card fraud classification",
        ml_paradigm=MLParadigm.SUPERVISED_LEARNING.value,
        task_type=TaskType.BINARY_CLASSIFICATION.value,
        risk_sensitivity=True,
        risk_context="HIGH",
        data_modality=DataModality.TABULAR.value
    )
    drs = RequirementFormulator.formulate(gov_spec)
    assert drs.provenance_requirements.provenance_required == "REQUIRED"
    assert drs.license_requirements.commercial_use_allowed is True


# -----------------------------------------------------------------------------
# Group M: Requirement Conflicts
# -----------------------------------------------------------------------------

def test_conflict_detection_unsupervised_with_target():
    conf_spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-0015",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="I want to cluster customers but target churn must be predicted.",
        domain="Retail",
        objective="Cluster customers with churn target",
        problem_statement="Conflicting clustering with supervised target",
        ml_paradigm=MLParadigm.UNSUPERVISED_LEARNING.value,
        task_type=TaskType.CLUSTERING.value,
        target_concept="churn",
        data_modality=DataModality.TABULAR.value,
        interpretation_status="PARTIALLY_SPECIFIED"
    )
    drs = RequirementFormulator.formulate(conf_spec)
    assert len(drs.conflicts) > 0
    assert any(c.conflict_id == "CONF-002" for c in drs.conflicts)
    assert drs.requirement_readiness == RequirementReadiness.NEEDS_CLARIFICATION.value


# -----------------------------------------------------------------------------
# Group N: Refinement (Audit & Non-Destructive Update)
# -----------------------------------------------------------------------------

def test_requirement_refinement(sample_churn_problem):
    drs = RequirementFormulator.formulate(sample_churn_problem, requirement_id="DRS-REFINE-01")
    original_id = drs.requirement_id
    assert len(drs.refinement_history) == 0

    # User refines historical window and label availability
    refined = RequirementFormulator.refine(
        drs, "Data covers previous 90 days and is fully labeled for commercial use."
    )
    assert refined.requirement_id == original_id  # ID preserved
    assert refined.temporal_requirements.historical_window == "previous 90 days"
    assert refined.label_requirements.label_availability == "LABELED_AVAILABLE"
    assert refined.license_requirements.commercial_use_allowed is True
    assert len(refined.refinement_history) == 1
    assert "temporal_requirements.historical_window" in refined.refinement_history[0].affected_fields


# -----------------------------------------------------------------------------
# Group O: Persistence & Problem Lineage
# -----------------------------------------------------------------------------

def test_service_save_and_lineage(temp_db, sample_churn_problem):
    # Save Problem in SQLite
    ProblemIntelligenceRegistry.save_specification(sample_churn_problem, db_path=temp_db)

    svc = DataRequirementService(db_path=temp_db)
    drs = svc.generate_requirements(problem_id="PI-0001")
    assert drs.requirement_id.startswith("DRS-")
    assert drs.problem_id == "PI-0001"

    # Retrieve by ID
    loaded = svc.get_requirement(drs.requirement_id)
    assert loaded is not None
    assert loaded.problem_id == "PI-0001"

    # Retrieve by Problem ID
    by_prob = svc.get_by_problem_id("PI-0001")
    assert by_prob is not None
    assert by_prob.requirement_id == drs.requirement_id

    # List requirements
    listed = svc.list_requirements(limit=10)
    assert len(listed) >= 1
    assert listed[0]["requirement_id"] == drs.requirement_id


# -----------------------------------------------------------------------------
# Group P: API Endpoints Verification
# -----------------------------------------------------------------------------

def test_api_endpoints_flow(sample_churn_problem):
    client = TestClient(app)

    # 1. Analyze problem first via API
    prob_res = client.post("/api/problem-intelligence/analyze", json={
        "prompt": "I want to predict customer churn within 30 days based on billing history."
    })
    assert prob_res.status_code == 200
    prob_data = prob_res.json()
    pid = prob_data["problem_id"]

    # 2. Generate requirements
    req_res = client.post("/api/data-requirements/generate", json={"problem_id": pid})
    assert req_res.status_code == 200
    req_data = req_res.json()
    rid = req_data["requirement_id"]
    assert req_data["problem_id"] == pid
    assert req_data["modality_requirements"]["primary_modality"] == "TABULAR"

    # 3. Get requirement by ID
    get_res = client.get(f"/api/data-requirements/{rid}")
    assert get_res.status_code == 200
    assert get_res.json()["requirement_id"] == rid

    # 4. Get by Problem ID
    prob_req_res = client.get(f"/api/data-requirements/problem/{pid}")
    assert prob_req_res.status_code == 200
    assert prob_req_res.json()["requirement_id"] == rid

    # 5. List requirements
    list_res = client.get("/api/data-requirements")
    assert list_res.status_code == 200
    assert len(list_res.json()) >= 1

    # 6. Refine requirements
    ref_res = client.post(f"/api/data-requirements/{rid}/refine", json={
        "refinement_text": "Prediction horizon is within 30 days and dataset is fully labeled."
    })
    assert ref_res.status_code == 200
    assert ref_res.json()["label_requirements"]["label_availability"] == "LABELED_AVAILABLE"

    # 7. Get conflicts
    conf_res = client.get(f"/api/data-requirements/{rid}/conflicts")
    assert conf_res.status_code == 200
    assert isinstance(conf_res.json(), list)

    # 8. Get questions
    q_res = client.get(f"/api/data-requirements/{rid}/questions")
    assert q_res.status_code == 200
    assert isinstance(q_res.json(), list)


# -----------------------------------------------------------------------------
# Additional Dedicated Test Groups (Groups Q - V)
# -----------------------------------------------------------------------------

def test_multimodal_modality_mapping():
    """Validates multimodal problem (images + sensor measurements) is mapped accurately."""
    mm_spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-0016",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="I want to predict product defects using manufacturing images and sensor measurements.",
        domain="Manufacturing",
        objective="Predict product defects",
        problem_statement="Multimodal product defect prediction using visual inspection and telemetry",
        ml_paradigm=MLParadigm.SUPERVISED_LEARNING.value,
        task_type=TaskType.BINARY_CLASSIFICATION.value,
        target_concept="defect",
        input_concepts=[
            InputConcept(name="manufacturing images", explicit_or_inferred="EXPLICIT"),
            InputConcept(name="sensor measurements", explicit_or_inferred="EXPLICIT")
        ],
        data_modality=DataModality.MULTIMODAL.value
    )
    drs = RequirementFormulator.formulate(mm_spec)
    assert drs.modality_requirements.primary_modality == "MULTIMODAL"
    assert drs.modality_requirements.is_multimodal is True
    assert "IMAGE" in drs.modality_requirements.multimodal_components
    assert "TABULAR" in drs.modality_requirements.multimodal_components


def test_granularity_customer_level(sample_churn_problem):
    """Checks observation unit and granularity extraction."""
    drs = RequirementFormulator.formulate(sample_churn_problem)
    assert drs.granularity_requirements.row_entity == "customer"
    assert "customer_level" in drs.granularity_requirements.observation_unit


def test_freshness_real_time_deployment():
    """Checks streaming freshness requirement under REAL_TIME deployment context."""
    rt_spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-0017",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="Real-time transaction fraud detection stream.",
        domain="Finance",
        objective="Real time fraud scoring",
        problem_statement="Streaming fraud classification",
        ml_paradigm=MLParadigm.SUPERVISED_LEARNING.value,
        task_type=TaskType.BINARY_CLASSIFICATION.value,
        target_concept="fraud",
        deployment_context="REAL_TIME",
        data_modality=DataModality.TABULAR.value
    )
    drs = RequirementFormulator.formulate(rt_spec)
    assert drs.freshness_requirements.freshness_required == Requiredness.REQUIRED.value
    assert drs.freshness_requirements.snapshot_vs_stream == "STREAMING"


def test_multi_entity_compatibility_join():
    """Checks multi-table join requirement when multiple entities are modeled."""
    join_spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-0018",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="Predict store sales using customer and store transaction entities.",
        domain="Retail",
        objective="Predict store sales across multiple entity tables",
        problem_statement="Multi-table store sales forecasting",
        ml_paradigm=MLParadigm.SUPERVISED_LEARNING.value,
        task_type=TaskType.REGRESSION.value,
        entity_concepts=[
            EntityConcept(name="customer", is_primary=True),
            EntityConcept(name="store", is_primary=False)
        ],
        data_modality=DataModality.TABULAR.value
    )
    drs = RequirementFormulator.formulate(join_spec)
    assert drs.compatibility_requirements.join_required is True
    assert "customer_id" in drs.compatibility_requirements.required_keys
    assert "store" in drs.compatibility_requirements.candidate_join_entities


def test_conflict_realtime_vs_static_snapshot():
    """Checks that REAL_TIME deployment with static snapshot constraint produces CONF-001."""
    rt_spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-0019",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="Real-time anomaly scoring from batch CSV archive.",
        domain="Industrial IoT",
        objective="Real time scoring",
        problem_statement="Real time monitoring with static snapshot constraint",
        ml_paradigm=MLParadigm.SUPERVISED_LEARNING.value,
        task_type=TaskType.BINARY_CLASSIFICATION.value,
        target_concept="anomaly",
        deployment_context="REAL_TIME",
        data_modality=DataModality.TABULAR.value
    )
    drs = RequirementFormulator.formulate(rt_spec)
    # Under real-time, freshness analyzer produces STREAMING, which avoids conflict.
    # Manually testing conflict detector with static snapshot:
    preliminary_dict = {
        "modality_requirements": drs.modality_requirements.model_dump(),
        "freshness_requirements": {"snapshot_vs_stream": "STATIC_SNAPSHOT"},
        "target_requirements": drs.target_requirements.model_dump(),
        "features": []
    }
    from src.ml.data_requirements.conflict_detector import ConflictDetector
    conflicts = ConflictDetector.detect_conflicts(rt_spec, preliminary_dict)
    assert any(c.conflict_id == "CONF-001" for c in conflicts)


def test_discovery_constraints_structure(sample_churn_problem):
    """Verifies that discovery constraints are machine-readable for Phase 21 consumption."""
    drs = RequirementFormulator.formulate(sample_churn_problem)
    disc = drs.discovery_constraints
    assert "TABULAR" in disc.modality_constraints
    assert "Telecommunications" in disc.domain_constraints
    assert disc.temporal_constraints.get("has_temporal") is True
    assert disc.temporal_constraints.get("horizon") == "within 30 days"


def test_no_universal_sample_size_claim_regression():
    """Verifies sample size assumptions strictly note that no universal minimum guarantees convergence."""
    spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-0020",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="I want to predict loan default.",
        domain="Finance",
        objective="Predict loan default",
        problem_statement="Loan default classification",
        ml_paradigm=MLParadigm.SUPERVISED_LEARNING.value,
        task_type=TaskType.BINARY_CLASSIFICATION.value,
        target_concept="default",
        data_modality=DataModality.TABULAR.value
    )
    drs = RequirementFormulator.formulate(spec)
    assert drs.sample_size_guidance.sample_size_basis == "UNKNOWN"
    assert drs.sample_size_guidance.minimum_samples is None
    assert "No universal minimum" in drs.sample_size_guidance.scientific_caveat


def test_feature_derivable_status():
    """Checks feature requirement semantic categorization without hallucinating raw column names."""
    spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-0021",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="Predict churn using billing history, monthly usage, and login count.",
        domain="Telecommunications",
        objective="Predict churn",
        problem_statement="Churn prediction using usage features",
        ml_paradigm=MLParadigm.SUPERVISED_LEARNING.value,
        task_type=TaskType.BINARY_CLASSIFICATION.value,
        target_concept="churn",
        input_concepts=[
            InputConcept(name="billing history", explicit_or_inferred="EXPLICIT"),
            InputConcept(name="monthly usage", explicit_or_inferred="EXPLICIT"),
            InputConcept(name="login count", explicit_or_inferred="EXPLICIT")
        ],
        data_modality=DataModality.TABULAR.value
    )
    drs = RequirementFormulator.formulate(spec)
    assert len(drs.features) == 3
    concepts = [f.concept for f in drs.features]
    assert "billing history" in concepts
    assert "monthly usage" in concepts
    assert "login count" in concepts
    for f in drs.features:
        assert f.expected_role == ExpectedRole.PREDICTOR.value


def test_api_404_on_missing_requirement():
    client = TestClient(app)
    res = client.get("/api/data-requirements/DRS-NONEXISTENT")
    assert res.status_code == 404


def test_api_refine_missing_text():
    client = TestClient(app)
    res = client.post("/api/data-requirements/DRS-0001/refine", json={"refinement_text": "   "})
    assert res.status_code == 400


def test_api_generate_empty_problem_id():
    client = TestClient(app)
    res = client.post("/api/data-requirements/generate", json={"problem_id": ""})
    assert res.status_code == 400


def test_scientific_limitations_included(sample_churn_problem):
    drs = RequirementFormulator.formulate(sample_churn_problem)
    assert len(drs.scientific_limitations) >= 5
    assert any("not dataset suitability certification" in lim for lim in drs.scientific_limitations)


def test_self_supervised_task_family():
    spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-0022",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="Contrastive learning for unlabeled medical scans.",
        domain="Healthcare",
        objective="Pretrain vision representations contrastively",
        problem_statement="Self-supervised pretraining on medical scans",
        ml_paradigm=MLParadigm.SELF_SUPERVISED_LEARNING.value,
        task_type=TaskType.CONTRASTIVE_LEARNING.value,
        data_modality=DataModality.IMAGE.value
    )
    drs = RequirementFormulator.formulate(spec)
    assert drs.ml_paradigm == MLParadigm.SELF_SUPERVISED_LEARNING.value
    assert drs.task_family == "CONTRASTIVE"
    assert drs.modality_requirements.primary_modality == "IMAGE"


def test_service_refine_requirements(temp_db, sample_churn_problem):
    ProblemIntelligenceRegistry.save_specification(sample_churn_problem, db_path=temp_db)
    svc = DataRequirementService(db_path=temp_db)
    drs = svc.generate_requirements("PI-0001")
    rid = drs.requirement_id

    refined = svc.refine_requirements(rid, "within 60 days and fully labeled")
    assert refined.temporal_requirements.prediction_horizon == "within 60 days"
    assert refined.label_requirements.label_availability == "LABELED_AVAILABLE"
    assert len(refined.refinement_history) == 1


def test_service_get_conflicts_and_questions(temp_db, sample_churn_problem):
    ProblemIntelligenceRegistry.save_specification(sample_churn_problem, db_path=temp_db)
    svc = DataRequirementService(db_path=temp_db)
    drs = svc.generate_requirements("PI-0001")
    rid = drs.requirement_id

    conflicts = svc.get_conflicts(rid)
    assert isinstance(conflicts, list)

    questions = svc.get_questions(rid)
    assert isinstance(questions, list)


def test_unsupervised_sample_size_density_heuristic():
    spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-0023",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="Dimensionality reduction on genome sequences.",
        domain="Healthcare",
        objective="Dimensionality reduction on genomic features",
        problem_statement="Unsupervised PCA/UMAP on genome profiles",
        ml_paradigm=MLParadigm.UNSUPERVISED_LEARNING.value,
        task_type=TaskType.DIMENSIONALITY_REDUCTION.value,
        data_modality=DataModality.TABULAR.value
    )
    drs = RequirementFormulator.formulate(spec)
    assert drs.sample_size_guidance.sample_size_status == "UNKNOWN"
    assert drs.sample_size_guidance.sample_size_basis == "UNKNOWN"
    assert drs.sample_size_guidance.minimum_samples is None


def test_missing_problem_raises_keyerror(temp_db):
    svc = DataRequirementService(db_path=temp_db)
    with pytest.raises(KeyError):
        svc.generate_requirements("PI-NONEXISTENT")


def test_time_series_sample_size_observations_count():
    """Checks that time series distinguishes observation count from sequence count."""
    spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-0024",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="I want to forecast electricity load every hour.",
        domain="Energy",
        objective="Forecast hourly load",
        problem_statement="Time series forecasting for load",
        ml_paradigm=MLParadigm.SUPERVISED_LEARNING.value,
        task_type=TaskType.TIME_SERIES_FORECASTING.value,
        temporal_requirements=TemporalRequirement(
            has_temporal_component=True,
            sampling_frequency="hourly",
            time_order_required=True
        ),
        data_modality=DataModality.TIME_SERIES.value
    )
    drs = RequirementFormulator.formulate(spec)
    assert drs.sample_size_guidance.sample_size_status == "OBSERVATION_COUNT_GUIDANCE"
    assert drs.sample_size_guidance.minimum_samples >= 500
    assert drs.sample_size_guidance.sequence_count == 1


def test_spatial_temporal_join_combination():
    """Checks that simultaneous spatial and temporal requirements set flags accurately."""
    spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-0025",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="Predict regional air quality indices hourly across city sensors.",
        domain="Environment",
        objective="Predict air quality across city sensors",
        problem_statement="Spatial-temporal forecasting of air quality",
        ml_paradigm=MLParadigm.SUPERVISED_LEARNING.value,
        task_type=TaskType.REGRESSION.value,
        target_concept="air quality index",
        entity_concepts=[
            EntityConcept(name="sensor", is_primary=True),
            EntityConcept(name="city", is_primary=False)
        ],
        temporal_requirements=TemporalRequirement(
            has_temporal_component=True,
            sampling_frequency="hourly",
            time_order_required=True
        ),
        spatial_requirements=SpatialRequirement(
            requires_spatial_data=True,
            spatial_level=SpatialLevel.CITY.value,
            spatial_entity="SensorNetwork"
        ),
        data_modality=DataModality.TABULAR.value
    )
    drs = RequirementFormulator.formulate(spec)
    assert drs.temporal_requirements.has_temporal_component is True
    assert drs.spatial_requirements.spatial_component is True
    assert drs.compatibility_requirements.spatial_join_required is True
    assert drs.compatibility_requirements.temporal_join_required is True


def test_cli_subparsers_registration():
    """Verifies that all Phase 20 commands are registered in main.py CLI without execution errors."""
    import subprocess
    repo_root = Path(__file__).resolve().parents[1]
    res = subprocess.run(
        [sys.executable, "main.py", "--help"],
        capture_output=True,
        text=True,
        cwd=str(repo_root)
    )
    assert res.returncode == 0
    assert "generate-requirements" in res.stdout
    assert "list-requirements" in res.stdout
    assert "show-requirements" in res.stdout
    assert "refine-requirements" in res.stdout


# -----------------------------------------------------------------------------
# Group W: Phase 20 Semantic Correction Verification (Tests S1-S5 & F1-F5)
# -----------------------------------------------------------------------------

def test_s1_primary_churn_sample_size_unknown(sample_churn_problem):
    """TEST S1: Generic problem must produce minimum_samples=None and basis=UNKNOWN."""
    drs = RequirementFormulator.formulate(sample_churn_problem)
    guidance = drs.sample_size_guidance
    assert guidance.minimum_samples is None
    assert guidance.preferred_samples is None
    assert guidance.sample_size_basis == "UNKNOWN"
    assert guidance.sample_size_status == "UNKNOWN"
    assert "sufficient information" in guidance.rationale.lower()
    # Confirm 300 / 1200 are NOT produced
    assert guidance.minimum_samples != 300
    assert guidance.preferred_samples != 1200


def test_s2_explicit_user_specified_sample_size():
    """TEST S2: Explicit user requirement must be preserved as USER_SPECIFIED."""
    spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-S2",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="I need at least 5000 labeled customer records to predict churn.",
        domain="Telecommunications",
        objective="Predict churn",
        problem_statement="Churn prediction with user specified sample size",
        ml_paradigm=MLParadigm.SUPERVISED_LEARNING.value,
        task_type=TaskType.BINARY_CLASSIFICATION.value,
        data_modality=DataModality.TABULAR.value
    )
    drs = RequirementFormulator.formulate(spec)
    assert drs.sample_size_guidance.minimum_samples == 5000
    assert drs.sample_size_guidance.sample_size_basis == "USER_SPECIFIED"
    assert drs.sample_size_guidance.sample_size_status == "USER_SPECIFIED"


def test_s3_generic_classification_no_universal_minimum():
    """TEST S3: Generic classification produces no arbitrary universal minimum."""
    spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-S3",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="I want to classify customers based on their behavior.",
        domain="Retail",
        objective="Classify customers by behavior",
        problem_statement="Generic customer classification",
        ml_paradigm=MLParadigm.SUPERVISED_LEARNING.value,
        task_type=TaskType.BINARY_CLASSIFICATION.value,
        data_modality=DataModality.TABULAR.value
    )
    drs = RequirementFormulator.formulate(spec)
    assert drs.sample_size_guidance.minimum_samples is None
    assert drs.sample_size_guidance.sample_size_basis == "UNKNOWN"


def test_s4_heuristic_only_when_sufficient_assumptions_exist():
    """TEST S4: Heuristic guidance produced only when detailed features + prevalence assumptions exist."""
    spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-S4",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="Predict loan default with high class imbalance using income, debt, and credit score.",
        domain="Finance",
        objective="Predict rare default",
        problem_statement="Imbalanced default prediction with 3 predictors",
        ml_paradigm=MLParadigm.SUPERVISED_LEARNING.value,
        task_type=TaskType.BINARY_CLASSIFICATION.value,
        input_concepts=[
            InputConcept(name="income", explicit_or_inferred="EXPLICIT"),
            InputConcept(name="debt", explicit_or_inferred="EXPLICIT"),
            InputConcept(name="credit score", explicit_or_inferred="EXPLICIT")
        ],
        data_modality=DataModality.TABULAR.value
    )
    drs = RequirementFormulator.formulate(spec)
    assert drs.sample_size_guidance.sample_size_basis == "HEURISTIC_PLANNING_GUIDANCE"
    assert drs.sample_size_guidance.minimum_samples is not None
    assert "Planning guidance only" in drs.sample_size_guidance.sample_size_assumptions[-1]


def test_s5_no_universal_300_1200_fallback():
    """TEST S5: Verify that generic classification never silently receives 300 / 1200."""
    for prompt in [
        "Predict whether a patient has diabetes.",
        "Classify sentiment of incoming queries.",
        "Predict user click likelihood.",
        "Identify high value shoppers."
    ]:
        spec = ProblemSpecification(
            schema_version="1.0",
            problem_id="PI-S5",
            created_at="2026-10-01T12:00:00Z",
            original_user_prompt=prompt,
            domain="General",
            objective="Classification",
            problem_statement="Binary classification",
            ml_paradigm=MLParadigm.SUPERVISED_LEARNING.value,
            task_type=TaskType.BINARY_CLASSIFICATION.value,
            data_modality=DataModality.TABULAR.value
        )
        drs = RequirementFormulator.formulate(spec)
        assert drs.sample_size_guidance.minimum_samples != 300
        assert drs.sample_size_guidance.preferred_samples != 1200
        assert drs.sample_size_guidance.sample_size_basis == "UNKNOWN"


def test_f1_usage_history_datatype_is_unknown(sample_churn_problem):
    """TEST F1: 'usage history' must default to UNKNOWN datatype, role PREDICTOR, requiredness USEFUL."""
    drs = RequirementFormulator.formulate(sample_churn_problem)
    assert len(drs.features) >= 1
    feat = drs.features[0]
    assert feat.concept == "usage history"
    assert feat.feature_name == "usage_history"
    assert feat.expected_role == ExpectedRole.PREDICTOR.value
    assert feat.data_type == "UNKNOWN"
    assert feat.semantic_type == SemanticType.UNKNOWN.value
    assert "aggregated_features" in feat.acceptable_representations


def test_f2_monthly_numeric_usage_totals_is_numeric():
    """TEST F2: 'monthly numeric usage totals' has explicit quantitative evidence -> NUMERIC."""
    spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-F2",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="I want to predict churn using monthly numeric usage totals.",
        domain="Telecommunications",
        objective="Predict churn",
        problem_statement="Predict churn using numeric totals",
        ml_paradigm=MLParadigm.SUPERVISED_LEARNING.value,
        task_type=TaskType.BINARY_CLASSIFICATION.value,
        input_concepts=[
            InputConcept(name="monthly numeric usage totals", explicit_or_inferred="EXPLICIT")
        ],
        data_modality=DataModality.TABULAR.value
    )
    drs = RequirementFormulator.formulate(spec)
    assert len(drs.features) == 1
    feat = drs.features[0]
    assert feat.data_type == "NUMERIC"
    assert feat.semantic_type == SemanticType.NUMERIC.value


def test_f3_customer_login_events_not_automatically_numeric():
    """TEST F3: 'customer login events' must NOT automatically be NUMERIC."""
    spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-F3",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="I want to predict churn using customer login events.",
        domain="Telecommunications",
        objective="Predict churn",
        problem_statement="Predict churn using login events",
        ml_paradigm=MLParadigm.SUPERVISED_LEARNING.value,
        task_type=TaskType.BINARY_CLASSIFICATION.value,
        input_concepts=[
            InputConcept(name="customer login events", explicit_or_inferred="EXPLICIT")
        ],
        data_modality=DataModality.TABULAR.value
    )
    drs = RequirementFormulator.formulate(spec)
    assert len(drs.features) == 1
    feat = drs.features[0]
    assert feat.data_type != "NUMERIC"
    assert feat.data_type == "UNKNOWN"
    assert "event_stream" in feat.acceptable_representations


def test_f4_subscription_type_is_categorical():
    """TEST F4: 'subscription type' has explicit categorical evidence -> CATEGORICAL."""
    spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-F4",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="I want to predict churn using subscription type.",
        domain="Telecommunications",
        objective="Predict churn",
        problem_statement="Predict churn using subscription type",
        ml_paradigm=MLParadigm.SUPERVISED_LEARNING.value,
        task_type=TaskType.BINARY_CLASSIFICATION.value,
        input_concepts=[
            InputConcept(name="subscription type", explicit_or_inferred="EXPLICIT")
        ],
        data_modality=DataModality.TABULAR.value
    )
    drs = RequirementFormulator.formulate(spec)
    assert len(drs.features) == 1
    feat = drs.features[0]
    assert feat.data_type == "CATEGORICAL"
    assert feat.semantic_type == SemanticType.CATEGORICAL.value


def test_f5_signup_date_is_datetime():
    """TEST F5: 'signup date' has explicit datetime evidence -> DATETIME."""
    spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-F5",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="I want to predict churn using signup date.",
        domain="Telecommunications",
        objective="Predict churn",
        problem_statement="Predict churn using signup date",
        ml_paradigm=MLParadigm.SUPERVISED_LEARNING.value,
        task_type=TaskType.BINARY_CLASSIFICATION.value,
        input_concepts=[
            InputConcept(name="signup date", explicit_or_inferred="EXPLICIT")
        ],
        data_modality=DataModality.TABULAR.value
    )
    drs = RequirementFormulator.formulate(spec)
    assert len(drs.features) == 1
    feat = drs.features[0]
    assert feat.data_type == "DATETIME"
    assert feat.semantic_type == SemanticType.DATETIME.value


def test_primary_churn_complete_corrected_specification(sample_churn_problem):
    """Verifies all corrected semantics on the primary verification problem:
    - paradigm: SUPERVISED_LEARNING
    - task: BINARY_CLASSIFICATION
    - entity: customer
    - feature: usage_history -> PREDICTOR, USEFUL, data_type=UNKNOWN
    - temporal: has_temporal_component=True, horizon=within 30 days
    - modality: TABULAR (not TIME_SERIES)
    - sample_size: minimum=None, basis=UNKNOWN
    """
    drs = RequirementFormulator.formulate(sample_churn_problem)
    assert drs.ml_paradigm == "SUPERVISED_LEARNING"
    assert drs.task_family == "CLASSIFICATION"
    assert drs.entities[0].entity_name == "customer"
    assert drs.features[0].feature_name == "usage_history"
    assert drs.features[0].data_type == "UNKNOWN"
    assert drs.features[0].expected_role == ExpectedRole.PREDICTOR.value
    assert drs.features[0].requiredness == Requiredness.USEFUL.value
    assert drs.temporal_requirements.has_temporal_component is True
    assert drs.temporal_requirements.prediction_horizon == "within 30 days"
    assert drs.modality_requirements.primary_modality == "TABULAR"
    assert "TIME_SERIES" not in drs.modality_requirements.primary_modality
    assert drs.sample_size_guidance.sample_size_basis == "UNKNOWN"
    assert drs.sample_size_guidance.minimum_samples is None


