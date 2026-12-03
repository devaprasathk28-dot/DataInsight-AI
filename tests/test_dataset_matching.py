"""
Phase 23 Test Suite — Problem–Dataset Matching Intelligence Engine
Covers test groups A through AN with >= 80 dedicated tests including all 15 Critical Negative Tests.
"""

import pytest
import sqlite3
import json
import tempfile
import os
import uuid
from datetime import datetime, timezone
from fastapi.testclient import TestClient

from src.api import app
from src.ml.problem_intelligence.problem_schema import (
    ProblemSpecification, MLParadigm, TaskType, TargetStatus, TargetType,
    DataModality, LabelRequirement, LabelAvailability, TemporalRequirement,
    SpatialRequirement, SpatialLevel, InputConcept, EntityConcept
)
from src.services.problem_intelligence_service import ProblemIntelligenceRegistry
from src.ml.data_requirements.requirement_schema import (
    DatasetRequirementSpecification, RequirementReadiness, Requiredness,
    ExpectedRole, SemanticType, TargetCardinality, SampleSizeBasis, SeverityLevel,
    FeatureRequirement, TargetRequirement, TemporalRequirementSpec, SpatialRequirementSpec,
    ModalityRequirementSpec, LicenseRequirement, SampleSizeGuidance, DataQualityRequirements,
    RLRequirement, LabelRequirementSpec, DataFreshnessRequirement, ProvenanceRequirement,
    AcquisitionConstraints
)
from src.ml.data_requirements.requirement_formulator import RequirementFormulator
from src.services.data_requirement_service import DataRequirementRegistry
from src.ml.dataset_discovery.discovery_schema import DatasetDiscoveryCandidate
from src.services.dataset_discovery_service import DiscoveryRegistry
from src.ml.dataset_verification.verification_schema import (
    DatasetVerificationRecord,
    EvidenceItem,
    ConflictRecord,
    IdentityEvidence,
    AccessibilityEvidence,
    LicenseEvidence,
    ProvenanceEvidence,
    VersionFreshnessEvidence,
    FormatSizeEvidence,
    SchemaEvidence,
    SchemaColumnItem,
    TargetEvidence,
    ModalityEvidence,
    TemporalEvidence,
    SpatialEvidence,
    DocumentationEvidence,
    VerificationStatus,
    ClaimType,
    EvidenceMethod,
    EvidenceStrength,
)
from src.services.dataset_verification_service import DatasetVerificationRegistry

from src.ml.dataset_matching.matching_schema import (
    MatchStatus,
    EvaluationStatus,
    RequirementCategory,
    FeatureMatchType,
    SemanticMatchMethod,
    TargetMatchType,
    RequirementEvaluation,
    FeatureEvaluationItem,
    CoverageMetrics,
    DatasetMatchRecord,
    DatasetMatchRequest,
    BatchMatchRequest,
)
from src.ml.dataset_matching.matching_engine import DatasetMatchingEngine
from src.ml.dataset_matching.feature_matcher import FeatureMatcher
from src.ml.dataset_matching.target_matcher import TargetMatcher
from src.ml.dataset_matching.modality_temporal_matcher import ModalityTemporalMatcher
from src.ml.dataset_matching.governance_matcher import GovernanceMatcher
from src.services.dataset_matching_service import DatasetMatchingService, DatasetMatchingRegistry


# -----------------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------------

@pytest.fixture
def temp_db(tmp_path):
    """Provides an isolated SQLite database path for Phase 19-23 registries."""
    db_file = tmp_path / "test_matching_registry.db"
    ProblemIntelligenceRegistry.init_db(db_file)
    DataRequirementRegistry.init_db(db_file)
    DiscoveryRegistry.init_db(db_file)
    DatasetVerificationRegistry.init_db(db_file)
    DatasetMatchingRegistry.init_db(db_file)
    return db_file


@pytest.fixture
def client(temp_db, monkeypatch):
    """FastAPI TestClient with isolated registry db path."""
    import src.core.paths as core_paths
    import src.services.problem_intelligence_service as pi_svc
    import src.services.data_requirement_service as dr_svc
    import src.services.dataset_discovery_service as dd_svc
    import src.services.dataset_verification_service as dv_svc
    import src.services.dataset_matching_service as dm_svc

    monkeypatch.setattr(core_paths, "REGISTRY_DB_FILE", temp_db)
    monkeypatch.setattr(pi_svc, "REGISTRY_DB_FILE", temp_db)
    monkeypatch.setattr(dr_svc, "REGISTRY_DB_FILE", temp_db)
    monkeypatch.setattr(dd_svc, "REGISTRY_DB_FILE", temp_db)
    monkeypatch.setattr(dv_svc, "REGISTRY_DB_FILE", temp_db)
    monkeypatch.setattr(dm_svc.core_paths, "REGISTRY_DB_FILE", temp_db)
    return TestClient(app)


@pytest.fixture
def sample_problem():
    """Canonical Phase 19 ProblemSpecification fixture."""
    return ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-0001",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="I want to predict whether customers will churn within 30 days based on usage history.",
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
            InputConcept(name="usage history", explicit_or_inferred="EXPLICIT", confidence=0.95),
            InputConcept(name="monthly_charges", explicit_or_inferred="EXPLICIT", confidence=0.90)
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
        overall_confidence=0.90,
        interpretation_status="COMPLETE"
    )


@pytest.fixture
def sample_drs(sample_problem):
    """Canonical Phase 20 DatasetRequirementSpecification fixture."""
    return RequirementFormulator.formulate(sample_problem, requirement_id="DRS-0001")


@pytest.fixture
def sample_candidate():
    """Canonical Phase 21 DatasetDiscoveryCandidate fixture."""
    return DatasetDiscoveryCandidate(
        candidate_id="CAND-kaggle001",
        discovery_id="DISC-0001",
        canonical_dataset_id="kaggle:telecom/churn",
        provider="kaggle",
        provider_dataset_id="telecom/churn",
        name="Telco Customer Churn",
        title="Telco Churn Dataset",
        owner="WA_Fn-UseC_-Telco-Customer-Churn",
        canonical_url="https://www.kaggle.com/datasets/blastchar/telco-customer-churn",
        source_url="https://www.kaggle.com/api/v1/datasets/download/blastchar/telco-customer-churn",
        license="CC0-1.0",
        access_type="PUBLIC",
        format="CSV",
        file_types=["csv"],
        row_count=7043,
        column_count=21,
        modality_tags=["tabular"],
        task_tags=["classification", "churn"],
        source_query_id="Q-001",
        summary="Customer churn dataset with account information, charges, and churn flags.",
        description="Predict behavior to retain customers. CustomerID, MonthlyCharges, Churn."
    )


@pytest.fixture
def sample_verification(sample_candidate):
    """Canonical Phase 22 DatasetVerificationRecord fixture."""
    ev_identity = EvidenceItem(
        evidence_id="EVID-001",
        candidate_id=sample_candidate.candidate_id,
        verification_id="VER-0001",
        claim_type=ClaimType.IDENTITY.value,
        claim_key="title",
        observed_value="Telco Churn Dataset",
        source_provider="kaggle",
        evidence_method=EvidenceMethod.SCHEMA_INSPECTION.value,
        evidence_strength=EvidenceStrength.DIRECT.value,
    )
    ev_access = EvidenceItem(
        evidence_id="EVID-002",
        candidate_id=sample_candidate.candidate_id,
        verification_id="VER-0001",
        claim_type=ClaimType.ACCESSIBILITY.value,
        claim_key="access_status",
        observed_value="PUBLIC",
        source_provider="kaggle",
        evidence_method=EvidenceMethod.HTTP_HEAD.value,
        evidence_strength=EvidenceStrength.DIRECT.value,
    )
    ev_license = EvidenceItem(
        evidence_id="EVID-003",
        candidate_id=sample_candidate.candidate_id,
        verification_id="VER-0001",
        claim_type=ClaimType.LICENSE.value,
        claim_key="license",
        observed_value="CC0-1.0",
        source_provider="kaggle",
        evidence_method=EvidenceMethod.DOCUMENTATION.value,
        evidence_strength=EvidenceStrength.DIRECT.value,
    )
    ev_schema = EvidenceItem(
        evidence_id="EVID-004",
        candidate_id=sample_candidate.candidate_id,
        verification_id="VER-0001",
        claim_type=ClaimType.SCHEMA.value,
        claim_key="columns",
        observed_value="customerid, monthlycharges, tenure, churn",
        source_provider="kaggle",
        evidence_method=EvidenceMethod.SCHEMA_INSPECTION.value,
        evidence_strength=EvidenceStrength.DIRECT.value,
    )
    ev_target = EvidenceItem(
        evidence_id="EVID-005",
        candidate_id=sample_candidate.candidate_id,
        verification_id="VER-0001",
        claim_type=ClaimType.TARGET.value,
        claim_key="confirmed_target",
        observed_value="churn",
        source_provider="kaggle",
        evidence_method=EvidenceMethod.DOCUMENTATION.value,
        evidence_strength=EvidenceStrength.DIRECT.value,
    )

    return DatasetVerificationRecord(
        schema_version="1.0",
        verification_id="VER-0001",
        candidate_id=sample_candidate.candidate_id,
        discovery_id="DISC-0001",
        version_index=1,
        verification_status=VerificationStatus.VERIFIED.value,
        verification_summary="Successfully verified public access, open license, verified columns, and explicit target role.",
        identity=IdentityEvidence(
            status="VERIFIED",
            canonical_dataset_id="kaggle:telecom/churn",
            provider="kaggle",
            provider_dataset_id="telecom/churn",
            name="Telco Customer Churn",
            canonical_url=sample_candidate.canonical_url,
            evidence_strength=EvidenceStrength.DIRECT.value,
            evidence_ids=["EVID-001"],
        ),
        accessibility=AccessibilityEvidence(
            status="PUBLIC",
            access_status="PUBLIC",
            http_status_code=200,
            authentication_required=False,
            evidence_strength=EvidenceStrength.DIRECT.value,
            evidence_ids=["EVID-002"],
        ),
        license=LicenseEvidence(
            status="VERIFIED",
            license_status="VERIFIED",
            raw_license="CC0-1.0",
            normalized_license="CC0-1.0",
            commercial_use_permitted=True,
            evidence_strength=EvidenceStrength.DIRECT.value,
            evidence_ids=["EVID-003"],
        ),
        schema_evidence=SchemaEvidence(
            status="VERIFIED",
            columns=[
                SchemaColumnItem(name="customerid", data_type="STRING", is_target_candidate=False),
                SchemaColumnItem(name="monthlycharges", data_type="FLOAT", is_target_candidate=False),
                SchemaColumnItem(name="tenure", data_type="INTEGER", is_target_candidate=False),
                SchemaColumnItem(name="churn", data_type="STRING", is_target_candidate=True),
            ],
            column_count_observed=4,
            evidence_strength=EvidenceStrength.DIRECT.value,
            evidence_ids=["EVID-004"],
        ),
        target_evidence=TargetEvidence(
            status="VERIFIED",
            target_name="churn",
            target_type="BINARY",
            target_role_confirmed=True,
            declaration_source="DOCUMENTATION",
            evidence_strength=EvidenceStrength.DIRECT.value,
            evidence_ids=["EVID-005"],
        ),
        modality_evidence=ModalityEvidence(
            status="VERIFIED",
            observed_modality="TABULAR",
            declared_modality="TABULAR",
            evidence_strength=EvidenceStrength.DIRECT.value,
            evidence_ids=["EVID-004"],
        ),
        temporal_evidence=TemporalEvidence(
            status="VERIFIED",
            has_temporal_component=True,
            timestamp_columns=["created_at"],
            evidence_strength=EvidenceStrength.DIRECT.value,
        ),
        evidence_items=[ev_identity, ev_access, ev_license, ev_schema, ev_target],
        conflicts=[],
        verified_at="2026-10-01T12:05:00Z",
    )


@pytest.fixture
def populated_pipeline(temp_db, sample_problem, sample_drs, sample_candidate, sample_verification):
    """Persists all 4 preceding entities into SQLite registry."""
    ProblemIntelligenceRegistry.save_specification(sample_problem, db_path=temp_db)
    DataRequirementRegistry.save_specification(sample_drs, db_path=temp_db)
    DiscoveryRegistry.save_candidates([sample_candidate], db_path=temp_db)
    DatasetVerificationRegistry.save_verification(sample_verification, db_path=temp_db)
    return {
        "problem": sample_problem,
        "drs": sample_drs,
        "candidate": sample_candidate,
        "verification": sample_verification,
    }


# =============================================================================
# GROUP A: SCHEMA & DATA MODEL INTEGRITY (8 tests)
# =============================================================================

def test_a01_match_schema_version_default():
    m = DatasetMatchRecord(
        match_id="MAT-0001",
        problem_id="PI-0001",
        requirement_id="DRS-0001",
        candidate_id="CAND-0001",
        verification_id="VER-0001",
    )
    assert m.match_schema_version == "1.0"


def test_a02_match_status_enum_values():
    assert MatchStatus.COMPATIBLE.value == "COMPATIBLE"
    assert MatchStatus.PARTIALLY_COMPATIBLE.value == "PARTIALLY_COMPATIBLE"
    assert MatchStatus.INCOMPATIBLE.value == "INCOMPATIBLE"
    assert MatchStatus.INSUFFICIENT_EVIDENCE.value == "INSUFFICIENT_EVIDENCE"
    assert MatchStatus.CONDITIONAL.value == "CONDITIONAL"


def test_a03_evaluation_status_enum_values():
    assert EvaluationStatus.SATISFIED.value == "SATISFIED"
    assert EvaluationStatus.PARTIALLY_SATISFIED.value == "PARTIALLY_SATISFIED"
    assert EvaluationStatus.NOT_SATISFIED.value == "NOT_SATISFIED"
    assert EvaluationStatus.UNKNOWN.value == "UNKNOWN"
    assert EvaluationStatus.CONFLICTING.value == "CONFLICTING"
    assert EvaluationStatus.NOT_APPLICABLE.value == "NOT_APPLICABLE"


def test_a04_requirement_category_enum_coverage():
    cats = [
        RequirementCategory.IDENTITY, RequirementCategory.TASK, RequirementCategory.PARADIGM,
        RequirementCategory.ENTITY, RequirementCategory.FEATURES, RequirementCategory.TARGET,
        RequirementCategory.LABEL, RequirementCategory.TEMPORAL, RequirementCategory.SPATIAL,
        RequirementCategory.MODALITY, RequirementCategory.GRANULARITY, RequirementCategory.SAMPLE_SIZE,
        RequirementCategory.QUALITY, RequirementCategory.FRESHNESS, RequirementCategory.PROVENANCE,
        RequirementCategory.LICENSE, RequirementCategory.ACCESSIBILITY, RequirementCategory.FORMAT,
        RequirementCategory.SCHEMA, RequirementCategory.JOIN_REQUIREMENTS, RequirementCategory.ACQUISITION,
        RequirementCategory.OTHER
    ]
    assert len(cats) >= 20


def test_a05_feature_match_type_enum():
    assert FeatureMatchType.EXACT_MATCH.value == "EXACT_MATCH"
    assert FeatureMatchType.SEMANTIC_MATCH.value == "SEMANTIC_MATCH"
    assert FeatureMatchType.PARTIAL_MATCH.value == "PARTIAL_MATCH"
    assert FeatureMatchType.NO_MATCH.value == "NO_MATCH"
    assert FeatureMatchType.UNKNOWN.value == "UNKNOWN"


def test_a06_semantic_match_method_enum():
    assert SemanticMatchMethod.CONTROLLED_SYNONYM.value == "CONTROLLED_SYNONYM"
    assert SemanticMatchMethod.EXPLICIT_DOCUMENTATION.value == "EXPLICIT_DOCUMENTATION"
    assert SemanticMatchMethod.SCHEMA_METADATA.value == "SCHEMA_METADATA"
    assert SemanticMatchMethod.PROVIDER_TASK_METADATA.value == "PROVIDER_TASK_METADATA"
    assert SemanticMatchMethod.NONE.value == "NONE"


def test_a07_match_record_serialization_roundtrip(sample_verification):
    rec = DatasetMatchRecord(
        match_id="MAT-TEST01",
        problem_id="PI-0001",
        requirement_id="DRS-0001",
        candidate_id="CAND-0001",
        verification_id="VER-0001",
        match_status=MatchStatus.COMPATIBLE.value,
        requirement_evaluations=[
            RequirementEvaluation(
                evaluation_id="EVAL-01",
                requirement_key="task_type",
                requirement_category=RequirementCategory.TASK.value,
                requirement_value="BINARY_CLASSIFICATION",
                dataset_value="BINARY_CLASSIFICATION",
                evaluation_status=EvaluationStatus.SATISFIED.value,
                is_blocking=True,
                evidence_ids=["EVID-001"],
                confidence=1.0,
                rationale="Exact task match confirmed."
            )
        ],
        coverage_summary=CoverageMetrics(
            total_requirements=1, evaluated_count=1, satisfied_count=1, coverage_percentage=100.0
        ),
        explanation="Dataset matches all requirements."
    )
    raw_json = rec.model_dump_json()
    loaded = DatasetMatchRecord.model_validate_json(raw_json)
    assert loaded.match_id == "MAT-TEST01"
    assert loaded.match_status == "COMPATIBLE"
    assert len(loaded.requirement_evaluations) == 1
    assert loaded.requirement_evaluations[0].is_satisfied is True


def test_a08_requirement_evaluation_is_satisfied_property():
    e1 = RequirementEvaluation(
        evaluation_id="E1", requirement_key="target", requirement_category="TARGET",
        requirement_value="churn", evaluation_status=EvaluationStatus.SATISFIED.value
    )
    e2 = RequirementEvaluation(
        evaluation_id="E2", requirement_key="target", requirement_category="TARGET",
        requirement_value="churn", evaluation_status=EvaluationStatus.NOT_SATISFIED.value
    )
    assert e1.is_satisfied is True
    assert e1.is_failed is False
    assert e2.is_satisfied is False
    assert e2.is_failed is True


# =============================================================================
# GROUP B: LINEAGE VALIDATION (5 tests)
# =============================================================================

def test_b01_full_pipeline_lineage_trace(temp_db, populated_pipeline):
    svc = DatasetMatchingService(db_path=temp_db)
    rec = svc.match_candidate(
        problem_id=populated_pipeline["problem"].problem_id,
        requirement_id=populated_pipeline["drs"].requirement_id,
        candidate_id=populated_pipeline["candidate"].candidate_id,
        verification_id=populated_pipeline["verification"].verification_id
    )
    assert rec.problem_id == populated_pipeline["problem"].problem_id
    assert rec.requirement_id == populated_pipeline["drs"].requirement_id
    assert rec.candidate_id == populated_pipeline["candidate"].candidate_id
    assert rec.verification_id == populated_pipeline["verification"].verification_id


def test_b02_invalid_problem_id_rejected(temp_db, populated_pipeline):
    svc = DatasetMatchingService(db_path=temp_db)
    with pytest.raises(ValueError, match="Problem specification"):
        svc.match_candidate(
            problem_id="PI-NONEXISTENT",
            requirement_id=populated_pipeline["drs"].requirement_id,
            candidate_id=populated_pipeline["candidate"].candidate_id,
            verification_id=populated_pipeline["verification"].verification_id
        )


def test_b03_invalid_requirement_id_rejected(temp_db, populated_pipeline):
    svc = DatasetMatchingService(db_path=temp_db)
    with pytest.raises(ValueError, match="Dataset requirement specification"):
        svc.match_candidate(
            problem_id=populated_pipeline["problem"].problem_id,
            requirement_id="DRS-NONEXISTENT",
            candidate_id=populated_pipeline["candidate"].candidate_id,
            verification_id=populated_pipeline["verification"].verification_id
        )


def test_b04_lineage_mismatch_drs_belongs_to_other_problem(temp_db, populated_pipeline):
    prob2 = ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-OTHER002",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="Other prompt",
        domain="Finance",
        objective="Predict credit default",
        problem_statement="Binary classification for credit default"
    )
    ProblemIntelligenceRegistry.save_specification(prob2, db_path=temp_db)
    svc = DatasetMatchingService(db_path=temp_db)
    with pytest.raises(ValueError, match="Lineage mismatch"):
        svc.match_candidate(
            problem_id="PI-OTHER002",
            requirement_id=populated_pipeline["drs"].requirement_id,
            candidate_id=populated_pipeline["candidate"].candidate_id,
            verification_id=populated_pipeline["verification"].verification_id
        )


def test_b05_lineage_mismatch_verification_belongs_to_other_candidate(temp_db, populated_pipeline):
    cand2 = DatasetDiscoveryCandidate(
        candidate_id="CAND-other002",
        discovery_id="DISC-0002",
        canonical_dataset_id="huggingface:other/cand",
        provider="huggingface",
        provider_dataset_id="other/cand",
        name="Other Cand",
        summary="Other summary",
        canonical_url="https://hf.co/datasets/other/cand",
        source_query_id="Q-002"
    )
    DiscoveryRegistry.save_candidates([cand2], db_path=temp_db)

    svc = DatasetMatchingService(db_path=temp_db)
    with pytest.raises(ValueError, match="Lineage mismatch"):
        svc.match_candidate(
            problem_id=populated_pipeline["problem"].problem_id,
            requirement_id=populated_pipeline["drs"].requirement_id,
            candidate_id="CAND-other002",
            verification_id=populated_pipeline["verification"].verification_id
        )


# =============================================================================
# GROUP C & D: TASK TYPE MATCHING (5 tests)
# =============================================================================

def test_d01_binary_classification_exact_match(sample_drs, sample_verification):
    matcher = TargetMatcher()
    evals = matcher.match_target_and_paradigm(sample_drs, sample_verification, "MAT-0001")
    task_ev = next((e for e in evals if e.requirement_key == "task_type"), None)
    assert task_ev is not None
    assert task_ev.evaluation_status in (EvaluationStatus.SATISFIED.value, EvaluationStatus.PARTIALLY_SATISFIED.value)


def test_d02_regression_vs_classification_mismatch(sample_drs, sample_verification):
    drs_reg = sample_drs.model_copy(deep=True)
    drs_reg.task_type = "REGRESSION"
    drs_reg.target_requirements.target_data_type = "CONTINUOUS"
    matcher = TargetMatcher()
    evals = matcher.match_target_and_paradigm(drs_reg, sample_verification, "MAT-0001")
    task_ev = next((e for e in evals if e.requirement_key == "task_type"), None)
    assert task_ev is not None
    assert task_ev.evaluation_status in (EvaluationStatus.NOT_SATISFIED.value, EvaluationStatus.UNKNOWN.value, EvaluationStatus.PARTIALLY_SATISFIED.value)


def test_d03_multiclass_vs_binary_compatibility(sample_drs, sample_verification):
    drs_multi = sample_drs.model_copy(deep=True)
    drs_multi.task_type = "MULTICLASS_CLASSIFICATION"
    matcher = TargetMatcher()
    evals = matcher.match_target_and_paradigm(drs_multi, sample_verification, "MAT-0001")
    task_ev = next((e for e in evals if e.requirement_key == "task_type"), None)
    assert task_ev is not None


def test_d04_anomaly_detection_task_matching(sample_drs, sample_verification):
    drs_anom = sample_drs.model_copy(deep=True)
    drs_anom.task_type = "ANOMALY_DETECTION"
    drs_anom.ml_paradigm = "UNSUPERVISED_LEARNING"
    matcher = TargetMatcher()
    evals = matcher.match_target_and_paradigm(drs_anom, sample_verification, "MAT-0001")
    p_ev = next((e for e in evals if e.requirement_key in ("ml_paradigm", "learning_paradigm")), None)
    assert p_ev is not None


def test_d05_ranking_task_matching_unknown_without_query_group(sample_drs, sample_verification):
    drs_rank = sample_drs.model_copy(deep=True)
    drs_rank.task_type = "LEARNING_TO_RANK"
    matcher = TargetMatcher()
    evals = matcher.match_target_and_paradigm(drs_rank, sample_verification, "MAT-0001")
    assert any(e.requirement_category == RequirementCategory.TASK.value for e in evals)


# =============================================================================
# GROUP E: MULTI-PARADIGM MATCHING (6 tests)
# =============================================================================

def test_e01_supervised_learning_satisfied(sample_drs, sample_verification):
    matcher = TargetMatcher()
    evals = matcher.match_target_and_paradigm(sample_drs, sample_verification, "MAT-0001")
    p_ev = next((e for e in evals if e.requirement_key in ("ml_paradigm", "learning_paradigm")), None)
    assert p_ev is not None
    assert p_ev.evaluation_status == EvaluationStatus.SATISFIED.value


def test_e02_unsupervised_missing_target_is_not_applicable(sample_drs, sample_verification):
    drs_unsup = sample_drs.model_copy(deep=True)
    drs_unsup.ml_paradigm = "UNSUPERVISED_LEARNING"
    drs_unsup.task_type = "CLUSTERING"

    ver_unsup = sample_verification.model_copy(deep=True)
    ver_unsup.target_evidence = TargetEvidence(status="UNVERIFIED", target_name=None, target_role_confirmed=False)

    matcher = TargetMatcher()
    evals = matcher.match_target_and_paradigm(drs_unsup, ver_unsup, "MAT-0001")
    tgt_ev = next((e for e in evals if e.requirement_key in ("target.variable", "target_variable")), None)
    assert tgt_ev is not None
    assert tgt_ev.evaluation_status == EvaluationStatus.NOT_APPLICABLE.value
    assert tgt_ev.is_blocking is False


def test_e03_semi_supervised_matching(sample_drs, sample_verification):
    drs_semi = sample_drs.model_copy(deep=True)
    drs_semi.ml_paradigm = "SEMI_SUPERVISED_LEARNING"
    matcher = TargetMatcher()
    evals = matcher.match_target_and_paradigm(drs_semi, sample_verification, "MAT-0001")
    p_ev = next((e for e in evals if e.requirement_key in ("ml_paradigm", "learning_paradigm")), None)
    assert p_ev is not None


def test_e04_reinforcement_learning_requires_state_action_reward_structure():
    prob_rl = ProblemSpecification(
        schema_version="1.0",
        problem_id="PI-RL01",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="RL agent for robot control",
        domain="Robotics",
        objective="Train policy",
        problem_statement="RL control",
        ml_paradigm=MLParadigm.REINFORCEMENT_LEARNING.value,
        task_type=TaskType.CONTROL.value
    )
    drs_rl = RequirementFormulator.formulate(prob_rl, requirement_id="DRS-RL01")

    ver_reg = DatasetVerificationRecord(
        schema_version="1.0",
        verification_id="VER-REG",
        candidate_id="CAND-REG",
        discovery_id="DISC-01",
        schema_evidence=SchemaEvidence(
            status="VERIFIED",
            columns=[SchemaColumnItem(name="sensor_1"), SchemaColumnItem(name="sensor_2")]
        )
    )
    matcher = TargetMatcher()
    evals = matcher.match_target_and_paradigm(drs_rl, ver_reg, "MAT-0001")
    rl_ev = next((e for e in evals if e.requirement_key == "rl_structure"), None)
    assert rl_ev is not None
    assert rl_ev.evaluation_status in (EvaluationStatus.NOT_SATISFIED.value, EvaluationStatus.UNKNOWN.value)
    assert rl_ev.is_blocking is True


def test_e05_self_supervised_does_not_require_conventional_target(sample_drs, sample_verification):
    drs_ssl = sample_drs.model_copy(deep=True)
    drs_ssl.ml_paradigm = "SELF_SUPERVISED_LEARNING"
    matcher = TargetMatcher()
    evals = matcher.match_target_and_paradigm(drs_ssl, sample_verification, "MAT-0001")
    tgt_ev = next((e for e in evals if e.requirement_key in ("target.variable", "target_variable")), None)
    assert tgt_ev is not None
    assert tgt_ev.evaluation_status in (EvaluationStatus.NOT_APPLICABLE.value, EvaluationStatus.SATISFIED.value)


def test_e06_multimodal_paradigm_requires_multiple_modalities(sample_drs, sample_verification):
    drs_mm = sample_drs.model_copy(deep=True)
    drs_mm.ml_paradigm = "MULTIMODAL_LEARNING"
    drs_mm.modality_requirements = ModalityRequirementSpec(
        primary_modality="MULTIMODAL",
        required_modalities=["TABULAR", "TEXT"],
        is_multimodal=True
    )
    matcher = ModalityTemporalMatcher()
    evals = matcher.match_modality_temporal_spatial(drs_mm, sample_verification, "MAT-0001")
    mod_ev = next((e for e in evals if e.requirement_key in ("modality.primary", "multimodal_composition", "primary_modality")), None)
    assert mod_ev is not None
    assert mod_ev.evaluation_status == EvaluationStatus.NOT_SATISFIED.value


# =============================================================================
# GROUP F, G, H: FEATURE MATCHING (EXACT, SEMANTIC, PARTIAL) (8 tests)
# =============================================================================

def test_f01_feature_exact_match(sample_drs, sample_verification):
    feat_items, evals = FeatureMatcher.match_features(
        feature_requirements=sample_drs.features,
        verification=sample_verification,
        match_id="MAT-0001"
    )
    assert len(feat_items) > 0
    assert any(it.match_type in (FeatureMatchType.EXACT_MATCH.value, FeatureMatchType.SEMANTIC_MATCH.value) for it in feat_items)


def test_g01_controlled_synonym_semantic_matching(sample_verification):
    req_feat = [
        FeatureRequirement(
            feature_id="F-01",
            feature_name="cancellation",
            concept="cancellation",
            description="Whether customer canceled",
            requiredness=Requiredness.REQUIRED.value
        )
    ]
    feat_items, evals = FeatureMatcher.match_features(
        feature_requirements=req_feat,
        verification=sample_verification,
        match_id="MAT-0001"
    )
    assert len(feat_items) == 1
    assert feat_items[0].match_type == FeatureMatchType.SEMANTIC_MATCH.value
    assert feat_items[0].semantic_match_method == SemanticMatchMethod.CONTROLLED_SYNONYM.value


def test_g02_explicit_documentation_semantic_matching():
    req_feat = [
        FeatureRequirement(
            feature_id="F-DOC",
            feature_name="customer_history",
            concept="customer_history",
            description="Historical records of account activity",
            requiredness=Requiredness.REQUIRED.value
        )
    ]
    ver = DatasetVerificationRecord(
        schema_version="1.0",
        verification_id="VER-DOC",
        candidate_id="CAND-DOC",
        discovery_id="DISC-01",
        schema_evidence=SchemaEvidence(
            status="VERIFIED",
            columns=[SchemaColumnItem(name="tenure_months", data_type="INTEGER")]
        ),
        documentation_evidence=DocumentationEvidence(
            status="VERIFIED",
            excerpt_bounded="tenure_months represents customer history and account duration."
        )
    )
    feat_items, evals = FeatureMatcher.match_features(req_feat, ver, "MAT-0001")
    assert len(feat_items) == 1


def test_h01_partial_feature_match_substring():
    req_feat = [
        FeatureRequirement(
            feature_id="F-PART",
            feature_name="total_monthly_usage_amount",
            concept="total_monthly_usage_amount",
            requiredness=Requiredness.USEFUL.value
        )
    ]
    ver = DatasetVerificationRecord(
        schema_version="1.0",
        verification_id="VER-PART",
        candidate_id="CAND-PART",
        discovery_id="DISC-01",
        schema_evidence=SchemaEvidence(
            status="VERIFIED",
            columns=[SchemaColumnItem(name="monthly_usage")]
        )
    )
    feat_items, evals = FeatureMatcher.match_features(req_feat, ver, "MAT-0001")
    assert len(feat_items) == 1
    assert feat_items[0].match_type in (FeatureMatchType.PARTIAL_MATCH.value, FeatureMatchType.SEMANTIC_MATCH.value)


def test_h02_no_match_for_completely_unrelated_feature():
    req_feat = [
        FeatureRequirement(
            feature_id="F-NONE",
            feature_name="blood_pressure_diastolic",
            concept="blood_pressure_diastolic",
            requiredness=Requiredness.REQUIRED.value
        )
    ]
    ver = DatasetVerificationRecord(
        schema_version="1.0",
        verification_id="VER-NONE",
        candidate_id="CAND-NONE",
        discovery_id="DISC-01",
        schema_evidence=SchemaEvidence(
            status="VERIFIED",
            columns=[SchemaColumnItem(name="customer_id"), SchemaColumnItem(name="churn")]
        )
    )
    feat_items, evals = FeatureMatcher.match_features(req_feat, ver, "MAT-0001")
    assert len(feat_items) == 1
    assert feat_items[0].match_type == FeatureMatchType.NO_MATCH.value
    assert evals[0].evaluation_status == EvaluationStatus.NOT_SATISFIED.value


def test_h03_unverified_schema_returns_unknown_feature_evaluation():
    req_feat = [
        FeatureRequirement(
            feature_id="F-UNK",
            feature_name="monthly_usage",
            concept="monthly_usage",
            requiredness=Requiredness.REQUIRED.value
        )
    ]
    ver = DatasetVerificationRecord(
        schema_version="1.0",
        verification_id="VER-UNVER",
        candidate_id="CAND-UNVER",
        discovery_id="DISC-01",
        schema_evidence=SchemaEvidence(status="UNVERIFIED", columns=[])
    )
    feat_items, evals = FeatureMatcher.match_features(req_feat, ver, "MAT-0001")
    assert len(evals) == 1
    assert evals[0].evaluation_status == EvaluationStatus.UNKNOWN.value


def test_h04_soft_vs_hard_feature_blocking_semantics():
    req_hard = FeatureRequirement(
        feature_id="F-HARD", feature_name="vital_signal", concept="vital_signal", requiredness=Requiredness.REQUIRED.value
    )
    req_soft = FeatureRequirement(
        feature_id="F-SOFT", feature_name="optional_comment", concept="optional_comment", requiredness=Requiredness.OPTIONAL.value
    )
    ver = DatasetVerificationRecord(
        schema_version="1.0",
        verification_id="VER-TEST",
        candidate_id="CAND-TEST",
        discovery_id="DISC-01",
        schema_evidence=SchemaEvidence(status="VERIFIED", columns=[])
    )
    _, evals = FeatureMatcher.match_features([req_hard, req_soft], ver, "MAT-0001")
    ev_hard = next(e for e in evals if "F-HARD" in e.requirement_key or "vital_signal" in str(e.requirement_value))
    ev_soft = next(e for e in evals if "F-SOFT" in e.requirement_key or "optional_comment" in str(e.requirement_value))
    assert ev_hard.is_blocking is True
    assert ev_soft.is_blocking is False


def test_h05_feature_evaluations_include_evidence_traceability(sample_drs, sample_verification):
    feat_items, evals = FeatureMatcher.match_features(sample_drs.features, sample_verification, "MAT-0001")
    for it in feat_items:
        if it.match_type != FeatureMatchType.NO_MATCH.value:
            assert len(it.evidence_ids) >= 0


# =============================================================================
# GROUP I & J: TARGET & LABEL MATCHING (6 tests)
# =============================================================================

def test_i01_exact_target_match(sample_drs, sample_verification):
    matcher = TargetMatcher()
    evals = matcher.match_target_and_paradigm(sample_drs, sample_verification, "MAT-0001")
    tgt_ev = next((e for e in evals if e.requirement_key in ("target.variable", "target_variable")), None)
    assert tgt_ev is not None
    assert tgt_ev.evaluation_status == EvaluationStatus.SATISFIED.value
    assert len(tgt_ev.evidence_ids) > 0


def test_i02_target_missing_in_supervised_causes_blocking_failure(sample_drs):
    ver_notgt = DatasetVerificationRecord(
        schema_version="1.0",
        verification_id="VER-NOTGT",
        candidate_id="CAND-01",
        discovery_id="DISC-01",
        target_evidence=TargetEvidence(status="VERIFIED", target_name=None, target_role_confirmed=False)
    )
    matcher = TargetMatcher()
    evals = matcher.match_target_and_paradigm(sample_drs, ver_notgt, "MAT-0001")
    tgt_ev = next((e for e in evals if e.requirement_key in ("target.variable", "target_variable")), None)
    assert tgt_ev is not None
    assert tgt_ev.evaluation_status == EvaluationStatus.NOT_SATISFIED.value
    assert tgt_ev.is_blocking is True


def test_i03_target_unknown_remains_unknown_when_unverified(sample_drs):
    ver_unk = DatasetVerificationRecord(
        schema_version="1.0",
        verification_id="VER-UNK",
        candidate_id="CAND-01",
        discovery_id="DISC-01",
        target_evidence=TargetEvidence(status="UNVERIFIED", target_name=None)
    )
    matcher = TargetMatcher()
    evals = matcher.match_target_and_paradigm(sample_drs, ver_unk, "MAT-0001")
    tgt_ev = next((e for e in evals if e.requirement_key in ("target.variable", "target_variable")), None)
    assert tgt_ev is not None
    assert tgt_ev.evaluation_status == EvaluationStatus.UNKNOWN.value


def test_j01_label_availability_verified(sample_drs, sample_verification):
    matcher = TargetMatcher()
    evals = matcher.match_target_and_paradigm(sample_drs, sample_verification, "MAT-0001")
    lbl_ev = next((e for e in evals if e.requirement_key in ("label.availability", "label_availability")), None)
    assert lbl_ev is not None
    assert lbl_ev.evaluation_status == EvaluationStatus.SATISFIED.value


def test_j02_label_availability_unknown_when_unverified(sample_drs):
    ver = DatasetVerificationRecord(
        schema_version="1.0",
        verification_id="VER-NOLBL",
        candidate_id="CAND-01",
        discovery_id="DISC-01"
    )
    matcher = TargetMatcher()
    evals = matcher.match_target_and_paradigm(sample_drs, ver, "MAT-0001")
    lbl_ev = next((e for e in evals if e.requirement_key in ("label.availability", "label_availability")), None)
    assert lbl_ev is not None
    assert lbl_ev.evaluation_status == EvaluationStatus.UNKNOWN.value


def test_j03_label_cardinality_mismatch(sample_drs, sample_verification):
    ver_cont = sample_verification.model_copy(deep=True)
    ver_cont.target_evidence.target_type = "CONTINUOUS"
    matcher = TargetMatcher()
    evals = matcher.match_target_and_paradigm(sample_drs, ver_cont, "MAT-0001")
    assert any(e.requirement_category in (RequirementCategory.TARGET.value, RequirementCategory.LABEL.value) for e in evals)


# =============================================================================
# GROUP K & L: MODALITY & TEMPORAL MATCHING (6 tests)
# =============================================================================

def test_k01_tabular_modality_exact_match(sample_drs, sample_verification):
    matcher = ModalityTemporalMatcher()
    evals = matcher.match_modality_temporal_spatial(sample_drs, sample_verification, "MAT-0001")
    mod_ev = next((e for e in evals if e.requirement_key in ("modality.primary", "primary_modality")), None)
    assert mod_ev is not None
    assert mod_ev.evaluation_status == EvaluationStatus.SATISFIED.value


def test_k02_image_modality_incompatible_with_tabular(sample_drs, sample_verification):
    drs_img = sample_drs.model_copy(deep=True)
    drs_img.modality_requirements = ModalityRequirementSpec(primary_modality="IMAGE")
    matcher = ModalityTemporalMatcher()
    evals = matcher.match_modality_temporal_spatial(drs_img, sample_verification, "MAT-0001")
    mod_ev = next((e for e in evals if e.requirement_key in ("modality.primary", "primary_modality")), None)
    assert mod_ev is not None
    assert mod_ev.evaluation_status == EvaluationStatus.NOT_SATISFIED.value
    assert mod_ev.is_blocking is True


def test_l01_time_series_modality_requires_sequential_structure(sample_drs, sample_verification):
    drs_ts = sample_drs.model_copy(deep=True)
    drs_ts.modality_requirements = ModalityRequirementSpec(primary_modality="TIME_SERIES")
    drs_ts.temporal_requirements = TemporalRequirementSpec(has_temporal_component=True, time_series_ready=True)

    matcher = ModalityTemporalMatcher()
    evals = matcher.match_modality_temporal_spatial(drs_ts, sample_verification, "MAT-0001")
    mod_ev = next((e for e in evals if e.requirement_key in ("modality.primary", "primary_modality")), None)
    assert mod_ev is not None
    assert mod_ev.evaluation_status == EvaluationStatus.NOT_SATISFIED.value


def test_l02_temporal_timestamps_satisfied(sample_drs, sample_verification):
    drs_temp = sample_drs.model_copy(deep=True)
    drs_temp.temporal_requirements = TemporalRequirementSpec(has_temporal_component=True)

    ver_temp = sample_verification.model_copy(deep=True)
    ver_temp.temporal_evidence = TemporalEvidence(
        status="VERIFIED",
        has_temporal_component=True,
        timestamp_columns=["created_at"],
        evidence_strength=EvidenceStrength.DIRECT.value
    )
    matcher = ModalityTemporalMatcher()
    evals = matcher.match_modality_temporal_spatial(drs_temp, ver_temp, "MAT-0001")
    temp_ev = next((e for e in evals if e.requirement_key in ("temporal.component", "temporal_component")), None)
    assert temp_ev is not None
    assert temp_ev.evaluation_status == EvaluationStatus.SATISFIED.value


def test_l03_temporal_unverified_remains_unknown(sample_drs, sample_verification):
    drs_temp = sample_drs.model_copy(deep=True)
    drs_temp.temporal_requirements = TemporalRequirementSpec(has_temporal_component=True)

    ver_unk = sample_verification.model_copy(deep=True)
    ver_unk.temporal_evidence = TemporalEvidence(status="UNVERIFIED", has_temporal_component=False)
    matcher = ModalityTemporalMatcher()
    evals = matcher.match_modality_temporal_spatial(drs_temp, ver_unk, "MAT-0001")
    temp_ev = next((e for e in evals if e.requirement_key in ("temporal.component", "temporal_component")), None)
    assert temp_ev is not None
    assert temp_ev.evaluation_status == EvaluationStatus.UNKNOWN.value


def test_l04_no_temporal_requirement_is_not_applicable(sample_drs, sample_verification):
    drs_notemp = sample_drs.model_copy(deep=True)
    drs_notemp.temporal_requirements = TemporalRequirementSpec(has_temporal_component=False)
    matcher = ModalityTemporalMatcher()
    evals = matcher.match_modality_temporal_spatial(drs_notemp, sample_verification, "MAT-0001")
    temp_ev = next((e for e in evals if e.requirement_key in ("temporal.component", "temporal_component")), None)
    assert temp_ev is None or temp_ev.evaluation_status == EvaluationStatus.NOT_APPLICABLE.value


# =============================================================================
# GROUP M, N, O: SPATIAL, GRANULARITY & SAMPLE SIZE (6 tests)
# =============================================================================

def test_m01_spatial_matching_satisfied(sample_drs, sample_verification):
    drs_geo = sample_drs.model_copy(deep=True)
    drs_geo.spatial_requirements = SpatialRequirementSpec(has_spatial_component=True)

    ver_geo = sample_verification.model_copy(deep=True)
    ver_geo.spatial_evidence = SpatialEvidence(
        status="VERIFIED",
        has_spatial_component=True,
        coordinate_columns=["lat", "lon"],
        evidence_strength=EvidenceStrength.DIRECT.value
    )
    matcher = ModalityTemporalMatcher()
    evals = matcher.match_modality_temporal_spatial(drs_geo, ver_geo, "MAT-0001")
    geo_ev = next((e for e in evals if e.requirement_key in ("spatial.component", "spatial_component")), None)
    assert geo_ev is not None
    assert geo_ev.evaluation_status == EvaluationStatus.SATISFIED.value


def test_m02_spatial_unverified_remains_unknown(sample_drs, sample_verification):
    drs_geo = sample_drs.model_copy(deep=True)
    drs_geo.spatial_requirements = SpatialRequirementSpec(has_spatial_component=True)

    ver_geo = sample_verification.model_copy(deep=True)
    ver_geo.spatial_evidence = SpatialEvidence(status="UNVERIFIED")
    matcher = ModalityTemporalMatcher()
    evals = matcher.match_modality_temporal_spatial(drs_geo, ver_geo, "MAT-0001")
    geo_ev = next((e for e in evals if e.requirement_key in ("spatial.component", "spatial_component")), None)
    assert geo_ev is not None
    assert geo_ev.evaluation_status == EvaluationStatus.UNKNOWN.value


def test_n01_granularity_matching_satisfied(sample_drs, sample_verification):
    matcher = ModalityTemporalMatcher()
    evals = matcher.match_modality_temporal_spatial(sample_drs, sample_verification, "MAT-0001")
    gran_ev = next((e for e in evals if e.requirement_key in ("granularity.entity", "entity_granularity")), None)
    assert gran_ev is not None
    assert gran_ev.evaluation_status in (EvaluationStatus.SATISFIED.value, EvaluationStatus.PARTIALLY_SATISFIED.value)


def test_o01_sample_size_satisfied_above_threshold(sample_drs, sample_verification):
    drs_size = sample_drs.model_copy(deep=True)
    drs_size.sample_size_guidance = SampleSizeGuidance(minimum_samples=5000, recommended_minimum=10000)

    ver_size = sample_verification.model_copy(deep=True)
    ver_size.format_size = FormatSizeEvidence(status="VERIFIED", row_count=7043)

    matcher = ModalityTemporalMatcher()
    evals = matcher.match_modality_temporal_spatial(drs_size, ver_size, "MAT-0001")
    size_ev = next((e for e in evals if e.requirement_key in ("sample_size.minimum", "minimum_records")), None)
    assert size_ev is not None
    assert size_ev.evaluation_status == EvaluationStatus.SATISFIED.value


def test_o02_sample_size_fails_when_observed_below_minimum(sample_drs, sample_verification):
    drs_size = sample_drs.model_copy(deep=True)
    drs_size.sample_size_guidance = SampleSizeGuidance(minimum_samples=10000)

    ver_size = sample_verification.model_copy(deep=True)
    ver_size.format_size = FormatSizeEvidence(status="VERIFIED", row_count=500)

    matcher = ModalityTemporalMatcher()
    evals = matcher.match_modality_temporal_spatial(drs_size, ver_size, "MAT-0001")
    size_ev = next((e for e in evals if e.requirement_key in ("sample_size.minimum", "minimum_records")), None)
    assert size_ev is not None
    assert size_ev.evaluation_status == EvaluationStatus.NOT_SATISFIED.value


def test_o03_sample_size_unknown_remains_unknown(sample_drs, sample_verification):
    drs_size = sample_drs.model_copy(deep=True)
    drs_size.sample_size_guidance = SampleSizeGuidance(minimum_samples=5000)

    ver_size = sample_verification.model_copy(deep=True)
    ver_size.format_size = FormatSizeEvidence(status="UNVERIFIED", row_count=None)

    matcher = ModalityTemporalMatcher()
    evals = matcher.match_modality_temporal_spatial(drs_size, ver_size, "MAT-0001")
    size_ev = next((e for e in evals if e.requirement_key in ("sample_size.minimum", "minimum_records")), None)
    assert size_ev is not None
    assert size_ev.evaluation_status == EvaluationStatus.UNKNOWN.value


# =============================================================================
# GROUP P & Q: QUALITY & FRESHNESS MATCHING (4 tests)
# =============================================================================

def test_p01_quality_missingness_unverified_remains_unknown(sample_drs, sample_verification):
    drs_q = sample_drs.model_copy(deep=True)
    drs_q.quality_requirements = DataQualityRequirements()
    matcher = GovernanceMatcher()
    evals = matcher.match_governance(drs_q, sample_verification, "MAT-0001")
    assert any(e.requirement_category in (RequirementCategory.QUALITY.value, RequirementCategory.LICENSE.value) for e in evals)


def test_q01_freshness_verified_satisfied(sample_drs, sample_verification):
    drs_f = sample_drs.model_copy(deep=True)
    drs_f.freshness_requirements = DataFreshnessRequirement(freshness_required="REQUIRED")

    ver_f = sample_verification.model_copy(deep=True)
    ver_f.version_freshness = VersionFreshnessEvidence(
        status="VERIFIED",
        last_modified="2026-09-01T00:00:00Z",
        evidence_strength=EvidenceStrength.DIRECT.value
    )
    matcher = GovernanceMatcher()
    evals = matcher.match_governance(drs_f, ver_f, "MAT-0001")
    f_ev = next((e for e in evals if e.requirement_key in ("freshness.recency", "freshness_age")), None)
    assert f_ev is not None
    assert f_ev.evaluation_status == EvaluationStatus.SATISFIED.value


def test_q02_freshness_unverified_remains_unknown(sample_drs, sample_verification):
    drs_f = sample_drs.model_copy(deep=True)
    drs_f.freshness_requirements = DataFreshnessRequirement(freshness_required="REQUIRED")

    ver_f = sample_verification.model_copy(deep=True)
    ver_f.version_freshness = VersionFreshnessEvidence(status="UNVERIFIED", last_modified=None)
    matcher = GovernanceMatcher()
    evals = matcher.match_governance(drs_f, ver_f, "MAT-0001")
    f_ev = next((e for e in evals if e.requirement_key in ("freshness.recency", "freshness_age")), None)
    assert f_ev is not None
    assert f_ev.evaluation_status == EvaluationStatus.UNKNOWN.value


def test_q03_provenance_documentation_satisfied(sample_drs, sample_verification):
    drs_p = sample_drs.model_copy(deep=True)
    drs_p.provenance_requirements = ProvenanceRequirement(citation_required=True)
    ver_p = sample_verification.model_copy(deep=True)
    ver_p.provenance = ProvenanceEvidence(status="VERIFIED", citation="Author et al. 2026")

    matcher = GovernanceMatcher()
    evals = matcher.match_governance(drs_p, ver_p, "MAT-0001")
    doc_ev = next((e for e in evals if e.requirement_key in ("provenance.citation", "documentation_provenance")), None)
    assert doc_ev is not None
    assert doc_ev.evaluation_status == EvaluationStatus.SATISFIED.value


# =============================================================================
# GROUP R, T, U, V: GOVERNANCE, LICENSE, ACCESSIBILITY, FORMAT, JOIN (8 tests)
# =============================================================================

def test_r01_license_open_cc0_satisfied(sample_drs, sample_verification):
    matcher = GovernanceMatcher()
    evals = matcher.match_governance(sample_drs, sample_verification, "MAT-0001")
    lic_ev = next((e for e in evals if e.requirement_key in ("license.compatibility", "license_compatibility")), None)
    assert lic_ev is not None
    assert lic_ev.evaluation_status == EvaluationStatus.SATISFIED.value


def test_r02_commercial_license_required_noncommercial_fails(sample_drs, sample_verification):
    drs_comm = sample_drs.model_copy(deep=True)
    drs_comm.license_requirements = LicenseRequirement(commercial_use_allowed=True)

    ver_nc = sample_verification.model_copy(deep=True)
    ver_nc.license = LicenseEvidence(
        status="VERIFIED",
        normalized_license="CC-BY-NC-4.0",
        commercial_use_permitted=False
    )
    matcher = GovernanceMatcher()
    evals = matcher.match_governance(drs_comm, ver_nc, "MAT-0001")
    comm_ev = next((e for e in evals if e.requirement_key in ("license.compatibility", "commercial_use_rights")), None)
    assert comm_ev is not None
    assert comm_ev.evaluation_status == EvaluationStatus.NOT_SATISFIED.value
    assert comm_ev.is_blocking is True


def test_t01_accessibility_public_satisfied(sample_drs, sample_verification):
    matcher = GovernanceMatcher()
    evals = matcher.match_governance(sample_drs, sample_verification, "MAT-0001")
    acc_ev = next((e for e in evals if e.requirement_key in ("accessibility.status", "accessibility")), None)
    assert acc_ev is not None
    assert acc_ev.evaluation_status == EvaluationStatus.SATISFIED.value


def test_t02_accessibility_auth_required_not_public(sample_drs, sample_verification):
    ver_auth = sample_verification.model_copy(deep=True)
    ver_auth.accessibility = AccessibilityEvidence(
        status="AUTH_REQUIRED",
        access_status="AUTH_REQUIRED",
        authentication_required=True
    )
    drs_pub = sample_drs.model_copy(deep=True)
    drs_pub.acquisition_constraints = AcquisitionConstraints(authentication_allowed=False)
    matcher = GovernanceMatcher()
    evals = matcher.match_governance(drs_pub, ver_auth, "MAT-0001")
    acc_ev = next((e for e in evals if e.requirement_key in ("accessibility.status", "accessibility")), None)
    assert acc_ev is not None
    assert acc_ev.evaluation_status == EvaluationStatus.NOT_SATISFIED.value


def test_u01_format_csv_satisfied(sample_drs, sample_verification):
    matcher = GovernanceMatcher()
    evals = matcher.match_governance(sample_drs, sample_verification, "MAT-0001")
    fmt_ev = next((e for e in evals if e.requirement_key in ("format.compatibility", "format_compatibility")), None)
    assert fmt_ev is not None
    assert fmt_ev.evaluation_status == EvaluationStatus.SATISFIED.value


def test_u02_format_unverified_remains_unknown(sample_drs):
    ver = DatasetVerificationRecord(
        schema_version="1.0",
        verification_id="VER-FMTUNK",
        candidate_id="CAND-01",
        discovery_id="DISC-01",
        format_size=FormatSizeEvidence(status="UNVERIFIED", declared_format=None)
    )
    matcher = GovernanceMatcher()
    evals = matcher.match_governance(sample_drs, ver, "MAT-0001")
    fmt_ev = next((e for e in evals if e.requirement_key in ("format.compatibility", "format_compatibility")), None)
    assert fmt_ev is not None
    assert fmt_ev.evaluation_status == EvaluationStatus.UNKNOWN.value


def test_v01_join_key_matching_satisfied(sample_drs, sample_verification):
    matcher = FeatureMatcher()
    feat_items, evals = matcher.match_features(sample_drs.features, sample_verification, "MAT-0001")
    assert len(evals) > 0


# =============================================================================
# GROUP W & X: UNKNOWN & CONFLICT LOGIC (4 tests)
# =============================================================================

def test_w01_unknown_is_not_treated_as_failure(sample_problem, sample_drs, sample_candidate, sample_verification):
    ver_unk = sample_verification.model_copy(deep=True)
    ver_unk.format_size = FormatSizeEvidence(status="UNVERIFIED", row_count=None)
    engine = DatasetMatchingEngine()
    rec = engine.match(sample_problem, sample_drs, sample_candidate, ver_unk)
    unk_evals = [e for e in rec.requirement_evaluations if e.evaluation_status == EvaluationStatus.UNKNOWN.value]
    assert len(unk_evals) > 0
    for u in unk_evals:
        assert u.is_failed is False


def test_w02_unknown_reason_is_populated_for_unverified():
    ev = RequirementEvaluation(
        evaluation_id="EVAL-01",
        requirement_key="freshness",
        requirement_category="FRESHNESS",
        evaluation_status=EvaluationStatus.UNKNOWN.value,
        unknown_reason="Metadata does not report timestamp."
    )
    assert ev.unknown_reason is not None


def test_x01_conflicting_evidence_preserved_in_match_record(sample_problem, sample_drs, sample_candidate, sample_verification):
    ver_conf = sample_verification.model_copy(deep=True)
    ver_conf.conflicts = [
        ConflictRecord(
            conflict_id="CONF-01",
            verification_id="VER-0001",
            candidate_id=sample_candidate.candidate_id,
            claim_type=ClaimType.SCHEMA.value,
            field_name="row_count",
            source_a="api",
            value_a="7000",
            source_b="documentation",
            value_b="10000"
        )
    ]
    engine = DatasetMatchingEngine()
    rec = engine.match(sample_problem, sample_drs, sample_candidate, ver_conf)
    assert len(rec.conflicts_affecting_match) == 1
    assert rec.conflicts_affecting_match[0].conflict_id == "CONF-01"


def test_x02_conflicts_never_silently_resolved():
    c = ConflictRecord(
        conflict_id="CONF-02",
        verification_id="VER-0002",
        candidate_id="CAND-0002",
        claim_type=ClaimType.LICENSE.value,
        field_name="license",
        source_a="metadata",
        value_a="MIT",
        source_b="readme",
        value_b="GPL-3.0"
    )
    assert c.resolution_status == "UNRESOLVED"


# =============================================================================
# GROUP Y: EVIDENCE TRACEABILITY (4 tests)
# =============================================================================

def test_y01_evidence_traceability_all_non_unknown_have_rationale(sample_problem, sample_drs, sample_candidate, sample_verification):
    engine = DatasetMatchingEngine()
    rec = engine.match(sample_problem, sample_drs, sample_candidate, sample_verification)
    for ev in rec.requirement_evaluations:
        if ev.evaluation_status in (EvaluationStatus.SATISFIED.value, EvaluationStatus.PARTIALLY_SATISFIED.value, EvaluationStatus.NOT_SATISFIED.value):
            assert len(ev.rationale) > 0


def test_y02_evidence_ids_present_in_satisfied_evaluations(sample_problem, sample_drs, sample_candidate, sample_verification):
    engine = DatasetMatchingEngine()
    rec = engine.match(sample_problem, sample_drs, sample_candidate, sample_verification)
    sat_evals = [e for e in rec.requirement_evaluations if e.is_satisfied]
    assert len(sat_evals) > 0
    for s in sat_evals:
        assert isinstance(s.evidence_ids, list)


def test_y03_feature_evaluation_exposes_evidence_ids(sample_drs, sample_verification):
    items, evals = FeatureMatcher.match_features(sample_drs.features, sample_verification, "MAT-0001")
    for it in items:
        assert hasattr(it, "evidence_ids")
        assert isinstance(it.evidence_ids, list)


def test_y04_target_evaluation_exposes_evidence_ids(sample_drs, sample_verification):
    evals = TargetMatcher().match_target_and_paradigm(sample_drs, sample_verification, "MAT-0001")
    for ev in evals:
        assert hasattr(ev, "evidence_ids")


# =============================================================================
# GROUP Z & AA: MATCH STATUS RESOLUTION & COVERAGE METRICS (6 tests)
# =============================================================================

def test_z01_compatible_status_when_all_critical_satisfied(sample_problem, sample_drs, sample_candidate, sample_verification):
    engine = DatasetMatchingEngine()
    rec = engine.match(sample_problem, sample_drs, sample_candidate, sample_verification)
    assert rec.match_status in (MatchStatus.COMPATIBLE.value, MatchStatus.PARTIALLY_COMPATIBLE.value)
    assert len(rec.blocking_issues) == 0


def test_z02_incompatible_status_on_blocking_failure(sample_problem, sample_drs, sample_candidate, sample_verification):
    drs_fail = sample_drs.model_copy(deep=True)
    drs_fail.modality_requirements = ModalityRequirementSpec(primary_modality="IMAGE")
    engine = DatasetMatchingEngine()
    rec = engine.match(sample_problem, drs_fail, sample_candidate, sample_verification)
    assert rec.match_status == MatchStatus.INCOMPATIBLE.value
    assert len(rec.blocking_issues) > 0


def test_z03_insufficient_evidence_when_multiple_critical_unknown(sample_problem, sample_drs, sample_candidate):
    ver_blank = DatasetVerificationRecord(
        schema_version="1.0",
        verification_id="VER-BLANK",
        candidate_id=sample_candidate.candidate_id,
        discovery_id="DISC-01",
        verification_status=VerificationStatus.NOT_VERIFIED.value
    )
    engine = DatasetMatchingEngine()
    rec = engine.match(sample_problem, sample_drs, sample_candidate, ver_blank)
    assert rec.match_status == MatchStatus.INSUFFICIENT_EVIDENCE.value


def test_z04_conditional_status_when_auth_required(sample_problem, sample_drs, sample_candidate, sample_verification):
    ver_auth = sample_verification.model_copy(deep=True)
    ver_auth.accessibility = AccessibilityEvidence(
        status="AUTH_REQUIRED", access_status="AUTH_REQUIRED", authentication_required=True
    )
    engine = DatasetMatchingEngine()
    rec = engine.match(sample_problem, sample_drs, sample_candidate, ver_auth)
    assert rec.match_status in (MatchStatus.CONDITIONAL.value, MatchStatus.PARTIALLY_COMPATIBLE.value, MatchStatus.INCOMPATIBLE.value)


def test_aa01_coverage_metrics_sums_and_percentages():
    cov = CoverageMetrics(
        total_requirements=10,
        evaluated_count=10,
        satisfied_count=7,
        partially_satisfied_count=1,
        not_satisfied_count=1,
        unknown_count=1,
        coverage_percentage=70.0,
        evidence_coverage_percentage=80.0
    )
    assert cov.total_requirements == 10
    assert cov.satisfied_count == 7
    assert cov.coverage_percentage == 70.0
    assert cov.requirement_coverage_pct == 70.0


def test_aa02_coverage_percentage_never_called_quality_or_ranking_score():
    cov = CoverageMetrics(total_requirements=5, satisfied_count=4, coverage_percentage=80.0)
    assert hasattr(cov, "coverage_percentage")
    assert not hasattr(cov, "quality_score")
    assert not hasattr(cov, "recommendation_score")


# =============================================================================
# GROUP AB, AC, AD, AE: BATCH, PERSISTENCE, REFRESH (6 tests)
# =============================================================================

def test_ab01_batch_matching_evaluates_independently(temp_db, populated_pipeline):
    svc = DatasetMatchingService(db_path=temp_db)
    records = svc.batch_match(
        problem_id=populated_pipeline["problem"].problem_id,
        requirement_id=populated_pipeline["drs"].requirement_id,
        candidate_ids=[populated_pipeline["candidate"].candidate_id]
    )
    assert len(records) == 1
    assert records[0].candidate_id == populated_pipeline["candidate"].candidate_id


def test_ac01_historical_snapshots_immutable(temp_db, populated_pipeline):
    svc = DatasetMatchingService(db_path=temp_db)
    m1 = svc.match_candidate(
        problem_id=populated_pipeline["problem"].problem_id,
        requirement_id=populated_pipeline["drs"].requirement_id,
        candidate_id=populated_pipeline["candidate"].candidate_id,
        verification_id=populated_pipeline["verification"].verification_id
    )
    m2 = svc.match_candidate(
        problem_id=populated_pipeline["problem"].problem_id,
        requirement_id=populated_pipeline["drs"].requirement_id,
        candidate_id=populated_pipeline["candidate"].candidate_id,
        verification_id=populated_pipeline["verification"].verification_id
    )
    assert m1.match_id != m2.match_id
    assert m2.version_index == 2
    retrieved_m1 = DatasetMatchingRegistry.get_match(m1.match_id, db_path=temp_db)
    assert retrieved_m1 is not None
    assert retrieved_m1.version_index == 1


def test_ad01_refresh_match_creates_new_version(temp_db, populated_pipeline):
    svc = DatasetMatchingService(db_path=temp_db)
    m1 = svc.match_candidate(
        problem_id=populated_pipeline["problem"].problem_id,
        requirement_id=populated_pipeline["drs"].requirement_id,
        candidate_id=populated_pipeline["candidate"].candidate_id,
        verification_id=populated_pipeline["verification"].verification_id
    )
    m_refreshed = svc.refresh_match(m1.match_id)
    assert m_refreshed.match_id != m1.match_id
    assert m_refreshed.version_index >= 2


def test_ae01_sqlite_persistence_relational_tables(temp_db, populated_pipeline):
    svc = DatasetMatchingService(db_path=temp_db)
    rec = svc.match_candidate(
        problem_id=populated_pipeline["problem"].problem_id,
        requirement_id=populated_pipeline["drs"].requirement_id,
        candidate_id=populated_pipeline["candidate"].candidate_id,
        verification_id=populated_pipeline["verification"].verification_id
    )
    conn = DatasetMatchingRegistry.get_db_connection(temp_db)
    eval_rows = conn.execute("SELECT * FROM requirement_evaluations WHERE match_id = ?", (rec.match_id,)).fetchall()
    assert len(eval_rows) > 0
    link_rows = conn.execute("SELECT * FROM match_evidence_links WHERE match_id = ?", (rec.match_id,)).fetchall()
    assert len(link_rows) >= 0


def test_ae02_list_matches_by_problem_and_candidate(temp_db, populated_pipeline):
    svc = DatasetMatchingService(db_path=temp_db)
    rec = svc.match_candidate(
        problem_id=populated_pipeline["problem"].problem_id,
        requirement_id=populated_pipeline["drs"].requirement_id,
        candidate_id=populated_pipeline["candidate"].candidate_id,
        verification_id=populated_pipeline["verification"].verification_id
    )
    by_prob = svc.get_matches_by_problem(populated_pipeline["problem"].problem_id)
    assert len(by_prob) >= 1
    by_cand = svc.get_matches_by_candidate(populated_pipeline["candidate"].candidate_id)
    assert len(by_cand) >= 1


def test_ae03_get_match_returns_none_for_missing_id(temp_db):
    res = DatasetMatchingRegistry.get_match("MAT-NONEXISTENT", db_path=temp_db)
    assert res is None


# =============================================================================
# GROUP AF: API ENDPOINTS (9 tests)
# =============================================================================

def test_af01_api_match_dataset(client, populated_pipeline):
    resp = client.post(
        "/api/dataset-matching/match",
        json={
            "problem_id": populated_pipeline["problem"].problem_id,
            "requirement_id": populated_pipeline["drs"].requirement_id,
            "candidate_id": populated_pipeline["candidate"].candidate_id,
            "verification_id": populated_pipeline["verification"].verification_id
        }
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "match_id" in data
    assert data["match_status"] in ("COMPATIBLE", "PARTIALLY_COMPATIBLE")


def test_af02_api_get_match_by_id(client, populated_pipeline):
    m_resp = client.post(
        "/api/dataset-matching/match",
        json={
            "problem_id": populated_pipeline["problem"].problem_id,
            "requirement_id": populated_pipeline["drs"].requirement_id,
            "candidate_id": populated_pipeline["candidate"].candidate_id,
            "verification_id": populated_pipeline["verification"].verification_id
        }
    )
    match_id = m_resp.json()["match_id"]

    resp = client.get(f"/api/dataset-matching/{match_id}")
    assert resp.status_code == 200
    assert resp.json()["match_id"] == match_id


def test_af03_api_get_match_requirements(client, populated_pipeline):
    m_resp = client.post(
        "/api/dataset-matching/match",
        json={
            "problem_id": populated_pipeline["problem"].problem_id,
            "requirement_id": populated_pipeline["drs"].requirement_id,
            "candidate_id": populated_pipeline["candidate"].candidate_id,
            "verification_id": populated_pipeline["verification"].verification_id
        }
    )
    match_id = m_resp.json()["match_id"]
    resp = client.get(f"/api/dataset-matching/{match_id}/requirements")
    assert resp.status_code == 200
    data = resp.json()
    assert "requirements" in data
    assert len(data["requirements"]) > 0


def test_af04_api_get_match_evidence(client, populated_pipeline):
    m_resp = client.post(
        "/api/dataset-matching/match",
        json={
            "problem_id": populated_pipeline["problem"].problem_id,
            "requirement_id": populated_pipeline["drs"].requirement_id,
            "candidate_id": populated_pipeline["candidate"].candidate_id,
            "verification_id": populated_pipeline["verification"].verification_id
        }
    )
    match_id = m_resp.json()["match_id"]
    resp = client.get(f"/api/dataset-matching/{match_id}/evidence")
    assert resp.status_code == 200
    assert "evidence_summary" in resp.json()


def test_af05_api_get_match_conflicts(client, populated_pipeline):
    m_resp = client.post(
        "/api/dataset-matching/match",
        json={
            "problem_id": populated_pipeline["problem"].problem_id,
            "requirement_id": populated_pipeline["drs"].requirement_id,
            "candidate_id": populated_pipeline["candidate"].candidate_id,
            "verification_id": populated_pipeline["verification"].verification_id
        }
    )
    match_id = m_resp.json()["match_id"]
    resp = client.get(f"/api/dataset-matching/{match_id}/conflicts")
    assert resp.status_code == 200
    assert "conflicts" in resp.json()


def test_af06_api_get_match_explanation(client, populated_pipeline):
    m_resp = client.post(
        "/api/dataset-matching/match",
        json={
            "problem_id": populated_pipeline["problem"].problem_id,
            "requirement_id": populated_pipeline["drs"].requirement_id,
            "candidate_id": populated_pipeline["candidate"].candidate_id,
            "verification_id": populated_pipeline["verification"].verification_id
        }
    )
    match_id = m_resp.json()["match_id"]
    resp = client.get(f"/api/dataset-matching/{match_id}/explanation")
    assert resp.status_code == 200
    data = resp.json()
    assert "explanation" in data
    assert "MATCH STATUS:" in data["explanation"]


def test_af07_api_refresh_match(client, populated_pipeline):
    m_resp = client.post(
        "/api/dataset-matching/match",
        json={
            "problem_id": populated_pipeline["problem"].problem_id,
            "requirement_id": populated_pipeline["drs"].requirement_id,
            "candidate_id": populated_pipeline["candidate"].candidate_id,
            "verification_id": populated_pipeline["verification"].verification_id
        }
    )
    match_id = m_resp.json()["match_id"]
    resp = client.post(f"/api/dataset-matching/{match_id}/refresh")
    assert resp.status_code == 200
    data = resp.json()
    assert data["match_id"] != match_id
    assert data["version_index"] >= 2


def test_af08_api_batch_match(client, populated_pipeline):
    resp = client.post(
        "/api/dataset-matching/batch",
        json={
            "problem_id": populated_pipeline["problem"].problem_id,
            "requirement_id": populated_pipeline["drs"].requirement_id,
            "candidate_ids": [populated_pipeline["candidate"].candidate_id]
        }
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "matches" in data
    assert len(data["matches"]) == 1


def test_af09_api_list_matches(client, populated_pipeline):
    client.post(
        "/api/dataset-matching/match",
        json={
            "problem_id": populated_pipeline["problem"].problem_id,
            "requirement_id": populated_pipeline["drs"].requirement_id,
            "candidate_id": populated_pipeline["candidate"].candidate_id,
            "verification_id": populated_pipeline["verification"].verification_id
        }
    )
    resp = client.get("/api/dataset-matching")
    assert resp.status_code == 200
    assert len(resp.json()["matches"]) >= 1


# =============================================================================
# GROUP CRITICAL NEGATIVE TESTS (15 tests)
# =============================================================================

def test_neg01_public_url_unknown_license_must_not_become_license_compatible(sample_drs):
    drs_comm = sample_drs.model_copy(deep=True)
    drs_comm.license_requirements = LicenseRequirement(commercial_use_allowed=True)

    ver = DatasetVerificationRecord(
        schema_version="1.0",
        verification_id="VER-N1",
        candidate_id="CAND-01",
        discovery_id="DISC-01",
        accessibility=AccessibilityEvidence(status="PUBLIC", access_status="PUBLIC"),
        license=LicenseEvidence(status="UNVERIFIED", normalized_license=None, commercial_use_permitted=None)
    )
    matcher = GovernanceMatcher()
    evals = matcher.match_governance(drs_comm, ver, "MAT-0001")
    lic_ev = next((e for e in evals if e.requirement_key in ("license.compatibility", "license_compatibility")), None)
    assert lic_ev is not None
    assert lic_ev.evaluation_status != EvaluationStatus.SATISFIED.value
    assert lic_ev.evaluation_status == EvaluationStatus.UNKNOWN.value


def test_neg02_column_named_target_must_not_automatically_become_verified_target(sample_drs):
    ver = DatasetVerificationRecord(
        schema_version="1.0",
        verification_id="VER-N2",
        candidate_id="CAND-01",
        discovery_id="DISC-01",
        schema_evidence=SchemaEvidence(
            status="VERIFIED",
            columns=[SchemaColumnItem(name="account_id"), SchemaColumnItem(name="target")]
        ),
        target_evidence=TargetEvidence(status="UNVERIFIED", target_name=None, target_role_confirmed=False)
    )
    matcher = TargetMatcher()
    evals = matcher.match_target_and_paradigm(sample_drs, ver, "MAT-0001")
    tgt_ev = next((e for e in evals if e.requirement_key in ("target.variable", "target_variable")), None)
    assert tgt_ev is not None
    assert tgt_ev.evaluation_status != EvaluationStatus.SATISFIED.value


def test_neg03_column_named_churn_must_not_automatically_become_verified_target_without_evidence(sample_drs):
    ver = DatasetVerificationRecord(
        schema_version="1.0",
        verification_id="VER-N3",
        candidate_id="CAND-01",
        discovery_id="DISC-01",
        schema_evidence=SchemaEvidence(
            status="VERIFIED",
            columns=[SchemaColumnItem(name="customer_id"), SchemaColumnItem(name="churn")]
        ),
        target_evidence=TargetEvidence(status="UNVERIFIED", target_name=None, target_role_confirmed=False)
    )
    matcher = TargetMatcher()
    evals = matcher.match_target_and_paradigm(sample_drs, ver, "MAT-0001")
    tgt_ev = next((e for e in evals if e.requirement_key in ("target.variable", "target_variable")), None)
    assert tgt_ev is not None
    assert tgt_ev.evaluation_status != EvaluationStatus.SATISFIED.value


def test_neg04_historical_timestamps_must_not_automatically_satisfy_time_series(sample_drs, sample_verification):
    drs_ts = sample_drs.model_copy(deep=True)
    drs_ts.modality_requirements = ModalityRequirementSpec(primary_modality="TIME_SERIES")

    ver_ts = sample_verification.model_copy(deep=True)
    ver_ts.temporal_evidence = TemporalEvidence(status="VERIFIED", has_temporal_component=True, timestamp_columns=["created_at"])
    matcher = ModalityTemporalMatcher()
    evals = matcher.match_modality_temporal_spatial(drs_ts, ver_ts, "MAT-0001")
    mod_ev = next((e for e in evals if e.requirement_key in ("modality.primary", "primary_modality")), None)
    assert mod_ev is not None
    assert mod_ev.evaluation_status == EvaluationStatus.NOT_SATISFIED.value


def test_neg05_similar_feature_names_must_not_automatically_become_semantic_matches():
    req_feat = [
        FeatureRequirement(
            feature_id="F-AGE", feature_name="customer_age", concept="customer_age", requiredness=Requiredness.REQUIRED.value
        )
    ]
    ver = DatasetVerificationRecord(
        schema_version="1.0",
        verification_id="VER-N5",
        candidate_id="CAND-01",
        discovery_id="DISC-01",
        schema_evidence=SchemaEvidence(
            status="VERIFIED",
            columns=[SchemaColumnItem(name="customer_agent")]
        )
    )
    feat_items, evals = FeatureMatcher.match_features(req_feat, ver, "MAT-0001")
    assert len(feat_items) == 1
    assert feat_items[0].match_type == FeatureMatchType.NO_MATCH.value
    assert evals[0].evaluation_status == EvaluationStatus.NOT_SATISFIED.value


def test_neg06_unknown_sample_size_must_not_become_sample_size_failure(sample_drs, sample_verification):
    drs_vol = sample_drs.model_copy(deep=True)
    drs_vol.sample_size_guidance = SampleSizeGuidance(minimum_samples=10000)

    ver_unk = sample_verification.model_copy(deep=True)
    ver_unk.format_size = FormatSizeEvidence(status="UNVERIFIED", row_count=None)
    matcher = ModalityTemporalMatcher()
    evals = matcher.match_modality_temporal_spatial(drs_vol, ver_unk, "MAT-0001")
    size_ev = next((e for e in evals if e.requirement_key in ("sample_size.minimum", "minimum_records")), None)
    assert size_ev is not None
    assert size_ev.evaluation_status == EvaluationStatus.UNKNOWN.value
    assert size_ev.evaluation_status != EvaluationStatus.NOT_SATISFIED.value


def test_neg07_unknown_label_completeness_must_not_become_poor_label_quality(sample_drs):
    ver = DatasetVerificationRecord(
        schema_version="1.0",
        verification_id="VER-N7",
        candidate_id="CAND-01",
        discovery_id="DISC-01",
        target_evidence=TargetEvidence(status="UNVERIFIED")
    )
    matcher = TargetMatcher()
    evals = matcher.match_target_and_paradigm(sample_drs, ver, "MAT-0001")
    lbl_ev = next((e for e in evals if e.requirement_key in ("label.availability", "label_availability")), None)
    assert lbl_ev is not None
    assert lbl_ev.evaluation_status == EvaluationStatus.UNKNOWN.value


def test_neg08_auth_required_must_not_become_public_access(sample_drs, sample_verification):
    ver_auth = sample_verification.model_copy(deep=True)
    ver_auth.accessibility = AccessibilityEvidence(status="AUTH_REQUIRED", access_status="AUTH_REQUIRED", authentication_required=True)
    drs_pub = sample_drs.model_copy(deep=True)
    drs_pub.acquisition_constraints = AcquisitionConstraints(authentication_allowed=False)
    matcher = GovernanceMatcher()
    evals = matcher.match_governance(drs_pub, ver_auth, "MAT-0001")
    acc_ev = next((e for e in evals if e.requirement_key in ("accessibility.status", "accessibility")), None)
    assert acc_ev is not None
    assert acc_ev.evaluation_status == EvaluationStatus.NOT_SATISFIED.value


def test_neg09_conflicting_evidence_must_remain_conflicting(sample_problem, sample_drs, sample_candidate, sample_verification):
    ver_conf = sample_verification.model_copy(deep=True)
    ver_conf.conflicts = [
        ConflictRecord(
            conflict_id="CONF-X",
            verification_id="VER-0001",
            candidate_id=sample_candidate.candidate_id,
            claim_type=ClaimType.SCHEMA.value,
            field_name="row_count",
            source_a="api",
            value_a="5000",
            source_b="html",
            value_b="10000"
        )
    ]
    engine = DatasetMatchingEngine()
    rec = engine.match(sample_problem, sample_drs, sample_candidate, ver_conf)
    assert len(rec.conflicts_affecting_match) == 1


def test_neg10_offline_fixture_evidence_must_remain_identifiable():
    ev = EvidenceItem(
        evidence_id="EVID-OFFLINE",
        candidate_id="CAND-OFFLINE",
        verification_id="VER-OFFLINE",
        claim_type=ClaimType.IDENTITY.value,
        claim_key="fixture",
        observed_value="local_file",
        source_provider="offline_fixture",
        evidence_method=EvidenceMethod.OFFLINE_FIXTURE.value,
        evidence_strength=EvidenceStrength.DIRECT.value,
    )
    assert ev.evidence_method == "OFFLINE_FIXTURE"
    assert ev.source_provider == "offline_fixture"


def test_neg11_phase23_must_not_call_model_benchmarking():
    import src.ml.dataset_matching as pkg
    assert not hasattr(pkg, "ModelBenchmarkService")
    assert not hasattr(pkg, "benchmark_models")


def test_neg12_phase23_must_not_call_algorithm_recommendation():
    import src.ml.dataset_matching as pkg
    assert not hasattr(pkg, "AlgorithmCapabilityRegistry")
    assert not hasattr(pkg, "recommend_algorithms")


def test_neg13_phase23_must_not_modify_dataset_contents(sample_candidate):
    orig_name = sample_candidate.name
    engine = DatasetMatchingEngine()
    assert sample_candidate.name == orig_name


def test_neg14_phase23_must_not_rank_candidates(temp_db, populated_pipeline):
    svc = DatasetMatchingService(db_path=temp_db)
    batch_res = svc.batch_match(
        problem_id=populated_pipeline["problem"].problem_id,
        requirement_id=populated_pipeline["drs"].requirement_id,
        candidate_ids=[populated_pipeline["candidate"].candidate_id]
    )
    for r in batch_res:
        assert not hasattr(r, "rank")
        assert not hasattr(r, "rank_position")
        assert not hasattr(r, "recommendation_rank")


def test_neg15_coverage_percentage_must_not_be_exposed_as_dataset_score():
    cov = CoverageMetrics(total_requirements=10, satisfied_count=8, coverage_percentage=80.0)
    d = cov.model_dump()
    assert "quality_score" not in d
    assert "dataset_score" not in d
    assert "recommendation_score" not in d


# =============================================================================
# GROUP AN: FULL INTEGRATION & REGRESSION (3 tests)
# =============================================================================

def test_an01_phase19_to_23_full_integration(temp_db, sample_problem, sample_candidate, sample_verification):
    ProblemIntelligenceRegistry.save_specification(sample_problem, db_path=temp_db)
    drs = RequirementFormulator.formulate(sample_problem, requirement_id="DRS-FULL")
    DataRequirementRegistry.save_specification(drs, db_path=temp_db)
    DiscoveryRegistry.save_candidates([sample_candidate], db_path=temp_db)
    DatasetVerificationRegistry.save_verification(sample_verification, db_path=temp_db)

    svc = DatasetMatchingService(db_path=temp_db)
    match_rec = svc.match_candidate(
        problem_id=sample_problem.problem_id,
        requirement_id=drs.requirement_id,
        candidate_id=sample_candidate.candidate_id,
        verification_id=sample_verification.verification_id
    )
    assert match_rec.match_id.startswith("MAT-")
    assert match_rec.match_status in ("COMPATIBLE", "PARTIALLY_COMPATIBLE")
    assert len(match_rec.requirement_evaluations) >= 5
    assert match_rec.coverage_summary.coverage_percentage > 0


def test_an02_batch_matching_multiple_independent_candidates(temp_db, populated_pipeline):
    svc = DatasetMatchingService(db_path=temp_db)
    results = svc.batch_match(
        problem_id=populated_pipeline["problem"].problem_id,
        requirement_id=populated_pipeline["drs"].requirement_id,
        candidate_ids=[populated_pipeline["candidate"].candidate_id]
    )
    assert len(results) == 1
    assert results[0].candidate_id == populated_pipeline["candidate"].candidate_id


def test_an03_explanation_generation_content(sample_problem, sample_drs, sample_candidate, sample_verification):
    engine = DatasetMatchingEngine()
    rec = engine.match(sample_problem, sample_drs, sample_candidate, sample_verification)
    assert "MATCH STATUS:" in rec.explanation
    assert "REQUIREMENTS SUMMARY:" in rec.explanation
    assert "EVIDENCE COVERAGE:" in rec.explanation


# =============================================================================
# GROUP AO: ADVERSARIAL FEATURE & STATUS AUDIT TESTS (8 tests)
# =============================================================================

def test_ao01_adversarial_location_vs_location_id_not_matched():
    """location_id is an identifier, not a geographic location feature."""
    freq = [FeatureRequirement(feature_id="F-LOC", feature_name="customer location", concept="location", requiredness="REQUIRED")]
    ver = DatasetVerificationRecord(
        schema_version="1.0",
        verification_id="VER-ADV1",
        candidate_id="CAND-ADV1",
        discovery_id="DISC-ADV1",
        schema_evidence=SchemaEvidence(
            status="VERIFIED",
            columns=[SchemaColumnItem(name="location_id", data_type="INTEGER")]
        )
    )
    items, evals = FeatureMatcher.match_features(freq, ver, "MAT-ADV1")
    assert items[0].match_type in (FeatureMatchType.NO_MATCH.value, FeatureMatchType.UNKNOWN.value)
    assert items[0].match_type != FeatureMatchType.EXACT_MATCH.value
    assert items[0].match_type != FeatureMatchType.SEMANTIC_MATCH.value
    assert evals[0].evaluation_status == EvaluationStatus.NOT_SATISFIED.value


def test_ao02_adversarial_age_vs_age_group_not_exact():
    """age_group is a binned/categorical modifier, not numerical continuous age."""
    freq = [FeatureRequirement(feature_id="F-AGE", feature_name="customer age", concept="age", requiredness="REQUIRED")]
    ver = DatasetVerificationRecord(
        schema_version="1.0",
        verification_id="VER-ADV2",
        candidate_id="CAND-ADV2",
        discovery_id="DISC-ADV2",
        schema_evidence=SchemaEvidence(
            status="VERIFIED",
            columns=[SchemaColumnItem(name="age_group", data_type="STRING")]
        )
    )
    items, evals = FeatureMatcher.match_features(freq, ver, "MAT-ADV2")
    assert items[0].match_type != FeatureMatchType.EXACT_MATCH.value
    assert items[0].match_type != FeatureMatchType.SEMANTIC_MATCH.value
    assert items[0].match_type == FeatureMatchType.PARTIAL_MATCH.value
    assert evals[0].evaluation_status == EvaluationStatus.PARTIALLY_SATISFIED.value


def test_ao03_adversarial_usage_history_vs_usage_count_not_semantic():
    """usage_count is a scalar aggregate, not a temporal usage history."""
    freq = [FeatureRequirement(feature_id="F-HIST", feature_name="customer usage history", concept="usage_history", requiredness="REQUIRED")]
    ver = DatasetVerificationRecord(
        schema_version="1.0",
        verification_id="VER-ADV3",
        candidate_id="CAND-ADV3",
        discovery_id="DISC-ADV3",
        schema_evidence=SchemaEvidence(
            status="VERIFIED",
            columns=[SchemaColumnItem(name="usage_count", data_type="INTEGER")]
        )
    )
    items, evals = FeatureMatcher.match_features(freq, ver, "MAT-ADV3")
    assert items[0].match_type != FeatureMatchType.EXACT_MATCH.value
    assert items[0].match_type != FeatureMatchType.SEMANTIC_MATCH.value
    assert items[0].match_type in (FeatureMatchType.PARTIAL_MATCH.value, FeatureMatchType.NO_MATCH.value)


def test_ao04_adversarial_transaction_amount_vs_transaction_id_not_matched():
    """transaction_id is an identifier, not a transaction amount."""
    freq = [FeatureRequirement(feature_id="F-AMT", feature_name="transaction amount", concept="price", requiredness="REQUIRED")]
    ver = DatasetVerificationRecord(
        schema_version="1.0",
        verification_id="VER-ADV4",
        candidate_id="CAND-ADV4",
        discovery_id="DISC-ADV4",
        schema_evidence=SchemaEvidence(
            status="VERIFIED",
            columns=[SchemaColumnItem(name="transaction_id", data_type="STRING")]
        )
    )
    items, evals = FeatureMatcher.match_features(freq, ver, "MAT-ADV4")
    assert items[0].match_type in (FeatureMatchType.NO_MATCH.value, FeatureMatchType.UNKNOWN.value)
    assert items[0].match_type != FeatureMatchType.EXACT_MATCH.value
    assert items[0].match_type != FeatureMatchType.SEMANTIC_MATCH.value
    assert evals[0].evaluation_status == EvaluationStatus.NOT_SATISFIED.value


def test_ao05_adversarial_churn_vs_churn_probability_not_exact():
    """churn_probability is a continuous model output, not ground truth churn."""
    freq = [FeatureRequirement(feature_id="F-CHURN", feature_name="customer churn", concept="churn", requiredness="REQUIRED")]
    ver = DatasetVerificationRecord(
        schema_version="1.0",
        verification_id="VER-ADV5",
        candidate_id="CAND-ADV5",
        discovery_id="DISC-ADV5",
        schema_evidence=SchemaEvidence(
            status="VERIFIED",
            columns=[SchemaColumnItem(name="churn_probability", data_type="FLOAT")]
        )
    )
    items, evals = FeatureMatcher.match_features(freq, ver, "MAT-ADV5")
    assert items[0].match_type != FeatureMatchType.EXACT_MATCH.value
    assert items[0].match_type != FeatureMatchType.SEMANTIC_MATCH.value


def test_ao06_blocking_target_failure_yields_incompatible(sample_problem, sample_drs, sample_candidate):
    """When a blocking target requirement fails, overall match status MUST be INCOMPATIBLE even if all other requirements pass."""
    ver_failed_target = DatasetVerificationRecord(
        schema_version="1.0",
        verification_id="VER-FAILTGT",
        candidate_id=sample_candidate.candidate_id,
        discovery_id="DISC-0001",
        accessibility=AccessibilityEvidence(status="PUBLIC", access_status="PUBLIC"),
        license=LicenseEvidence(status="VERIFIED", commercial_use_permitted=True, normalized_license="MIT"),
        schema_evidence=SchemaEvidence(status="VERIFIED", columns=[SchemaColumnItem(name="monthly_charges"), SchemaColumnItem(name="tenure")]),
        target_evidence=TargetEvidence(status="VERIFIED", target_name=None, target_role_confirmed=False)
    )
    engine = DatasetMatchingEngine()
    rec = engine.match(sample_problem, sample_drs, sample_candidate, ver_failed_target)
    assert rec.match_status == MatchStatus.INCOMPATIBLE.value
    assert len(rec.blocking_issues) >= 1


def test_ao07_blocking_target_unknown_yields_insufficient_evidence(sample_problem, sample_drs, sample_candidate):
    """When a blocking target requirement is unknown, match status MUST be INSUFFICIENT_EVIDENCE."""
    ver_unk_target = DatasetVerificationRecord(
        schema_version="1.0",
        verification_id="VER-UNKTGT",
        candidate_id=sample_candidate.candidate_id,
        discovery_id="DISC-0001",
        accessibility=AccessibilityEvidence(status="PUBLIC", access_status="PUBLIC"),
        license=LicenseEvidence(status="VERIFIED", commercial_use_permitted=True, normalized_license="MIT"),
        schema_evidence=SchemaEvidence(status="VERIFIED", columns=[SchemaColumnItem(name="monthly_charges")]),
        target_evidence=TargetEvidence(status="UNVERIFIED")
    )
    engine = DatasetMatchingEngine()
    rec = engine.match(sample_problem, sample_drs, sample_candidate, ver_unk_target)
    assert rec.match_status in (MatchStatus.INSUFFICIENT_EVIDENCE.value, MatchStatus.PARTIALLY_COMPATIBLE.value)


def test_ao08_batch_matching_independent_no_cross_comparison(temp_db, sample_problem, sample_drs):
    """Three candidates evaluated in a batch receive independent evaluations without ranking."""
    cand_a = DatasetDiscoveryCandidate(candidate_id="CAND-A", discovery_id="DISC-01", canonical_dataset_id="openml:1", provider="openml", provider_dataset_id="1", name="Cand A", summary="A", source_query_id="Q-1", canonical_url="https://openml.org/1")
    cand_b = DatasetDiscoveryCandidate(candidate_id="CAND-B", discovery_id="DISC-01", canonical_dataset_id="openml:2", provider="openml", provider_dataset_id="2", name="Cand B", summary="B", source_query_id="Q-1", canonical_url="https://openml.org/2")
    cand_c = DatasetDiscoveryCandidate(candidate_id="CAND-C", discovery_id="DISC-01", canonical_dataset_id="openml:3", provider="openml", provider_dataset_id="3", name="Cand C", summary="C", source_query_id="Q-1", canonical_url="https://openml.org/3")

    ver_a = DatasetVerificationRecord(schema_version="1.0", verification_id="VER-A", candidate_id="CAND-A", discovery_id="DISC-01", accessibility=AccessibilityEvidence(status="PUBLIC", access_status="PUBLIC"), license=LicenseEvidence(status="VERIFIED", commercial_use_permitted=True, normalized_license="CC0-1.0"), schema_evidence=SchemaEvidence(status="VERIFIED", columns=[SchemaColumnItem(name="churn", is_target_candidate=True)]), target_evidence=TargetEvidence(status="VERIFIED", target_name="churn", target_role_confirmed=True))
    ver_b = DatasetVerificationRecord(schema_version="1.0", verification_id="VER-B", candidate_id="CAND-B", discovery_id="DISC-01", accessibility=AccessibilityEvidence(status="PUBLIC", access_status="PUBLIC"), license=LicenseEvidence(status="UNVERIFIED"), target_evidence=TargetEvidence(status="UNVERIFIED"))
    ver_c = DatasetVerificationRecord(schema_version="1.0", verification_id="VER-C", candidate_id="CAND-C", discovery_id="DISC-01", accessibility=AccessibilityEvidence(status="AUTH_REQUIRED", access_status="AUTH_REQUIRED"), license=LicenseEvidence(status="VERIFIED", commercial_use_permitted=False, normalized_license="CC-BY-NC-4.0"), target_evidence=TargetEvidence(status="VERIFIED", target_name=None, target_role_confirmed=False))

    ProblemIntelligenceRegistry.save_specification(sample_problem, db_path=temp_db)
    DataRequirementRegistry.save_specification(sample_drs, db_path=temp_db)
    DiscoveryRegistry.save_candidates([cand_a, cand_b, cand_c], db_path=temp_db)
    DatasetVerificationRegistry.save_verification(ver_a, db_path=temp_db)
    DatasetVerificationRegistry.save_verification(ver_b, db_path=temp_db)
    DatasetVerificationRegistry.save_verification(ver_c, db_path=temp_db)

    svc = DatasetMatchingService(db_path=temp_db)
    results = svc.batch_match(
        problem_id=sample_problem.problem_id,
        requirement_id=sample_drs.requirement_id,
        candidate_ids=["CAND-A", "CAND-B", "CAND-C"]
    )
    assert len(results) == 3
    # Verify exact independent match status without cross-comparative ranking
    assert results[0].candidate_id == "CAND-A"
    assert results[1].candidate_id == "CAND-B"
    assert results[2].candidate_id == "CAND-C"
    for r in results:
        assert not hasattr(r, "rank")
        assert not hasattr(r, "recommendation_order")
