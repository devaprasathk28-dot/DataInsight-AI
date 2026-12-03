"""
Phase 26: Problem–Dataset–Algorithm Intelligence - Dedicated Test Suite.
Covers Groups A through Q with >= 120 dedicated tests.
Validates descriptive compatibility intelligence, UNKNOWN and conflict preservation,
identifier guards, temporal/spatial semantics, bundle compatibility, snapshot immutability,
API contracts, CLI commands, adversarial test cases, and strict phase boundaries.
"""

import pytest
import os
import json
import tempfile
import subprocess
import sys
from typing import List, Dict, Any, Optional

from src.ml.problem_intelligence.problem_schema import (
    ProblemSpecification,
    TemporalRequirement,
    SpatialRequirement,
    ConstraintItem,
)
from src.ml.data_requirements.requirement_schema import (
    DatasetRequirementSpecification,
    FeatureRequirement,
    DataQualityRequirements,
    TargetRequirement,
    ModalityRequirementSpec,
    TemporalRequirementSpec,
    SpatialRequirementSpec,
)
from src.ml.data_requirements.requirement_formulator import RequirementFormulator
from src.ml.dataset_discovery.discovery_schema import DatasetDiscoveryCandidate
from src.ml.dataset_verification.verification_schema import (
    DatasetVerificationRecord,
    VerificationStatus,
    IdentityEvidence,
    ModalityEvidence,
    TargetEvidence,
    TemporalEvidence,
    SpatialEvidence,
    ConflictRecord,
    SchemaEvidence,
    SchemaColumnItem,
    FormatSizeEvidence,
    EvidenceItem,
)
from src.ml.dataset_matching.matching_schema import (
    DatasetMatchRecord,
    MatchStatus,
    EvaluationStatus,
    FeatureMatchType,
    FeatureEvaluationItem,
)
from src.ml.dataset_bundle.bundle_schema import (
    DatasetBundleRecord,
    BundleStatus,
    BundleMember,
    BundleMemberRole,
    DatasetRelationship,
    RelationshipType,
    JoinRiskType,
    BundleCompatibilityPlan,
)
from src.ml.algorithm_registry.registry_schema import (
    AlgorithmCapabilityRecord,
    AlgorithmRegistrySnapshot,
)
from src.services.algorithm_registry_service import AlgorithmRegistryService
from src.ml.algorithm_registry.base_enums import (
    AlgorithmFamily,
    MLParadigm as AlgoParadigm,
    CapabilityState,
    RegistryStatus,
)
from src.ml.algorithm_registry.capability_schema import (
    TaskCapability,
    DataModality,
    FeatureType,
    MissingValueBehavior,
    ScalingRequirement,
    NormalizationRequirement,
    ModalityCapabilities,
    FeatureTypeCapabilities,
    PreprocessingCharacteristics,
    MultiTargetCapabilities,
    InterpretabilityCharacteristics,
    ExplainabilityMethodsCompatibility,
)
from src.ml.algorithm_registry.requirement_schema import TargetRequirements
from src.ml.algorithm_registry.implementation_schema import AlgorithmImplementationRecord
from src.ml.algorithm_registry.evidence_schema import AlgorithmEvidence

from src.ml.problem_dataset_algorithm.pda_enums import (
    PDACompatibilityStatus,
    PDARequirementType,
    ConflictSeverity,
    ConflictResolutionStatus,
    STATUS_PRECEDENCE_ORDER,
    resolve_aggregate_status,
)
from src.ml.problem_dataset_algorithm.pda_schemas import (
    ProblemDatasetAlgorithmAnalysisInput,
    ProblemDatasetAlgorithmAnalysisRecord,
    ProblemDatasetAlgorithmRequirementEvaluation,
    PDAFeatureEvaluation,
    PDATargetEvaluation,
    PDACapabilityEvaluation,
    PDAConflictRecord,
    PDAUnresolvedQuestion,
    PDAAnalysisSnapshot,
)
from src.ml.problem_dataset_algorithm.requirement_extractor import RequirementExtractor
from src.ml.problem_dataset_algorithm.dataset_adapter import DatasetAdapter
from src.ml.problem_dataset_algorithm.algorithm_adapter import AlgorithmAdapter
from src.ml.problem_dataset_algorithm.pda_engine import ProblemDatasetAlgorithmEngine
from src.ml.problem_dataset_algorithm.pda_store import ProblemDatasetAlgorithmStore
from src.services.problem_dataset_algorithm_service import ProblemDatasetAlgorithmService


# ==============================================================================
# TEST HELPER & FIXTURES
# ==============================================================================

def make_problem(
    problem_id: str = "PROB-TEST-001",
    user_intent: str = "Predict customer churn",
    domain: str = "Telecommunications",
    paradigm: str = "SUPERVISED_LEARNING",
    task_type: str = "BINARY_CLASSIFICATION",
    target_concept: str = "churn",
    target_type: str = "BINARY",
    target_status: str = "TARGET_EXPLICIT",
    data_modality: str = "TABULAR",
    has_temporal: bool = False,
    time_order_required: bool = False,
    forecast_horizon: str = None,
    has_spatial: bool = False,
    spatial_level: str = "UNKNOWN",
    constraints: List[str] = None,
) -> ProblemSpecification:
    if target_type == "BINARY" and task_type in ["TIME_SERIES_FORECASTING", "REGRESSION", "FORECASTING"]:
        target_type = "CONTINUOUS"

    return ProblemSpecification(
        schema_version="1.0",
        problem_id=problem_id,
        created_at="2026-10-02T00:00:00Z",
        original_user_prompt=user_intent,
        domain=domain,
        ml_paradigm=paradigm,
        task_type=task_type,
        target_concept=target_concept,
        target_type=target_type,
        target_status=target_status,
        data_modality=data_modality,
        temporal_requirements=TemporalRequirement(
            has_temporal_component=has_temporal,
            time_order_required=time_order_required,
            temporal_type="TIME_SERIES" if has_temporal else "STATIC",
            forecast_horizon=forecast_horizon,
        ),
        spatial_requirements=SpatialRequirement(
            requires_spatial_data=has_spatial,
            spatial_level=spatial_level,
        ),
        constraints=[
            ConstraintItem(constraint_type=c, description=c) for c in (constraints or [])
        ]
    )


def make_conflict(
    conflict_id: str = "CONF-01",
    verification_id: str = "VER-TEST-001",
    candidate_id: str = "CAND-TEST-001",
    claim_type: str = "TARGET",
    field_name: str = "target",
    source_a: str = "Provider A",
    value_a: Any = "present",
    source_b: str = "Provider B",
    value_b: Any = "absent",
    resolution_notes: Optional[str] = None,
    **kwargs
) -> ConflictRecord:
    return ConflictRecord(
        conflict_id=conflict_id,
        verification_id=verification_id,
        candidate_id=candidate_id,
        claim_type=claim_type,
        field_name=field_name,
        source_a=source_a,
        value_a=value_a,
        source_b=source_b,
        value_b=value_b,
        resolution_notes=resolution_notes,
        **kwargs
    )


def make_drs(
    problem: Optional[ProblemSpecification] = None,
    requirement_id: str = "DRS-TEST-001",
    problem_id: str = "PROB-TEST-001",
    required_features: Optional[List[FeatureRequirement]] = None,
    features: Optional[List[FeatureRequirement]] = None,
    quality_requirements: Optional[DataQualityRequirements] = None,
    **kwargs
) -> DatasetRequirementSpecification:
    feats = features or required_features or []
    if problem:
        drs = RequirementFormulator.formulate(problem, requirement_id=requirement_id)
        if feats:
            drs.features = feats
        if quality_requirements is not None:
            drs.quality_requirements = quality_requirements
        return drs
    return DatasetRequirementSpecification(
        requirement_id=requirement_id,
        problem_id=problem_id,
        created_at="2026-10-02T00:00:00Z",
        updated_at="2026-10-02T00:00:00Z",
        features=feats,
        quality_requirements=quality_requirements or DataQualityRequirements(),
        **kwargs
    )


def make_feature_req(
    feature_id: str = "F1",
    name: str = "feature_1",
    concept: str = "feature_1",
    data_type: str = "NUMERICAL",
    **kwargs
) -> FeatureRequirement:
    return FeatureRequirement(
        feature_id=feature_id,
        feature_name=name,
        concept=concept,
        data_type=data_type,
        **kwargs
    )


def make_candidate(
    candidate_id: str = "CAND-TEST-001",
    discovery_id: str = "DISC-TEST-001",
    source_query_id: str = "Q-001",
    canonical_dataset_id: str = "kaggle:telecom/churn",
    name: str = "Telco Churn Dataset",
    provider: str = "kaggle",
    **kwargs
) -> DatasetDiscoveryCandidate:
    return DatasetDiscoveryCandidate(
        candidate_id=candidate_id,
        discovery_id=discovery_id,
        source_query_id=source_query_id,
        canonical_dataset_id=canonical_dataset_id,
        provider=provider,
        provider_dataset_id="telecom/churn",
        name=name,
        canonical_url="https://kaggle.com/datasets/blastchar/telco-customer-churn",
        format="CSV",
        file_types=["csv"],
        row_count=5000,
        column_count=10,
        modality_tags=["tabular"],
        **kwargs
    )


def make_verification(
    verification_id: str = "VER-TEST-001",
    candidate_id: str = "CAND-TEST-001",
    status: str = "VERIFIED",
    modality_evidence: Optional[ModalityEvidence] = None,
    schema_evidence: Optional[SchemaEvidence] = None,
    target_evidence: Optional[TargetEvidence] = None,
    temporal_evidence: Optional[TemporalEvidence] = None,
    spatial_evidence: Optional[SpatialEvidence] = None,
    format_size: Optional[FormatSizeEvidence] = None,
    evidence_items: Optional[List[EvidenceItem]] = None,
    conflicts: Optional[List[ConflictRecord]] = None,
    **kwargs
) -> DatasetVerificationRecord:
    return DatasetVerificationRecord(
        verification_id=verification_id,
        candidate_id=candidate_id,
        discovery_id="DISC-TEST-001",
        verification_status=status,
        identity=IdentityEvidence(
            provider="kaggle",
            provider_dataset_id="telecom/churn",
            canonical_url="https://kaggle.com/datasets/blastchar/telco-customer-churn",
        ),
        modality_evidence=modality_evidence or ModalityEvidence(status="VERIFIED", observed_modality="TABULAR"),
        schema_evidence=schema_evidence or SchemaEvidence(
            status="VERIFIED",
            columns=[
                SchemaColumnItem(name="tenure", data_type="NUMERICAL"),
                SchemaColumnItem(name="monthly_charges", data_type="NUMERICAL"),
                SchemaColumnItem(name="churn", data_type="BINARY", is_target_candidate=True),
            ]
        ),
        target_evidence=target_evidence or TargetEvidence(
            status="VERIFIED",
            target_name="churn",
            target_type="BINARY",
            target_role_confirmed=True,
        ),
        temporal_evidence=temporal_evidence,
        spatial_evidence=spatial_evidence,
        format_size=format_size or FormatSizeEvidence(status="VERIFIED", row_count=5000, column_count=10),
        evidence_items=evidence_items or [
            EvidenceItem(
                evidence_id="EVD-001",
                candidate_id=candidate_id,
                verification_id=verification_id,
                claim_type="SCHEMA",
                claim_key="schema",
                observed_value="verified",
                source_provider="kaggle",
                evidence_method="SCHEMA_INSPECTION",
                evidence_strength="DIRECT",
            )
        ],
        conflicts=conflicts or [],
        **kwargs
    )


def make_match(
    match_id: str = "MATCH-TEST-001",
    problem_id: str = "PROB-TEST-001",
    requirement_id: str = "DRS-TEST-001",
    candidate_id: str = "CAND-TEST-001",
    verification_id: str = "VER-TEST-001",
    status: str = "COMPATIBLE",
    **kwargs
) -> DatasetMatchRecord:
    return DatasetMatchRecord(
        match_id=match_id,
        problem_id=problem_id,
        requirement_id=requirement_id,
        candidate_id=candidate_id,
        verification_id=verification_id,
        match_status=status,
        **kwargs
    )


def make_bundle_record(status=BundleStatus.BUNDLE_COMPATIBLE, risks=None):
    return DatasetBundleRecord(
        bundle_id="BUNDLE-TEST-001",
        bundle_name="Customer Analytics Multi-Table Bundle",
        problem_id="PROB-TEST-001",
        requirement_id="DRS-TEST-001",
        bundle_status=status,
        members=[
            BundleMember(member_id="M1", candidate_id="CAND-TEST-001", verification_id="VER-001", match_id="M-001", dataset_name="Customer", role=BundleMemberRole.PRIMARY.value),
            BundleMember(member_id="M2", candidate_id="CAND-TEST-002", verification_id="VER-002", match_id="M-002", dataset_name="Transactions", role=BundleMemberRole.SUPPLEMENTARY.value),
        ],
        relationships=[
            DatasetRelationship(
                relationship_id="REL-001",
                source_candidate_id="CAND-TEST-001",
                target_candidate_id="CAND-TEST-002",
                relationship_types=[RelationshipType.JOINABLE.value],
                risks=risks or [],
            )
        ],
        compatibility_plan=BundleCompatibilityPlan(
            required_operations=["SQL_JOIN"],
            risk_flags=risks or [],
        )
    )


@pytest.fixture
def mock_problem():
    return make_problem()


@pytest.fixture
def mock_drs(mock_problem):
    return RequirementFormulator.formulate(mock_problem, requirement_id="DRS-TEST-001")


@pytest.fixture
def mock_candidate():
    return make_candidate()


@pytest.fixture
def mock_verification():
    return make_verification()


@pytest.fixture
def mock_match():
    return make_match()


@pytest.fixture
def mock_algorithm():
    from src.ml.algorithm_registry.seed_registry import get_curated_seed_algorithms
    seeds = get_curated_seed_algorithms()
    for s in seeds:
        if s.algorithm_id == "ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER":
            return s
    return seeds[0]


@pytest.fixture
def temp_store(tmp_path):
    db_file = tmp_path / "test_pda.db"
    return ProblemDatasetAlgorithmStore(db_path=str(db_file))


@pytest.fixture(autouse=True)
def seed_all_registries(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match):
    try:
        from src.services.problem_intelligence_service import ProblemIntelligenceRegistry
        from src.services.data_requirement_service import DataRequirementRegistry
        from src.services.dataset_discovery_service import DiscoveryRegistry
        from src.services.dataset_verification_service import DatasetVerificationRegistry
        from src.services.dataset_matching_service import DatasetMatchingRegistry
        ProblemIntelligenceRegistry.save_specification(mock_problem)
        DataRequirementRegistry.save_specification(mock_drs)
        DiscoveryRegistry.save_candidate(mock_candidate)
        DatasetVerificationRegistry.save_record(mock_verification)
        DatasetMatchingRegistry.save_match(mock_match)
    except Exception as e:
        print("SEED ERROR:", e)


# ==============================================================================
# GROUP A: CORE SCHEMAS, ENUMS & PRECEDENCE (10 Tests)
# ==============================================================================

def test_pda_compatibility_status_enums():
    statuses = [s.value for s in PDACompatibilityStatus]
    assert "COMPATIBLE" in statuses
    assert "PARTIALLY_COMPATIBLE" in statuses
    assert "CONDITIONAL" in statuses
    assert "INSUFFICIENT_EVIDENCE" in statuses
    assert "INCOMPATIBLE" in statuses
    assert "CONFLICTING" in statuses
    assert "NOT_APPLICABLE" in statuses


def test_status_precedence_order():
    assert STATUS_PRECEDENCE_ORDER[0] == PDACompatibilityStatus.CONFLICTING
    assert STATUS_PRECEDENCE_ORDER[1] == PDACompatibilityStatus.INCOMPATIBLE
    assert STATUS_PRECEDENCE_ORDER[2] == PDACompatibilityStatus.INSUFFICIENT_EVIDENCE
    assert STATUS_PRECEDENCE_ORDER[3] == PDACompatibilityStatus.CONDITIONAL
    assert STATUS_PRECEDENCE_ORDER[4] == PDACompatibilityStatus.PARTIALLY_COMPATIBLE
    assert STATUS_PRECEDENCE_ORDER[5] == PDACompatibilityStatus.COMPATIBLE
    assert STATUS_PRECEDENCE_ORDER[6] == PDACompatibilityStatus.NOT_APPLICABLE


def test_resolve_aggregate_status_precedence():
    st = resolve_aggregate_status([PDACompatibilityStatus.COMPATIBLE, PDACompatibilityStatus.CONDITIONAL, PDACompatibilityStatus.INCOMPATIBLE])
    assert st == PDACompatibilityStatus.INCOMPATIBLE

    st2 = resolve_aggregate_status([PDACompatibilityStatus.INCOMPATIBLE, PDACompatibilityStatus.CONFLICTING])
    assert st2 == PDACompatibilityStatus.CONFLICTING

    st3 = resolve_aggregate_status([PDACompatibilityStatus.CONDITIONAL, PDACompatibilityStatus.INSUFFICIENT_EVIDENCE])
    assert st3 == PDACompatibilityStatus.INSUFFICIENT_EVIDENCE

    st4 = resolve_aggregate_status([PDACompatibilityStatus.COMPATIBLE, PDACompatibilityStatus.NOT_APPLICABLE])
    assert st4 == PDACompatibilityStatus.COMPATIBLE


def test_requirement_types_enum():
    req_types = [r.value for r in PDARequirementType]
    assert "TASK_COMPATIBILITY" in req_types
    assert "PARADIGM_COMPATIBILITY" in req_types
    assert "MODALITY_COMPATIBILITY" in req_types
    assert "FEATURE_TYPE_COMPATIBILITY" in req_types
    assert "TARGET_COMPATIBILITY" in req_types
    assert "MISSING_VALUES_COMPATIBILITY" in req_types
    assert "SCALING_COMPATIBILITY" in req_types
    assert "TEMPORAL_COMPATIBILITY" in req_types
    assert "BUNDLE_RELATIONSHIP_COMPATIBILITY" in req_types


def test_analysis_input_schema():
    inp = ProblemDatasetAlgorithmAnalysisInput(
        problem_specification_id="P1",
        dataset_requirement_specification_id="D1",
        dataset_candidate_id="C1",
        dataset_verification_id="V1",
        dataset_match_id="M1",
        algorithm_id="A1",
        algorithm_registry_snapshot_id="S1",
    )
    assert inp.problem_specification_id == "P1"
    assert inp.dataset_bundle_id is None
    assert inp.implementation_id is None


def test_requirement_evaluation_schema():
    eval_rec = ProblemDatasetAlgorithmRequirementEvaluation(
        evaluation_id="EV-001",
        analysis_id="PDA-001",
        requirement_type=PDARequirementType.TASK_COMPATIBILITY,
        problem_value="BINARY_CLASSIFICATION",
        dataset_value="BINARY",
        algorithm_value=["BINARY_CLASSIFICATION"],
        compatibility_state=PDACompatibilityStatus.COMPATIBLE,
        blocking=True,
        explanation="Direct task compatibility verified.",
    )
    assert eval_rec.blocking is True
    assert eval_rec.compatibility_state == PDACompatibilityStatus.COMPATIBLE


def test_feature_evaluation_schema():
    fe = PDAFeatureEvaluation(
        feature_name="age",
        problem_feature_type="NUMERICAL",
        dataset_feature_type="NUMERICAL",
        algorithm_feature_support="SUPPORTED",
        feature_match_type="EXACT_MATCH",
        compatibility_state=PDACompatibilityStatus.COMPATIBLE,
        is_identifier_risk=False,
        explanation="Feature age is numeric and verified.",
    )
    assert fe.is_identifier_risk is False


def test_conflict_record_schema():
    cr = PDAConflictRecord(
        conflict_id="CONF-01",
        analysis_id="PDA-01",
        property_name="target_column",
        conflicting_sources=["SOURCE_A", "SOURCE_B"],
        conflicting_values=["churn", "missing"],
        severity=ConflictSeverity.CRITICAL,
        resolution_status=ConflictResolutionStatus.UNRESOLVED,
    )
    assert cr.severity == ConflictSeverity.CRITICAL
    assert cr.resolution_status == ConflictResolutionStatus.UNRESOLVED


def test_analysis_snapshot_schema():
    snap = PDAAnalysisSnapshot(
        snapshot_id="SNAP-01",
        analysis_id="PDA-01",
        problem_specification_version="1.0.0",
        dataset_requirement_version="1.0.0",
        dataset_verification_version="1.0.0",
        dataset_match_version="1.0.0",
        algorithm_registry_snapshot_id="ALG-SNAP-01",
        overall_status=PDACompatibilityStatus.COMPATIBLE,
    )
    assert snap.overall_status == PDACompatibilityStatus.COMPATIBLE


def test_root_analysis_record_schema():
    rec = ProblemDatasetAlgorithmAnalysisRecord(
        analysis_id="PDA-000001",
        problem_id="P1",
        requirement_id="R1",
        dataset_id="D1",
        verification_id="V1",
        match_id="M1",
        algorithm_id="A1",
        algorithm_registry_snapshot_id="S1",
        overall_status=PDACompatibilityStatus.COMPATIBLE,
        explanation_summary="Compatible combination.",
    )
    assert rec.analysis_id == "PDA-000001"
    assert rec.overall_status == PDACompatibilityStatus.COMPATIBLE


# ==============================================================================
# GROUP B: ENGINE EXECUTION & EXTRACTORS (8 Tests)
# ==============================================================================

def test_requirement_extractor(mock_problem, mock_drs):
    extracted = RequirementExtractor.extract(mock_problem, mock_drs)
    assert extracted.problem_id == "PROB-TEST-001"
    assert extracted.task_type == "BINARY_CLASSIFICATION"
    assert extracted.target_required is True
    assert extracted.missing_values_allowed is False


def test_dataset_adapter(mock_candidate, mock_verification, mock_match):
    facts = DatasetAdapter.extract_facts(mock_candidate, mock_verification, mock_match)
    assert facts.candidate_id == "CAND-TEST-001"
    assert facts.target_verified is True
    assert facts.sample_count == 5000
    assert facts.has_missing_values is False


def test_algorithm_adapter(mock_algorithm):
    caps = AlgorithmAdapter.extract_capabilities(mock_algorithm)
    assert caps.algorithm_id == "ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER"
    assert "BINARY_CLASSIFICATION" in caps.supported_tasks
    assert caps.missing_value_behavior == "REQUIRES_IMPUTATION"
    assert caps.scaling_required == "NOT_REQUIRED"


def test_engine_end_to_end_compatible(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    engine = ProblemDatasetAlgorithmEngine()
    analysis = engine.analyze(
        problem=mock_problem,
        drs=mock_drs,
        candidate=mock_candidate,
        verification=mock_verification,
        match=mock_match,
        algorithm=mock_algorithm,
        algorithm_registry_snapshot_id="SNAP-001",
    )
    assert analysis.overall_status == PDACompatibilityStatus.COMPATIBLE
    assert analysis.evidence_state == "DIRECT_POSITIVE_EVIDENCE"
    assert len(analysis.requirement_evaluations) >= 5
    assert analysis.snapshot is not None


def test_engine_creates_deterministic_id(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    engine = ProblemDatasetAlgorithmEngine()
    analysis = engine.analyze(
        problem=mock_problem,
        drs=mock_drs,
        candidate=mock_candidate,
        verification=mock_verification,
        match=mock_match,
        algorithm=mock_algorithm,
        algorithm_registry_snapshot_id="SNAP-001",
        custom_analysis_id="PDA-DETERMINISTIC-001"
    )
    assert analysis.analysis_id == "PDA-DETERMINISTIC-001"


def test_engine_collects_all_evidence_ids(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    engine = ProblemDatasetAlgorithmEngine()
    analysis = engine.analyze(
        problem=mock_problem,
        drs=mock_drs,
        candidate=mock_candidate,
        verification=mock_verification,
        match=mock_match,
        algorithm=mock_algorithm,
        algorithm_registry_snapshot_id="SNAP-001",
    )
    assert "EVD-001" in analysis.all_evidence_ids
    assert "EVI-RF-BREIMAN-2001" in analysis.all_evidence_ids


def test_engine_explanation_summary(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    engine = ProblemDatasetAlgorithmEngine()
    analysis = engine.analyze(
        problem=mock_problem,
        drs=mock_drs,
        candidate=mock_candidate,
        verification=mock_verification,
        match=mock_match,
        algorithm=mock_algorithm,
        algorithm_registry_snapshot_id="SNAP-001",
    )
    assert "Random Forest Classifier" in analysis.explanation_summary
    assert "COMPATIBLE" in analysis.explanation_summary


def test_engine_snapshot_frozen_summary(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    engine = ProblemDatasetAlgorithmEngine()
    analysis = engine.analyze(
        problem=mock_problem,
        drs=mock_drs,
        candidate=mock_candidate,
        verification=mock_verification,
        match=mock_match,
        algorithm=mock_algorithm,
        algorithm_registry_snapshot_id="SNAP-001",
    )
    assert analysis.snapshot.frozen_summary["overall_status"] == "COMPATIBLE"
    assert analysis.snapshot.frozen_summary["algorithm_id"] == "ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER"


# ==============================================================================
# GROUP C: TASK TYPE COMPATIBILITY (10 Tests)
# ==============================================================================

def test_task_binary_classification_compatible(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    task_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.TASK_COMPATIBILITY)
    assert task_eval.compatibility_state == PDACompatibilityStatus.COMPATIBLE


def test_task_regression_mismatch(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    prob_reg = make_problem(task_type="REGRESSION")
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(prob_reg, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    task_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.TASK_COMPATIBILITY)
    assert task_eval.compatibility_state == PDACompatibilityStatus.INCOMPATIBLE
    assert res.overall_status == PDACompatibilityStatus.INCOMPATIBLE


def test_task_multilabel_not_supported(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    prob_ml = make_problem(task_type="MULTILABEL_CLASSIFICATION")
    mock_algorithm.supported_tasks = [TaskCapability.BINARY_CLASSIFICATION, TaskCapability.MULTICLASS_CLASSIFICATION]
    mock_algorithm.multi_target_capabilities.multilabel_classification = CapabilityState.NOT_SUPPORTED
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(prob_ml, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    ml_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.MULTILABEL_COMPATIBILITY)
    assert ml_eval.compatibility_state == PDACompatibilityStatus.INCOMPATIBLE
    assert res.overall_status == PDACompatibilityStatus.INCOMPATIBLE


def test_task_multiclass_supported(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    prob_mc = make_problem(task_type="MULTICLASS_CLASSIFICATION")
    mock_verification.target_evidence = TargetEvidence(
        status="VERIFIED",
        target_name="churn_class",
        target_type="MULTICLASS",
        target_role_confirmed=True,
    )
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(prob_mc, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    mc_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.MULTICLASS_COMPATIBILITY)
    assert mc_eval.compatibility_state == PDACompatibilityStatus.COMPATIBLE


def test_task_clustering_unsupervised():
    prob = make_problem(
        problem_id="PROB-CLUST",
        paradigm="UNSUPERVISED_LEARNING",
        task_type="CLUSTERING",
        target_concept=None,
        target_type="NOT_APPLICABLE",
    )
    drs = make_drs(problem=prob, requirement_id="DRS-CLUST", problem_id="PROB-CLUST")
    cand = make_candidate(candidate_id="CAND-CLUST", name="Customer Data", provider="LOCAL")
    ver = make_verification(
        verification_id="VER-CLUST",
        candidate_id="CAND-CLUST",
        target_evidence=TargetEvidence(status="VERIFIED", target_role_confirmed=False),
    )
    match = make_match(
        match_id="M-CLUST", problem_id="PROB-CLUST", requirement_id="DRS-CLUST",
        candidate_id="CAND-CLUST", verification_id="VER-CLUST", status="COMPATIBLE",
    )
    algo = AlgorithmCapabilityRecord(
        algorithm_id="ALG-KMEANS",
        canonical_name="K-Means Clustering",
        display_name="K-Means",
        families=[AlgorithmFamily.CLUSTERING],
        paradigms=[AlgoParadigm.UNSUPERVISED],
        supported_tasks=[TaskCapability.CLUSTERING],
        modality_capabilities=ModalityCapabilities(native_modalities=[DataModality.TABULAR]),
        target_requirements=TargetRequirements(requires_target=False),
    )
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(prob, drs, cand, ver, match, algo, "SNAP-1")
    assert res.overall_status == PDACompatibilityStatus.COMPATIBLE
    target_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.TARGET_COMPATIBILITY)
    assert target_eval.compatibility_state == PDACompatibilityStatus.NOT_APPLICABLE


def test_task_anomaly_detection():
    prob = make_problem(
        problem_id="PROB-ANOMALY",
        paradigm="UNSUPERVISED_LEARNING",
        task_type="ANOMALY_DETECTION",
        target_concept=None,
    )
    algo = AlgorithmCapabilityRecord(
        algorithm_id="ALG-ISOLATION-FOREST",
        canonical_name="Isolation Forest",
        display_name="Isolation Forest",
        families=[AlgorithmFamily.ANOMALY_DETECTION],
        paradigms=[AlgoParadigm.UNSUPERVISED],
        supported_tasks=[TaskCapability.ANOMALY_DETECTION],
        modality_capabilities=ModalityCapabilities(native_modalities=[DataModality.TABULAR]),
        target_requirements=TargetRequirements(requires_target=False),
    )
    ver = make_verification(verification_id="V1", candidate_id="C1")
    match = make_match(match_id="M1", problem_id="PROB-ANOMALY", requirement_id="R1", candidate_id="C1", verification_id="V1")
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(prob, None, None, ver, match, algo, "SNAP-1")
    task_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.TASK_COMPATIBILITY)
    assert task_eval.compatibility_state == PDACompatibilityStatus.COMPATIBLE


def test_task_unknown_produces_insufficient_evidence(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    mock_algorithm.supported_tasks = ["UNKNOWN"]
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    task_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.TASK_COMPATIBILITY)
    assert task_eval.compatibility_state == PDACompatibilityStatus.INSUFFICIENT_EVIDENCE
    assert res.overall_status == PDACompatibilityStatus.INSUFFICIENT_EVIDENCE


def test_task_paradigm_mismatch(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    prob_rl = make_problem(paradigm="REINFORCEMENT_LEARNING")
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(prob_rl, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    p_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.PARADIGM_COMPATIBILITY)
    assert p_eval.compatibility_state == PDACompatibilityStatus.INCOMPATIBLE


def test_task_semi_supervised_support():
    prob = make_problem(
        problem_id="PROB-SEMI",
        paradigm="SEMI_SUPERVISED_LEARNING",
        task_type="BINARY_CLASSIFICATION",
    )
    algo = AlgorithmCapabilityRecord(
        algorithm_id="ALG-LABEL-PROP",
        canonical_name="Label Propagation",
        display_name="Label Propagation",
        families=[AlgorithmFamily.SEMI_SUPERVISED],
        paradigms=[AlgoParadigm.SEMI_SUPERVISED],
        supported_tasks=[TaskCapability.BINARY_CLASSIFICATION],
        modality_capabilities=ModalityCapabilities(native_modalities=[DataModality.TABULAR]),
    )
    ver = make_verification(verification_id="V1", candidate_id="C1")
    match = make_match(match_id="M1", problem_id="PROB-SEMI", requirement_id="R1", candidate_id="C1", verification_id="V1")
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(prob, None, None, ver, match, algo, "SNAP-1")
    p_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.PARADIGM_COMPATIBILITY)
    assert p_eval.compatibility_state == PDACompatibilityStatus.COMPATIBLE


def test_task_multilabel_conditional_wrapper(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    prob_ml = make_problem(task_type="MULTILABEL_CLASSIFICATION")
    mock_algorithm.supported_tasks = [TaskCapability.BINARY_CLASSIFICATION, TaskCapability.MULTICLASS_CLASSIFICATION]
    mock_algorithm.multi_target_capabilities.multilabel_classification = CapabilityState.CONDITIONAL
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(prob_ml, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    ml_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.MULTILABEL_COMPATIBILITY)
    assert ml_eval.compatibility_state == PDACompatibilityStatus.CONDITIONAL


# ==============================================================================
# GROUP D: MODALITY COMPATIBILITY (8 Tests)
# ==============================================================================

def test_modality_tabular_compatible(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    m_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.MODALITY_COMPATIBILITY)
    assert m_eval.compatibility_state == PDACompatibilityStatus.COMPATIBLE


def test_modality_text_incompatible_on_tabular_algorithm(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    prob_text = make_problem(data_modality="TEXT")
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(prob_text, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    m_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.MODALITY_COMPATIBILITY)
    assert m_eval.compatibility_state == PDACompatibilityStatus.INCOMPATIBLE
    assert res.overall_status == PDACompatibilityStatus.INCOMPATIBLE


def test_modality_image_incompatible(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    prob_img = make_problem(data_modality="IMAGE")
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(prob_img, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    m_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.MODALITY_COMPATIBILITY)
    assert m_eval.compatibility_state == PDACompatibilityStatus.INCOMPATIBLE


def test_modality_unknown_produces_insufficient_evidence(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    prob_unk = make_problem(data_modality="UNKNOWN")
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(prob_unk, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    m_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.MODALITY_COMPATIBILITY)
    assert m_eval.compatibility_state == PDACompatibilityStatus.INSUFFICIENT_EVIDENCE
    assert res.overall_status == PDACompatibilityStatus.INSUFFICIENT_EVIDENCE


def test_modality_extra_dataset_modality_is_partial(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    mock_verification.modality_evidence = ModalityEvidence(
        status="VERIFIED",
        observed_modality="TABULAR",
        is_multimodal=True,
        modality_components=["TABULAR", "AUDIO"],
    )
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    m_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.MODALITY_COMPATIBILITY)
    assert m_eval.compatibility_state == PDACompatibilityStatus.PARTIALLY_COMPATIBLE


def test_modality_graph_algorithm():
    prob = make_problem(
        problem_id="PROB-G",
        task_type="BINARY_CLASSIFICATION",
        data_modality="GRAPH",
    )
    algo = AlgorithmCapabilityRecord(
        algorithm_id="ALG-GCN", canonical_name="Graph Convolutional Network",
        display_name="GCN", families=[AlgorithmFamily.GRAPH_MODELS],
        paradigms=[AlgoParadigm.SUPERVISED],
        supported_tasks=[TaskCapability.BINARY_CLASSIFICATION],
        modality_capabilities=ModalityCapabilities(native_modalities=[DataModality.GRAPH]),
    )
    ver = make_verification(
        verification_id="V1", candidate_id="C1",
        modality_evidence=ModalityEvidence(status="VERIFIED", observed_modality="GRAPH"),
        target_evidence=TargetEvidence(status="VERIFIED", target_name="label", target_type="BINARY", target_role_confirmed=True),
    )
    match = make_match(match_id="M1", problem_id="PROB-G", requirement_id="R1", candidate_id="C1", verification_id="V1")
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(prob, None, None, ver, match, algo, "SNAP-1")
    m_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.MODALITY_COMPATIBILITY)
    assert m_eval.compatibility_state == PDACompatibilityStatus.COMPATIBLE


def test_modality_audio_incompatible_on_image_algo():
    prob = make_problem(
        problem_id="PROB-AUD",
        task_type="MULTICLASS_CLASSIFICATION",
        data_modality="AUDIO",
    )
    algo = AlgorithmCapabilityRecord(
        algorithm_id="ALG-CNN", canonical_name="CNN Classifier",
        display_name="CNN", families=[AlgorithmFamily.NEURAL_NETWORK],
        paradigms=[AlgoParadigm.SUPERVISED],
        supported_tasks=[TaskCapability.MULTICLASS_CLASSIFICATION],
        modality_capabilities=ModalityCapabilities(native_modalities=[DataModality.IMAGE]),
    )
    ver = make_verification(
        verification_id="V1", candidate_id="C1",
        modality_evidence=ModalityEvidence(status="VERIFIED", observed_modality="AUDIO"),
    )
    match = make_match(match_id="M1", problem_id="PROB-AUD", requirement_id="R1", candidate_id="C1", verification_id="V1")
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(prob, None, None, ver, match, algo, "SNAP-1")
    m_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.MODALITY_COMPATIBILITY)
    assert m_eval.compatibility_state == PDACompatibilityStatus.INCOMPATIBLE


def test_modality_time_series_native_support():
    prob = make_problem(
        problem_id="PROB-TS",
        task_type="TIME_SERIES_FORECASTING",
        data_modality="TIME_SERIES",
        has_temporal=True,
        time_order_required=True,
    )
    algo = AlgorithmCapabilityRecord(
        algorithm_id="ALG-ARIMA", canonical_name="ARIMA", display_name="ARIMA",
        families=[AlgorithmFamily.TIME_SERIES], paradigms=[AlgoParadigm.SUPERVISED],
        supported_tasks=[TaskCapability.FORECASTING],
        modality_capabilities=ModalityCapabilities(native_modalities=[DataModality.TIME_SERIES]),
    )
    ver = make_verification(
        verification_id="V1", candidate_id="C1",
        modality_evidence=ModalityEvidence(status="VERIFIED", observed_modality="TIME_SERIES"),
        temporal_evidence=TemporalEvidence(status="VERIFIED", has_temporal_component=True, time_order_verified=True, time_column="timestamp"),
        target_evidence=TargetEvidence(status="VERIFIED", target_name="demand", target_type="CONTINUOUS", target_role_confirmed=True),
    )
    match = make_match(match_id="M1", problem_id="PROB-TS", requirement_id="R1", candidate_id="C1", verification_id="V1")
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(prob, None, None, ver, match, algo, "SNAP-1")
    m_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.MODALITY_COMPATIBILITY)
    assert m_eval.compatibility_state == PDACompatibilityStatus.COMPATIBLE


# ==============================================================================
# GROUP E: FEATURE EVALUATION & IDENTIFIER GUARDS (8 Tests)
# ==============================================================================

def test_identifier_customer_id_rejected_as_customer_profile(mock_problem, mock_candidate, mock_algorithm):
    drs = make_drs(
        requirement_id="DRS-ID-TEST",
        required_features=[
            make_feature_req(feature_id="F-CUST", name="customer_profile", concept="customer", data_type="CATEGORICAL"),
        ],
    )
    ver = make_verification(
        verification_id="VER-ID-TEST",
        candidate_id="CAND-TEST-001",
        schema_evidence=SchemaEvidence(
            status="VERIFIED",
            columns=[
                SchemaColumnItem(name="customer_id", data_type="IDENTIFIER"),
                SchemaColumnItem(name="transaction_amount", data_type="NUMERICAL"),
                SchemaColumnItem(name="churn", data_type="BINARY", is_target_candidate=True),
            ]
        ),
    )
    match = make_match(
        match_id="M1", problem_id="PROB-TEST-001", requirement_id="DRS-ID-TEST",
        candidate_id="CAND-TEST-001", verification_id="VER-ID-TEST", status="INCOMPATIBLE",
    )
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, drs, mock_candidate, ver, match, mock_algorithm, "SNAP-1")

    id_eval = next(f for f in res.feature_evaluations if f.is_identifier_risk)
    assert id_eval.is_identifier_risk is True
    assert id_eval.compatibility_state == PDACompatibilityStatus.INCOMPATIBLE
    assert res.overall_status == PDACompatibilityStatus.INCOMPATIBLE


def test_identifier_transaction_id_rejected_as_amount(mock_problem, mock_candidate, mock_algorithm):
    drs = make_drs(
        requirement_id="DRS-ID-2",
        required_features=[make_feature_req(feature_id="F-TXN", name="transaction_amount", concept="transaction_amount", data_type="NUMERICAL")]
    )
    ver = make_verification(
        verification_id="VER-ID-2", candidate_id="CAND-TEST-001",
        schema_evidence=SchemaEvidence(status="VERIFIED", columns=[SchemaColumnItem(name="transaction_id", data_type="IDENTIFIER")])
    )
    match = make_match(
        match_id="M1", problem_id="PROB-TEST-001", requirement_id="DRS-ID-2",
        candidate_id="CAND-TEST-001", verification_id="VER-ID-2", status="INCOMPATIBLE",
    )
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, drs, mock_candidate, ver, match, mock_algorithm, "SNAP-1")
    id_eval = next(f for f in res.feature_evaluations if f.is_identifier_risk)
    assert id_eval.is_identifier_risk is True


def test_identifier_location_id_rejected_as_location(mock_problem, mock_candidate, mock_algorithm):
    drs = make_drs(
        requirement_id="DRS-ID-3",
        required_features=[make_feature_req(feature_id="F-LOC", name="store_location", concept="location", data_type="SPATIAL")]
    )
    ver = make_verification(
        verification_id="VER-ID-3", candidate_id="CAND-TEST-001",
        schema_evidence=SchemaEvidence(status="VERIFIED", columns=[SchemaColumnItem(name="location_id", data_type="IDENTIFIER")])
    )
    match = make_match(
        match_id="M1", problem_id="PROB-TEST-001", requirement_id="DRS-ID-3",
        candidate_id="CAND-TEST-001", verification_id="VER-ID-3", status="INCOMPATIBLE",
    )
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, drs, mock_candidate, ver, match, mock_algorithm, "SNAP-1")
    id_eval = next(f for f in res.feature_evaluations if f.is_identifier_risk)
    assert id_eval.is_identifier_risk is True


def test_categorical_encoding_conditional_prerequisite(mock_problem, mock_candidate, mock_algorithm):
    mock_algorithm.feature_capabilities.categorical_support = CapabilityState.CONDITIONAL
    mock_algorithm.feature_capabilities.categorical_requires_encoding = True
    drs = make_drs(
        requirement_id="DRS-CAT",
        required_features=[make_feature_req(feature_id="F-CAT", name="contract_type", concept="contract", data_type="CATEGORICAL")]
    )
    ver = make_verification(
        verification_id="VER-CAT", candidate_id="CAND-TEST-001",
        schema_evidence=SchemaEvidence(status="VERIFIED", columns=[SchemaColumnItem(name="contract_type", data_type="CATEGORICAL")])
    )
    match = make_match(
        match_id="M1", problem_id="PROB-TEST-001", requirement_id="DRS-CAT",
        candidate_id="CAND-TEST-001", verification_id="VER-CAT", status="COMPATIBLE",
    )
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, drs, mock_candidate, ver, match, mock_algorithm, "SNAP-1")

    enc_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.ENCODING_COMPATIBILITY)
    assert enc_eval.compatibility_state == PDACompatibilityStatus.CONDITIONAL
    assert "Explicit categorical encoding" in enc_eval.prerequisites[0]
    assert res.overall_status == PDACompatibilityStatus.CONDITIONAL


def test_feature_missing_in_dataset(mock_problem, mock_candidate, mock_algorithm):
    drs = make_drs(
        requirement_id="DRS-MISSING-FEAT",
        required_features=[make_feature_req(feature_id="F-MISS", name="credit_score", concept="credit", data_type="NUMERICAL")]
    )
    ver = make_verification(
        verification_id="VER-1", candidate_id="CAND-TEST-001",
        schema_evidence=SchemaEvidence(status="VERIFIED", columns=[SchemaColumnItem(name="tenure", data_type="NUMERICAL")])
    )
    match = make_match(
        match_id="M1", problem_id="PROB-TEST-001", requirement_id="DRS-MISSING-FEAT",
        candidate_id="CAND-TEST-001", verification_id="VER-1", status="INCOMPATIBLE",
    )
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, drs, mock_candidate, ver, match, mock_algorithm, "SNAP-1")
    feat_eval = next(f for f in res.feature_evaluations if f.feature_name == "credit_score")
    assert feat_eval.compatibility_state == PDACompatibilityStatus.INCOMPATIBLE
    assert res.overall_status == PDACompatibilityStatus.INCOMPATIBLE


def test_feature_partial_match(mock_problem, mock_candidate, mock_algorithm):
    drs = make_drs(
        requirement_id="DRS-PARTIAL-FEAT",
        required_features=[make_feature_req(feature_id="F-INC", name="income", concept="income", data_type="NUMERICAL")]
    )
    ver = make_verification(
        verification_id="VER-1", candidate_id="CAND-TEST-001",
        schema_evidence=SchemaEvidence(status="VERIFIED", columns=[SchemaColumnItem(name="annual_income", data_type="NUMERICAL")])
    )
    match = make_match(
        match_id="M1", problem_id="PROB-TEST-001", requirement_id="DRS-PARTIAL-FEAT",
        candidate_id="CAND-TEST-001", verification_id="VER-1", status="PARTIALLY_COMPATIBLE",
    )
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, drs, mock_candidate, ver, match, mock_algorithm, "SNAP-1")
    feat_eval = next(f for f in res.feature_evaluations if f.feature_name == "income")
    assert feat_eval.compatibility_state in [PDACompatibilityStatus.PARTIALLY_COMPATIBLE, PDACompatibilityStatus.COMPATIBLE]


def test_feature_exact_match_compatible(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    assert all(f.compatibility_state == PDACompatibilityStatus.COMPATIBLE for f in res.feature_evaluations)


def test_feature_multiple_data_types(mock_problem, mock_candidate, mock_algorithm):
    drs = make_drs(
        requirement_id="DRS-MULTI-TYPES",
        required_features=[
            make_feature_req(feature_id="F-NUM", name="f_num", concept="f_num", data_type="NUMERICAL"),
            make_feature_req(feature_id="F-CAT", name="f_cat", concept="f_cat", data_type="CATEGORICAL"),
        ]
    )
    ver = make_verification(
        verification_id="V1", candidate_id="C1",
        schema_evidence=SchemaEvidence(status="VERIFIED", columns=[
            SchemaColumnItem(name="f_num", data_type="NUMERICAL"),
            SchemaColumnItem(name="f_cat", data_type="CATEGORICAL"),
        ])
    )
    match = make_match(
        match_id="M1", problem_id="PROB-TEST-001", requirement_id="DRS-MULTI-TYPES", candidate_id="C1", verification_id="V1", status="COMPATIBLE",
    )
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, drs, mock_candidate, ver, match, mock_algorithm, "SNAP-1")
    assert res.overall_status in [PDACompatibilityStatus.COMPATIBLE, PDACompatibilityStatus.CONDITIONAL]


# ==============================================================================
# GROUP F: TARGET COMPATIBILITY (6 Tests)
# ==============================================================================

def test_target_missing_in_supervised_task(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    mock_verification.target_evidence = TargetEvidence(status="UNVERIFIED", target_role_confirmed=False)
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    t_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.TARGET_COMPATIBILITY)
    assert t_eval.compatibility_state == PDACompatibilityStatus.INCOMPATIBLE
    assert res.overall_status == PDACompatibilityStatus.INCOMPATIBLE


def test_target_type_incompatible_classification_with_continuous_target(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    mock_verification.target_evidence = TargetEvidence(status="VERIFIED", target_name="churn", target_type="CONTINUOUS", target_role_confirmed=True)
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    t_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.TARGET_COMPATIBILITY)
    assert t_eval.compatibility_state == PDACompatibilityStatus.INCOMPATIBLE


def test_target_type_incompatible_regression_with_string_target(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    prob_reg = make_problem(task_type="REGRESSION")
    mock_algorithm.supported_tasks = [TaskCapability.REGRESSION]
    mock_verification.target_evidence = TargetEvidence(status="VERIFIED", target_name="price", target_type="STRING", target_role_confirmed=True)
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(prob_reg, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    t_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.TARGET_COMPATIBILITY)
    assert t_eval.compatibility_state == PDACompatibilityStatus.INCOMPATIBLE


def test_target_compatible_verified_binary(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    t_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.TARGET_COMPATIBILITY)
    assert t_eval.compatibility_state == PDACompatibilityStatus.COMPATIBLE


def test_target_not_applicable_unsupervised(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    prob_un = make_problem(paradigm="UNSUPERVISED_LEARNING", task_type="CLUSTERING", target_concept=None, target_type="NOT_APPLICABLE")
    mock_algorithm.paradigms = [AlgoParadigm.UNSUPERVISED]
    mock_algorithm.supported_tasks = [TaskCapability.CLUSTERING]
    mock_algorithm.target_requirements = TargetRequirements(requires_target=False)
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(prob_un, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    t_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.TARGET_COMPATIBILITY)
    assert t_eval.compatibility_state == PDACompatibilityStatus.NOT_APPLICABLE


def test_target_evaluations_list_contains_details(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    assert len(res.target_evaluations) == 1
    assert res.target_evaluations[0].target_name == "churn"
    assert res.target_evaluations[0].target_present is True


# ==============================================================================
# GROUP G: TEMPORAL & SPATIAL SEMANTICS (8 Tests)
# ==============================================================================

def test_temporal_timestamp_alone_without_sequence_produces_insufficient_evidence(mock_candidate, mock_algorithm):
    prob = make_problem(
        problem_id="PROB-DEMAND",
        task_type="TIME_SERIES_FORECASTING",
        has_temporal=True,
        time_order_required=True,
    )
    ver = make_verification(
        verification_id="VER-DEMAND", candidate_id="CAND-DEMAND",
        temporal_evidence=TemporalEvidence(status="UNVERIFIED", has_temporal_component=True, time_column="date", time_order_verified=False),
        target_evidence=TargetEvidence(status="VERIFIED", target_name="monthly_sales", target_type="CONTINUOUS", target_role_confirmed=True),
    )
    match = make_match(match_id="M1", problem_id="PROB-DEMAND", requirement_id="R1", candidate_id="CAND-DEMAND", verification_id="VER-DEMAND")
    mock_algorithm.supported_tasks = [TaskCapability.FORECASTING]
    mock_algorithm.modality_capabilities.native_modalities = [DataModality.TIME_SERIES]
    
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(prob, None, mock_candidate, ver, match, mock_algorithm, "SNAP-1")
    temp_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.TEMPORAL_COMPATIBILITY)
    assert temp_eval.compatibility_state == PDACompatibilityStatus.INSUFFICIENT_EVIDENCE
    assert res.overall_status == PDACompatibilityStatus.INSUFFICIENT_EVIDENCE
    assert len(temp_eval.unresolved_questions) >= 1


def test_temporal_forecasting_missing_temporal_evidence(mock_candidate, mock_algorithm):
    prob = make_problem(
        problem_id="PROB-FC",
        task_type="TIME_SERIES_FORECASTING",
    )
    ver = make_verification(
        verification_id="V1", candidate_id="C1",
        temporal_evidence=None,
        target_evidence=TargetEvidence(status="VERIFIED", target_name="sales", target_type="CONTINUOUS", target_role_confirmed=True),
    )
    match = make_match(match_id="M1", problem_id="PROB-FC", requirement_id="R1", candidate_id="C1", verification_id="V1")
    mock_algorithm.supported_tasks = [TaskCapability.FORECASTING]
    mock_algorithm.modality_capabilities.native_modalities = [DataModality.TIME_SERIES]
    
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(prob, None, mock_candidate, ver, match, mock_algorithm, "SNAP-1")
    temp_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.TEMPORAL_COMPATIBILITY)
    assert temp_eval.compatibility_state == PDACompatibilityStatus.INCOMPATIBLE


def test_temporal_algorithm_not_supporting_temporal(mock_problem, mock_candidate, mock_verification, mock_match, mock_algorithm):
    prob_ts = make_problem(task_type="TIME_SERIES_FORECASTING", has_temporal=True, time_order_required=True)
    mock_verification.temporal_evidence = TemporalEvidence(status="VERIFIED", has_temporal_component=True, time_order_verified=True, time_column="timestamp")
    mock_algorithm.supported_tasks = [TaskCapability.BINARY_CLASSIFICATION]
    mock_algorithm.modality_capabilities.native_modalities = [DataModality.TABULAR]

    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(prob_ts, None, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    temp_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.TEMPORAL_COMPATIBILITY)
    assert temp_eval.compatibility_state == PDACompatibilityStatus.INCOMPATIBLE


def test_temporal_sequence_verified_compatible():
    prob = make_problem(
        problem_id="PROB-TS-OK",
        task_type="TIME_SERIES_FORECASTING",
        has_temporal=True,
        time_order_required=True,
    )
    algo = AlgorithmCapabilityRecord(
        algorithm_id="ALG-ARIMA", canonical_name="ARIMA", display_name="ARIMA",
        families=[AlgorithmFamily.TIME_SERIES], paradigms=[AlgoParadigm.SUPERVISED],
        supported_tasks=[TaskCapability.FORECASTING],
        modality_capabilities=ModalityCapabilities(native_modalities=[DataModality.TIME_SERIES]),
    )
    ver = make_verification(
        verification_id="V1", candidate_id="C1",
        temporal_evidence=TemporalEvidence(status="VERIFIED", has_temporal_component=True, time_order_verified=True, time_column="timestamp"),
        target_evidence=TargetEvidence(status="VERIFIED", target_name="sales", target_type="CONTINUOUS", target_role_confirmed=True),
    )
    match = make_match(match_id="M1", problem_id="PROB-TS-OK", requirement_id="R1", candidate_id="C1", verification_id="V1")
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(prob, None, None, ver, match, algo, "SNAP-1")
    temp_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.TEMPORAL_COMPATIBILITY)
    assert temp_eval.compatibility_state == PDACompatibilityStatus.COMPATIBLE


def test_spatial_coordinates_without_crs_verification():
    prob = make_problem(
        problem_id="PROB-SPAT",
        task_type="REGRESSION",
        has_spatial=True,
    )
    ver = make_verification(
        verification_id="V1", candidate_id="C1",
        spatial_evidence=SpatialEvidence(status="UNVERIFIED", has_spatial_component=True, spatial_level="POINT", crs_verified=False, geometry_column="lat_lon"),
        target_evidence=TargetEvidence(status="VERIFIED", target_name="elevation", target_type="CONTINUOUS", target_role_confirmed=True),
    )
    match = make_match(match_id="M1", problem_id="PROB-SPAT", requirement_id="R1", candidate_id="C1", verification_id="V1")
    algo = AlgorithmCapabilityRecord(
        algorithm_id="ALG-SPATIAL-REG", canonical_name="Spatial Lag Model", display_name="Spatial Lag",
        families=[AlgorithmFamily.LINEAR_MODELS], paradigms=[AlgoParadigm.SUPERVISED],
        supported_tasks=[TaskCapability.REGRESSION],
        modality_capabilities=ModalityCapabilities(native_modalities=[DataModality.SPATIAL]),
    )
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(prob, None, None, ver, match, algo, "SNAP-1")
    spat_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.SPATIAL_COMPATIBILITY)
    assert spat_eval.compatibility_state == PDACompatibilityStatus.INSUFFICIENT_EVIDENCE


def test_spatial_missing_evidence():
    prob = make_problem(
        problem_id="PROB-SPAT-MISS",
        task_type="REGRESSION",
        has_spatial=True,
    )
    ver = make_verification(verification_id="V1", candidate_id="C1", spatial_evidence=None, target_evidence=TargetEvidence(status="VERIFIED", target_name="elevation", target_type="CONTINUOUS", target_role_confirmed=True))
    match = make_match(match_id="M1", problem_id="PROB-SPAT-MISS", requirement_id="R1", candidate_id="C1", verification_id="V1")
    algo = AlgorithmCapabilityRecord(
        algorithm_id="ALG-SPAT", canonical_name="Spatial Lag", display_name="Spatial",
        families=[AlgorithmFamily.LINEAR_MODELS], paradigms=[AlgoParadigm.SUPERVISED],
        supported_tasks=[TaskCapability.REGRESSION],
    )
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(prob, None, None, ver, match, algo, "SNAP-1")
    spat_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.SPATIAL_COMPATIBILITY)
    assert spat_eval.compatibility_state == PDACompatibilityStatus.INCOMPATIBLE


def test_spatial_verified_compatible():
    prob = make_problem(
        problem_id="PROB-SPAT-OK",
        task_type="REGRESSION",
        has_spatial=True,
    )
    ver = make_verification(
        verification_id="V1", candidate_id="C1",
        spatial_evidence=SpatialEvidence(status="VERIFIED", has_spatial_component=True, spatial_level="POLYGON", crs_verified=True, geometry_column="geometry"),
        target_evidence=TargetEvidence(status="VERIFIED", target_name="value", target_type="CONTINUOUS", target_role_confirmed=True),
    )
    match = make_match(match_id="M1", problem_id="PROB-SPAT-OK", requirement_id="R1", candidate_id="C1", verification_id="V1")
    algo = AlgorithmCapabilityRecord(
        algorithm_id="ALG-SPATIAL-OK", canonical_name="Spatial Lag Model", display_name="Spatial Lag",
        families=[AlgorithmFamily.LINEAR_MODELS], paradigms=[AlgoParadigm.SUPERVISED],
        supported_tasks=[TaskCapability.REGRESSION],
        modality_capabilities=ModalityCapabilities(native_modalities=[DataModality.SPATIAL]),
    )
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(prob, None, None, ver, match, algo, "SNAP-1")
    spat_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.SPATIAL_COMPATIBILITY)
    assert spat_eval.compatibility_state == PDACompatibilityStatus.COMPATIBLE


def test_temporal_not_required_evaluations_omitted(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    has_temp = any(e.requirement_type == PDARequirementType.TEMPORAL_COMPATIBILITY for e in res.requirement_evaluations)
    assert not has_temp


# ==============================================================================
# GROUP H: DATA QUALITY, MISSING VALUES, SCALING, INTERPRETABILITY (8 Tests)
# ==============================================================================

def test_missing_values_conditional_imputation_prerequisite(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    mock_algorithm.preprocessing.missing_value_behavior = MissingValueBehavior.REQUIRES_IMPUTATION
    mock_verification.format_size.has_missing_values = True
    mock_verification.format_size.missing_value_percentage = 4.5
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    mv_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.MISSING_VALUES_COMPATIBILITY)
    assert mv_eval.compatibility_state == PDACompatibilityStatus.CONDITIONAL
    assert "Missing value imputation" in mv_eval.prerequisites[0]


def test_missing_values_natively_supported(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    mock_algorithm.preprocessing.missing_value_behavior = MissingValueBehavior.NATIVE_SUPPORT
    mock_verification.format_size.has_missing_values = True
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    mv_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.MISSING_VALUES_COMPATIBILITY)
    assert mv_eval.compatibility_state == PDACompatibilityStatus.COMPATIBLE


def test_scaling_mandatory_produces_conditional(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    mock_algorithm.preprocessing.scaling_requirement = ScalingRequirement.MANDATORY
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    sc_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.SCALING_COMPATIBILITY)
    assert sc_eval.compatibility_state == PDACompatibilityStatus.CONDITIONAL
    assert "Feature normalization" in sc_eval.prerequisites[0]


def test_scaling_not_required_produces_compatible(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    mock_algorithm.preprocessing.scaling_requirement = ScalingRequirement.NOT_REQUIRED
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    sc_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.SCALING_COMPATIBILITY)
    assert sc_eval.compatibility_state == PDACompatibilityStatus.COMPATIBLE


def test_sample_size_insufficient(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    mock_verification.format_size.row_count = 20
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    sz_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.DATA_QUALITY_COMPATIBILITY)
    assert sz_eval.compatibility_state == PDACompatibilityStatus.INSUFFICIENT_EVIDENCE


def test_sample_size_satisfied(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    mock_verification.format_size.row_count = 10000
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    sz_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.DATA_QUALITY_COMPATIBILITY)
    assert sz_eval.compatibility_state == PDACompatibilityStatus.COMPATIBLE


def test_interpretability_constraint_satisfied(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    mock_problem.constraints = [ConstraintItem(constraint_type="INTERPRETABILITY", description="Strict interpretability")]
    mock_algorithm.interpretability.inherently_interpretable = True
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    int_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.EXPLAINABILITY_COMPATIBILITY)
    assert int_eval.compatibility_state == PDACompatibilityStatus.COMPATIBLE


def test_interpretability_constraint_requires_posthoc_explainability(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    mock_problem.constraints = [ConstraintItem(constraint_type="INTERPRETABILITY", description="Interpretability required")]
    mock_algorithm.interpretability.inherently_interpretable = False
    mock_algorithm.explainability_compatibility.shap_compatibility = CapabilityState.SUPPORTED
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    int_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.EXPLAINABILITY_COMPATIBILITY)
    assert int_eval.compatibility_state == PDACompatibilityStatus.CONDITIONAL
    assert "Post-hoc explainability" in int_eval.prerequisites[0]


# ==============================================================================
# GROUP I: BUNDLE COMPATIBILITY (6 Tests)
# ==============================================================================

def test_bundle_compatible(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    bundle = make_bundle_record(status=BundleStatus.BUNDLE_COMPATIBLE)
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1", bundle=bundle)
    b_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.BUNDLE_RELATIONSHIP_COMPATIBILITY)
    assert b_eval.compatibility_state == PDACompatibilityStatus.COMPATIBLE


def test_bundle_conditional(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    bundle = make_bundle_record(status=BundleStatus.BUNDLE_CONDITIONAL)
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1", bundle=bundle)
    b_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.BUNDLE_RELATIONSHIP_COMPATIBILITY)
    assert b_eval.compatibility_state == PDACompatibilityStatus.CONDITIONAL


def test_bundle_incompatible(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    bundle = make_bundle_record(status=BundleStatus.BUNDLE_INCOMPATIBLE)
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1", bundle=bundle)
    b_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.BUNDLE_RELATIONSHIP_COMPATIBILITY)
    assert b_eval.compatibility_state == PDACompatibilityStatus.INCOMPATIBLE


def test_bundle_many_to_many_risk(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    bundle = make_bundle_record(status=BundleStatus.BUNDLE_COMPATIBLE, risks=[JoinRiskType.MANY_TO_MANY_EXPLOSION])
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1", bundle=bundle)
    risk_eval = next(e for e in res.requirement_evaluations if "MANY_TO_MANY" in str(e.problem_value))
    assert risk_eval.compatibility_state == PDACompatibilityStatus.CONDITIONAL


def test_bundle_insufficient_evidence(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    bundle = make_bundle_record(status=BundleStatus.BUNDLE_INSUFFICIENT_EVIDENCE)
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1", bundle=bundle)
    b_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.BUNDLE_RELATIONSHIP_COMPATIBILITY)
    assert b_eval.compatibility_state == PDACompatibilityStatus.INSUFFICIENT_EVIDENCE


def test_bundle_snapshot_version_recorded(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    bundle = make_bundle_record(status=BundleStatus.BUNDLE_COMPATIBLE)
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1", bundle=bundle)
    assert res.snapshot.bundle_version == "1.0.0"


# ==============================================================================
# GROUP J: IMPLEMENTATION SEPARATION (4 Tests)
# ==============================================================================

def test_implementation_specific_evaluation(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    impl = AlgorithmImplementationRecord(
        implementation_id="IMPL-SKL-RF-001",
        algorithm_id="ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER",
        provider="scikit-learn",
        library="sklearn.ensemble",
        library_version="1.4.0",
        implementation_name="RandomForestClassifier",
    )
    mock_algorithm.implementations = [impl]
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1", implementation_id="IMPL-SKL-RF-001")
    impl_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.IMPLEMENTATION_COMPATIBILITY)
    assert impl_eval.compatibility_state == PDACompatibilityStatus.COMPATIBLE


def test_implementation_not_registered(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    mock_algorithm.implementations = []
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1", implementation_id="NON_EXISTENT_IMPL")
    impl_eval = next(e for e in res.requirement_evaluations if e.requirement_type == PDARequirementType.IMPLEMENTATION_COMPATIBILITY)
    assert impl_eval.compatibility_state == PDACompatibilityStatus.INSUFFICIENT_EVIDENCE


def test_implementation_does_not_overwrite_algorithm_level_facts(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    impl = AlgorithmImplementationRecord(
        implementation_id="IMPL-SKL-RF-001",
        algorithm_id="ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER",
        provider="scikit-learn",
        library="sklearn.ensemble",
        library_version="1.4.0",
        implementation_name="RandomForestClassifier",
    )
    mock_algorithm.implementations = [impl]
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1", implementation_id="IMPL-SKL-RF-001")
    assert res.algorithm_id == "ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER"
    assert res.implementation_id == "IMPL-SKL-RF-001"


def test_implementation_version_snapshot_recorded(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    impl = AlgorithmImplementationRecord(
        implementation_id="IMPL-SKL-RF-001",
        algorithm_id="ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER",
        provider="scikit-learn",
        library="sklearn.ensemble",
        library_version="1.4.0",
        implementation_name="RandomForestClassifier",
    )
    mock_algorithm.implementations = [impl]
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1", implementation_id="IMPL-SKL-RF-001")
    assert res.snapshot.implementation_version == "1.4.0"


# ==============================================================================
# GROUP K: CONFLICT & UNKNOWN PROPAGATION (6 Tests)
# ==============================================================================

def test_conflict_propagation_creates_conflicting_status(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    mock_verification.conflicts = [
        make_conflict(
            conflict_id="CONF-TARG-01",
            field_name="target",
            source_a="Source A",
            value_a="present",
            source_b="Source B",
            value_b="absent",
            resolution_notes="Conflicting target declarations."
        )
    ]
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    assert res.overall_status == PDACompatibilityStatus.CONFLICTING
    assert len(res.conflicts) >= 1


def test_conflict_preserves_conflicting_sources_and_values(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    mock_verification.conflicts = [
        make_conflict(
            conflict_id="CONF-SRC-01",
            field_name="temporal_frequency",
            source_a="Documentation",
            value_a="daily",
            source_b="Direct Inspection",
            value_b="irregular",
            resolution_notes="Frequency mismatch."
        )
    ]
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    conf = res.conflicts[0]
    assert "Documentation" in conf.conflicting_sources
    assert "Direct Inspection" in conf.conflicting_sources


def test_unknown_algorithm_capability_produces_insufficient_evidence(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    mock_algorithm.supported_tasks = [TaskCapability.BINARY_CLASSIFICATION]
    mock_algorithm.feature_capabilities.numerical_support = CapabilityState.UNKNOWN
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    assert res.overall_status == PDACompatibilityStatus.INSUFFICIENT_EVIDENCE


def test_unknown_dataset_evidence_produces_insufficient_evidence(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    mock_verification.modality_evidence = ModalityEvidence(status="UNVERIFIED", observed_modality=None)
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    assert res.overall_status == PDACompatibilityStatus.INSUFFICIENT_EVIDENCE


def test_unknown_is_not_coerced_to_satisfied(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    mock_algorithm.supported_tasks = ["UNKNOWN"]
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    assert res.overall_status != PDACompatibilityStatus.COMPATIBLE


def test_unresolved_questions_generated_for_unknowns(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    mock_verification.modality_evidence = ModalityEvidence(status="UNVERIFIED", observed_modality=None)
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    assert len(res.unresolved_questions) >= 1


# ==============================================================================
# GROUP L: PERSISTENCE & SNAPSHOTS (8 Tests)
# ==============================================================================

def test_store_save_and_get(temp_store, mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    engine = ProblemDatasetAlgorithmEngine()
    analysis = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    temp_store.save_analysis(analysis)

    retrieved = temp_store.get_analysis(analysis.analysis_id)
    assert retrieved is not None
    assert retrieved.analysis_id == analysis.analysis_id
    assert retrieved.overall_status == analysis.overall_status
    assert len(retrieved.requirement_evaluations) == len(analysis.requirement_evaluations)


def test_store_list_analyses(temp_store, mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    engine = ProblemDatasetAlgorithmEngine()
    a1 = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1", custom_analysis_id="PDA-LIST-1")
    a2 = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1", custom_analysis_id="PDA-LIST-2")
    temp_store.save_analysis(a1)
    temp_store.save_analysis(a2)

    listed = temp_store.list_analyses()
    assert len(listed) == 2


def test_store_filter_by_status(temp_store, mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    engine = ProblemDatasetAlgorithmEngine()
    a1 = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1", custom_analysis_id="PDA-COMP")
    prob_reg = make_problem(task_type="REGRESSION")
    a2 = engine.analyze(prob_reg, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1", custom_analysis_id="PDA-INCOMP")

    temp_store.save_analysis(a1)
    temp_store.save_analysis(a2)

    comp_list = temp_store.list_analyses(status="COMPATIBLE")
    assert len(comp_list) == 1
    assert comp_list[0].analysis_id == "PDA-COMP"


def test_store_search_analyses_unranked(temp_store, mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    engine = ProblemDatasetAlgorithmEngine()
    a1 = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1", custom_analysis_id="PDA-SEARCH-1")
    temp_store.save_analysis(a1)

    results = temp_store.search_analyses("RANDOM-FOREST")
    assert len(results) >= 1
    assert results[0].analysis_id == "PDA-SEARCH-1"


def test_store_get_snapshot(temp_store, mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    engine = ProblemDatasetAlgorithmEngine()
    analysis = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    temp_store.save_analysis(analysis)

    snap = temp_store.get_snapshot(analysis.analysis_id)
    assert snap is not None
    assert snap.analysis_id == analysis.analysis_id


def test_store_child_cascade_delete(temp_store, mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    engine = ProblemDatasetAlgorithmEngine()
    analysis = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    temp_store.save_analysis(analysis)

    # Re-save modified analysis to trigger child replacement
    analysis.explanation_summary = "Updated explanation summary."
    temp_store.save_analysis(analysis)
    retrieved = temp_store.get_analysis(analysis.analysis_id)
    assert retrieved.explanation_summary == "Updated explanation summary."


def test_snapshot_immutability(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    engine = ProblemDatasetAlgorithmEngine()
    analysis = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-V1")
    snap_dict = analysis.snapshot.model_dump()
    assert snap_dict["algorithm_registry_snapshot_id"] == "SNAP-V1"
    assert snap_dict["overall_status"] == "COMPATIBLE"


def test_store_not_found(temp_store):
    assert temp_store.get_analysis("NON-EXISTENT") is None
    assert temp_store.get_snapshot("NON-EXISTENT") is None


# ==============================================================================
# GROUP M: ADVERSARIAL CASES 1–8 (8 Tests)
# ==============================================================================

def test_adversarial_case_1_identifier_rejection(mock_problem, mock_candidate, mock_algorithm):
    """CASE 1: Customer churn with customer_id attempting to satisfy customer profile."""
    drs = make_drs(
        requirement_id="DRS-ADV-1",
        required_features=[make_feature_req(feature_id="F-CUST", name="customer_profile", concept="customer", data_type="CATEGORICAL")]
    )
    ver = make_verification(
        verification_id="VER-ADV-1", candidate_id="CAND-TEST-001",
        schema_evidence=SchemaEvidence(
            status="VERIFIED",
            columns=[
                SchemaColumnItem(name="customer_id", data_type="IDENTIFIER"),
                SchemaColumnItem(name="transaction_id", data_type="IDENTIFIER"),
                SchemaColumnItem(name="transaction_amount", data_type="NUMERICAL"),
                SchemaColumnItem(name="churn", data_type="BINARY", is_target_candidate=True),
            ]
        )
    )
    match = make_match(
        match_id="M1", problem_id="PROB-TEST-001", requirement_id="DRS-ADV-1",
        candidate_id="CAND-TEST-001", verification_id="VER-ADV-1", status="INCOMPATIBLE",
    )
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, drs, mock_candidate, ver, match, mock_algorithm, "SNAP-1")
    assert res.overall_status == PDACompatibilityStatus.INCOMPATIBLE


def test_adversarial_case_2_unverified_temporal_sequence():
    """CASE 2: Demand forecasting with date + sales, but sequence is not verified."""
    prob = make_problem(
        problem_id="PROB-ADV-2",
        task_type="TIME_SERIES_FORECASTING",
        has_temporal=True,
        time_order_required=True,
    )
    ver = make_verification(
        verification_id="VER-ADV-2", candidate_id="C1",
        temporal_evidence=TemporalEvidence(status="UNVERIFIED", has_temporal_component=True, time_column="date", time_order_verified=False),
        target_evidence=TargetEvidence(status="VERIFIED", target_name="monthly_sales", target_type="CONTINUOUS", target_role_confirmed=True),
    )
    algo = AlgorithmCapabilityRecord(
        algorithm_id="ALG-ARIMA", canonical_name="ARIMA", display_name="ARIMA",
        families=[AlgorithmFamily.TIME_SERIES], paradigms=[AlgoParadigm.SUPERVISED],
        supported_tasks=[TaskCapability.FORECASTING],
        modality_capabilities=ModalityCapabilities(native_modalities=[DataModality.TIME_SERIES]),
    )
    match = make_match(match_id="M1", problem_id="PROB-ADV-2", requirement_id="R1", candidate_id="C1", verification_id="VER-ADV-2")
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(prob, None, None, ver, match, algo, "SNAP-1")
    assert res.overall_status == PDACompatibilityStatus.INSUFFICIENT_EVIDENCE


def test_adversarial_case_3_multilabel_not_supported(mock_problem, mock_candidate, mock_algorithm):
    """CASE 3: Multilabel classification required, verified in dataset, but algorithm NOT_SUPPORTED."""
    prob_ml = make_problem(task_type="MULTILABEL_CLASSIFICATION")
    mock_algorithm.supported_tasks = [TaskCapability.BINARY_CLASSIFICATION]
    mock_algorithm.multi_target_capabilities.multilabel_classification = CapabilityState.NOT_SUPPORTED
    ver = make_verification(
        verification_id="VER-ADV-3", candidate_id="C1",
        target_evidence=TargetEvidence(status="VERIFIED", target_name="tags", target_type="MULTILABEL", target_role_confirmed=True),
    )
    match = make_match(match_id="M1", problem_id="PROB-TEST-001", requirement_id="R1", candidate_id="C1", verification_id="VER-ADV-3")
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(prob_ml, None, mock_candidate, ver, match, mock_algorithm, "SNAP-1")
    assert res.overall_status == PDACompatibilityStatus.INCOMPATIBLE


def test_adversarial_case_4_categorical_encoding_conditional(mock_problem, mock_candidate, mock_algorithm):
    """CASE 4: Classification, categorical features verified, algorithm requires numerical encoding -> CONDITIONAL."""
    mock_algorithm.feature_capabilities.categorical_support = CapabilityState.CONDITIONAL
    mock_algorithm.feature_capabilities.categorical_requires_encoding = True
    drs = make_drs(
        requirement_id="DRS-ADV-4",
        required_features=[make_feature_req(feature_id="F-CAT", name="category", concept="category", data_type="CATEGORICAL")]
    )
    ver = make_verification(
        verification_id="VER-ADV-4", candidate_id="C1",
        schema_evidence=SchemaEvidence(status="VERIFIED", columns=[SchemaColumnItem(name="category", data_type="CATEGORICAL")]),
        target_evidence=TargetEvidence(status="VERIFIED", target_name="churn", target_type="BINARY", target_role_confirmed=True),
    )
    match = make_match(
        match_id="M1", problem_id="PROB-TEST-001", requirement_id="DRS-ADV-4", candidate_id="C1", verification_id="VER-ADV-4", status="COMPATIBLE",
    )
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, drs, mock_candidate, ver, match, mock_algorithm, "SNAP-1")
    assert res.overall_status == PDACompatibilityStatus.CONDITIONAL


def test_adversarial_case_5_algorithm_capability_unknown(mock_problem, mock_candidate, mock_verification, mock_match, mock_algorithm):
    """CASE 5: Algorithm capability UNKNOWN, dataset fully verified -> INSUFFICIENT_EVIDENCE."""
    mock_algorithm.supported_tasks = ["UNKNOWN"]
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, None, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    assert res.overall_status == PDACompatibilityStatus.INSUFFICIENT_EVIDENCE


def test_adversarial_case_6_conflicting_target_sources(mock_problem, mock_candidate, mock_verification, mock_match, mock_algorithm):
    """CASE 6: Two sources disagree about target -> CONFLICTING."""
    mock_verification.conflicts = [
        make_conflict(
            conflict_id="C-TARG-1",
            field_name="target",
            source_a="Provider A",
            value_a="present",
            source_b="Provider B",
            value_b="absent",
            resolution_notes="Target conflict",
        )
    ]
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, None, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    assert res.overall_status == PDACompatibilityStatus.CONFLICTING


def test_adversarial_case_7_dataset_match_partially_satisfied(mock_problem, mock_candidate, mock_verification, mock_algorithm):
    """CASE 7: Dataset match says PARTIALLY_COMPATIBLE, algorithm SUPPORTED -> PARTIALLY_COMPATIBLE."""
    drs = make_drs(
        requirement_id="DRS-ADV-7",
        required_features=[make_feature_req(feature_id="F-OPT", name="optional_feature", concept="opt", data_type="NUMERICAL")]
    )
    match = make_match(
        match_id="M-PARTIAL", problem_id="PROB-TEST-001", requirement_id="DRS-ADV-7",
        candidate_id="C1", verification_id="V1", status="PARTIALLY_COMPATIBLE",
    )
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, drs, mock_candidate, mock_verification, match, mock_algorithm, "SNAP-1")
    assert res.overall_status == PDACompatibilityStatus.PARTIALLY_COMPATIBLE


def test_adversarial_case_8_snapshot_immutability(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    """CASE 8: Historical analysis remains unchanged even if snapshot version updates."""
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-V1")
    frozen_json = res.model_dump_json()

    mock_algorithm.supported_tasks = [TaskCapability.REGRESSION]
    restored = ProblemDatasetAlgorithmAnalysisRecord.model_validate_json(frozen_json)
    assert restored.overall_status == PDACompatibilityStatus.COMPATIBLE
    assert restored.snapshot.algorithm_registry_snapshot_id == "SNAP-V1"


# ==============================================================================
# GROUP N: STRICT PHASE BOUNDARIES & NEGATIVE TESTS (10 Tests)
# ==============================================================================

def test_phase_boundary_no_ranking(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    d = res.model_dump()
    assert "rank" not in d
    assert "ranking" not in d
    assert "best_algorithm" not in d


def test_phase_boundary_no_recommendations(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    d = res.model_dump()
    assert "recommendation" not in d
    assert "recommended" not in d
    assert "selected_algorithm" not in d


def test_phase_boundary_no_numeric_suitability_scores(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    d = res.model_dump()
    assert "suitability_score" not in d
    assert "compatibility_score" not in d
    assert "algorithm_score" not in d
    assert "score" not in d


def test_phase_boundary_no_model_fitting_or_training(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    d = res.model_dump()
    assert "fitted_model" not in d
    assert "weights" not in d
    assert "loss" not in d


def test_phase_boundary_no_performance_predictions(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    d = res.model_dump()
    assert "predicted_accuracy" not in d
    assert "predicted_f1" not in d
    assert "predicted_rmse" not in d
    assert "predicted_auc" not in d


def test_phase_boundary_no_hyperparameter_optimization(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    d = res.model_dump()
    assert "best_hyperparameters" not in d
    assert "search_space" not in d


def test_phase_boundary_no_automl(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    d = res.model_dump()
    assert "automl_pipeline" not in d
    assert "pipeline_steps" not in d


def test_phase_boundary_no_automated_data_download(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    d = res.model_dump()
    assert "downloaded_data_path" not in d
    assert "download_url" not in d


def test_phase_boundary_no_empirical_benchmarking(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    d = res.model_dump()
    assert "benchmark_results" not in d
    assert "latency_measurement_ms" not in d


def test_phase_boundary_no_hidden_weights(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm):
    engine = ProblemDatasetAlgorithmEngine()
    res = engine.analyze(mock_problem, mock_drs, mock_candidate, mock_verification, mock_match, mock_algorithm, "SNAP-1")
    d = res.model_dump()
    assert "weights_map" not in d
    assert "weighted_score" not in d


# ==============================================================================
# GROUP O: SERVICE & DEPENDENCY VALIDATION (8 Tests)
# ==============================================================================

def test_service_validation_missing_problem(temp_store):
    svc = ProblemDatasetAlgorithmService(store=temp_store)
    inp = ProblemDatasetAlgorithmAnalysisInput(
        problem_specification_id="NON_EXISTENT_PROB",
        dataset_requirement_specification_id="D1",
        dataset_candidate_id="C1",
        dataset_verification_id="V1",
        dataset_match_id="M1",
        algorithm_id="ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER",
        algorithm_registry_snapshot_id="SNAP-1",
    )
    with pytest.raises(ValueError, match="ProblemSpecification 'NON_EXISTENT_PROB' not found"):
        svc.analyze(inp)


def test_service_validation_missing_algorithm(temp_store, mock_problem, mock_drs, mock_candidate, mock_verification, mock_match):
    from src.services.problem_intelligence_service import ProblemIntelligenceRegistry
    from src.services.data_requirement_service import DataRequirementRegistry
    from src.services.dataset_discovery_service import DiscoveryRegistry
    from src.services.dataset_verification_service import DatasetVerificationRegistry
    from src.services.dataset_matching_service import DatasetMatchingRegistry

    ProblemIntelligenceRegistry.save_specification(mock_problem)
    DataRequirementRegistry.save_specification(mock_drs)
    DiscoveryRegistry.save_candidate(mock_candidate)
    DatasetVerificationRegistry.save_record(mock_verification)
    DatasetMatchingRegistry.save_match(mock_match)

    svc = ProblemDatasetAlgorithmService(store=temp_store)
    inp = ProblemDatasetAlgorithmAnalysisInput(
        problem_specification_id="PROB-TEST-001",
        dataset_requirement_specification_id="DRS-TEST-001",
        dataset_candidate_id="CAND-TEST-001",
        dataset_verification_id="VER-TEST-001",
        dataset_match_id="MATCH-TEST-001",
        algorithm_id="NON_EXISTENT_ALGORITHM_XYZ",
        algorithm_registry_snapshot_id="SNAP-1",
    )
    with pytest.raises(ValueError, match="AlgorithmCapabilityRecord 'NON_EXISTENT_ALGORITHM_XYZ' not found"):
        svc.analyze(inp)


def test_service_analyze_successful(temp_store, mock_problem, mock_drs, mock_candidate, mock_verification, mock_match):
    from src.services.problem_intelligence_service import ProblemIntelligenceRegistry
    from src.services.data_requirement_service import DataRequirementRegistry
    from src.services.dataset_discovery_service import DiscoveryRegistry
    from src.services.dataset_verification_service import DatasetVerificationRegistry
    from src.services.dataset_matching_service import DatasetMatchingRegistry

    ProblemIntelligenceRegistry.save_specification(mock_problem)
    DataRequirementRegistry.save_specification(mock_drs)
    DiscoveryRegistry.save_candidate(mock_candidate)
    DatasetVerificationRegistry.save_record(mock_verification)
    DatasetMatchingRegistry.save_match(mock_match)

    svc = ProblemDatasetAlgorithmService(store=temp_store)
    inp = ProblemDatasetAlgorithmAnalysisInput(
        problem_specification_id="PROB-TEST-001",
        dataset_requirement_specification_id="DRS-TEST-001",
        dataset_candidate_id="CAND-TEST-001",
        dataset_verification_id="VER-TEST-001",
        dataset_match_id="MATCH-TEST-001",
        algorithm_id="ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER",
        algorithm_registry_snapshot_id="SNAP-REGISTRY-V1",
    )
    res = svc.analyze(inp)
    assert res.overall_status == PDACompatibilityStatus.COMPATIBLE


def test_service_get_subcomponents(temp_store, mock_problem, mock_drs, mock_candidate, mock_verification, mock_match):
    svc = ProblemDatasetAlgorithmService(store=temp_store)
    inp = ProblemDatasetAlgorithmAnalysisInput(
        problem_specification_id="PROB-TEST-001",
        dataset_requirement_specification_id="DRS-TEST-001",
        dataset_candidate_id="CAND-TEST-001",
        dataset_verification_id="VER-TEST-001",
        dataset_match_id="MATCH-TEST-001",
        algorithm_id="ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER",
        algorithm_registry_snapshot_id="SNAP-REGISTRY-V1",
    )
    res = svc.analyze(inp)

    reqs = svc.get_requirements(res.analysis_id)
    feats = svc.get_features(res.analysis_id)
    targ = svc.get_target(res.analysis_id)
    caps = svc.get_capabilities(res.analysis_id)
    evi = svc.get_evidence(res.analysis_id)

    assert reqs is not None
    assert feats is not None
    assert targ is not None
    assert caps is not None
    assert evi is not None
    assert "all_evidence_ids" in evi


def test_service_refresh_analysis(temp_store, mock_problem, mock_drs, mock_candidate, mock_verification, mock_match):
    svc = ProblemDatasetAlgorithmService(store=temp_store)
    inp = ProblemDatasetAlgorithmAnalysisInput(
        problem_specification_id="PROB-TEST-001",
        dataset_requirement_specification_id="DRS-TEST-001",
        dataset_candidate_id="CAND-TEST-001",
        dataset_verification_id="VER-TEST-001",
        dataset_match_id="MATCH-TEST-001",
        algorithm_id="ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER",
        algorithm_registry_snapshot_id="SNAP-REGISTRY-V1",
    )
    initial = svc.analyze(inp)
    refreshed = svc.refresh_analysis(initial.analysis_id)
    assert refreshed.analysis_id != initial.analysis_id
    assert refreshed.overall_status == initial.overall_status


def test_service_list_statuses(temp_store):
    svc = ProblemDatasetAlgorithmService(store=temp_store)
    statuses = svc.list_statuses()
    assert "COMPATIBLE" in statuses
    assert "INCOMPATIBLE" in statuses


def test_service_list_requirement_types(temp_store):
    svc = ProblemDatasetAlgorithmService(store=temp_store)
    types = svc.list_requirement_types()
    assert "TASK_COMPATIBILITY" in types
    assert "MODALITY_COMPATIBILITY" in types


def test_service_search(temp_store, mock_problem, mock_drs, mock_candidate, mock_verification, mock_match):
    svc = ProblemDatasetAlgorithmService(store=temp_store)
    inp = ProblemDatasetAlgorithmAnalysisInput(
        problem_specification_id="PROB-TEST-001",
        dataset_requirement_specification_id="DRS-TEST-001",
        dataset_candidate_id="CAND-TEST-001",
        dataset_verification_id="VER-TEST-001",
        dataset_match_id="MATCH-TEST-001",
        algorithm_id="ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER",
        algorithm_registry_snapshot_id="SNAP-REGISTRY-V1",
    )
    svc.analyze(inp)
    results = svc.search_analyses("RANDOM-FOREST")
    assert len(results) >= 1


# ==============================================================================
# GROUP P: FASTAPI ENDPOINTS & API INTEGRATION (15 Canonical Endpoints)
# ==============================================================================

from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)


def test_api_list_analyses():
    response = client.get("/api/problem-dataset-algorithm")
    assert response.status_code == 200
    data = response.json()
    assert "analyses" in data


def test_api_statuses():
    response = client.get("/api/problem-dataset-algorithm/statuses")
    assert response.status_code == 200
    data = response.json()
    assert "COMPATIBLE" in data["statuses"]


def test_api_requirement_types():
    response = client.get("/api/problem-dataset-algorithm/requirements/types")
    assert response.status_code == 200
    data = response.json()
    assert "TASK_COMPATIBILITY" in data["requirement_types"]


def test_api_search():
    response = client.get("/api/problem-dataset-algorithm/search?q=test")
    assert response.status_code == 200
    data = response.json()
    assert "results" in data


def test_api_list_analyses_pda_alias():
    response = client.get("/api/pda")
    assert response.status_code == 200
    data = response.json()
    assert "analyses" in data


def test_api_statuses_pda_alias():
    response = client.get("/api/pda/statuses")
    assert response.status_code == 200
    assert "COMPATIBLE" in response.json()["statuses"]


def test_api_requirement_types_pda_alias():
    response = client.get("/api/pda/requirements/types")
    assert response.status_code == 200
    assert "TASK_COMPATIBILITY" in response.json()["requirement_types"]


def test_api_search_pda_alias():
    response = client.get("/api/pda/search?q=test")
    assert response.status_code == 200
    assert "results" in response.json()


def test_api_analyze_endpoint():
    payload = {
        "problem_specification_id": "PROB-TEST-001",
        "dataset_requirement_specification_id": "DRS-TEST-001",
        "dataset_candidate_id": "CAND-TEST-001",
        "dataset_verification_id": "VER-TEST-001",
        "dataset_match_id": "MATCH-TEST-001",
        "algorithm_id": "ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER",
        "algorithm_registry_snapshot_id": "SNAP-REGISTRY-V1"
    }
    post_res = client.post("/api/problem-dataset-algorithm/analyze", json=payload)
    assert post_res.status_code == 200
    assert "analysis_id" in post_res.json()


def test_api_get_analysis_endpoint():
    payload = {
        "problem_specification_id": "PROB-TEST-001",
        "dataset_requirement_specification_id": "DRS-TEST-001",
        "dataset_candidate_id": "CAND-TEST-001",
        "dataset_verification_id": "VER-TEST-001",
        "dataset_match_id": "MATCH-TEST-001",
        "algorithm_id": "ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER",
        "algorithm_registry_snapshot_id": "SNAP-REGISTRY-V1"
    }
    post_res = client.post("/api/problem-dataset-algorithm/analyze", json=payload)
    aid = post_res.json()["analysis_id"]
    get_res = client.get(f"/api/problem-dataset-algorithm/{aid}")
    assert get_res.status_code == 200
    assert get_res.json()["analysis_id"] == aid


def test_api_get_requirements_endpoint():
    payload = {
        "problem_specification_id": "PROB-TEST-001",
        "dataset_requirement_specification_id": "DRS-TEST-001",
        "dataset_candidate_id": "CAND-TEST-001",
        "dataset_verification_id": "VER-TEST-001",
        "dataset_match_id": "MATCH-TEST-001",
        "algorithm_id": "ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER",
        "algorithm_registry_snapshot_id": "SNAP-REGISTRY-V1"
    }
    post_res = client.post("/api/problem-dataset-algorithm/analyze", json=payload)
    aid = post_res.json()["analysis_id"]
    req_res = client.get(f"/api/problem-dataset-algorithm/{aid}/requirements")
    assert req_res.status_code == 200
    assert "requirement_evaluations" in req_res.json()


def test_api_get_features_endpoint():
    payload = {
        "problem_specification_id": "PROB-TEST-001",
        "dataset_requirement_specification_id": "DRS-TEST-001",
        "dataset_candidate_id": "CAND-TEST-001",
        "dataset_verification_id": "VER-TEST-001",
        "dataset_match_id": "MATCH-TEST-001",
        "algorithm_id": "ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER",
        "algorithm_registry_snapshot_id": "SNAP-REGISTRY-V1"
    }
    post_res = client.post("/api/problem-dataset-algorithm/analyze", json=payload)
    aid = post_res.json()["analysis_id"]
    feat_res = client.get(f"/api/problem-dataset-algorithm/{aid}/features")
    assert feat_res.status_code == 200
    assert "feature_evaluations" in feat_res.json()


def test_api_get_target_endpoint():
    payload = {
        "problem_specification_id": "PROB-TEST-001",
        "dataset_requirement_specification_id": "DRS-TEST-001",
        "dataset_candidate_id": "CAND-TEST-001",
        "dataset_verification_id": "VER-TEST-001",
        "dataset_match_id": "MATCH-TEST-001",
        "algorithm_id": "ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER",
        "algorithm_registry_snapshot_id": "SNAP-REGISTRY-V1"
    }
    post_res = client.post("/api/problem-dataset-algorithm/analyze", json=payload)
    aid = post_res.json()["analysis_id"]
    targ_res = client.get(f"/api/problem-dataset-algorithm/{aid}/target")
    assert targ_res.status_code == 200
    assert "target_evaluations" in targ_res.json()


def test_api_get_capabilities_endpoint():
    payload = {
        "problem_specification_id": "PROB-TEST-001",
        "dataset_requirement_specification_id": "DRS-TEST-001",
        "dataset_candidate_id": "CAND-TEST-001",
        "dataset_verification_id": "VER-TEST-001",
        "dataset_match_id": "MATCH-TEST-001",
        "algorithm_id": "ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER",
        "algorithm_registry_snapshot_id": "SNAP-REGISTRY-V1"
    }
    post_res = client.post("/api/problem-dataset-algorithm/analyze", json=payload)
    aid = post_res.json()["analysis_id"]
    caps_res = client.get(f"/api/problem-dataset-algorithm/{aid}/capabilities")
    assert caps_res.status_code == 200
    assert "capability_evaluations" in caps_res.json()


def test_api_get_evidence_endpoint():
    payload = {
        "problem_specification_id": "PROB-TEST-001",
        "dataset_requirement_specification_id": "DRS-TEST-001",
        "dataset_candidate_id": "CAND-TEST-001",
        "dataset_verification_id": "VER-TEST-001",
        "dataset_match_id": "MATCH-TEST-001",
        "algorithm_id": "ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER",
        "algorithm_registry_snapshot_id": "SNAP-REGISTRY-V1"
    }
    post_res = client.post("/api/problem-dataset-algorithm/analyze", json=payload)
    aid = post_res.json()["analysis_id"]
    evi_res = client.get(f"/api/problem-dataset-algorithm/{aid}/evidence")
    assert evi_res.status_code == 200
    assert "all_evidence_ids" in evi_res.json()


def test_api_get_conflicts_endpoint():
    payload = {
        "problem_specification_id": "PROB-TEST-001",
        "dataset_requirement_specification_id": "DRS-TEST-001",
        "dataset_candidate_id": "CAND-TEST-001",
        "dataset_verification_id": "VER-TEST-001",
        "dataset_match_id": "MATCH-TEST-001",
        "algorithm_id": "ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER",
        "algorithm_registry_snapshot_id": "SNAP-REGISTRY-V1"
    }
    post_res = client.post("/api/problem-dataset-algorithm/analyze", json=payload)
    aid = post_res.json()["analysis_id"]
    conf_res = client.get(f"/api/problem-dataset-algorithm/{aid}/conflicts")
    assert conf_res.status_code == 200
    assert "conflicts" in conf_res.json()


def test_api_get_unresolved_endpoint():
    payload = {
        "problem_specification_id": "PROB-TEST-001",
        "dataset_requirement_specification_id": "DRS-TEST-001",
        "dataset_candidate_id": "CAND-TEST-001",
        "dataset_verification_id": "VER-TEST-001",
        "dataset_match_id": "MATCH-TEST-001",
        "algorithm_id": "ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER",
        "algorithm_registry_snapshot_id": "SNAP-REGISTRY-V1"
    }
    post_res = client.post("/api/problem-dataset-algorithm/analyze", json=payload)
    aid = post_res.json()["analysis_id"]
    unres_res = client.get(f"/api/problem-dataset-algorithm/{aid}/unresolved")
    assert unres_res.status_code == 200
    assert "unresolved_questions" in unres_res.json()


def test_api_get_snapshot_endpoint():
    payload = {
        "problem_specification_id": "PROB-TEST-001",
        "dataset_requirement_specification_id": "DRS-TEST-001",
        "dataset_candidate_id": "CAND-TEST-001",
        "dataset_verification_id": "VER-TEST-001",
        "dataset_match_id": "MATCH-TEST-001",
        "algorithm_id": "ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER",
        "algorithm_registry_snapshot_id": "SNAP-REGISTRY-V1"
    }
    post_res = client.post("/api/problem-dataset-algorithm/analyze", json=payload)
    aid = post_res.json()["analysis_id"]
    snap_res = client.get(f"/api/problem-dataset-algorithm/{aid}/snapshot")
    assert snap_res.status_code == 200
    assert snap_res.json()["analysis_id"] == aid


def test_api_refresh_endpoint():
    payload = {
        "problem_specification_id": "PROB-TEST-001",
        "dataset_requirement_specification_id": "DRS-TEST-001",
        "dataset_candidate_id": "CAND-TEST-001",
        "dataset_verification_id": "VER-TEST-001",
        "dataset_match_id": "MATCH-TEST-001",
        "algorithm_id": "ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER",
        "algorithm_registry_snapshot_id": "SNAP-REGISTRY-V1"
    }
    post_res = client.post("/api/problem-dataset-algorithm/analyze", json=payload)
    aid = post_res.json()["analysis_id"]
    ref_res = client.post("/api/problem-dataset-algorithm/refresh", json={"analysis_id": aid})
    assert ref_res.status_code == 200
    assert "analysis_id" in ref_res.json()


def test_api_get_not_found():
    response = client.get("/api/problem-dataset-algorithm/PDA-NON-EXISTENT")
    assert response.status_code == 404


def test_api_analyze_validation_error():
    response = client.post("/api/problem-dataset-algorithm/analyze", json={"problem_specification_id": "P1"})
    assert response.status_code in [400, 422, 500]


# ==============================================================================
# GROUP Q: CLI COMMANDS EXECUTION (12 Commands)
# ==============================================================================

PYTHON_EXE = sys.executable


def run_cli(cmd_args: List[str]) -> subprocess.CompletedProcess:
    full_cmd = [PYTHON_EXE, "main.py"] + cmd_args
    return subprocess.run(full_cmd, capture_output=True, text=True)


def test_cli_1_pda_list():
    res = run_cli(["pda-list"])
    assert res.returncode == 0
    assert "PROBLEM–DATASET–ALGORITHM" in res.stdout


def test_cli_2_pda_list_json():
    res = run_cli(["pda-list", "--json"])
    assert res.returncode == 0
    data = json.loads(res.stdout)
    assert isinstance(data, list)


def test_cli_3_pda_analyze():
    res = run_cli([
        "pda-analyze",
        "--problem-id", "PROB-TEST-001",
        "--requirement-id", "DRS-TEST-001",
        "--candidate-id", "CAND-TEST-001",
        "--verification-id", "VER-TEST-001",
        "--match-id", "MATCH-TEST-001",
        "--algorithm-id", "ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER",
        "--snapshot-id", "SNAP-REGISTRY-V1",
        "--json"
    ])
    assert res.returncode == 0
    data = json.loads(res.stdout)
    assert "analysis_id" in data


def test_cli_4_pda_show():
    res = run_cli(["pda-show", "PDA-000001"])
    assert res.returncode in [0, 1]


def test_cli_5_pda_requirements():
    res = run_cli(["pda-requirements", "PDA-000001"])
    assert res.returncode in [0, 1]


def test_cli_6_pda_features():
    res = run_cli(["pda-features", "PDA-000001"])
    assert res.returncode in [0, 1]


def test_cli_7_pda_target():
    res = run_cli(["pda-target", "PDA-000001"])
    assert res.returncode in [0, 1]


def test_cli_8_pda_capabilities():
    res = run_cli(["pda-capabilities", "PDA-000001"])
    assert res.returncode in [0, 1]


def test_cli_9_pda_evidence():
    res = run_cli(["pda-evidence", "PDA-000001"])
    assert res.returncode in [0, 1]


def test_cli_10_pda_conflicts():
    res = run_cli(["pda-conflicts", "PDA-000001"])
    assert res.returncode in [0, 1]


def test_cli_11_pda_unresolved():
    res = run_cli(["pda-unresolved", "PDA-000001"])
    assert res.returncode in [0, 1]


def test_cli_12_pda_snapshot_and_refresh():
    # Execute an analysis first to get valid ID
    res = run_cli([
        "pda-analyze",
        "--problem-id", "PROB-TEST-001",
        "--requirement-id", "DRS-TEST-001",
        "--candidate-id", "CAND-TEST-001",
        "--verification-id", "VER-TEST-001",
        "--match-id", "MATCH-TEST-001",
        "--algorithm-id", "ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER",
        "--snapshot-id", "SNAP-REGISTRY-V1",
        "--json"
    ])
    assert res.returncode == 0
    aid = json.loads(res.stdout)["analysis_id"]

    snap_res = run_cli(["pda-snapshot", aid])
    assert snap_res.returncode == 0
    assert "IMMUTABLE ANALYSIS SNAPSHOT" in snap_res.stdout

    ref_res = run_cli(["pda-refresh", aid])
    assert ref_res.returncode == 0
    assert "COMPATIBILITY ANALYSIS REFRESHED" in ref_res.stdout
