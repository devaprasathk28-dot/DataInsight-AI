"""
Phase 25: Algorithm Capability Registry Test Suite.
Comprehensive test suite verifying canonical schemas, controlled vocabularies, capability dimensions,
evidence traceability, provenance, conflict preservation, UNKNOWN state preservation, SQLite store,
REST API, CLI commands, and strict Phase 25 boundaries (NO ranking, NO recommendations, NO scoring).
"""

import os
import json
import pytest
import sqlite3
import tempfile
from fastapi.testclient import TestClient

from src.api import app
from src.ml.algorithm_registry.registry_schema import (
    AlgorithmCapabilityRecord,
    AlgorithmFamily,
    MLParadigm,
    CapabilityState,
    RegistryStatus,
    AlgorithmVersion,
    AlgorithmRegistrySnapshot,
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
    OutputCharacteristics,
    MultiTargetCapabilities,
    ImbalanceCapabilities,
    InterpretabilityCharacteristics,
    ExplainabilityMethodsCompatibility,
    ComputationalCharacteristics,
    DeploymentCharacteristics,
    RobustnessCharacteristics,
)
from src.ml.algorithm_registry.requirement_schema import (
    RequirementCategory,
    AlgorithmRequirement,
    InputRequirements,
    TargetRequirements,
    SampleDimensionalityRequirements,
)
from src.ml.algorithm_registry.constraint_schema import (
    ConstraintSeverity,
    ConstraintCategory,
    AlgorithmConstraint,
    AlgorithmContraindication,
)
from src.ml.algorithm_registry.limitation_schema import AlgorithmLimitation
from src.ml.algorithm_registry.implementation_schema import AlgorithmImplementationRecord
from src.ml.algorithm_registry.evidence_schema import (
    EvidenceStrength,
    SourceType,
    AlgorithmEvidence,
)
from src.ml.algorithm_registry.provenance_schema import (
    AlgorithmProvenance,
    AlgorithmConflict,
)
from src.ml.algorithm_registry.registry_store import AlgorithmRegistryStore
from src.ml.algorithm_registry.registry_engine import AlgorithmRegistryEngine
from src.ml.algorithm_registry.registry_service import AlgorithmRegistryService
from src.ml.algorithm_registry.seed_registry import get_curated_seed_algorithms


@pytest.fixture
def tmp_db():
    """Provides an isolated temporary SQLite database for test runs."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
        db_path = tf.name
    AlgorithmRegistryStore.init_db(db_path)
    AlgorithmRegistryStore.seed_default_algorithms(db_path)
    yield db_path
    if os.path.exists(db_path):
        try:
            os.remove(db_path)
        except Exception:
            pass


@pytest.fixture
def client():
    return TestClient(app)


# ==============================================================================
# GROUP A: SCHEMA VALIDATION & MODEL INTEGRITY
# ==============================================================================

class TestGroupA_SchemaValidation:
    def test_record_instantiation_minimal(self):
        rec = AlgorithmCapabilityRecord(
            algorithm_id="ALG-TEST-MODEL",
            canonical_name="Test Model",
            display_name="Test Model Display",
            families=[AlgorithmFamily.LINEAR_MODELS],
            paradigms=[MLParadigm.SUPERVISED],
            supported_tasks=[TaskCapability.BINARY_CLASSIFICATION]
        )
        assert rec.algorithm_id == "ALG-TEST-MODEL"
        assert rec.record_version == "1.0.0"
        assert rec.registry_status == RegistryStatus.ACTIVE

    def test_record_json_roundtrip(self):
        seeds = get_curated_seed_algorithms()
        for seed in seeds:
            dumped = seed.model_dump_json()
            loaded = AlgorithmCapabilityRecord.model_validate_json(dumped)
            assert loaded.algorithm_id == seed.algorithm_id
            assert loaded.canonical_name == seed.canonical_name

    def test_extra_fields_forbidden(self):
        with pytest.raises(Exception):
            AlgorithmCapabilityRecord(
                algorithm_id="ALG-INVALID",
                canonical_name="Invalid Model",
                display_name="Invalid Model",
                recommendation_score=95.0  # FORBIDDEN FIELD
            )


# ==============================================================================
# GROUP B: ALGORITHM IDENTITY & ALIASES
# ==============================================================================

class TestGroupB_AlgorithmIdentity:
    def test_seed_algorithm_ids_unique(self):
        seeds = get_curated_seed_algorithms()
        ids = [s.algorithm_id for s in seeds]
        assert len(ids) == len(set(ids)), "Algorithm IDs in seed registry must be unique"

    def test_id_format_prefix(self):
        seeds = get_curated_seed_algorithms()
        for s in seeds:
            assert s.algorithm_id.startswith("ALG-"), f"Algorithm ID {s.algorithm_id} must start with ALG-"

    def test_aliases_support(self, tmp_db):
        engine = AlgorithmRegistryEngine(db_path=tmp_db)
        rec = engine.get_algorithm("RandomForest")
        assert rec is not None
        assert rec.algorithm_id == "ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER"


# ==============================================================================
# GROUP C: ALGORITHM FAMILIES CONTROLLED VOCABULARY
# ==============================================================================

class TestGroupC_FamilyVocabulary:
    def test_all_twenty_two_families_defined(self):
        assert len(AlgorithmFamily) == 22

    def test_multi_family_membership_supported(self):
        rec = AlgorithmCapabilityRecord(
            algorithm_id="ALG-MULTI-FAMILY",
            canonical_name="Multi-Family Algorithm",
            display_name="Multi-Family Algorithm",
            families=[AlgorithmFamily.TREE_BASED, AlgorithmFamily.ENSEMBLE, AlgorithmFamily.PROBABILISTIC]
        )
        assert len(rec.families) == 3


# ==============================================================================
# GROUP D: ML PARADIGMS
# ==============================================================================

class TestGroupD_MLParadigms:
    def test_paradigm_enums(self):
        assert MLParadigm.SUPERVISED.value == "SUPERVISED"
        assert MLParadigm.UNSUPERVISED.value == "UNSUPERVISED"
        assert MLParadigm.SEMI_SUPERVISED.value == "SEMI_SUPERVISED"
        assert MLParadigm.SELF_SUPERVISED.value == "SELF_SUPERVISED"
        assert MLParadigm.REINFORCEMENT.value == "REINFORCEMENT"
        assert MLParadigm.UNKNOWN.value == "UNKNOWN"


# ==============================================================================
# GROUP E: TASK CAPABILITIES
# ==============================================================================

class TestGroupE_TaskCapabilities:
    def test_supervised_tasks(self):
        assert TaskCapability.BINARY_CLASSIFICATION.value == "BINARY_CLASSIFICATION"
        assert TaskCapability.REGRESSION.value == "REGRESSION"
        assert TaskCapability.MULTILABEL_CLASSIFICATION.value == "MULTILABEL_CLASSIFICATION"

    def test_unsupervised_tasks(self):
        assert TaskCapability.CLUSTERING.value == "CLUSTERING"
        assert TaskCapability.DIMENSIONALITY_REDUCTION.value == "DIMENSIONALITY_REDUCTION"
        assert TaskCapability.ANOMALY_DETECTION.value == "ANOMALY_DETECTION"


# ==============================================================================
# GROUP F: DATA MODALITY (NATIVE VS DERIVED)
# ==============================================================================

class TestGroupF_DataModality:
    def test_native_vs_derived_separation(self):
        rec = AlgorithmCapabilityRecord(
            algorithm_id="ALG-MODALITY-TEST",
            canonical_name="Modality Model",
            display_name="Modality Model",
            modality_capabilities=ModalityCapabilities(
                native_modalities=[DataModality.TABULAR],
                derived_modalities=[DataModality.TEXT, DataModality.IMAGE],
                unsupported_modalities=[DataModality.AUDIO, DataModality.VIDEO]
            )
        )
        assert DataModality.TABULAR in rec.modality_capabilities.native_modalities
        assert DataModality.IMAGE not in rec.modality_capabilities.native_modalities
        assert DataModality.IMAGE in rec.modality_capabilities.derived_modalities


# ==============================================================================
# GROUP G: FEATURE-TYPE SUPPORT
# ==============================================================================

class TestGroupG_FeatureTypeSupport:
    def test_categorical_requires_encoding(self):
        seeds = get_curated_seed_algorithms()
        rf = next(s for s in seeds if s.algorithm_id == "ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER")
        assert rf.feature_capabilities.categorical_requires_encoding is True
        assert rf.feature_capabilities.categorical_support == CapabilityState.CONDITIONAL


# ==============================================================================
# GROUP H: MISSING VALUE BEHAVIOR
# ==============================================================================

class TestGroupH_MissingValueBehavior:
    def test_missing_value_behavior_states(self):
        assert MissingValueBehavior.NATIVE_SUPPORT.value == "NATIVE_SUPPORT"
        assert MissingValueBehavior.REQUIRES_IMPUTATION.value == "REQUIRES_IMPUTATION"
        assert MissingValueBehavior.IMPLEMENTATION_DEPENDENT.value == "IMPLEMENTATION_DEPENDENT"
        assert MissingValueBehavior.UNKNOWN.value == "UNKNOWN"


# ==============================================================================
# GROUP I: SCALING & NORMALIZATION
# ==============================================================================

class TestGroupI_ScalingRequirements:
    def test_scaling_requirement_separation(self):
        seeds = get_curated_seed_algorithms()
        svc = next(s for s in seeds if s.algorithm_id == "ALG-SKLEARN-SVC")
        rf = next(s for s in seeds if s.algorithm_id == "ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER")
        assert svc.preprocessing.scaling_requirement == ScalingRequirement.REQUIRED
        assert rf.preprocessing.scaling_requirement == ScalingRequirement.NOT_REQUIRED


# ==============================================================================
# GROUP J: ENCODING REQUIREMENTS
# ==============================================================================

class TestGroupJ_EncodingRequirements:
    def test_encoding_compatibility_list(self):
        fc = FeatureTypeCapabilities(
            supported_encodings=["ONE_HOT", "ORDINAL", "TARGET", "EMBEDDING"]
        )
        assert "ONE_HOT" in fc.supported_encodings
        assert len(fc.supported_encodings) == 4


# ==============================================================================
# GROUP K: TARGET REQUIREMENTS
# ==============================================================================

class TestGroupK_TargetRequirements:
    def test_target_requirement_structures(self):
        tr_sup = TargetRequirements(requires_target=True, target_type="CATEGORICAL", min_classes=2)
        tr_unsup = TargetRequirements(requires_target=False, target_type="NONE")
        assert tr_sup.requires_target is True
        assert tr_unsup.requires_target is False


# ==============================================================================
# GROUP L: SAMPLE & DIMENSIONALITY CHARACTERISTICS
# ==============================================================================

class TestGroupL_SampleDimensionality:
    def test_sample_dimensionality_metadata(self):
        sd = SampleDimensionalityRequirements(
            sample_scaling_behavior="LINEAR",
            dimension_scaling_behavior="HIGH_DIMENSIONAL_COMPATIBLE"
        )
        assert sd.sample_scaling_behavior == "LINEAR"


# ==============================================================================
# GROUP M: TEMPORAL CAPABILITIES
# ==============================================================================

class TestGroupM_TemporalCapabilities:
    def test_temporal_feature_vs_native_sequence(self):
        # A standard tabular model accepts datetime engineered features without being a native sequence model
        rf = get_curated_seed_algorithms()[1]
        assert DataModality.TIME_SERIES not in rf.modality_capabilities.native_modalities
        assert rf.feature_capabilities.datetime_support == CapabilityState.CONDITIONAL
        assert rf.feature_capabilities.datetime_requires_feature_engineering is True


# ==============================================================================
# GROUP N: SPATIAL CAPABILITIES
# ==============================================================================

class TestGroupN_SpatialCapabilities:
    def test_spatial_modality_separation(self):
        rec = AlgorithmCapabilityRecord(
            algorithm_id="ALG-SPATIAL-TEST",
            canonical_name="Spatial Model",
            display_name="Spatial Model",
            modality_capabilities=ModalityCapabilities(
                unsupported_modalities=[DataModality.SPATIAL]
            )
        )
        assert DataModality.SPATIAL in rec.modality_capabilities.unsupported_modalities


# ==============================================================================
# GROUP O: PROBABILISTIC OUTPUTS
# ==============================================================================

class TestGroupO_ProbabilisticOutputs:
    def test_probability_support_states(self):
        seeds = get_curated_seed_algorithms()
        lr = next(s for s in seeds if s.algorithm_id == "ALG-SKLEARN-LOGISTIC-REGRESSION")
        kmeans = next(s for s in seeds if s.algorithm_id == "ALG-SKLEARN-KMEANS")
        assert lr.output_characteristics.probability_support == CapabilityState.SUPPORTED
        assert kmeans.output_characteristics.probability_support == CapabilityState.NOT_SUPPORTED


# ==============================================================================
# GROUP P: CALIBRATION METADATA
# ==============================================================================

class TestGroupP_CalibrationMetadata:
    def test_raw_probabilities_not_calibrated_by_default(self):
        seeds = get_curated_seed_algorithms()
        for s in seeds:
            if s.output_characteristics.probability_support == CapabilityState.SUPPORTED:
                # Raw probabilities in scikit-learn tree/logistic/SVM are NOT natively guaranteed calibrated
                assert s.output_characteristics.calibrated_probability_native is False
                assert s.output_characteristics.calibration_required_for_reliable_probability is True


# ==============================================================================
# GROUP Q & R & S: MULTICLASS, MULTILABEL, MULTIOUTPUT
# ==============================================================================

class TestGroupQRS_MultiTargetSupport:
    def test_multiclass_does_not_imply_multilabel(self):
        seeds = get_curated_seed_algorithms()
        dt = next(s for s in seeds if s.algorithm_id == "ALG-SKLEARN-DECISION-TREE-CLASSIFIER")
        assert dt.multi_target_capabilities.multiclass_classification == CapabilityState.SUPPORTED
        assert dt.multi_target_capabilities.multilabel_classification == CapabilityState.NOT_SUPPORTED

    def test_multilabel_explicit_support(self):
        seeds = get_curated_seed_algorithms()
        mlp = next(s for s in seeds if s.algorithm_id == "ALG-SKLEARN-MLP-CLASSIFIER")
        assert mlp.multi_target_capabilities.multilabel_classification == CapabilityState.SUPPORTED


# ==============================================================================
# GROUP T: CLASS IMBALANCE CAPABILITIES
# ==============================================================================

class TestGroupT_ClassImbalance:
    def test_class_weight_support(self):
        seeds = get_curated_seed_algorithms()
        lr = next(s for s in seeds if s.algorithm_id == "ALG-SKLEARN-LOGISTIC-REGRESSION")
        assert lr.imbalance_capabilities.class_weight_support == CapabilityState.SUPPORTED
        assert lr.imbalance_capabilities.sample_weight_support == CapabilityState.SUPPORTED


# ==============================================================================
# GROUP U & V: INTERPRETABILITY & EXPLAINABILITY
# ==============================================================================

class TestGroupUV_InterpretabilityExplainability:
    def test_explanation_not_causation_disclaimer(self):
        seeds = get_curated_seed_algorithms()
        for s in seeds:
            assert "causal" in s.interpretability.causality_disclaimer.lower()

    def test_inherently_interpretable_distinction(self):
        seeds = get_curated_seed_algorithms()
        lr = next(s for s in seeds if s.algorithm_id == "ALG-SKLEARN-LOGISTIC-REGRESSION")
        rf = next(s for s in seeds if s.algorithm_id == "ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER")
        assert lr.interpretability.inherently_interpretable is True
        assert rf.interpretability.inherently_interpretable is False


# ==============================================================================
# GROUP W & X: COMPUTATIONAL & HARDWARE METADATA
# ==============================================================================

class TestGroupWX_ComputationalCharacteristics:
    def test_cpu_gpu_support(self):
        seeds = get_curated_seed_algorithms()
        rf = next(s for s in seeds if s.algorithm_id == "ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER")
        assert rf.computational.cpu_support == CapabilityState.SUPPORTED
        assert rf.computational.gpu_support == CapabilityState.UNKNOWN


# ==============================================================================
# GROUP Y & Z: INCREMENTAL LEARNING & DEPLOYMENT
# ==============================================================================

class TestGroupYZ_DeploymentIncremental:
    def test_incremental_learning_support(self):
        seeds = get_curated_seed_algorithms()
        gnb = next(s for s in seeds if s.algorithm_id == "ALG-SKLEARN-GAUSSIAN-NB")
        svc = next(s for s in seeds if s.algorithm_id == "ALG-SKLEARN-SVC")
        assert gnb.computational.incremental_training == CapabilityState.SUPPORTED
        assert svc.computational.incremental_training == CapabilityState.UNKNOWN


# ==============================================================================
# GROUP AA & AB: STRUCTURED LIMITATIONS & CONTRAINDICATIONS
# ==============================================================================

class TestGroupAA_LimitationsContraindications:
    def test_contraindication_structure(self):
        seeds = get_curated_seed_algorithms()
        lr = next(s for s in seeds if s.algorithm_id == "ALG-SKLEARN-LOGISTIC-REGRESSION")
        assert len(lr.contraindications) >= 1
        assert lr.contraindications[0].condition == "UNSUPERVISED_DATA"


# ==============================================================================
# GROUP AC: IMPLEMENTATION RECORDS
# ==============================================================================

class TestGroupAC_Implementations:
    def test_implementation_separation(self):
        seeds = get_curated_seed_algorithms()
        for s in seeds:
            assert len(s.implementations) >= 1
            impl = s.implementations[0]
            assert impl.provider in ["scikit-learn", "statsmodels"]
            assert impl.algorithm_id == s.algorithm_id


# ==============================================================================
# GROUP AD & AE: EVIDENCE & PROVENANCE
# ==============================================================================

class TestGroupAD_EvidenceProvenance:
    def test_evidence_structure(self):
        seeds = get_curated_seed_algorithms()
        lr = next(s for s in seeds if s.algorithm_id == "ALG-SKLEARN-LOGISTIC-REGRESSION")
        assert len(lr.evidence) >= 1
        evi = lr.evidence[0]
        assert evi.evidence_id.startswith("EVI-")
        assert evi.evidence_strength == EvidenceStrength.DIRECT


# ==============================================================================
# GROUP AF: CONFLICT PRESERVATION
# ==============================================================================

class TestGroupAF_ConflictPreservation:
    def test_conflicting_evidence_preserved(self, tmp_db):
        engine = AlgorithmRegistryEngine(db_path=tmp_db)
        rec = AlgorithmCapabilityRecord(
            algorithm_id="ALG-CONFLICT-MODEL",
            canonical_name="Conflict Model",
            display_name="Conflict Model",
            conflicts=[
                AlgorithmConflict(
                    conflict_id="CONF-001",
                    algorithm_id="ALG-CONFLICT-MODEL",
                    claim_type="CATEGORICAL_SUPPORT",
                    claim_key="native_support",
                    source_a_id="SRC-DOCS-A",
                    source_a_claim="Supported natively",
                    source_b_id="SRC-CODE-B",
                    source_b_claim="Throws TypeError on string columns",
                    conflict_status="CONFLICTING"
                )
            ],
            registry_status=RegistryStatus.CONFLICTING
        )
        engine.register_algorithm(rec)
        retrieved = engine.get_algorithm("ALG-CONFLICT-MODEL")
        assert retrieved is not None
        assert retrieved.registry_status == RegistryStatus.CONFLICTING
        assert len(retrieved.conflicts) == 1
        assert retrieved.conflicts[0].conflict_status == "CONFLICTING"


# ==============================================================================
# GROUP AG & AH: VERSIONING & IMMUTABLE SNAPSHOTS
# ==============================================================================

class TestGroupAG_VersioningSnapshots:
    def test_snapshot_creation(self, tmp_db):
        engine = AlgorithmRegistryEngine(db_path=tmp_db)
        snap = engine.create_snapshot(version_label="1.2.0")
        assert snap.snapshot_id.startswith("SNAP-")
        assert snap.algorithm_count >= 10
        assert len(snap.algorithm_ids) == snap.algorithm_count

        retrieved_snap = engine.get_snapshot(snap.snapshot_id)
        assert retrieved_snap is not None
        assert retrieved_snap.snapshot_id == snap.snapshot_id


# ==============================================================================
# GROUP AI: REST API ENDPOINTS
# ==============================================================================

class TestGroupAI_RESTAPI:
    def test_list_algorithms_endpoint(self, client):
        res = client.get("/api/algorithm-registry")
        assert res.status_code == 200
        data = res.json()
        assert "algorithms" in data
        assert len(data["algorithms"]) >= 10

    def test_get_algorithm_endpoint(self, client):
        res = client.get("/api/algorithm-registry/ALG-SKLEARN-LOGISTIC-REGRESSION")
        assert res.status_code == 200
        data = res.json()
        assert data["canonical_name"] == "Logistic Regression"

    def test_get_algorithm_capabilities_endpoint(self, client):
        res = client.get("/api/algorithm-registry/ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER/capabilities")
        assert res.status_code == 200
        data = res.json()
        assert "modality_capabilities" in data

    def test_get_algorithm_requirements_endpoint(self, client):
        res = client.get("/api/algorithm-registry/ALG-SKLEARN-SVC/requirements")
        assert res.status_code == 200
        data = res.json()
        assert "input_requirements" in data

    def test_get_algorithm_constraints_endpoint(self, client):
        res = client.get("/api/algorithm-registry/ALG-SKLEARN-LOGISTIC-REGRESSION/constraints")
        assert res.status_code == 200
        data = res.json()
        assert "constraints" in data

    def test_get_algorithm_limitations_endpoint(self, client):
        res = client.get("/api/algorithm-registry/ALG-SKLEARN-LOGISTIC-REGRESSION/limitations")
        assert res.status_code == 200
        data = res.json()
        assert "limitations" in data

    def test_get_algorithm_implementations_endpoint(self, client):
        res = client.get("/api/algorithm-registry/ALG-SKLEARN-LOGISTIC-REGRESSION/implementations")
        assert res.status_code == 200
        data = res.json()
        assert "implementations" in data

    def test_get_algorithm_evidence_endpoint(self, client):
        res = client.get("/api/algorithm-registry/ALG-SKLEARN-LOGISTIC-REGRESSION/evidence")
        assert res.status_code == 200
        data = res.json()
        assert "evidence" in data

    def test_get_algorithm_provenance_endpoint(self, client):
        res = client.get("/api/algorithm-registry/ALG-SKLEARN-LOGISTIC-REGRESSION/provenance")
        assert res.status_code == 200
        data = res.json()
        assert "provenance" in data

    def test_get_algorithm_versions_endpoint(self, client):
        res = client.get("/api/algorithm-registry/ALG-SKLEARN-LOGISTIC-REGRESSION/versions")
        assert res.status_code == 200
        data = res.json()
        assert "record_version" in data

    def test_list_families_endpoint(self, client):
        res = client.get("/api/algorithm-registry/families")
        assert res.status_code == 200
        data = res.json()
        assert "families" in data
        assert len(data["families"]) == 22

    def test_list_tasks_endpoint(self, client):
        res = client.get("/api/algorithm-registry/tasks")
        assert res.status_code == 200
        data = res.json()
        assert "tasks" in data

    def test_list_modalities_endpoint(self, client):
        res = client.get("/api/algorithm-registry/modalities")
        assert res.status_code == 200
        data = res.json()
        assert "modalities" in data

    def test_search_endpoint(self, client):
        res = client.get("/api/algorithm-registry/search?q=forest")
        assert res.status_code == 200
        data = res.json()
        assert data["count"] >= 1


# ==============================================================================
# GROUP AJ: CLI COMMAND INTEGRATION
# ==============================================================================

class TestGroupAJ_CLICommands:
    def test_cli_list_algorithms(self, tmp_db):
        svc = AlgorithmRegistryService(db_path=tmp_db)
        algs = svc.list_algorithms()
        assert len(algs) >= 10

    def test_cli_show_algorithm(self, tmp_db):
        svc = AlgorithmRegistryService(db_path=tmp_db)
        rec = svc.get_algorithm("ALG-SKLEARN-LOGISTIC-REGRESSION")
        assert rec is not None
        assert rec.canonical_name == "Logistic Regression"


# ==============================================================================
# GROUP AL: NEUTRAL SEARCH & FILTER BEHAVIOR
# ==============================================================================

class TestGroupAL_NeutralSearchFilters:
    def test_search_results_sorted_alphabetically(self, tmp_db):
        engine = AlgorithmRegistryEngine(db_path=tmp_db)
        results = engine.search_algorithms("classifier")
        names = [r.canonical_name for r in results]
        assert names == sorted(names), "Search results must be sorted alphabetically, not by suitability"


# ==============================================================================
# GROUP AM: UNKNOWN PRESERVATION
# ==============================================================================

class TestGroupAM_UnknownPreservation:
    def test_unknown_remains_unknown(self):
        rec = AlgorithmCapabilityRecord(
            algorithm_id="ALG-UNKNOWN-TEST",
            canonical_name="Unknown Test",
            display_name="Unknown Test",
            computational=ComputationalCharacteristics(
                gpu_support=CapabilityState.UNKNOWN,
                distributed_training=CapabilityState.UNKNOWN
            )
        )
        assert rec.computational.gpu_support == CapabilityState.UNKNOWN
        assert rec.computational.gpu_support != CapabilityState.NOT_SUPPORTED


# ==============================================================================
# GROUP AO: STRICT PHASE BOUNDARY NEGATIVE TESTS (25 CRITICAL NEGATIVES)
# ==============================================================================

class TestGroupAO_PhaseBoundaryNegatives:
    def test_no_ranking_or_score_attributes(self):
        seeds = get_curated_seed_algorithms()
        forbidden = [
            "score", "rank", "ranking", "suitability_score", "recommendation_score",
            "compatibility_score", "expected_accuracy", "expected_f1", "performance_prediction"
        ]
        for s in seeds:
            d = s.model_dump()
            for f in forbidden:
                assert f not in d, f"Forbidden attribute {f} found in AlgorithmCapabilityRecord"

    def test_no_model_training_methods_in_engine(self):
        engine = AlgorithmRegistryEngine()
        forbidden_methods = ["fit", "train", "tune", "optimize", "recommend", "select_best"]
        for m in forbidden_methods:
            assert not hasattr(engine, m), f"Forbidden method {m} must not exist in AlgorithmRegistryEngine"

    def test_no_benchmarking_in_registry(self):
        service = AlgorithmRegistryService()
        assert not hasattr(service, "benchmark_algorithm")
        assert not hasattr(service, "rank_algorithms")
        assert not hasattr(service, "recommend_algorithm")

    def test_no_problem_algorithm_coupling_in_phase25(self):
        service = AlgorithmRegistryService()
        assert not hasattr(service, "evaluate_problem_fit")
        assert not hasattr(service, "recommend_for_problem")

    def test_negative_01_no_algorithm_ranking(self):
        svc = AlgorithmRegistryService()
        algs = svc.list_algorithms()
        # Ensure returned objects contain NO ranking attributes
        for a in algs:
            assert not hasattr(a, "rank")
            assert not hasattr(a, "rank_position")

    def test_negative_02_no_algorithm_recommendation(self):
        svc = AlgorithmRegistryService()
        assert not hasattr(svc, "recommend_algorithm")
        assert not hasattr(svc, "get_recommended_algorithms")

    def test_negative_03_no_algorithm_selection(self):
        svc = AlgorithmRegistryService()
        assert not hasattr(svc, "select_algorithm")
        assert not hasattr(svc, "choose_best_algorithm")

    def test_negative_04_no_compatibility_score(self):
        seeds = get_curated_seed_algorithms()
        for s in seeds:
            assert "compatibility_score" not in s.model_dump()

    def test_negative_05_no_suitability_score(self):
        seeds = get_curated_seed_algorithms()
        for s in seeds:
            assert "suitability_score" not in s.model_dump()

    def test_negative_06_no_performance_prediction(self):
        seeds = get_curated_seed_algorithms()
        for s in seeds:
            assert not hasattr(s, "predicted_accuracy")
            assert not hasattr(s, "predicted_f1")

    def test_negative_07_no_model_training_execution(self):
        engine = AlgorithmRegistryEngine()
        assert not hasattr(engine, "train_model")

    def test_negative_08_no_benchmark_execution(self):
        engine = AlgorithmRegistryEngine()
        assert not hasattr(engine, "run_benchmark")

    def test_negative_09_no_hyperparameter_optimization(self):
        engine = AlgorithmRegistryEngine()
        assert not hasattr(engine, "optimize_hyperparameters")

    def test_negative_10_no_problem_to_algorithm_recommendation(self):
        svc = AlgorithmRegistryService()
        assert not hasattr(svc, "recommend_for_problem_spec")

    def test_negative_11_no_dataset_to_algorithm_recommendation(self):
        svc = AlgorithmRegistryService()
        assert not hasattr(svc, "recommend_for_dataset")

    def test_negative_12_unknown_capability_remains_unknown(self):
        rec = AlgorithmCapabilityRecord(
            algorithm_id="ALG-NEG-UNKNOWN",
            canonical_name="Unknown Capability Test",
            display_name="Unknown Capability Test",
            computational=ComputationalCharacteristics(gpu_support=CapabilityState.UNKNOWN)
        )
        assert rec.computational.gpu_support == CapabilityState.UNKNOWN
        assert rec.computational.gpu_support != CapabilityState.NOT_SUPPORTED

    def test_negative_13_conflicting_evidence_remains_conflicting(self):
        conf = AlgorithmConflict(
            conflict_id="CONF-NEG-01",
            algorithm_id="ALG-NEG-CONF",
            claim_type="SPARSE_SUPPORT",
            claim_key="sparse_feature_support",
            source_a_id="SRC-1",
            source_a_claim="Supported",
            source_b_id="SRC-2",
            source_b_claim="Unsupported",
            conflict_status="CONFLICTING"
        )
        assert conf.conflict_status == "CONFLICTING"

    def test_negative_14_missing_evidence_does_not_become_not_supported(self):
        fc = FeatureTypeCapabilities(sparse_feature_support=CapabilityState.UNKNOWN)
        assert fc.sparse_feature_support != CapabilityState.NOT_SUPPORTED

    def test_negative_15_not_supported_does_not_become_unknown(self):
        fc = FeatureTypeCapabilities(categorical_support=CapabilityState.NOT_SUPPORTED)
        assert fc.categorical_support != CapabilityState.UNKNOWN

    def test_negative_16_implementation_facts_do_not_become_universal(self):
        # Specific implementation parameters must live in implementations, not on root record
        rf = next(a for a in get_curated_seed_algorithms() if a.algorithm_id == "ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER")
        assert not hasattr(rf, "n_estimators")
        assert "n_estimators" not in rf.model_dump()
        assert "sklearn.ensemble" == rf.implementations[0].library

    def test_negative_17_timestamp_presence_does_not_imply_time_series(self):
        rec = AlgorithmCapabilityRecord(
            algorithm_id="ALG-TABULAR-DATETIME",
            canonical_name="Tabular Model with Timestamp Feature",
            display_name="Tabular Model with Timestamp Feature",
            feature_capabilities=FeatureTypeCapabilities(
                datetime_support=CapabilityState.CONDITIONAL,
                datetime_requires_feature_engineering=True
            ),
            modality_capabilities=ModalityCapabilities(
                native_modalities=[DataModality.TABULAR]
            )
        )
        assert DataModality.TIME_SERIES not in rec.modality_capabilities.native_modalities

    def test_negative_18_numeric_representation_does_not_imply_native_support(self):
        rec = AlgorithmCapabilityRecord(
            algorithm_id="ALG-EMBEDDINGS",
            canonical_name="Embedding Consumer",
            display_name="Embedding Consumer",
            modality_capabilities=ModalityCapabilities(
                native_modalities=[DataModality.VECTOR],
                derived_modalities=[DataModality.IMAGE]
            )
        )
        assert DataModality.IMAGE not in rec.modality_capabilities.native_modalities
        assert DataModality.IMAGE in rec.modality_capabilities.derived_modalities

    def test_negative_19_probability_output_does_not_imply_calibration(self):
        lr = get_curated_seed_algorithms()[0]
        assert lr.output_characteristics.probability_support == CapabilityState.SUPPORTED
        assert lr.output_characteristics.calibrated_probability_native is False

    def test_negative_20_feature_importance_does_not_imply_causality(self):
        rf = get_curated_seed_algorithms()[1]
        assert rf.interpretability.feature_importance_support == CapabilityState.SUPPORTED
        assert "causal" in rf.interpretability.causality_disclaimer.lower()

    def test_negative_21_transformation_compatible_modality_is_derived(self):
        rec = AlgorithmCapabilityRecord(
            algorithm_id="ALG-TEXT-TFIDF",
            canonical_name="Linear Model with TFIDF",
            display_name="Linear Model with TFIDF",
            modality_capabilities=ModalityCapabilities(
                native_modalities=[DataModality.TABULAR],
                derived_modalities=[DataModality.TEXT]
            )
        )
        assert DataModality.TEXT in rec.modality_capabilities.derived_modalities
        assert DataModality.TEXT not in rec.modality_capabilities.native_modalities

    def test_negative_22_no_arbitrary_sample_size_thresholds(self):
        sd = SampleDimensionalityRequirements()
        assert sd.min_samples_theoretical == 2
        assert "1000" not in str(sd.sample_scaling_behavior)

    def test_negative_23_no_arbitrary_runtime_benchmarks(self):
        seeds = get_curated_seed_algorithms()
        for s in seeds:
            assert not hasattr(s.computational, "benchmark_seconds")
            assert not hasattr(s.computational, "throughput_qps")

    def test_negative_24_registry_search_does_not_rank_by_suitability(self, tmp_db):
        engine = AlgorithmRegistryEngine(db_path=tmp_db)
        res = engine.search_algorithms("classifier")
        names = [r.canonical_name for r in res]
        assert names == sorted(names)

    def test_negative_25_alphabetical_ordering_is_presentation_only(self, tmp_db):
        engine = AlgorithmRegistryEngine(db_path=tmp_db)
        algs = engine.list_algorithms()
        names = [a.canonical_name for a in algs]
        assert names == sorted(names)


# ==============================================================================
# GROUP AP & AQ: SECURITY, BOUNDED METADATA & OFFLINE DETERMINISM
# ==============================================================================

class TestGroupAP_SecurityAndDeterminism:
    def test_offline_seed_determinism(self):
        seeds1 = get_curated_seed_algorithms()
        seeds2 = get_curated_seed_algorithms()
        assert len(seeds1) == len(seeds2)
        for s1, s2 in zip(seeds1, seeds2):
            assert s1.algorithm_id == s2.algorithm_id
            assert s1.canonical_name == s2.canonical_name

    def test_no_secrets_in_records(self):
        seeds = get_curated_seed_algorithms()
        for s in seeds:
            dumped = s.model_dump_json().lower()
            assert "bearer" not in dumped
            assert "api_key" not in dumped
            assert "secret" not in dumped
            assert "password" not in dumped

    def test_bounded_strings(self):
        with pytest.raises(Exception):
            AlgorithmRequirement(
                requirement_id="REQ-OVERSIZED",
                category=RequirementCategory.DATA_TYPE,
                name="x" * 200,  # Max length 100
                description="Valid description"
            )


# ==============================================================================
# GROUP AR: DETAILED ALGORITHM COVERAGE & GRANULARITY
# ==============================================================================

class TestGroupAR_DetailedAlgorithmCoverage:
    def test_linear_models_present(self, tmp_db):
        svc = AlgorithmRegistryService(db_path=tmp_db)
        algs = svc.list_algorithms(family="LINEAR_MODELS")
        names = [a.canonical_name for a in algs]
        assert "Logistic Regression" in names or "PCA (Linear Dimensionality Reduction)" in [a.display_name for a in algs]

    def test_tree_models_present(self, tmp_db):
        svc = AlgorithmRegistryService(db_path=tmp_db)
        algs = svc.list_algorithms(family="TREE_BASED")
        assert len(algs) >= 2

    def test_ensemble_models_present(self, tmp_db):
        svc = AlgorithmRegistryService(db_path=tmp_db)
        algs = svc.list_algorithms(family="ENSEMBLE")
        assert any("Random Forest" in a.canonical_name for a in algs)

    def test_clustering_models_present(self, tmp_db):
        svc = AlgorithmRegistryService(db_path=tmp_db)
        algs = svc.list_algorithms(family="CLUSTERING")
        assert any("K-Means" in a.canonical_name for a in algs)

    def test_anomaly_models_present(self, tmp_db):
        svc = AlgorithmRegistryService(db_path=tmp_db)
        algs = svc.list_algorithms(family="ANOMALY_DETECTION")
        assert any("Isolation Forest" in a.canonical_name for a in algs)

    def test_neural_models_present(self, tmp_db):
        svc = AlgorithmRegistryService(db_path=tmp_db)
        algs = svc.list_algorithms(family="NEURAL_NETWORK")
        assert any("Perceptron" in a.canonical_name or "MLP" in a.canonical_name for a in algs)

    def test_kernel_models_present(self, tmp_db):
        svc = AlgorithmRegistryService(db_path=tmp_db)
        algs = svc.list_algorithms(family="KERNEL_METHODS")
        assert any("Support Vector" in a.canonical_name for a in algs)

    def test_distance_models_present(self, tmp_db):
        svc = AlgorithmRegistryService(db_path=tmp_db)
        algs = svc.list_algorithms(family="DISTANCE_BASED")
        assert len(algs) >= 2

    def test_probabilistic_models_present(self, tmp_db):
        svc = AlgorithmRegistryService(db_path=tmp_db)
        algs = svc.list_algorithms(family="PROBABILISTIC")
        assert len(algs) >= 2

    def test_dimensionality_reduction_models_present(self, tmp_db):
        svc = AlgorithmRegistryService(db_path=tmp_db)
        algs = svc.list_algorithms(family="DIMENSIONALITY_REDUCTION")
        assert any("PCA" in a.canonical_name or "Principal" in a.canonical_name for a in algs)

    def test_supervised_paradigms_filter(self, tmp_db):
        svc = AlgorithmRegistryService(db_path=tmp_db)
        sup = svc.list_algorithms(paradigm="SUPERVISED")
        for s in sup:
            assert MLParadigm.SUPERVISED in s.paradigms

    def test_unsupervised_paradigms_filter(self, tmp_db):
        svc = AlgorithmRegistryService(db_path=tmp_db)
        unsup = svc.list_algorithms(paradigm="UNSUPERVISED")
        for u in unsup:
            assert MLParadigm.UNSUPERVISED in u.paradigms

    def test_task_filtering(self, tmp_db):
        svc = AlgorithmRegistryService(db_path=tmp_db)
        cl_tasks = svc.list_algorithms(task="CLUSTERING")
        for c in cl_tasks:
            assert TaskCapability.CLUSTERING in c.supported_tasks

    def test_modality_filtering(self, tmp_db):
        svc = AlgorithmRegistryService(db_path=tmp_db)
        tab = svc.list_algorithms(modality="TABULAR")
        assert len(tab) >= 5

    def test_status_filtering(self, tmp_db):
        svc = AlgorithmRegistryService(db_path=tmp_db)
        active = svc.list_algorithms(status="ACTIVE")
        for a in active:
            assert a.registry_status == RegistryStatus.ACTIVE

    def test_get_algorithm_by_id(self, tmp_db):
        svc = AlgorithmRegistryService(db_path=tmp_db)
        rec = svc.get_algorithm("ALG-SKLEARN-KNN-CLASSIFIER")
        assert rec is not None
        assert rec.canonical_name == "K-Nearest Neighbors Classifier"

    def test_get_nonexistent_algorithm(self, tmp_db):
        svc = AlgorithmRegistryService(db_path=tmp_db)
        rec = svc.get_algorithm("ALG-NONEXISTENT")
        assert rec is None

    def test_snapshot_lifecycle(self, tmp_db):
        svc = AlgorithmRegistryService(db_path=tmp_db)
        snap = svc.create_snapshot("1.0.0")
        assert snap is not None
        snaps = svc.list_snapshots()
        assert len(snaps) >= 1
        fetched = svc.get_snapshot(snap.snapshot_id)
        assert fetched.snapshot_id == snap.snapshot_id

    def test_refresh_registry_service(self, tmp_db):
        svc = AlgorithmRegistryService(db_path=tmp_db)
        snap = svc.refresh_registry()
        assert snap.algorithm_count >= 10

    def test_api_404_nonexistent_algorithm(self, client):
        res = client.get("/api/algorithm-registry/ALG-NONEXISTENT")
        assert res.status_code == 404

    def test_api_404_capabilities_nonexistent(self, client):
        res = client.get("/api/algorithm-registry/ALG-NONEXISTENT/capabilities")
        assert res.status_code == 404

    def test_api_404_requirements_nonexistent(self, client):
        res = client.get("/api/algorithm-registry/ALG-NONEXISTENT/requirements")
        assert res.status_code == 404

    def test_api_404_constraints_nonexistent(self, client):
        res = client.get("/api/algorithm-registry/ALG-NONEXISTENT/constraints")
        assert res.status_code == 404

    def test_api_404_limitations_nonexistent(self, client):
        res = client.get("/api/algorithm-registry/ALG-NONEXISTENT/limitations")
        assert res.status_code == 404

    def test_api_404_implementations_nonexistent(self, client):
        res = client.get("/api/algorithm-registry/ALG-NONEXISTENT/implementations")
        assert res.status_code == 404

    def test_api_404_evidence_nonexistent(self, client):
        res = client.get("/api/algorithm-registry/ALG-NONEXISTENT/evidence")
        assert res.status_code == 404

    def test_api_404_provenance_nonexistent(self, client):
        res = client.get("/api/algorithm-registry/ALG-NONEXISTENT/provenance")
        assert res.status_code == 404

    def test_api_404_versions_nonexistent(self, client):
        res = client.get("/api/algorithm-registry/ALG-NONEXISTENT/versions")
        assert res.status_code == 404

    def test_api_refresh_endpoint(self, client):
        res = client.post("/api/algorithm-registry/refresh")
        assert res.status_code == 200
        data = res.json()
        assert "snapshot_id" in data
        assert data["algorithm_count"] >= 20


# =============================================================================
# GROUP AS: COMPLETE 15 CANONICAL API ENDPOINTS CONTRACT VERIFICATION
# =============================================================================

class TestAPIContractVerification:
    """Verifies all 15 canonical endpoints specified in the Phase 25 master contract."""

    @pytest.fixture(autouse=True)
    def setup_client(self):
        self.client = TestClient(app)
        self.alg_id = "ALG-SKLEARN-LOGISTIC-REGRESSION"

    def test_endpoint_1_list_algorithms(self):
        res = self.client.get("/api/algorithm-registry")
        assert res.status_code == 200
        data = res.json()
        assert "algorithms" in data
        assert len(data["algorithms"]) >= 20

    def test_endpoint_2_get_algorithm(self):
        res = self.client.get(f"/api/algorithm-registry/{self.alg_id}")
        assert res.status_code == 200
        data = res.json()
        assert data["algorithm_id"] == self.alg_id
        assert data["canonical_name"] == "Logistic Regression"

    def test_endpoint_3_get_capabilities(self):
        res = self.client.get(f"/api/algorithm-registry/{self.alg_id}/capabilities")
        assert res.status_code == 200
        data = res.json()
        assert "modality_capabilities" in data
        assert "feature_capabilities" in data

    def test_endpoint_4_get_requirements(self):
        res = self.client.get(f"/api/algorithm-registry/{self.alg_id}/requirements")
        assert res.status_code == 200
        data = res.json()
        assert "requirements" in data
        assert isinstance(data["requirements"], list)

    def test_endpoint_5_get_constraints(self):
        res = self.client.get(f"/api/algorithm-registry/{self.alg_id}/constraints")
        assert res.status_code == 200
        data = res.json()
        assert "constraints" in data
        assert "contraindications" in data

    def test_endpoint_6_get_limitations(self):
        res = self.client.get(f"/api/algorithm-registry/{self.alg_id}/limitations")
        assert res.status_code == 200
        data = res.json()
        assert "limitations" in data
        assert isinstance(data["limitations"], list)

    def test_endpoint_7_get_implementations(self):
        res = self.client.get(f"/api/algorithm-registry/{self.alg_id}/implementations")
        assert res.status_code == 200
        data = res.json()
        assert "implementations" in data
        assert len(data["implementations"]) >= 1

    def test_endpoint_8_get_evidence(self):
        res = self.client.get(f"/api/algorithm-registry/{self.alg_id}/evidence")
        assert res.status_code == 200
        data = res.json()
        assert "evidence" in data
        assert len(data["evidence"]) >= 1

    def test_endpoint_9_get_provenance(self):
        res = self.client.get(f"/api/algorithm-registry/{self.alg_id}/provenance")
        assert res.status_code == 200
        data = res.json()
        assert "provenance" in data
        assert len(data["provenance"]) >= 1

    def test_endpoint_10_get_versions(self):
        res = self.client.get(f"/api/algorithm-registry/{self.alg_id}/versions")
        assert res.status_code == 200
        data = res.json()
        assert "record_version" in data
        assert data["algorithm_id"] == self.alg_id

    def test_endpoint_11_get_families(self):
        res = self.client.get("/api/algorithm-registry/families")
        assert res.status_code == 200
        data = res.json()
        assert "families" in data
        assert "LINEAR_MODELS" in data["families"]
        assert "TREE_BASED" in data["families"]

    def test_endpoint_12_get_tasks(self):
        res = self.client.get("/api/algorithm-registry/tasks")
        assert res.status_code == 200
        data = res.json()
        assert "tasks" in data
        assert "BINARY_CLASSIFICATION" in data["tasks"]
        assert "REGRESSION" in data["tasks"]

    def test_endpoint_13_get_modalities(self):
        res = self.client.get("/api/algorithm-registry/modalities")
        assert res.status_code == 200
        data = res.json()
        assert "modalities" in data
        assert "TABULAR" in data["modalities"]

    def test_endpoint_14_get_snapshots(self):
        res = self.client.get("/api/algorithm-registry/snapshots")
        assert res.status_code == 200
        data = res.json()
        assert "snapshots" in data
        assert isinstance(data["snapshots"], list)

    def test_endpoint_15_post_refresh(self):
        res = self.client.post("/api/algorithm-registry/refresh")
        assert res.status_code == 200
        data = res.json()
        assert "snapshot_id" in data
        assert data["algorithm_count"] >= 20

    def test_optional_search_endpoint(self):
        res = self.client.get("/api/algorithm-registry/search?q=Random")
        assert res.status_code == 200
        data = res.json()
        assert data["count"] >= 1
        assert any("Random" in r["canonical_name"] or "Tree" in r["canonical_name"] for r in data["results"])


# =============================================================================
# GROUP AT: SEED REGISTRY COVERAGE OF REPRESENTATIVE ALGORITHMS
# =============================================================================

class TestSeedRegistryCoverage:
    """Verifies that all representative algorithm categories and algorithms are present."""

    @pytest.fixture(autouse=True)
    def setup_seeds(self):
        from src.ml.algorithm_registry.seed_registry import get_curated_seed_algorithms
        self.seeds = get_curated_seed_algorithms()
        self.seed_ids = {a.algorithm_id for a in self.seeds}
        self.canonical_names = {a.canonical_name for a in self.seeds}

    def test_minimum_seed_count_is_comprehensive(self):
        assert len(self.seeds) == 27, f"Expected exactly 27 seed algorithms, got {len(self.seeds)}"

    def test_linear_models_coverage(self):
        required_linear = [
            "Logistic Regression",
            "Linear Regression",
            "Ridge Regression",
            "Lasso Regression",
            "Elastic Net"
        ]
        for name in required_linear:
            assert name in self.canonical_names, f"Missing linear algorithm: {name}"

    def test_tree_models_coverage(self):
        required_trees = [
            "Decision Tree Classifier",
            "Decision Tree Regressor"
        ]
        for name in required_trees:
            assert name in self.canonical_names, f"Missing tree algorithm: {name}"

    def test_ensemble_models_coverage(self):
        required_ensembles = [
            "Random Forest Classifier",
            "Random Forest Regressor",
            "Gradient Boosting Classifier",
            "Extra Trees Classifier",
            "Histogram Gradient Boosting Classifier"
        ]
        for name in required_ensembles:
            assert name in self.canonical_names, f"Missing ensemble algorithm: {name}"

    def test_kernel_methods_coverage(self):
        required_kernel = [
            "Support Vector Classifier",
            "Support Vector Regressor"
        ]
        for name in required_kernel:
            assert name in self.canonical_names, f"Missing kernel algorithm: {name}"

    def test_distance_based_coverage(self):
        assert "K-Nearest Neighbors Classifier" in self.canonical_names

    def test_naive_bayes_coverage(self):
        required_nb = [
            "Gaussian Naive Bayes",
            "Multinomial Naive Bayes"
        ]
        for name in required_nb:
            assert name in self.canonical_names, f"Missing Naive Bayes algorithm: {name}"

    def test_clustering_coverage(self):
        required_clustering = [
            "K-Means Clustering",
            "DBSCAN",
            "Agglomerative Clustering"
        ]
        for name in required_clustering:
            assert name in self.canonical_names, f"Missing clustering algorithm: {name}"

    def test_dimensionality_reduction_coverage(self):
        required_dim_red = [
            "Principal Component Analysis",
            "Truncated SVD"
        ]
        for name in required_dim_red:
            assert name in self.canonical_names, f"Missing dim reduction algorithm: {name}"

    def test_anomaly_detection_coverage(self):
        required_anomaly = [
            "Isolation Forest",
            "Local Outlier Factor"
        ]
        for name in required_anomaly:
            assert name in self.canonical_names, f"Missing anomaly algorithm: {name}"

    def test_neural_networks_coverage(self):
        required_neural = [
            "Multi-layer Perceptron Classifier",
            "Multi-layer Perceptron Regressor"
        ]
        for name in required_neural:
            assert name in self.canonical_names, f"Missing neural network algorithm: {name}"

    def test_time_series_coverage(self):
        assert "ARIMA" in self.canonical_names

    def test_no_duplicate_algorithm_ids(self):
        ids = [a.algorithm_id for a in self.seeds]
        assert len(ids) == len(set(ids)), "Duplicate algorithm_id detected in seed registry"

    def test_all_seeds_have_evidence_and_provenance(self):
        for alg in self.seeds:
            assert len(alg.evidence) >= 1, f"Algorithm {alg.canonical_name} lacks evidence"
            assert len(alg.provenance) >= 1, f"Algorithm {alg.canonical_name} lacks provenance"
            assert len(alg.implementations) >= 1, f"Algorithm {alg.canonical_name} lacks implementation record"

    def test_strict_negative_assertions_on_seeds(self):
        for alg in self.seeds:
            # Must not contain any recommendation or ranking fields
            d = alg.model_dump()
            assert "score" not in d
            assert "recommendation" not in d
            assert "suitability" not in d
            assert "ranking" not in d


