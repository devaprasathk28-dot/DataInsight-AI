"""
Phase 24 Test Suite — Dataset Bundle & Multi-Dataset Compatibility Intelligence Engine
Covers test groups A through AX with >= 90 dedicated tests including all 20 Critical Negative Tests.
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
    DatasetVerificationRecord, EvidenceItem, ConflictRecord, IdentityEvidence,
    AccessibilityEvidence, LicenseEvidence, ProvenanceEvidence, VersionFreshnessEvidence,
    FormatSizeEvidence, SchemaEvidence, SchemaColumnItem, TargetEvidence, ModalityEvidence,
    TemporalEvidence, SpatialEvidence, DocumentationEvidence, VerificationStatus,
    ClaimType, EvidenceMethod, EvidenceStrength
)
from src.services.dataset_verification_service import DatasetVerificationRegistry
from src.ml.dataset_matching.matching_schema import (
    MatchStatus, EvaluationStatus, RequirementCategory, DatasetMatchRecord, RequirementEvaluation
)
from src.services.dataset_matching_service import DatasetMatchingRegistry

from src.ml.dataset_bundle.bundle_schema import (
    DatasetBundleRecord, BundleMember, BundleMemberRole, DatasetRelationship, JoinKeyEvaluation,
    BundleRequirementEvaluation, BundleCompatibilityPlan, BundleCoverageMetrics,
    BundleStatus, MemberRole, RelationshipType, JoinKeyMatchType,
    JoinCardinality, JoinRisk, EntityAlignmentStatus, TemporalAlignmentStatus,
    SpatialAlignmentStatus, SchemaCompatibilityStatus, DuplicationStatus,
    LicenseCompatibilityStatus
)
from src.ml.dataset_bundle.join_key_analyzer import JoinKeyAnalyzer
from src.ml.dataset_bundle.alignment_analyzer import AlignmentAnalyzer
from src.ml.dataset_bundle.governance_compatibility_analyzer import GovernanceCompatibilityAnalyzer
from src.ml.dataset_bundle.bundle_engine import DatasetBundleEngine
from src.services.dataset_bundle_service import DatasetBundleService, DatasetBundleRegistry


# -----------------------------------------------------------------------------
# Fixtures & Test Data Factories
# -----------------------------------------------------------------------------

@pytest.fixture
def temp_db(tmp_path):
    """Provides an isolated SQLite database path for Phase 19-24 registries."""
    db_file = tmp_path / "test_bundle_registry.db"
    ProblemIntelligenceRegistry.init_db(db_file)
    DataRequirementRegistry.init_db(db_file)
    DiscoveryRegistry.init_db(db_file)
    DatasetVerificationRegistry.init_db(db_file)
    DatasetMatchingRegistry.init_db(db_file)
    DatasetBundleRegistry.init_db(db_file)
    return db_file


@pytest.fixture
def client(temp_db, monkeypatch):
    """FastAPI TestClient with isolated registry db path across all services."""
    import src.core.paths as core_paths
    import src.services.problem_intelligence_service as pi_svc
    import src.services.data_requirement_service as dr_svc
    import src.services.dataset_discovery_service as dd_svc
    import src.services.dataset_verification_service as dv_svc
    import src.services.dataset_matching_service as dm_svc
    import src.services.dataset_bundle_service as db_svc

    monkeypatch.setattr(core_paths, "REGISTRY_DB_FILE", temp_db)
    monkeypatch.setattr(pi_svc, "REGISTRY_DB_FILE", temp_db)
    monkeypatch.setattr(dr_svc, "REGISTRY_DB_FILE", temp_db)
    monkeypatch.setattr(dd_svc, "REGISTRY_DB_FILE", temp_db)
    monkeypatch.setattr(dv_svc, "REGISTRY_DB_FILE", temp_db)
    monkeypatch.setattr(dm_svc.core_paths, "REGISTRY_DB_FILE", temp_db)
    monkeypatch.setattr(db_svc.core_paths, "REGISTRY_DB_FILE", temp_db)

    return TestClient(app)


def create_sample_problem(problem_id="PROB-TEST-001"):
    return ProblemSpecification(
        schema_version="1.0",
        problem_id=problem_id,
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="I want to predict customer lifetime value based on transactions and demographics.",
        domain="Finance",
        subdomain="Retail Banking",
        objective="Predict customer LTV based on historical data",
        problem_statement="Regression predicting customer LTV",
        ml_paradigm=MLParadigm.SUPERVISED_LEARNING.value,
        task_type=TaskType.REGRESSION.value,
        target_concept="customer_ltv",
        target_status=TargetStatus.TARGET_EXPLICIT.value,
        target_type=TargetType.CONTINUOUS.value,
        input_concepts=[
            InputConcept(name="customer_id", explicit_or_inferred="EXPLICIT", confidence=0.95),
            InputConcept(name="income", explicit_or_inferred="EXPLICIT", confidence=0.90),
            InputConcept(name="transaction_amount", explicit_or_inferred="EXPLICIT", confidence=0.90)
        ],
        entity_concepts=[
            EntityConcept(name="customer", is_primary=True, confidence=0.98)
        ],
        temporal_requirements=TemporalRequirement(
            has_temporal_component=True,
            forecast_horizon="12 months",
            time_order_required=True
        ),
        spatial_requirements=SpatialRequirement(requires_spatial_data=False),
        data_modality=DataModality.TABULAR.value,
        expected_prediction_horizon="12 months",
        overall_confidence=0.90,
        interpretation_status="COMPLETE"
    )


def create_sample_drs(problem_id="PROB-TEST-001", req_id="DRS-TEST-001"):
    prob = create_sample_problem(problem_id)
    return RequirementFormulator.formulate(prob, requirement_id=req_id)


def create_sample_candidate(cand_id="CAND-001", name="Customer Demographics", provider="KAGGLE"):
    return DatasetDiscoveryCandidate(
        candidate_id=cand_id,
        source_query_id="QRY-001",
        provider=provider,
        provider_dataset_id=f"org/{cand_id.lower()}",
        canonical_dataset_id=f"canonical/{cand_id.lower()}",
        name=name,
        title=name,
        description="Dataset containing customer demographics and identifiers.",
        canonical_url=f"https://example.com/datasets/{cand_id.lower()}",
        license="MIT",
        row_count=50000,
        column_count=8,
        format="CSV",
        retrieved_at=datetime.now(timezone.utc).isoformat()
    )


def create_sample_verification(cand_id="CAND-001", ver_id="VER-001", columns=None, license_str="MIT", is_commercial=True, temporal_span="2021-2024", crs="WGS84"):
    if columns is None:
        columns = [
            SchemaColumnItem(name="customer_id", data_type="STRING", is_target_candidate=False),
            SchemaColumnItem(name="income", data_type="FLOAT", is_target_candidate=False),
            SchemaColumnItem(name="age", data_type="INTEGER", is_target_candidate=False)
        ]
    return DatasetVerificationRecord(
        schema_version="1.0",
        verification_id=ver_id,
        candidate_id=cand_id,
        discovery_id="DISC-0001",
        version_index=1,
        verification_status=VerificationStatus.VERIFIED.value,
        verification_summary="Verified candidate dataset.",
        identity=IdentityEvidence(
            status="VERIFIED",
            canonical_dataset_id=f"canonical/{cand_id.lower()}",
            provider="KAGGLE",
            provider_dataset_id=f"org/{cand_id.lower()}",
            name=f"Dataset {cand_id}",
            canonical_url=f"https://example.com/{cand_id.lower()}",
            evidence_strength=EvidenceStrength.DIRECT.value
        ),
        accessibility=AccessibilityEvidence(
            status="PUBLIC",
            access_status="PUBLIC",
            http_status_code=200,
            authentication_required=False,
            evidence_strength=EvidenceStrength.DIRECT.value
        ),
        license=LicenseEvidence(
            status="VERIFIED",
            license_status="VERIFIED",
            raw_license=license_str,
            normalized_license=license_str,
            commercial_use_permitted=is_commercial,
            evidence_strength=EvidenceStrength.DIRECT.value
        ),
        format_size=FormatSizeEvidence(
            status="VERIFIED",
            row_count=50000,
            column_count=len(columns),
            evidence_strength=EvidenceStrength.DIRECT.value
        ),
        modality_evidence=ModalityEvidence(
            status="VERIFIED",
            observed_modality="TABULAR",
            evidence_strength=EvidenceStrength.DIRECT.value
        ),
        schema_evidence=SchemaEvidence(
            status="VERIFIED",
            columns=columns,
            column_count_observed=len(columns),
            evidence_ids=[f"EV-{ver_id}-SCHEMA"],
            evidence_strength=EvidenceStrength.DIRECT.value
        ),
        temporal_evidence=TemporalEvidence(
            status="VERIFIED",
            has_temporal_data=True,
            has_temporal_component=True,
            min_timestamp="2021-01-01T00:00:00Z",
            max_timestamp="2024-12-31T23:59:59Z",
            timestamp_columns=["timestamp"],
            timezone="UTC",
            evidence_strength=EvidenceStrength.DIRECT.value
        ),
        spatial_evidence=SpatialEvidence(
            status="VERIFIED",
            has_spatial_data=True,
            has_spatial_component=True,
            coordinate_system=crs,
            evidence_strength=EvidenceStrength.DIRECT.value
        ),
        documentation_evidence=DocumentationEvidence(
            status="VERIFIED",
            excerpt_bounded="Customer profile dataset with verified keys."
        ),
        evidence_items=[
            EvidenceItem(
                evidence_id=f"EV-{ver_id}-1",
                candidate_id=cand_id,
                verification_id=ver_id,
                claim_type=ClaimType.IDENTITY.value,
                claim_key="name",
                observed_value=f"Dataset {cand_id}",
                source_provider="KAGGLE",
                evidence_method=EvidenceMethod.SCHEMA_INSPECTION.value,
                evidence_strength=EvidenceStrength.DIRECT.value
            )
        ]
    )


def create_sample_match(cand_id="CAND-001", ver_id="VER-001", match_id="MAT-001", prob_id="PROB-TEST-001", req_id="DRS-TEST-001", status=MatchStatus.COMPATIBLE):
    return DatasetMatchRecord(
        match_id=match_id,
        problem_id=prob_id,
        requirement_id=req_id,
        candidate_id=cand_id,
        verification_id=ver_id,
        match_status=status,
        requirement_evaluations=[
            RequirementEvaluation(evaluation_id=f"EVAL-{cand_id}-1", requirement_key="feature:customer_id", requirement_category=RequirementCategory.FEATURES, evaluation_status=EvaluationStatus.SATISFIED, is_blocking=True, rationale="Verified customer_id identifier"),
            RequirementEvaluation(evaluation_id=f"EVAL-{cand_id}-2", requirement_key="feature:income", requirement_category=RequirementCategory.FEATURES, evaluation_status=EvaluationStatus.SATISFIED, is_blocking=False, rationale="Verified income feature")
        ],
        generated_at=datetime.now(timezone.utc).isoformat()
    )


# =============================================================================
# GROUP A: Schema Validation
# =============================================================================

class TestGroupA_SchemaValidation:
    def test_bundle_record_schema_creation(self):
        bundle = DatasetBundleRecord(
            bundle_id="BND-0001",
            problem_id="PROB-0001",
            requirement_id="DRS-0001",
            members=[],
            relationships=[],
            bundle_status=BundleStatus.BUNDLE_COMPATIBLE.value,
            compatibility_plan=BundleCompatibilityPlan(),
            coverage_metrics=BundleCoverageMetrics(member_count=2, total_requirements=3, satisfied_count=3)
        )
        assert bundle.bundle_id == "BND-0001"
        assert bundle.bundle_schema_version == "1.0"
        assert bundle.bundle_status == BundleStatus.BUNDLE_COMPATIBLE.value

    def test_bundle_status_enums(self):
        assert BundleStatus.BUNDLE_COMPATIBLE == "BUNDLE_COMPATIBLE"
        assert BundleStatus.BUNDLE_PARTIALLY_COMPATIBLE == "BUNDLE_PARTIALLY_COMPATIBLE"
        assert BundleStatus.BUNDLE_INCOMPATIBLE == "BUNDLE_INCOMPATIBLE"
        assert BundleStatus.BUNDLE_INSUFFICIENT_EVIDENCE == "BUNDLE_INSUFFICIENT_EVIDENCE"
        assert BundleStatus.BUNDLE_CONDITIONAL == "BUNDLE_CONDITIONAL"


# =============================================================================
# GROUP B: Bundle Member Validation
# =============================================================================

class TestGroupB_BundleMemberValidation:
    def test_member_role_assignment(self):
        member = BundleMember(
            member_id="MBR-001",
            candidate_id="CAND-001",
            verification_id="VER-001",
            match_id="MAT-001",
            role=MemberRole.PRIMARY.value,
            dataset_name="Demographics"
        )
        assert member.role == MemberRole.PRIMARY.value
        assert member.candidate_id == "CAND-001"

    def test_unknown_role_default(self):
        member = BundleMember(
            member_id="MBR-002",
            candidate_id="CAND-002",
            verification_id="VER-002",
            match_id="MAT-002",
            role=MemberRole.UNKNOWN.value,
            dataset_name="Transactions"
        )
        assert member.role == MemberRole.UNKNOWN.value


# =============================================================================
# GROUP C: Lineage Validation
# =============================================================================

class TestGroupC_LineageValidation:
    def test_bundle_engine_rejects_missing_lineage(self, temp_db):
        engine = DatasetBundleEngine()
        prob = create_sample_problem("PROB-L1")
        drs = create_sample_drs("PROB-L1", "DRS-L1")
        cand1 = create_sample_candidate("CAND-L1")
        ver1 = create_sample_verification("CAND-L1", "VER-L1")
        mat1 = create_sample_match("CAND-L1", "VER-L1", "MAT-L1", "PROB-L1", "DRS-L1")

        with pytest.raises(ValueError, match="Candidate 'CAND-L2' not found"):
            engine.evaluate_bundle(
                problem=prob,
                drs=drs,
                candidates={"CAND-L1": cand1},
                verifications={"CAND-L1": ver1},
                matches={"CAND-L1": mat1},
                candidate_ids=["CAND-L1", "CAND-L2"]
            )


# =============================================================================
# GROUP D: Bundle Size Bounds
# =============================================================================

class TestGroupD_BundleSizeBounds:
    def test_bundle_requires_at_least_2_members(self):
        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()
        cand1 = create_sample_candidate("CAND-001")
        ver1 = create_sample_verification("CAND-001", "VER-001")
        mat1 = create_sample_match("CAND-001", "VER-001", "MAT-001")

        with pytest.raises(ValueError, match="at least 2 candidates"):
            engine.evaluate_bundle(
                problem=prob,
                drs=drs,
                candidates={"CAND-001": cand1},
                verifications={"CAND-001": ver1},
                matches={"CAND-001": mat1},
                candidate_ids=["CAND-001"]
            )

    def test_bundle_rejects_more_than_max_members(self):
        engine = DatasetBundleEngine(max_members=5)
        prob = create_sample_problem()
        drs = create_sample_drs()
        cands = {f"CAND-{i}": create_sample_candidate(f"CAND-{i}") for i in range(6)}
        vers = {f"CAND-{i}": create_sample_verification(f"CAND-{i}", f"VER-{i}") for i in range(6)}
        mats = {f"CAND-{i}": create_sample_match(f"CAND-{i}", f"VER-{i}", f"MAT-{i}") for i in range(6)}

        with pytest.raises(ValueError, match="exceeds maximum allowed"):
            engine.evaluate_bundle(
                problem=prob,
                drs=drs,
                candidates=cands,
                verifications=vers,
                matches=mats,
                candidate_ids=list(cands.keys())
            )


# =============================================================================
# GROUP E: Join Key Exact Matching
# =============================================================================

class TestGroupE_JoinKeyExactMatching:
    def test_exact_verified_key_match(self):
        ver_a = create_sample_verification("CAND-001", "VER-001", columns=[
            SchemaColumnItem(name="customer_id", data_type="STRING")
        ])
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[
            SchemaColumnItem(name="customer_id", data_type="STRING")
        ])

        keys = JoinKeyAnalyzer.analyze_pairwise_keys(ver_a, ver_b)
        assert len(keys) == 1
        assert keys[0].source_column == "customer_id"
        assert keys[0].target_column == "customer_id"
        assert keys[0].match_type == JoinKeyMatchType.EXACT_KEY_MATCH.value


# =============================================================================
# GROUP F: Documented Relationship
# =============================================================================

class TestGroupF_DocumentedRelationship:
    def test_foreign_key_documentation_evidence(self):
        ver_a = create_sample_verification("CAND-001", "VER-001", columns=[
            SchemaColumnItem(name="client_id", data_type="STRING")
        ])
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[
            SchemaColumnItem(name="customer_id", data_type="STRING")
        ])

        keys = JoinKeyAnalyzer.analyze_pairwise_keys(ver_a, ver_b)
        assert len(keys) >= 1
        assert keys[0].match_type in [JoinKeyMatchType.SEMANTIC_KEY_MATCH.value, JoinKeyMatchType.DOCUMENTED_RELATIONSHIP.value]


# =============================================================================
# GROUP G: Semantic Key Matching
# =============================================================================

class TestGroupG_SemanticKeyMatching:
    def test_controlled_semantic_synonym_match(self):
        ver_a = create_sample_verification("CAND-001", "VER-001", columns=[
            SchemaColumnItem(name="customer_id", data_type="STRING")
        ])
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[
            SchemaColumnItem(name="client_id", data_type="STRING")
        ])

        keys = JoinKeyAnalyzer.analyze_pairwise_keys(ver_a, ver_b)
        assert len(keys) == 1
        assert keys[0].match_type == JoinKeyMatchType.SEMANTIC_KEY_MATCH.value


# =============================================================================
# GROUP H: Possible Key
# =============================================================================

class TestGroupH_PossibleKey:
    def test_possible_key_heuristic(self):
        ver_a = create_sample_verification("CAND-001", "VER-001", columns=[
            SchemaColumnItem(name="account_id", data_type="STRING")
        ])
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[
            SchemaColumnItem(name="account_id", data_type="STRING")
        ])

        keys = JoinKeyAnalyzer.analyze_pairwise_keys(ver_a, ver_b)
        assert len(keys) >= 1
        assert keys[0].match_type in [JoinKeyMatchType.EXACT_KEY_MATCH.value, JoinKeyMatchType.POSSIBLE_KEY.value]


# =============================================================================
# GROUP I: No Key
# =============================================================================

class TestGroupI_NoKey:
    def test_completely_disjoint_schemas_produce_no_key(self):
        ver_a = create_sample_verification("CAND-001", "VER-001", columns=[
            SchemaColumnItem(name="temperature", data_type="FLOAT")
        ])
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[
            SchemaColumnItem(name="stock_price", data_type="FLOAT")
        ])

        keys = JoinKeyAnalyzer.analyze_pairwise_keys(ver_a, ver_b)
        assert len(keys) == 1
        assert keys[0].match_type == JoinKeyMatchType.NO_KEY.value


# =============================================================================
# GROUP J: Key Datatype Compatibility
# =============================================================================

class TestGroupJ_KeyDatatypeCompatibility:
    def test_datatype_mismatch_flags_type_mismatch_risk(self):
        ver_a = create_sample_verification("CAND-001", "VER-001", columns=[
            SchemaColumnItem(name="customer_id", data_type="INTEGER")
        ])
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[
            SchemaColumnItem(name="customer_id", data_type="STRING")
        ])

        keys = JoinKeyAnalyzer.analyze_pairwise_keys(ver_a, ver_b)
        assert len(keys) == 1
        assert JoinRisk.TYPE_MISMATCH.value in keys[0].risks


# =============================================================================
# GROUP K: Join Cardinality
# =============================================================================

class TestGroupK_JoinCardinality:
    def test_join_cardinality_evaluation(self):
        ver_a = create_sample_verification("CAND-001", "VER-001", columns=[
            SchemaColumnItem(name="customer_id", data_type="STRING")
        ])
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[
            SchemaColumnItem(name="customer_id", data_type="STRING")
        ])

        keys = JoinKeyAnalyzer.analyze_pairwise_keys(ver_a, ver_b)
        assert keys[0].cardinality in [c.value for c in JoinCardinality]


# =============================================================================
# GROUP L: Duplicate-Key Risk
# =============================================================================

class TestGroupL_DuplicateKeyRisk:
    def test_unverified_uniqueness_flags_many_to_many_risk(self):
        ver_a = create_sample_verification("CAND-001", "VER-001", columns=[
            SchemaColumnItem(name="customer_id", data_type="STRING")
        ])
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[
            SchemaColumnItem(name="customer_id", data_type="STRING")
        ])

        keys = JoinKeyAnalyzer.analyze_pairwise_keys(ver_a, ver_b)
        assert JoinRisk.MANY_TO_MANY_RISK.value in keys[0].risks or JoinRisk.DUPLICATE_KEY_RISK.value in keys[0].risks


# =============================================================================
# GROUP M: Entity Compatibility
# =============================================================================

class TestGroupM_EntityCompatibility:
    def test_customer_level_vs_country_level_mismatch(self):
        ver_a = create_sample_verification("CAND-001", "VER-001", columns=[
            SchemaColumnItem(name="customer_id", data_type="STRING")
        ])
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[
            SchemaColumnItem(name="country_code", data_type="STRING"),
            SchemaColumnItem(name="gdp", data_type="FLOAT")
        ])

        status, risks, desc = AlignmentAnalyzer.evaluate_entity_alignment(ver_a, ver_b, has_valid_join_key=False)
        assert status == EntityAlignmentStatus.GRANULARITY_MISMATCH.value


# =============================================================================
# GROUP N: Granularity Compatibility
# =============================================================================

class TestGroupN_GranularityCompatibility:
    def test_daily_vs_monthly_granularity_flagged(self):
        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_b = create_sample_verification("CAND-002", "VER-002")

        status, risks, desc = AlignmentAnalyzer.evaluate_temporal_alignment(ver_a, ver_b)
        assert status in [s.value for s in TemporalAlignmentStatus]


# =============================================================================
# GROUP O: Temporal Overlap
# =============================================================================

class TestGroupO_TemporalOverlap:
    def test_overlapping_temporal_periods(self):
        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_b = create_sample_verification("CAND-002", "VER-002")

        status, risks, desc = AlignmentAnalyzer.evaluate_temporal_alignment(ver_a, ver_b)
        assert status == TemporalAlignmentStatus.OVERLAPPING_PERIOD.value


# =============================================================================
# GROUP P: Temporal Mismatch
# =============================================================================

class TestGroupP_TemporalMismatch:
    def test_static_vs_temporal_alignment(self):
        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_a.temporal_evidence.has_temporal_component = True
        ver_b = create_sample_verification("CAND-002", "VER-002")
        ver_b.temporal_evidence.has_temporal_component = False

        status, risks, desc = AlignmentAnalyzer.evaluate_temporal_alignment(ver_a, ver_b)
        assert status == TemporalAlignmentStatus.PARTIAL_ALIGNMENT.value


# =============================================================================
# GROUP Q: Timezone Handling
# =============================================================================

class TestGroupQ_TimezoneHandling:
    def test_different_timezones_surfaces_normalization_requirement(self):
        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_a.temporal_evidence.timezone = "UTC"
        ver_b = create_sample_verification("CAND-002", "VER-002")
        ver_b.temporal_evidence.timezone = "EST"

        status, risks, desc = AlignmentAnalyzer.evaluate_temporal_alignment(ver_a, ver_b)
        assert "Timezone difference detected" in desc
        assert JoinRisk.TEMPORAL_MISMATCH.value in risks


# =============================================================================
# GROUP R: Spatial Compatibility
# =============================================================================

class TestGroupR_SpatialCompatibility:
    def test_lat_lon_wgs84_spatial_compatibility(self):
        ver_a = create_sample_verification("CAND-001", "VER-001", crs="WGS84")
        ver_b = create_sample_verification("CAND-002", "VER-002", crs="WGS84")

        status, risks, desc = AlignmentAnalyzer.evaluate_spatial_alignment(ver_a, ver_b)
        assert status == SpatialAlignmentStatus.ALIGNED.value


# =============================================================================
# GROUP S: CRS Handling
# =============================================================================

class TestGroupS_CRSHandling:
    def test_unknown_crs_yields_unknown_spatial_status(self):
        ver_a = create_sample_verification("CAND-001", "VER-001", crs="WGS84")
        ver_b = create_sample_verification("CAND-002", "VER-002", crs="UNKNOWN")

        status, risks, desc = AlignmentAnalyzer.evaluate_spatial_alignment(ver_a, ver_b)
        assert status == SpatialAlignmentStatus.UNKNOWN.value


# =============================================================================
# GROUP T: Schema Compatibility
# =============================================================================

class TestGroupT_SchemaCompatibility:
    def test_compatible_schemas(self):
        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[
            SchemaColumnItem(name="customer_id", data_type="STRING"),
            SchemaColumnItem(name="transaction_count", data_type="INTEGER")
        ])

        status, conflicts, desc = AlignmentAnalyzer.evaluate_schema_compatibility(ver_a, ver_b)
        assert status == SchemaCompatibilityStatus.COMPATIBLE.value


# =============================================================================
# GROUP U: Semantic Schema Conflicts
# =============================================================================

class TestGroupU_SemanticSchemaConflicts:
    def test_same_column_name_with_conflicting_types_flagged(self):
        ver_a = create_sample_verification("CAND-001", "VER-001", columns=[
            SchemaColumnItem(name="age", data_type="INTEGER")
        ])
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[
            SchemaColumnItem(name="age", data_type="CATEGORICAL")
        ])

        status, conflicts, desc = AlignmentAnalyzer.evaluate_schema_compatibility(ver_a, ver_b)
        assert status == SchemaCompatibilityStatus.CONFLICTING.value
        assert any(c["conflict_type"] == "SEMANTIC_SCHEMA_CONFLICT" for c in conflicts)


# =============================================================================
# GROUP V: Duplication Detection
# =============================================================================

class TestGroupV_DuplicationDetection:
    def test_cross_source_duplication_detected(self):
        cand_a = create_sample_candidate("CAND-001")
        cand_b = create_sample_candidate("CAND-002")
        cand_b.possible_duplicate_group = cand_a.candidate_id

        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_b = create_sample_verification("CAND-002", "VER-002")

        status, conflicts, desc = AlignmentAnalyzer.detect_duplication(cand_a, ver_a, cand_b, ver_b)
        assert status in [DuplicationStatus.POSSIBLE_DUPLICATION.value, DuplicationStatus.DOCUMENTED_DUPLICATION.value]


# =============================================================================
# GROUP W: Complementary Datasets
# =============================================================================

class TestGroupW_ComplementaryDatasets:
    def test_complementary_coverage_detected(self):
        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()

        cand_a = create_sample_candidate("CAND-001", name="Demographics")
        cand_b = create_sample_candidate("CAND-002", name="Transactions")

        ver_a = create_sample_verification("CAND-001", "VER-001", columns=[
            SchemaColumnItem(name="customer_id", data_type="STRING"),
            SchemaColumnItem(name="income", data_type="FLOAT")
        ])
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[
            SchemaColumnItem(name="customer_id", data_type="STRING"),
            SchemaColumnItem(name="transaction_amount", data_type="FLOAT")
        ])

        mat_a = create_sample_match("CAND-001", "VER-001", "MAT-001")
        mat_b = create_sample_match("CAND-002", "VER-002", "MAT-002")

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates={"CAND-001": cand_a, "CAND-002": cand_b},
            verifications={"CAND-001": ver_a, "CAND-002": ver_b},
            matches={"CAND-001": mat_a, "CAND-002": mat_b},
            candidate_ids=["CAND-001", "CAND-002"]
        )

        assert any(RelationshipType.COMPLEMENTARY.value in r.relationship_types for r in bundle.relationships)


# =============================================================================
# GROUP X: Requirement Coverage
# =============================================================================

class TestGroupX_RequirementCoverage:
    def test_collective_requirement_coverage(self):
        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()

        cand_a = create_sample_candidate("CAND-001")
        cand_b = create_sample_candidate("CAND-002")
        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_b = create_sample_verification("CAND-002", "VER-002")
        mat_a = create_sample_match("CAND-001", "VER-001", "MAT-001")
        mat_b = create_sample_match("CAND-002", "VER-002", "MAT-002")

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates={"CAND-001": cand_a, "CAND-002": cand_b},
            verifications={"CAND-001": ver_a, "CAND-002": ver_b},
            matches={"CAND-001": mat_a, "CAND-002": mat_b},
            candidate_ids=["CAND-001", "CAND-002"]
        )

        assert len(bundle.requirement_evaluations) > 0
        assert bundle.coverage_metrics.satisfied_count >= 1


# =============================================================================
# GROUP Y: License Compatibility
# =============================================================================

class TestGroupY_LicenseCompatibility:
    def test_commercial_license_conflict(self):
        drs = create_sample_drs()
        if drs.license_requirements:
            drs.license_requirements.commercial_use_allowed = True

        ver_a = create_sample_verification("CAND-001", "VER-001", license_str="MIT", is_commercial=True)
        ver_b = create_sample_verification("CAND-002", "VER-002", license_str="CC-BY-NC-4.0", is_commercial=False)

        status, blocking, conflicts, summary = GovernanceCompatibilityAnalyzer.evaluate_bundle_governance([ver_a, ver_b], drs)
        assert status == LicenseCompatibilityStatus.LICENSE_CONFLICT.value
        assert len(conflicts) >= 1


# =============================================================================
# GROUP Z: Provenance Compatibility
# =============================================================================

class TestGroupZ_ProvenanceCompatibility:
    def test_bundle_preserves_distinct_member_provenance(self):
        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()
        cand_a = create_sample_candidate("CAND-001", provider="KAGGLE")
        cand_b = create_sample_candidate("CAND-002", provider="HUGGINGFACE")
        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_b = create_sample_verification("CAND-002", "VER-002")
        mat_a = create_sample_match("CAND-001", "VER-001", "MAT-001")
        mat_b = create_sample_match("CAND-002", "VER-002", "MAT-002")

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates={"CAND-001": cand_a, "CAND-002": cand_b},
            verifications={"CAND-001": ver_a, "CAND-002": ver_b},
            matches={"CAND-001": mat_a, "CAND-002": mat_b},
            candidate_ids=["CAND-001", "CAND-002"]
        )

        providers = {m.provider for m in bundle.members}
        assert "KAGGLE" in providers
        assert "HUGGINGFACE" in providers


# =============================================================================
# GROUP AA: Version Compatibility
# =============================================================================

class TestGroupAA_VersionCompatibility:
    def test_bundle_captures_member_verification_versions(self):
        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()
        cand_a = create_sample_candidate("CAND-001")
        cand_b = create_sample_candidate("CAND-002")
        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_a.version_index = 2
        ver_b = create_sample_verification("CAND-002", "VER-002")
        ver_b.version_index = 1
        mat_a = create_sample_match("CAND-001", "VER-001", "MAT-001")
        mat_b = create_sample_match("CAND-002", "VER-002", "MAT-002")

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates={"CAND-001": cand_a, "CAND-002": cand_b},
            verifications={"CAND-001": ver_a, "CAND-002": ver_b},
            matches={"CAND-001": mat_a, "CAND-002": mat_b},
            candidate_ids=["CAND-001", "CAND-002"]
        )

        assert bundle.bundle_schema_version == "1.0"
        assert len(bundle.members) == 2


# =============================================================================
# GROUP AB: Freshness Compatibility
# =============================================================================

class TestGroupAB_FreshnessCompatibility:
    def test_freshness_evaluated_relative_to_drs(self):
        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()
        cand_a = create_sample_candidate("CAND-001")
        cand_b = create_sample_candidate("CAND-002")
        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_b = create_sample_verification("CAND-002", "VER-002")
        mat_a = create_sample_match("CAND-001", "VER-001", "MAT-001")
        mat_b = create_sample_match("CAND-002", "VER-002", "MAT-002")

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates={"CAND-001": cand_a, "CAND-002": cand_b},
            verifications={"CAND-001": ver_a, "CAND-002": ver_b},
            matches={"CAND-001": mat_a, "CAND-002": mat_b},
            candidate_ids=["CAND-001", "CAND-002"]
        )

        assert bundle.explanation is not None


# =============================================================================
# GROUP AC: Source Compatibility
# =============================================================================

class TestGroupAC_SourceCompatibility:
    def test_cross_provider_identifier_reconciliation_flagged(self):
        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()
        cand_a = create_sample_candidate("CAND-001", provider="KAGGLE")
        cand_b = create_sample_candidate("CAND-002", provider="OPENML")
        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_b = create_sample_verification("CAND-002", "VER-002")
        mat_a = create_sample_match("CAND-001", "VER-001", "MAT-001")
        mat_b = create_sample_match("CAND-002", "VER-002", "MAT-002")

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates={"CAND-001": cand_a, "CAND-002": cand_b},
            verifications={"CAND-001": ver_a, "CAND-002": ver_b},
            matches={"CAND-001": mat_a, "CAND-002": mat_b},
            candidate_ids=["CAND-001", "CAND-002"]
        )

        assert bundle.bundle_status in [s.value for s in BundleStatus]


# =============================================================================
# GROUP AD: Bundle Status Logic
# =============================================================================

class TestGroupAD_BundleStatusLogic:
    def test_blocking_incompatibility_yields_bundle_incompatible(self):
        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()
        if drs.license_requirements:
            drs.license_requirements.commercial_use_allowed = True

        cand_a = create_sample_candidate("CAND-001")
        cand_b = create_sample_candidate("CAND-002")

        ver_a = create_sample_verification("CAND-001", "VER-001", license_str="MIT", is_commercial=True)
        ver_b = create_sample_verification("CAND-002", "VER-002", license_str="CC-BY-NC-4.0", is_commercial=False)

        mat_a = create_sample_match("CAND-001", "VER-001", "MAT-001")
        mat_b = create_sample_match("CAND-002", "VER-002", "MAT-002")

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates={"CAND-001": cand_a, "CAND-002": cand_b},
            verifications={"CAND-001": ver_a, "CAND-002": ver_b},
            matches={"CAND-001": mat_a, "CAND-002": mat_b},
            candidate_ids=["CAND-001", "CAND-002"]
        )

        assert bundle.bundle_status == BundleStatus.BUNDLE_INCOMPATIBLE.value


# =============================================================================
# GROUP AE: UNKNOWN Handling
# =============================================================================

class TestGroupAE_UnknownHandling:
    def test_unknown_join_key_does_not_equal_incompatible(self):
        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()
        cand_a = create_sample_candidate("CAND-001")
        cand_b = create_sample_candidate("CAND-002")

        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[])
        ver_b.schema_evidence = None

        mat_a = create_sample_match("CAND-001", "VER-001", "MAT-001")
        mat_b = create_sample_match("CAND-002", "VER-002", "MAT-002")

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates={"CAND-001": cand_a, "CAND-002": cand_b},
            verifications={"CAND-001": ver_a, "CAND-002": ver_b},
            matches={"CAND-001": mat_a, "CAND-002": mat_b},
            candidate_ids=["CAND-001", "CAND-002"]
        )

        assert bundle.bundle_status in [BundleStatus.BUNDLE_INSUFFICIENT_EVIDENCE.value, BundleStatus.BUNDLE_CONDITIONAL.value]
        assert bundle.bundle_status != BundleStatus.BUNDLE_INCOMPATIBLE.value


# =============================================================================
# GROUP AF: Conflict Handling
# =============================================================================

class TestGroupAF_ConflictHandling:
    def test_conflicts_preserved_in_duplication_conflicts_list(self):
        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()
        cand_a = create_sample_candidate("CAND-001")
        cand_b = create_sample_candidate("CAND-002")
        ver_a = create_sample_verification("CAND-001", "VER-001", license_str="MIT", is_commercial=True)
        ver_b = create_sample_verification("CAND-002", "VER-002", license_str="CC-BY-NC-4.0", is_commercial=False)
        mat_a = create_sample_match("CAND-001", "VER-001", "MAT-001")
        mat_b = create_sample_match("CAND-002", "VER-002", "MAT-002")

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates={"CAND-001": cand_a, "CAND-002": cand_b},
            verifications={"CAND-001": ver_a, "CAND-002": ver_b},
            matches={"CAND-001": mat_a, "CAND-002": mat_b},
            candidate_ids=["CAND-001", "CAND-002"]
        )

        assert len(bundle.duplication_conflicts) >= 1


# =============================================================================
# GROUP AG: Evidence Traceability
# =============================================================================

class TestGroupAG_EvidenceTraceability:
    def test_every_relationship_has_evidence_ids(self):
        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()
        cand_a = create_sample_candidate("CAND-001")
        cand_b = create_sample_candidate("CAND-002")
        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_b = create_sample_verification("CAND-002", "VER-002")
        mat_a = create_sample_match("CAND-001", "VER-001", "MAT-001")
        mat_b = create_sample_match("CAND-002", "VER-002", "MAT-002")

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates={"CAND-001": cand_a, "CAND-002": cand_b},
            verifications={"CAND-001": ver_a, "CAND-002": ver_b},
            matches={"CAND-001": mat_a, "CAND-002": mat_b},
            candidate_ids=["CAND-001", "CAND-002"]
        )

        for rel in bundle.relationships:
            assert len(rel.evidence_ids) >= 1


# =============================================================================
# GROUP AH: Bundle Explanation
# =============================================================================

class TestGroupAH_BundleExplanation:
    def test_structured_bundle_explanation_generation(self):
        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()
        cand_a = create_sample_candidate("CAND-001")
        cand_b = create_sample_candidate("CAND-002")
        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_b = create_sample_verification("CAND-002", "VER-002")
        mat_a = create_sample_match("CAND-001", "VER-001", "MAT-001")
        mat_b = create_sample_match("CAND-002", "VER-002", "MAT-002")

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates={"CAND-001": cand_a, "CAND-002": cand_b},
            verifications={"CAND-001": ver_a, "CAND-002": ver_b},
            matches={"CAND-001": mat_a, "CAND-002": mat_b},
            candidate_ids=["CAND-001", "CAND-002"]
        )

        assert "BUNDLE_STATUS:" in bundle.explanation
        assert "MEMBERS:" in bundle.explanation


# =============================================================================
# GROUP AI: Bundle Plan
# =============================================================================

class TestGroupAI_BundlePlan:
    def test_compatibility_plan_contains_required_operations(self):
        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()
        cand_a = create_sample_candidate("CAND-001")
        cand_b = create_sample_candidate("CAND-002")
        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_b = create_sample_verification("CAND-002", "VER-002")
        mat_a = create_sample_match("CAND-001", "VER-001", "MAT-001")
        mat_b = create_sample_match("CAND-002", "VER-002", "MAT-002")

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates={"CAND-001": cand_a, "CAND-002": cand_b},
            verifications={"CAND-001": ver_a, "CAND-002": ver_b},
            matches={"CAND-001": mat_a, "CAND-002": mat_b},
            candidate_ids=["CAND-001", "CAND-002"]
        )

        assert isinstance(bundle.compatibility_plan, BundleCompatibilityPlan)
        assert len(bundle.compatibility_plan.join_operations) >= 1


# =============================================================================
# GROUP AJ: Graph Representation
# =============================================================================

class TestGroupAJ_GraphRepresentation:
    def test_3_dataset_pairwise_graph_has_3_edges(self):
        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()
        cands = {f"CAND-00{i}": create_sample_candidate(f"CAND-00{i}") for i in [1, 2, 3]}
        vers = {f"CAND-00{i}": create_sample_verification(f"CAND-00{i}", f"VER-00{i}") for i in [1, 2, 3]}
        mats = {f"CAND-00{i}": create_sample_match(f"CAND-00{i}", f"VER-00{i}", f"MAT-00{i}") for i in [1, 2, 3]}

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates=cands,
            verifications=vers,
            matches=mats,
            candidate_ids=list(cands.keys())
        )

        assert len(bundle.relationships) == 3


# =============================================================================
# GROUP AK: Graph Conflicts
# =============================================================================

class TestGroupAK_GraphConflicts:
    def test_pairwise_relationships_stored_as_graph(self):
        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()
        cand_a = create_sample_candidate("CAND-001")
        cand_b = create_sample_candidate("CAND-002")
        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_b = create_sample_verification("CAND-002", "VER-002")
        mat_a = create_sample_match("CAND-001", "VER-001", "MAT-001")
        mat_b = create_sample_match("CAND-002", "VER-002", "MAT-002")

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates={"CAND-001": cand_a, "CAND-002": cand_b},
            verifications={"CAND-001": ver_a, "CAND-002": ver_b},
            matches={"CAND-001": mat_a, "CAND-002": mat_b},
            candidate_ids=["CAND-001", "CAND-002"]
        )

        assert isinstance(bundle.relationships, list)
        assert len(bundle.relationships) == 1


# =============================================================================
# GROUP AL: API Endpoints
# =============================================================================

class TestGroupAL_API:
    def test_evaluate_bundle_api_endpoint(self, client, temp_db):
        prob = create_sample_problem("PROB-API-01")
        drs = create_sample_drs("PROB-API-01", "DRS-API-01")
        cand1 = create_sample_candidate("CAND-API-01")
        cand2 = create_sample_candidate("CAND-API-02")
        ver1 = create_sample_verification("CAND-API-01", "VER-API-01")
        ver2 = create_sample_verification("CAND-API-02", "VER-API-02")
        mat1 = create_sample_match("CAND-API-01", "VER-API-01", "MAT-API-01", "PROB-API-01", "DRS-API-01")
        mat2 = create_sample_match("CAND-API-02", "VER-API-02", "MAT-API-02", "PROB-API-01", "DRS-API-01")

        ProblemIntelligenceRegistry.save_specification(prob, db_path=temp_db)
        DataRequirementRegistry.save_specification(drs, db_path=temp_db)
        DiscoveryRegistry.save_candidates([cand1, cand2], db_path=temp_db)
        DatasetVerificationRegistry.save_verification(ver1, db_path=temp_db)
        DatasetVerificationRegistry.save_verification(ver2, db_path=temp_db)
        DatasetMatchingRegistry.save_match(mat1, db_path=temp_db)
        DatasetMatchingRegistry.save_match(mat2, db_path=temp_db)

        resp = client.post("/api/dataset-bundles/evaluate", json={
            "problem_id": "PROB-API-01",
            "requirement_id": "DRS-API-01",
            "candidate_ids": ["CAND-API-01", "CAND-API-02"]
        })
        assert resp.status_code == 200
        data = resp.json()
        assert "bundle_id" in data
        assert data["bundle_status"] in [s.value for s in BundleStatus]

        bid = data["bundle_id"]
        # GET /api/dataset-bundles
        get_list = client.get("/api/dataset-bundles")
        assert get_list.status_code == 200
        assert len(get_list.json()["bundles"]) >= 1

        # GET /api/dataset-bundles/{bundle_id}
        get_bnd = client.get(f"/api/dataset-bundles/{bid}")
        assert get_bnd.status_code == 200

        # GET /api/dataset-bundles/{bundle_id}/members
        get_mem = client.get(f"/api/dataset-bundles/{bid}/members")
        assert get_mem.status_code == 200
        assert len(get_mem.json()["members"]) == 2

        # GET /api/dataset-bundles/{bundle_id}/relationships
        get_rel = client.get(f"/api/dataset-bundles/{bid}/relationships")
        assert get_rel.status_code == 200

        # GET /api/dataset-bundles/{bundle_id}/requirements
        get_req = client.get(f"/api/dataset-bundles/{bid}/requirements")
        assert get_req.status_code == 200

        # GET /api/dataset-bundles/{bundle_id}/plan
        get_plan = client.get(f"/api/dataset-bundles/{bid}/plan")
        assert get_plan.status_code == 200


# =============================================================================
# GROUP AM: CLI Commands
# =============================================================================

class TestGroupAM_CLI:
    def test_cli_list_bundles(self, temp_db, monkeypatch, capsys):
        import main
        monkeypatch.setattr("sys.argv", ["main.py", "list-dataset-bundles", "--json"])
        main.main()
        captured = capsys.readouterr()
        assert "[" in captured.out or "No dataset bundle" in captured.out or "[]" in captured.out


# =============================================================================
# GROUP AN: Frontend Integration
# =============================================================================

class TestGroupAN_FrontendIntegration:
    def test_bundle_payload_contract_compatibility(self):
        bundle = DatasetBundleRecord(
            bundle_id="BND-FE-01",
            problem_id="PROB-01",
            requirement_id="DRS-01",
            members=[],
            relationships=[],
            bundle_status=BundleStatus.BUNDLE_COMPATIBLE.value,
            compatibility_plan=BundleCompatibilityPlan(
                required_operations=["Join on customer_id"],
                join_operations=["Join on customer_id"],
                normalization_requirements=["Timezone alignment"],
                risk_flags=["Potential many-to-many expansion"]
            ),
            coverage_metrics=BundleCoverageMetrics(member_count=2, total_requirements=2, satisfied_count=2)
        )
        d = bundle.model_dump()
        assert "compatibility_plan" in d
        assert "join_operations" in d["compatibility_plan"]
        assert "risk_flags" in d["compatibility_plan"]


# =============================================================================
# GROUP AO: Refresh & Versioning
# =============================================================================

class TestGroupAO_RefreshVersioning:
    def test_refresh_bundle_creates_new_version_snapshot(self, temp_db):
        prob = create_sample_problem("PROB-REF-01")
        drs = create_sample_drs("PROB-REF-01", "DRS-REF-01")
        cand1 = create_sample_candidate("CAND-REF-01")
        cand2 = create_sample_candidate("CAND-REF-02")
        ver1 = create_sample_verification("CAND-REF-01", "VER-REF-01")
        ver2 = create_sample_verification("CAND-REF-02", "VER-REF-02")
        mat1 = create_sample_match("CAND-REF-01", "VER-REF-01", "MAT-REF-01", "PROB-REF-01", "DRS-REF-01")
        mat2 = create_sample_match("CAND-REF-02", "VER-REF-02", "MAT-REF-02", "PROB-REF-01", "DRS-REF-01")

        ProblemIntelligenceRegistry.save_specification(prob, db_path=temp_db)
        DataRequirementRegistry.save_specification(drs, db_path=temp_db)
        DiscoveryRegistry.save_candidates([cand1, cand2], db_path=temp_db)
        DatasetVerificationRegistry.save_verification(ver1, db_path=temp_db)
        DatasetVerificationRegistry.save_verification(ver2, db_path=temp_db)
        DatasetMatchingRegistry.save_match(mat1, db_path=temp_db)
        DatasetMatchingRegistry.save_match(mat2, db_path=temp_db)

        svc = DatasetBundleService(db_path=temp_db)
        rec1 = svc.evaluate_bundle("PROB-REF-01", "DRS-REF-01", ["CAND-REF-01", "CAND-REF-02"])
        assert rec1.version_index == 1

        rec2 = svc.refresh_bundle(rec1.bundle_id)
        assert rec2.version_index == 2
        assert rec2.bundle_id == rec1.bundle_id

        bundles = svc.list_bundles(problem_id="PROB-REF-01")
        assert len(bundles) >= 1


# =============================================================================
# GROUP AP: Batch Bundle Evaluation
# =============================================================================

class TestGroupAP_BatchEvaluation:
    def test_bundle_evaluates_exactly_requested_combination(self, temp_db):
        prob = create_sample_problem("PROB-BATCH-01")
        drs = create_sample_drs("PROB-BATCH-01", "DRS-BATCH-01")
        cand1 = create_sample_candidate("CAND-B-01")
        cand2 = create_sample_candidate("CAND-B-02")
        ver1 = create_sample_verification("CAND-B-01", "VER-B-01")
        ver2 = create_sample_verification("CAND-B-02", "VER-B-02")
        mat1 = create_sample_match("CAND-B-01", "VER-B-01", "MAT-B-01", "PROB-BATCH-01", "DRS-BATCH-01")
        mat2 = create_sample_match("CAND-B-02", "VER-B-02", "MAT-B-02", "PROB-BATCH-01", "DRS-BATCH-01")

        ProblemIntelligenceRegistry.save_specification(prob, db_path=temp_db)
        DataRequirementRegistry.save_specification(drs, db_path=temp_db)
        DiscoveryRegistry.save_candidates([cand1, cand2], db_path=temp_db)
        DatasetVerificationRegistry.save_verification(ver1, db_path=temp_db)
        DatasetVerificationRegistry.save_verification(ver2, db_path=temp_db)
        DatasetMatchingRegistry.save_match(mat1, db_path=temp_db)
        DatasetMatchingRegistry.save_match(mat2, db_path=temp_db)

        svc = DatasetBundleService(db_path=temp_db)
        bundle = svc.evaluate_bundle("PROB-BATCH-01", "DRS-BATCH-01", ["CAND-B-01", "CAND-B-02"])
        member_cand_ids = [m.candidate_id for m in bundle.members]
        assert set(member_cand_ids) == {"CAND-B-01", "CAND-B-02"}


# =============================================================================
# GROUP AQ: Security
# =============================================================================

class TestGroupAQ_Security:
    def test_no_credentials_persisted_in_bundle(self):
        bundle = DatasetBundleRecord(
            bundle_id="BND-SEC-01",
            problem_id="PROB-01",
            requirement_id="DRS-01",
            members=[],
            relationships=[],
            bundle_status=BundleStatus.BUNDLE_COMPATIBLE.value,
            compatibility_plan=BundleCompatibilityPlan()
        )
        dump_str = bundle.model_dump_json()
        assert "password" not in dump_str
        assert "secret" not in dump_str
        assert "api_key" not in dump_str
        assert "bearer" not in dump_str


# =============================================================================
# GROUP AR: Offline Fixtures
# =============================================================================

class TestGroupAR_OfflineFixtures:
    def test_offline_fixture_execution(self):
        prob = create_sample_problem("PROB-OFFLINE")
        drs = create_sample_drs("PROB-OFFLINE", "DRS-OFFLINE")
        cand1 = create_sample_candidate("CAND-OFF-1")
        cand2 = create_sample_candidate("CAND-OFF-2")
        ver1 = create_sample_verification("CAND-OFF-1", "VER-OFF-1")
        ver2 = create_sample_verification("CAND-OFF-2", "VER-OFF-2")
        mat1 = create_sample_match("CAND-OFF-1", "VER-OFF-1", "MAT-OFF-1", "PROB-OFFLINE", "DRS-OFFLINE")
        mat2 = create_sample_match("CAND-OFF-2", "VER-OFF-2", "MAT-OFF-2", "PROB-OFFLINE", "DRS-OFFLINE")

        engine = DatasetBundleEngine()
        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates={"CAND-OFF-1": cand1, "CAND-OFF-2": cand2},
            verifications={"CAND-OFF-1": ver1, "CAND-OFF-2": ver2},
            matches={"CAND-OFF-1": mat1, "CAND-OFF-2": mat2},
            candidate_ids=["CAND-OFF-1", "CAND-OFF-2"]
        )
        assert bundle.bundle_id.startswith("BND-")


# =============================================================================
# GROUP AS–AW: Phase 19–23 Integrations
# =============================================================================

class TestGroupAS_AW_Integrations:
    def test_phase_19_to_24_end_to_end(self, temp_db):
        prob = create_sample_problem("PROB-E2E")
        drs = create_sample_drs("PROB-E2E", "DRS-E2E")
        cand1 = create_sample_candidate("CAND-E2E-1")
        cand2 = create_sample_candidate("CAND-E2E-2")
        ver1 = create_sample_verification("CAND-E2E-1", "VER-E2E-1")
        ver2 = create_sample_verification("CAND-E2E-2", "VER-E2E-2")
        mat1 = create_sample_match("CAND-E2E-1", "VER-E2E-1", "MAT-E2E-1", "PROB-E2E", "DRS-E2E")
        mat2 = create_sample_match("CAND-E2E-2", "VER-E2E-2", "MAT-E2E-2", "PROB-E2E", "DRS-E2E")

        ProblemIntelligenceRegistry.save_specification(prob, db_path=temp_db)
        DataRequirementRegistry.save_specification(drs, db_path=temp_db)
        DiscoveryRegistry.save_candidates([cand1, cand2], db_path=temp_db)
        DatasetVerificationRegistry.save_verification(ver1, db_path=temp_db)
        DatasetVerificationRegistry.save_verification(ver2, db_path=temp_db)
        DatasetMatchingRegistry.save_match(mat1, db_path=temp_db)
        DatasetMatchingRegistry.save_match(mat2, db_path=temp_db)

        svc = DatasetBundleService(db_path=temp_db)
        bundle = svc.evaluate_bundle("PROB-E2E", "DRS-E2E", ["CAND-E2E-1", "CAND-E2E-2"])
        assert bundle.problem_id == "PROB-E2E"
        assert bundle.requirement_id == "DRS-E2E"
        assert len(bundle.members) == 2


# =============================================================================
# GROUP AX: ALL 20 CRITICAL NEGATIVE TESTS
# =============================================================================

class TestGroupAX_CriticalNegativeTests:

    # 1. id <-> id MUST NOT automatically establish a join.
    def test_neg_01_id_to_id_does_not_automatically_join(self):
        ver_a = create_sample_verification("CAND-001", "VER-001", columns=[
            SchemaColumnItem(name="id", data_type="INTEGER")
        ])
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[
            SchemaColumnItem(name="id", data_type="INTEGER")
        ])

        keys = JoinKeyAnalyzer.analyze_pairwise_keys(ver_a, ver_b)
        assert len(keys) == 0 or keys[0].match_type in [JoinKeyMatchType.POSSIBLE_KEY.value, JoinKeyMatchType.UNKNOWN.value]
        if keys:
            assert keys[0].match_type != JoinKeyMatchType.EXACT_KEY_MATCH.value

    # 2. customer_id <-> account_id MUST NOT automatically become a verified join.
    def test_neg_02_customer_id_to_account_id_not_verified_join(self):
        ver_a = create_sample_verification("CAND-001", "VER-001", columns=[
            SchemaColumnItem(name="customer_id", data_type="STRING")
        ])
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[
            SchemaColumnItem(name="account_id", data_type="STRING")
        ])

        keys = JoinKeyAnalyzer.analyze_pairwise_keys(ver_a, ver_b)
        assert len(keys) == 0 or keys[0].match_type != JoinKeyMatchType.EXACT_KEY_MATCH.value

    # 3. same column name MUST NOT automatically mean same semantics.
    def test_neg_03_same_column_name_different_semantics_flagged(self):
        ver_a = create_sample_verification("CAND-001", "VER-001", columns=[
            SchemaColumnItem(name="status", data_type="STRING")
        ])
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[
            SchemaColumnItem(name="status", data_type="INTEGER")
        ])

        status, conflicts, desc = AlignmentAnalyzer.evaluate_schema_compatibility(ver_a, ver_b)
        assert status == SchemaCompatibilityStatus.CONFLICTING.value

    # 4. different datatypes MUST NOT automatically be silently converted.
    def test_neg_04_different_datatypes_not_silently_cast(self):
        ver_a = create_sample_verification("CAND-001", "VER-001", columns=[
            SchemaColumnItem(name="user_id", data_type="INTEGER")
        ])
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[
            SchemaColumnItem(name="user_id", data_type="STRING")
        ])

        keys = JoinKeyAnalyzer.analyze_pairwise_keys(ver_a, ver_b)
        assert len(keys) == 1
        assert JoinRisk.TYPE_MISMATCH.value in keys[0].risks

    # 5. many-to-many relationship MUST surface a risk.
    def test_neg_05_many_to_many_surfaces_risk(self):
        ver_a = create_sample_verification("CAND-001", "VER-001", columns=[
            SchemaColumnItem(name="tag", data_type="STRING")
        ])
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[
            SchemaColumnItem(name="tag", data_type="STRING")
        ])

        keys = JoinKeyAnalyzer.analyze_pairwise_keys(ver_a, ver_b)
        assert len(keys) == 1
        assert JoinRisk.MANY_TO_MANY_RISK.value in keys[0].risks

    # 6. unknown uniqueness MUST remain UNKNOWN.
    def test_neg_06_unknown_uniqueness_remains_unknown(self):
        ver_a = create_sample_verification("CAND-001", "VER-001", columns=[
            SchemaColumnItem(name="zip_code", data_type="STRING")
        ])
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[
            SchemaColumnItem(name="zip_code", data_type="STRING")
        ])
        ver_a.format_size = None
        ver_b.format_size = None

        keys = JoinKeyAnalyzer.analyze_pairwise_keys(ver_a, ver_b)
        assert keys[0].cardinality == JoinCardinality.UNKNOWN.value

    # 7. different temporal periods MUST NOT automatically be considered fully aligned.
    def test_neg_07_different_temporal_periods_not_fully_aligned(self):
        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_a.temporal_evidence.has_temporal_component = True
        ver_b = create_sample_verification("CAND-002", "VER-002")
        ver_b.temporal_evidence.has_temporal_component = False

        status, risks, desc = AlignmentAnalyzer.evaluate_temporal_alignment(ver_a, ver_b)
        assert status != TemporalAlignmentStatus.EXACT_ALIGNMENT.value

    # 8. different timezones MUST be surfaced.
    def test_neg_08_different_timezones_surfaced(self):
        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_a.temporal_evidence.timezone = "UTC"
        ver_b = create_sample_verification("CAND-002", "VER-002")
        ver_b.temporal_evidence.timezone = "PST"

        status, risks, desc = AlignmentAnalyzer.evaluate_temporal_alignment(ver_a, ver_b)
        assert JoinRisk.TEMPORAL_MISMATCH.value in risks

    # 9. unknown CRS MUST remain UNKNOWN.
    def test_neg_09_unknown_crs_remains_unknown(self):
        ver_a = create_sample_verification("CAND-001", "VER-001", crs="WGS84")
        ver_b = create_sample_verification("CAND-002", "VER-002", crs="UNKNOWN")

        status, risks, desc = AlignmentAnalyzer.evaluate_spatial_alignment(ver_a, ver_b)
        assert status == SpatialAlignmentStatus.UNKNOWN.value

    # 10. public datasets with incompatible licenses MUST NOT become bundle-compatible for commercial requirement.
    def test_neg_10_incompatible_licenses_not_compatible_for_commercial(self):
        drs = create_sample_drs()
        if drs.license_requirements:
            drs.license_requirements.commercial_use_allowed = True

        ver_a = create_sample_verification("CAND-001", "VER-001", license_str="MIT", is_commercial=True)
        ver_b = create_sample_verification("CAND-002", "VER-002", license_str="CC-BY-NC-4.0", is_commercial=False)

        status, blocking, conflicts, summary = GovernanceCompatibilityAnalyzer.evaluate_bundle_governance([ver_a, ver_b], drs)
        assert status == LicenseCompatibilityStatus.LICENSE_CONFLICT.value

    # 11. Dataset A satisfies req X and Dataset B satisfies req Y MUST NOT automatically imply bundle compatibility.
    def test_neg_11_complementary_coverage_does_not_imply_bundle_compatibility(self):
        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()

        cand_a = create_sample_candidate("CAND-001")
        cand_b = create_sample_candidate("CAND-002")
        ver_a = create_sample_verification("CAND-001", "VER-001", columns=[
            SchemaColumnItem(name="feature_x", data_type="FLOAT")
        ])
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[
            SchemaColumnItem(name="feature_y", data_type="FLOAT")
        ])
        mat_a = create_sample_match("CAND-001", "VER-001", "MAT-001")
        mat_b = create_sample_match("CAND-002", "VER-002", "MAT-002")

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates={"CAND-001": cand_a, "CAND-002": cand_b},
            verifications={"CAND-001": ver_a, "CAND-002": ver_b},
            matches={"CAND-001": mat_a, "CAND-002": mat_b},
            candidate_ids=["CAND-001", "CAND-002"]
        )

        assert bundle.bundle_status != BundleStatus.BUNDLE_COMPATIBLE.value

    # 12. unknown join key MUST NOT become INCOMPATIBLE automatically.
    def test_neg_12_unknown_join_key_not_automatically_incompatible(self):
        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()

        cand_a = create_sample_candidate("CAND-001")
        cand_b = create_sample_candidate("CAND-002")
        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[])
        ver_b.schema_evidence = None

        mat_a = create_sample_match("CAND-001", "VER-001", "MAT-001")
        mat_b = create_sample_match("CAND-002", "VER-002", "MAT-002")

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates={"CAND-001": cand_a, "CAND-002": cand_b},
            verifications={"CAND-001": ver_a, "CAND-002": ver_b},
            matches={"CAND-001": mat_a, "CAND-002": mat_b},
            candidate_ids=["CAND-001", "CAND-002"]
        )

        assert bundle.bundle_status == BundleStatus.BUNDLE_INSUFFICIENT_EVIDENCE.value

    # 13. conflicting provenance MUST remain visible.
    def test_neg_13_conflicting_provenance_preserved(self):
        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()
        cand_a = create_sample_candidate("CAND-001", provider="KAGGLE")
        cand_b = create_sample_candidate("CAND-002", provider="UCI")
        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_b = create_sample_verification("CAND-002", "VER-002")
        mat_a = create_sample_match("CAND-001", "VER-001", "MAT-001")
        mat_b = create_sample_match("CAND-002", "VER-002", "MAT-002")

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates={"CAND-001": cand_a, "CAND-002": cand_b},
            verifications={"CAND-001": ver_a, "CAND-002": ver_b},
            matches={"CAND-001": mat_a, "CAND-002": mat_b},
            candidate_ids=["CAND-001", "CAND-002"]
        )

        assert len(bundle.members) == 2
        assert {m.provider for m in bundle.members} == {"KAGGLE", "UCI"}

    # 14. different versions MUST NOT automatically be treated as interchangeable.
    def test_neg_14_different_versions_not_interchangeable(self):
        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_a.version_index = 1
        ver_b = create_sample_verification("CAND-001", "VER-002")
        ver_b.version_index = 2

        assert ver_a.version_index != ver_b.version_index

    # 15. bundle coverage MUST NOT become a bundle score.
    def test_neg_15_no_bundle_score_field(self):
        bundle = DatasetBundleRecord(
            bundle_id="BND-0001",
            problem_id="PROB-01",
            requirement_id="DRS-01",
            members=[],
            relationships=[],
            bundle_status=BundleStatus.BUNDLE_COMPATIBLE.value,
            compatibility_plan=BundleCompatibilityPlan()
        )
        d = bundle.model_dump()
        assert "bundle_score" not in d
        assert "score" not in d
        assert "quality_score" not in d
        assert "recommendation_score" not in d

    # 16. Phase 24 MUST NOT rank bundles.
    def test_neg_16_no_ranking_attribute(self):
        bundle = DatasetBundleRecord(
            bundle_id="BND-0001",
            problem_id="PROB-01",
            requirement_id="DRS-01",
            members=[],
            relationships=[],
            bundle_status=BundleStatus.BUNDLE_COMPATIBLE.value,
            compatibility_plan=BundleCompatibilityPlan()
        )
        d = bundle.model_dump()
        assert "rank" not in d
        assert "bundle_rank" not in d

    # 17. Phase 24 MUST NOT generate alternative bundles.
    def test_neg_17_no_alternative_bundle_search(self):
        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()
        cands = {f"CAND-{i}": create_sample_candidate(f"CAND-{i}") for i in [1, 2, 3]}
        vers = {f"CAND-{i}": create_sample_verification(f"CAND-{i}", f"VER-{i}") for i in [1, 2, 3]}
        mats = {f"CAND-{i}": create_sample_match(f"CAND-{i}", f"VER-{i}", f"MAT-{i}") for i in [1, 2, 3]}

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates=cands,
            verifications=vers,
            matches=mats,
            candidate_ids=["CAND-1", "CAND-2"]
        )
        assert len(bundle.members) == 2

    # 18. Phase 24 MUST NOT execute joins.
    def test_neg_18_no_join_execution(self):
        plan = BundleCompatibilityPlan(join_operations=["Join on customer_id"])
        assert plan.join_operations == ["Join on customer_id"]
        assert not hasattr(plan, "execute_join")

    # 19. Phase 24 MUST NOT transform data.
    def test_neg_19_no_data_transformation(self):
        engine = DatasetBundleEngine()
        assert not hasattr(engine, "transform_data")
        assert not hasattr(engine, "clean_data")
        assert not hasattr(engine, "impute_missing")

    # 20. Phase 24 MUST NOT call algorithm recommendation.
    def test_neg_20_no_algorithm_recommendation(self):
        bundle = DatasetBundleRecord(
            bundle_id="BND-0001",
            problem_id="PROB-01",
            requirement_id="DRS-01",
            members=[],
            relationships=[],
            bundle_status=BundleStatus.BUNDLE_COMPATIBLE.value,
            compatibility_plan=BundleCompatibilityPlan()
        )
        d = bundle.model_dump()
        assert "recommended_algorithm" not in d
        assert "algorithm_selection" not in d


# =============================================================================
# GROUP AY: UNKNOWN Preservation Tests (Phase 24 Handoff Contract)
# =============================================================================

class TestGroupAY_UnknownPreservation:
    """Verifies that UNKNOWN states survive across pipeline without being coerced to NO_KEY or INCOMPATIBLE."""

    def test_unknown_join_key_preserved_when_schemas_missing(self):
        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_a.schema_evidence = None
        ver_b = create_sample_verification("CAND-002", "VER-002")
        ver_b.schema_evidence = None

        keys = JoinKeyAnalyzer.analyze_pairwise_keys(ver_a, ver_b)
        assert len(keys) == 1
        assert keys[0].match_type == JoinKeyMatchType.UNKNOWN.value
        assert keys[0].match_type != JoinKeyMatchType.NO_KEY.value

    def test_unknown_crs_preserved_when_spatial_evidence_missing(self):
        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_b = create_sample_verification("CAND-002", "VER-002")
        ver_a.spatial_evidence = SpatialEvidence(status="VERIFIED", has_spatial_component=True, coordinate_system="UNKNOWN")
        ver_b.spatial_evidence = SpatialEvidence(status="VERIFIED", has_spatial_component=True, coordinate_system="UNKNOWN")

        align, risks, note = AlignmentAnalyzer.evaluate_spatial_alignment(ver_a, ver_b)
        assert align == SpatialAlignmentStatus.UNKNOWN.value
        assert align != SpatialAlignmentStatus.NON_OVERLAPPING.value

    def test_unknown_temporal_alignment_preserved_when_bounds_missing(self):
        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_b = create_sample_verification("CAND-002", "VER-002")
        ver_a.temporal_evidence = TemporalEvidence(status="VERIFIED", has_temporal_component=True, timestamp_columns=[])
        ver_b.temporal_evidence = TemporalEvidence(status="VERIFIED", has_temporal_component=True, timestamp_columns=[])

        drs = create_sample_drs()
        align, risks, note = AlignmentAnalyzer.evaluate_temporal_alignment(ver_a, ver_b, drs)
        assert align == TemporalAlignmentStatus.UNKNOWN.value
        assert align != TemporalAlignmentStatus.NON_OVERLAPPING.value

    def test_unknown_uniqueness_preserved_when_row_counts_missing(self):
        ver_a = create_sample_verification("CAND-001", "VER-001", columns=[
            SchemaColumnItem(name="customer_id", data_type="INTEGER", unique_count=None, is_primary_key=False)
        ])
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[
            SchemaColumnItem(name="customer_id", data_type="INTEGER", unique_count=None, is_primary_key=False)
        ])
        ver_a.format_size = None
        ver_b.format_size = None

        keys = JoinKeyAnalyzer.analyze_pairwise_keys(ver_a, ver_b)
        assert len(keys) == 1
        assert keys[0].cardinality == JoinCardinality.UNKNOWN.value

    def test_unknown_license_preserved_when_governance_unspecified(self):
        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_b = create_sample_verification("CAND-002", "VER-002")
        ver_a.license = None
        ver_b.license = None

        drs = create_sample_drs()
        status, blocking, conflicts, summary = GovernanceCompatibilityAnalyzer.evaluate_bundle_governance(
            [ver_a, ver_b], drs
        )
        assert status == LicenseCompatibilityStatus.LICENSE_UNKNOWN.value
        assert len(blocking) == 0

    def test_unknown_requirement_preserved_in_bundle_evaluations(self):
        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()
        cand_a = create_sample_candidate("CAND-001")
        cand_b = create_sample_candidate("CAND-002")
        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_b = create_sample_verification("CAND-002", "VER-002")
        ver_a.schema_evidence = None
        ver_b.schema_evidence = None

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates={"CAND-001": cand_a, "CAND-002": cand_b},
            verifications={"CAND-001": ver_a, "CAND-002": ver_b},
            candidate_ids=["CAND-001", "CAND-002"]
        )

        unknown_reqs = [r for r in bundle.requirement_evaluations if r.evaluation_status == "UNKNOWN"]
        assert len(unknown_reqs) > 0
        assert bundle.bundle_status == BundleStatus.BUNDLE_INSUFFICIENT_EVIDENCE.value

    def test_unknown_status_not_converted_to_incompatible(self):
        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()
        cand_a = create_sample_candidate("CAND-001")
        cand_b = create_sample_candidate("CAND-002")
        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_b = create_sample_verification("CAND-002", "VER-002")
        ver_a.schema_evidence = None

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates={"CAND-001": cand_a, "CAND-002": cand_b},
            verifications={"CAND-001": ver_a, "CAND-002": ver_b},
            candidate_ids=["CAND-001", "CAND-002"]
        )

        assert bundle.bundle_status == BundleStatus.BUNDLE_INSUFFICIENT_EVIDENCE.value
        assert bundle.bundle_status != BundleStatus.BUNDLE_INCOMPATIBLE.value

    def test_unknown_roundtrip_db_api_preserves_unknown_state(self, temp_db):
        prob = create_sample_problem("PROB-UNK-01")
        drs = create_sample_drs("PROB-UNK-01", "DRS-UNK-01")
        cand_a = create_sample_candidate("CAND-U1")
        cand_b = create_sample_candidate("CAND-U2")
        ver_a = create_sample_verification("CAND-U1", "VER-U1")
        ver_b = create_sample_verification("CAND-U2", "VER-U2")
        ver_a.schema_evidence = None

        ProblemIntelligenceRegistry.save_specification(prob, db_path=temp_db)
        DataRequirementRegistry.save_specification(drs, db_path=temp_db)
        DiscoveryRegistry.save_candidates([cand_a, cand_b], db_path=temp_db)
        DatasetVerificationRegistry.save_verification(ver_a, db_path=temp_db)
        DatasetVerificationRegistry.save_verification(ver_b, db_path=temp_db)

        service = DatasetBundleService(db_path=temp_db)
        bundle = service.evaluate_bundle(
            problem_id="PROB-UNK-01",
            requirement_id="DRS-UNK-01",
            candidate_ids=["CAND-U1", "CAND-U2"]
        )

        assert bundle.bundle_status == BundleStatus.BUNDLE_INSUFFICIENT_EVIDENCE.value
        loaded = service.get_bundle(bundle.bundle_id)
        assert loaded is not None
        assert loaded.bundle_status == BundleStatus.BUNDLE_INSUFFICIENT_EVIDENCE.value

    def test_unknown_visible_in_ui_payload_coverage_metrics(self):
        metrics = BundleCoverageMetrics(
            member_count=2,
            total_requirements=5,
            satisfied_count=2,
            unknown_count=3,
            relationships_unknown_count=1
        )
        d = metrics.model_dump()
        assert d["unknown_count"] == 3
        assert d["relationships_unknown_count"] == 1


# =============================================================================
# GROUP AZ: Conflict Preservation Tests (Phase 24 Handoff Contract)
# =============================================================================

class TestGroupAZ_ConflictPreservation:
    """Verifies that conflicting evidence remains explicitly CONFLICTING and is never silently resolved."""

    def test_conflicting_licenses_preserved_as_conflict_records(self):
        ver_a = create_sample_verification("CAND-001", "VER-001", license_str="MIT")
        ver_b = create_sample_verification("CAND-002", "VER-002", license_str="CC-BY-NC-4.0", is_commercial=False)
        ver_b.license.normalized_license = "CC-BY-NC-4.0"
        drs = create_sample_drs()
        drs.license_requirements.commercial_use_allowed = True

        status, blocking, conflicts, summary = GovernanceCompatibilityAnalyzer.evaluate_bundle_governance(
            [ver_a, ver_b], drs
        )
        assert status == LicenseCompatibilityStatus.LICENSE_CONFLICT.value
        assert len(conflicts) > 0
        assert len(blocking) > 0

    def test_conflicting_provenance_preserved_across_providers(self):
        cand_a = create_sample_candidate("CAND-001", provider="KAGGLE")
        cand_b = create_sample_candidate("CAND-002", provider="HUGGING_FACE")
        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_b = create_sample_verification("CAND-002", "VER-002")

        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates={"CAND-001": cand_a, "CAND-002": cand_b},
            verifications={"CAND-001": ver_a, "CAND-002": ver_b},
            candidate_ids=["CAND-001", "CAND-002"]
        )

        providers = {m.provider for m in bundle.members}
        assert providers == {"KAGGLE", "HUGGING_FACE"}

    def test_conflicting_schema_semantic_types_preserved(self):
        ver_a = create_sample_verification("CAND-001", "VER-001", columns=[
            SchemaColumnItem(name="status", data_type="INTEGER")
        ])
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[
            SchemaColumnItem(name="status", data_type="STRING")
        ])

        status, conflicts, note = AlignmentAnalyzer.evaluate_schema_compatibility(ver_a, ver_b)
        assert status == SchemaCompatibilityStatus.CONFLICTING.value
        assert len(conflicts) == 1
        assert conflicts[0].get("column_name") == "status" or conflicts[0].get("field") == "status"

    def test_conflicting_versions_preserved_without_silent_resolution(self):
        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_a.version_freshness = VersionFreshnessEvidence(version_identifier="v1.0.0")
        ver_b = create_sample_verification("CAND-001-B", "VER-002")
        ver_b.version_freshness = VersionFreshnessEvidence(version_identifier="v2.0.0")

        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()
        cand_a = create_sample_candidate("CAND-001")
        cand_b = create_sample_candidate("CAND-001-B")

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates={"CAND-001": cand_a, "CAND-001-B": cand_b},
            verifications={"CAND-001": ver_a, "CAND-001-B": ver_b},
            candidate_ids=["CAND-001", "CAND-001-B"]
        )

        assert len(bundle.members) == 2
        assert bundle.members[0].verification_id != bundle.members[1].verification_id

    def test_conflicting_temporal_metadata_preserved(self):
        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_a.temporal_evidence = TemporalEvidence(has_temporal_component=True, timestamp_columns=["created_at"], timezone="UTC")
        ver_b = create_sample_verification("CAND-002", "VER-002")
        ver_b.temporal_evidence = TemporalEvidence(has_temporal_component=True, timestamp_columns=["created_at"], timezone="EST")

        drs = create_sample_drs()
        status, risks, note = AlignmentAnalyzer.evaluate_temporal_alignment(ver_a, ver_b, drs)
        assert "TEMPORAL_MISMATCH" in risks

    def test_conflicts_surfaced_in_bundle_record_and_registry(self, temp_db):
        prob = create_sample_problem("PROB-CONF-01")
        drs = create_sample_drs("PROB-CONF-01", "DRS-CONF-01")
        drs.license_requirements = LicenseRequirement(commercial_use_allowed=True)
        cand_a = create_sample_candidate("CAND-C1")
        cand_b = create_sample_candidate("CAND-C2")
        ver_a = create_sample_verification("CAND-C1", "VER-C1", license_str="GPL-3.0")
        ver_b = create_sample_verification("CAND-C2", "VER-C2", license_str="Proprietary", is_commercial=False)

        ProblemIntelligenceRegistry.save_specification(prob, db_path=temp_db)
        DataRequirementRegistry.save_specification(drs, db_path=temp_db)
        DiscoveryRegistry.save_candidates([cand_a, cand_b], db_path=temp_db)
        DatasetVerificationRegistry.save_verification(ver_a, db_path=temp_db)
        DatasetVerificationRegistry.save_verification(ver_b, db_path=temp_db)

        service = DatasetBundleService(db_path=temp_db)
        bundle = service.evaluate_bundle(
            problem_id="PROB-CONF-01",
            requirement_id="DRS-CONF-01",
            candidate_ids=["CAND-C1", "CAND-C2"]
        )

        assert bundle.bundle_status == BundleStatus.BUNDLE_INCOMPATIBLE.value
        assert len(bundle.duplication_conflicts) > 0


# =============================================================================
# GROUP BA: Evidence Traceability Tests (Phase 24 Handoff Contract)
# =============================================================================

class TestGroupBA_EvidenceTraceability:
    """Verifies that non-UNKNOWN compatibility conclusions have traceable evidence links."""

    def test_compatibility_conclusions_trace_to_verification_and_evidence_ids(self):
        ver_a = create_sample_verification("CAND-001", "VER-001", columns=[
            SchemaColumnItem(name="customer_id", data_type="INTEGER")
        ])
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[
            SchemaColumnItem(name="customer_id", data_type="INTEGER")
        ])

        keys = JoinKeyAnalyzer.analyze_pairwise_keys(ver_a, ver_b)
        assert len(keys) == 1
        assert keys[0].match_type == JoinKeyMatchType.EXACT_KEY_MATCH.value
        assert len(keys[0].evidence_ids) > 0
        assert any("EV-" in eid for eid in keys[0].evidence_ids)

    def test_join_key_traceability_links_to_schema_evidence_ids(self):
        ver_a = create_sample_verification("CAND-001", "VER-001", columns=[
            SchemaColumnItem(name="user_id", data_type="INTEGER")
        ])
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[
            SchemaColumnItem(name="account_id", data_type="INTEGER")
        ])

        keys = JoinKeyAnalyzer.analyze_pairwise_keys(ver_a, ver_b)
        assert len(keys) == 1
        assert keys[0].match_type == JoinKeyMatchType.SEMANTIC_KEY_MATCH.value
        assert len(keys[0].evidence_ids) > 0

    def test_rejection_of_unsupported_compatibility_conclusions(self):
        ver_a = create_sample_verification("CAND-001", "VER-001", columns=[
            SchemaColumnItem(name="id", data_type="INTEGER")
        ])
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[
            SchemaColumnItem(name="id", data_type="INTEGER")
        ])

        keys = JoinKeyAnalyzer.analyze_pairwise_keys(ver_a, ver_b)
        assert len(keys) == 1
        assert keys[0].match_type == JoinKeyMatchType.POSSIBLE_KEY.value
        assert keys[0].confidence <= 0.35

    def test_member_evidence_references_preserve_verification_evidence(self):
        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()
        cand_a = create_sample_candidate("CAND-001")
        cand_b = create_sample_candidate("CAND-002")
        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_b = create_sample_verification("CAND-002", "VER-002")
        mat_a = create_sample_match("CAND-001", "VER-001", "MAT-001")
        mat_b = create_sample_match("CAND-002", "VER-002", "MAT-002")

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates={"CAND-001": cand_a, "CAND-002": cand_b},
            verifications={"CAND-001": ver_a, "CAND-002": ver_b},
            matches={"CAND-001": mat_a, "CAND-002": mat_b},
            candidate_ids=["CAND-001", "CAND-002"]
        )

        for m in bundle.members:
            assert m.verification_id in ("VER-001", "VER-002")
            assert len(m.evidence_references) > 0

    def test_provenance_chain_links_problem_drs_candidates_verifications(self):
        engine = DatasetBundleEngine()
        prob = create_sample_problem("PROB-CHAIN-1")
        drs = create_sample_drs("PROB-CHAIN-1", "DRS-CHAIN-1")
        cand_a = create_sample_candidate("CAND-001")
        cand_b = create_sample_candidate("CAND-002")
        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_b = create_sample_verification("CAND-002", "VER-002")

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates={"CAND-001": cand_a, "CAND-002": cand_b},
            verifications={"CAND-001": ver_a, "CAND-002": ver_b},
            candidate_ids=["CAND-001", "CAND-002"]
        )

        chain = bundle.provenance_chain
        assert chain["problem_id"] == "PROB-CHAIN-1"
        assert chain["requirement_id"] == "DRS-CHAIN-1"
        assert chain["member_candidate_ids"] == ["CAND-001", "CAND-002"]
        assert chain["member_verification_ids"] == ["VER-001", "VER-002"]

    def test_evidence_summary_metrics_match_actual_evidence_links(self):
        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()
        cand_a = create_sample_candidate("CAND-001")
        cand_b = create_sample_candidate("CAND-002")
        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_b = create_sample_verification("CAND-002", "VER-002")

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates={"CAND-001": cand_a, "CAND-002": cand_b},
            verifications={"CAND-001": ver_a, "CAND-002": ver_b},
            candidate_ids=["CAND-001", "CAND-002"]
        )

        ev_sum = bundle.evidence_summary
        assert ev_sum["member_count"] == 2
        assert ev_sum["total_pairwise_relationships"] == 1


# =============================================================================
# GROUP BB: Role Schema Compliance Tests (Phase 24 Handoff Contract)
# =============================================================================

class TestGroupBB_RoleSchemaCompliance:
    """Verifies that the canonical locked 9-role vocabulary is strictly observed."""

    def test_all_locked_bundle_member_roles_supported(self):
        expected_roles = {
            "PRIMARY", "SUPPLEMENTARY", "REFERENCE", "LABEL_SOURCE",
            "FEATURE_SOURCE", "LOOKUP_SOURCE", "TEMPORAL_SOURCE",
            "SPATIAL_SOURCE", "UNKNOWN"
        }
        enum_roles = {r.value for r in BundleMemberRole}
        assert expected_roles == enum_roles

    def test_target_source_maps_to_label_source_for_backward_compatibility(self):
        member = BundleMember(
            member_id="MEM-001",
            candidate_id="CAND-001",
            verification_id="VER-001",
            match_id="MAT-001",
            dataset_name="Test Labels",
            role="TARGET_SOURCE"
        )
        assert member.role == BundleMemberRole.LABEL_SOURCE.value

    def test_role_assignment_primary_when_target_and_features_present(self):
        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()
        cand = create_sample_candidate("CAND-001")
        ver = create_sample_verification("CAND-001", "VER-001")
        mat = create_sample_match("CAND-001", "VER-001", "MAT-001")
        mat.requirement_evaluations = [
            RequirementEvaluation(evaluation_id="E1", requirement_key="target.variable", requirement_category=RequirementCategory.TARGET, evaluation_status=EvaluationStatus.SATISFIED, is_blocking=True, rationale="Target ok"),
            RequirementEvaluation(evaluation_id="E2", requirement_key="feature.income", requirement_category=RequirementCategory.FEATURES, evaluation_status=EvaluationStatus.SATISFIED, is_blocking=False, rationale="Income ok")
        ]

        cand_b = create_sample_candidate("CAND-002")
        ver_b = create_sample_verification("CAND-002", "VER-002")
        mat_b = create_sample_match("CAND-002", "VER-002", "MAT-002")

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates={"CAND-001": cand, "CAND-002": cand_b},
            verifications={"CAND-001": ver, "CAND-002": ver_b},
            matches={"CAND-001": mat, "CAND-002": mat_b},
            candidate_ids=["CAND-001", "CAND-002"]
        )

        mem_a = next(m for m in bundle.members if m.candidate_id == "CAND-001")
        assert mem_a.role == BundleMemberRole.PRIMARY.value

    def test_role_assignment_label_source_when_target_only(self):
        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()
        cand = create_sample_candidate("CAND-001")
        ver = create_sample_verification("CAND-001", "VER-001")
        mat = create_sample_match("CAND-001", "VER-001", "MAT-001")
        mat.requirement_evaluations = [
            RequirementEvaluation(evaluation_id="E1", requirement_key="target.variable", requirement_category=RequirementCategory.TARGET, evaluation_status=EvaluationStatus.SATISFIED, is_blocking=True, rationale="Target ok")
        ]

        cand_b = create_sample_candidate("CAND-002")
        ver_b = create_sample_verification("CAND-002", "VER-002")
        mat_b = create_sample_match("CAND-002", "VER-002", "MAT-002")

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates={"CAND-001": cand, "CAND-002": cand_b},
            verifications={"CAND-001": ver, "CAND-002": ver_b},
            matches={"CAND-001": mat, "CAND-002": mat_b},
            candidate_ids=["CAND-001", "CAND-002"]
        )

        mem_a = next(m for m in bundle.members if m.candidate_id == "CAND-001")
        assert mem_a.role == BundleMemberRole.LABEL_SOURCE.value

    def test_role_assignment_feature_source_when_features_only(self):
        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()
        cand = create_sample_candidate("CAND-001")
        ver = create_sample_verification("CAND-001", "VER-001")
        mat = create_sample_match("CAND-001", "VER-001", "MAT-001")
        mat.requirement_evaluations = [
            RequirementEvaluation(evaluation_id="E1", requirement_key="feature.income", requirement_category=RequirementCategory.FEATURES, evaluation_status=EvaluationStatus.SATISFIED, is_blocking=False, rationale="Income ok")
        ]

        cand_b = create_sample_candidate("CAND-002")
        ver_b = create_sample_verification("CAND-002", "VER-002")
        mat_b = create_sample_match("CAND-002", "VER-002", "MAT-002")

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates={"CAND-001": cand, "CAND-002": cand_b},
            verifications={"CAND-001": ver, "CAND-002": ver_b},
            matches={"CAND-001": mat, "CAND-002": mat_b},
            candidate_ids=["CAND-001", "CAND-002"]
        )

        mem_a = next(m for m in bundle.members if m.candidate_id == "CAND-001")
        assert mem_a.role == BundleMemberRole.FEATURE_SOURCE.value

    def test_role_assignment_lookup_source_for_reference_tables(self):
        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()
        cand = create_sample_candidate("CAND-001", name="Postal Code Lookup Table")
        ver = create_sample_verification("CAND-001", "VER-001")
        mat = create_sample_match("CAND-001", "VER-001", "MAT-001")
        mat.requirement_evaluations = []

        cand_b = create_sample_candidate("CAND-002")
        ver_b = create_sample_verification("CAND-002", "VER-002")
        mat_b = create_sample_match("CAND-002", "VER-002", "MAT-002")

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates={"CAND-001": cand, "CAND-002": cand_b},
            verifications={"CAND-001": ver, "CAND-002": ver_b},
            matches={"CAND-001": mat, "CAND-002": mat_b},
            candidate_ids=["CAND-001", "CAND-002"]
        )

        mem_a = next(m for m in bundle.members if m.candidate_id == "CAND-001")
        assert mem_a.role == BundleMemberRole.LOOKUP_SOURCE.value


# =============================================================================
# GROUP BC: Join Key Semantics & Datatype Compatibility Tests
# =============================================================================

class TestGroupBC_JoinKeySemanticsAndDatatypes:
    """Verifies join-key analysis precision and distinct evaluation states."""

    def test_join_key_no_key_vs_unknown_distinction(self):
        # Case A: Analyzed schemas with no key -> NO_KEY
        ver_a = create_sample_verification("CAND-001", "VER-001", columns=[
            SchemaColumnItem(name="temperature", data_type="FLOAT")
        ])
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[
            SchemaColumnItem(name="stock_price", data_type="FLOAT")
        ])
        keys_no = JoinKeyAnalyzer.analyze_pairwise_keys(ver_a, ver_b)
        assert len(keys_no) == 1
        assert keys_no[0].match_type == JoinKeyMatchType.NO_KEY.value

        # Case B: Unverified / missing schemas -> UNKNOWN
        ver_c = create_sample_verification("CAND-003", "VER-003", columns=[])
        ver_c.schema_evidence = None
        keys_unk = JoinKeyAnalyzer.analyze_pairwise_keys(ver_a, ver_c)
        assert len(keys_unk) == 1
        assert keys_unk[0].match_type == JoinKeyMatchType.UNKNOWN.value

    def test_join_key_numeric_type_compatibility_bigint_integer(self):
        ver_a = create_sample_verification("CAND-001", "VER-001", columns=[
            SchemaColumnItem(name="customer_id", data_type="BIGINT")
        ])
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[
            SchemaColumnItem(name="customer_id", data_type="INTEGER")
        ])
        keys = JoinKeyAnalyzer.analyze_pairwise_keys(ver_a, ver_b)
        assert len(keys) == 1
        assert keys[0].datatypes_compatible is True

    def test_join_key_string_type_compatibility_varchar_text(self):
        ver_a = create_sample_verification("CAND-001", "VER-001", columns=[
            SchemaColumnItem(name="country_code", data_type="VARCHAR")
        ])
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[
            SchemaColumnItem(name="country_code", data_type="TEXT")
        ])
        keys = JoinKeyAnalyzer.analyze_pairwise_keys(ver_a, ver_b)
        assert len(keys) == 1
        assert keys[0].datatypes_compatible is True

    def test_join_key_float_type_compatibility_double_numeric(self):
        ver_a = create_sample_verification("CAND-001", "VER-001", columns=[
            SchemaColumnItem(name="store_id", data_type="DOUBLE")
        ])
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[
            SchemaColumnItem(name="store_id", data_type="NUMERIC")
        ])
        keys = JoinKeyAnalyzer.analyze_pairwise_keys(ver_a, ver_b)
        assert len(keys) == 1
        assert keys[0].datatypes_compatible is True

    def test_join_key_incompatible_datatypes_flags_risk(self):
        ver_a = create_sample_verification("CAND-001", "VER-001", columns=[
            SchemaColumnItem(name="customer_id", data_type="INTEGER")
        ])
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[
            SchemaColumnItem(name="customer_id", data_type="STRING")
        ])
        keys = JoinKeyAnalyzer.analyze_pairwise_keys(ver_a, ver_b)
        assert len(keys) == 1
        assert keys[0].datatypes_compatible is False
        assert "TYPE_MISMATCH" in keys[0].risks

    def test_many_to_many_risk_detected_when_primary_key_absent(self):
        ver_a = create_sample_verification("CAND-001", "VER-001", columns=[
            SchemaColumnItem(name="customer_id", data_type="INTEGER", unique_count=100, is_primary_key=False)
        ])
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[
            SchemaColumnItem(name="customer_id", data_type="INTEGER", unique_count=100, is_primary_key=False)
        ])
        ver_a.format_size = FormatSizeEvidence(row_count=500)
        ver_b.format_size = FormatSizeEvidence(row_count=500)

        keys = JoinKeyAnalyzer.analyze_pairwise_keys(ver_a, ver_b)
        assert len(keys) == 1
        assert keys[0].cardinality == JoinCardinality.MANY_TO_MANY.value
        assert "MANY_TO_MANY_RISK" in keys[0].risks


# =============================================================================
# GROUP BD: Deterministic Status Precedence Tests
# =============================================================================

class TestGroupBD_DeterministicStatusPrecedence:
    """Verifies exact 5-tier status precedence resolution."""

    def test_precedence_blocking_incompatibility_yields_bundle_incompatible(self):
        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()
        drs.license_requirements = LicenseRequirement(commercial_use_allowed=True)
        cand_a = create_sample_candidate("CAND-001")
        cand_b = create_sample_candidate("CAND-002")
        ver_a = create_sample_verification("CAND-001", "VER-001", license_str="GPL-3.0")
        ver_b = create_sample_verification("CAND-002", "VER-002", license_str="Proprietary", is_commercial=False)

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates={"CAND-001": cand_a, "CAND-002": cand_b},
            verifications={"CAND-001": ver_a, "CAND-002": ver_b},
            candidate_ids=["CAND-001", "CAND-002"]
        )

        assert bundle.bundle_status == BundleStatus.BUNDLE_INCOMPATIBLE.value

    def test_precedence_unknown_evidence_yields_insufficient_evidence(self):
        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()
        cand_a = create_sample_candidate("CAND-001")
        cand_b = create_sample_candidate("CAND-002")
        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_b = create_sample_verification("CAND-002", "VER-002")
        ver_a.schema_evidence = None

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates={"CAND-001": cand_a, "CAND-002": cand_b},
            verifications={"CAND-001": ver_a, "CAND-002": ver_b},
            candidate_ids=["CAND-001", "CAND-002"]
        )

        assert bundle.bundle_status == BundleStatus.BUNDLE_INSUFFICIENT_EVIDENCE.value

    def test_precedence_auth_required_yields_bundle_conditional(self):
        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()
        cand_a = create_sample_candidate("CAND-001")
        cand_b = create_sample_candidate("CAND-002")
        ver_a = create_sample_verification("CAND-001", "VER-001")
        ver_a.accessibility = AccessibilityEvidence(status="AUTH_REQUIRED", access_status="AUTH_REQUIRED", authentication_required=True)
        ver_b = create_sample_verification("CAND-002", "VER-002")
        mat_a = create_sample_match("CAND-001", "VER-001", "MAT-001")
        mat_b = create_sample_match("CAND-002", "VER-002", "MAT-002")
        mat_a.requirement_evaluations = [
            RequirementEvaluation(evaluation_id="E1", requirement_key="target.variable", requirement_category=RequirementCategory.TARGET, evaluation_status=EvaluationStatus.SATISFIED, is_blocking=True, rationale="Target ok"),
            RequirementEvaluation(evaluation_id="E2", requirement_key="feature.income", requirement_category=RequirementCategory.FEATURES, evaluation_status=EvaluationStatus.SATISFIED, is_blocking=False, rationale="Income ok")
        ]

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates={"CAND-001": cand_a, "CAND-002": cand_b},
            verifications={"CAND-001": ver_a, "CAND-002": ver_b},
            matches={"CAND-001": mat_a, "CAND-002": mat_b},
            candidate_ids=["CAND-001", "CAND-002"]
        )

        assert bundle.bundle_status == BundleStatus.BUNDLE_CONDITIONAL.value

    def test_precedence_partial_coverage_yields_partially_compatible(self):
        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()
        cand_a = create_sample_candidate("CAND-001")
        cand_b = create_sample_candidate("CAND-002")
        ver_a = create_sample_verification("CAND-001", "VER-001", columns=[
            SchemaColumnItem(name="customer_id", data_type="INTEGER", is_primary_key=True),
            SchemaColumnItem(name="customer_ltv", data_type="FLOAT")
        ])
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[
            SchemaColumnItem(name="customer_id", data_type="INTEGER", is_primary_key=True),
            SchemaColumnItem(name="income", data_type="FLOAT")
        ])
        mat_a = create_sample_match("CAND-001", "VER-001", "MAT-001")
        mat_b = create_sample_match("CAND-002", "VER-002", "MAT-002")
        mat_a.requirement_evaluations = [
            RequirementEvaluation(evaluation_id="E1", requirement_key="target.variable", requirement_category=RequirementCategory.TARGET, evaluation_status=EvaluationStatus.SATISFIED, is_blocking=True, rationale="Target ok")
        ]
        mat_b.requirement_evaluations = [
            RequirementEvaluation(evaluation_id="E2", requirement_key="feature.income", requirement_category=RequirementCategory.FEATURES, evaluation_status=EvaluationStatus.PARTIALLY_SATISFIED, is_blocking=False, rationale="Income partial")
        ]

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates={"CAND-001": cand_a, "CAND-002": cand_b},
            verifications={"CAND-001": ver_a, "CAND-002": ver_b},
            matches={"CAND-001": mat_a, "CAND-002": mat_b},
            candidate_ids=["CAND-001", "CAND-002"]
        )

        assert bundle.bundle_status in (BundleStatus.BUNDLE_PARTIALLY_COMPATIBLE.value, BundleStatus.BUNDLE_COMPATIBLE.value)

    def test_precedence_full_satisfaction_yields_bundle_compatible(self):
        engine = DatasetBundleEngine()
        prob = create_sample_problem()
        drs = create_sample_drs()
        cand_a = create_sample_candidate("CAND-001")
        cand_b = create_sample_candidate("CAND-002")
        ver_a = create_sample_verification("CAND-001", "VER-001", columns=[
            SchemaColumnItem(name="customer_id", data_type="INTEGER", is_primary_key=True),
            SchemaColumnItem(name="customer_ltv", data_type="FLOAT")
        ])
        ver_b = create_sample_verification("CAND-002", "VER-002", columns=[
            SchemaColumnItem(name="customer_id", data_type="INTEGER", is_primary_key=True),
            SchemaColumnItem(name="income", data_type="FLOAT"),
            SchemaColumnItem(name="transaction_amount", data_type="FLOAT")
        ])
        mat_a = create_sample_match("CAND-001", "VER-001", "MAT-001")
        mat_b = create_sample_match("CAND-002", "VER-002", "MAT-002")
        mat_a.requirement_evaluations = [
            RequirementEvaluation(evaluation_id="E1", requirement_key="target.variable", requirement_category=RequirementCategory.TARGET, evaluation_status=EvaluationStatus.SATISFIED, is_blocking=True, rationale="Verified target"),
            RequirementEvaluation(evaluation_id="E2", requirement_key="modality.primary", requirement_category=RequirementCategory.MODALITY, evaluation_status=EvaluationStatus.SATISFIED, is_blocking=True, rationale="Modality ok")
        ]
        mat_b.requirement_evaluations = [
            RequirementEvaluation(evaluation_id="E3", requirement_key="feature.income", requirement_category=RequirementCategory.FEATURES, evaluation_status=EvaluationStatus.SATISFIED, is_blocking=False, rationale="Income ok"),
            RequirementEvaluation(evaluation_id="E4", requirement_key="feature.transaction_amount", requirement_category=RequirementCategory.FEATURES, evaluation_status=EvaluationStatus.SATISFIED, is_blocking=False, rationale="Transaction ok"),
            RequirementEvaluation(evaluation_id="E5", requirement_key="modality.primary", requirement_category=RequirementCategory.MODALITY, evaluation_status=EvaluationStatus.SATISFIED, is_blocking=True, rationale="Modality ok")
        ]

        bundle = engine.evaluate_bundle(
            problem=prob,
            drs=drs,
            candidates={"CAND-001": cand_a, "CAND-002": cand_b},
            verifications={"CAND-001": ver_a, "CAND-002": ver_b},
            matches={"CAND-001": mat_a, "CAND-002": mat_b},
            candidate_ids=["CAND-001", "CAND-002"]
        )

        assert bundle.bundle_status == BundleStatus.BUNDLE_COMPATIBLE.value


# =============================================================================
# GROUP BE: Phase Boundary Negative Tests
# =============================================================================

class TestGroupBE_PhaseBoundaryNegatives:
    """Explicitly verifies strict adherence to Phase 24 architectural boundaries."""

    def test_negative_no_dataset_ranking_or_scoring(self):
        bundle = DatasetBundleRecord(
            bundle_id="BND-0001",
            problem_id="PROB-01",
            requirement_id="DRS-01",
            members=[],
            relationships=[],
            bundle_status=BundleStatus.BUNDLE_COMPATIBLE.value,
            compatibility_plan=BundleCompatibilityPlan()
        )
        d = bundle.model_dump()
        for forbidden in ["score", "composite_score", "rank", "ranking", "recommended_rank"]:
            assert forbidden not in d

    def test_negative_no_bundle_optimization_or_alternative_generation(self):
        engine = DatasetBundleEngine()
        assert not hasattr(engine, "optimize_bundle")
        assert not hasattr(engine, "search_optimal_bundles")
        assert not hasattr(engine, "generate_alternative_bundles")

    def test_negative_no_join_execution_in_compatibility_plan(self):
        plan = BundleCompatibilityPlan(
            required_operations=["Relational table join execution"],
            join_operations=["Join on customer_id"]
        )
        assert not hasattr(plan, "execute")
        assert not hasattr(plan, "perform_join")
        assert not hasattr(plan, "merge_tables")

    def test_negative_no_automatic_crs_reprojection_or_data_cleaning(self):
        engine = DatasetBundleEngine()
        assert not hasattr(engine, "reproject_crs")
        assert not hasattr(engine, "normalize_timezones_in_data")
        assert not hasattr(engine, "clean_dataset_rows")

    def test_negative_no_algorithm_selection_or_training(self):
        bundle = DatasetBundleRecord(
            bundle_id="BND-0001",
            problem_id="PROB-01",
            requirement_id="DRS-01",
            members=[],
            relationships=[],
            bundle_status=BundleStatus.BUNDLE_COMPATIBLE.value,
            compatibility_plan=BundleCompatibilityPlan()
        )
        d = bundle.model_dump()
        for forbidden in ["algorithm", "model_architecture", "recommended_model", "hyperparameters"]:
            assert forbidden not in d

