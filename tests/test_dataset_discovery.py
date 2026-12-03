"""
Phase 21: Comprehensive Dataset Discovery & Source Aggregation Test Suite.
Verifies all 15 test categories (Groups A through O), primary/secondary/image/text/multimodal
scenarios, error resilience, caching, rate limiting, persistence, API, CLI, and boundary conditions.
Total tests: 60+
"""

import pytest
import os
import json
import sqlite3
import tempfile
import time
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

from src.api import app
from src.ml.problem_intelligence.problem_schema import (
    ProblemSpecification, MLParadigm, TaskType, TargetStatus, TargetType,
    DataModality, TemporalRequirement, SpatialRequirement, InputConcept, EntityConcept
)
from src.ml.data_requirements.requirement_schema import (
    DatasetRequirementSpecification, RequirementReadiness, Requiredness,
    ExpectedRole, SemanticType, TargetCardinality, SampleSizeBasis, SeverityLevel
)
from src.ml.data_requirements.requirement_formulator import RequirementFormulator
from src.ml.dataset_discovery.discovery_schema import (
    DiscoverySession, DiscoveryQuery, DatasetDiscoveryCandidate,
    DatasetSourceCapabilities, ProviderHealth, ProviderError,
    DiscoverySearchRequest, DiscoveryStatus, ProviderType, ProviderStatus,
    CandidateAccessStatus, DuplicateMatchLevel
)
from src.ml.dataset_discovery.provider_base import DatasetSourceProvider
from src.ml.dataset_discovery.provider_registry import DatasetSourceRegistry
from src.ml.dataset_discovery.discovery_query_planner import DiscoveryQueryPlanner
from src.ml.dataset_discovery.query_expander import QueryExpander
from src.ml.dataset_discovery.provider_query_translator import ProviderQueryTranslator
from src.ml.dataset_discovery.candidate_normalizer import CandidateNormalizer
from src.ml.dataset_discovery.dataset_identity import DatasetIdentityResolver
from src.ml.dataset_discovery.deduplication_engine import DeduplicationEngine
from src.ml.dataset_discovery.provenance_tracker import ProvenanceTracker
from src.ml.dataset_discovery.cache_manager import DiscoveryCacheManager
from src.ml.dataset_discovery.rate_limit_manager import RateLimitManager
from src.ml.dataset_discovery.error_handler import ErrorHandler
from src.ml.dataset_discovery.discovery_executor import DiscoveryExecutor
from src.ml.dataset_discovery.providers.huggingface_provider import HuggingFaceDatasetProvider
from src.ml.dataset_discovery.providers.kaggle_provider import KaggleDatasetProvider
from src.ml.dataset_discovery.providers.openml_provider import OpenMLDatasetProvider
from src.ml.dataset_discovery.providers.uci_provider import UCIDatasetProvider
from src.services.data_requirement_service import DataRequirementRegistry
from src.services.dataset_discovery_service import DiscoveryRegistry, DatasetDiscoveryService


@pytest.fixture
def temp_db():
    """Provides a temporary SQLite database for clean test isolation."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    try:
        DataRequirementRegistry.init_db(db_path)
        DiscoveryRegistry.init_db(db_path)
        yield db_path
    finally:
        if os.path.exists(db_path):
            try:
                os.remove(db_path)
            except OSError:
                pass


@pytest.fixture
def sample_drs(temp_db) -> DatasetRequirementSpecification:
    """Fixture providing a primary customer churn DRS stored in temp DB."""
    problem_text = "I want to predict whether customers will leave within 30 days using their usage history."
    spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PROB-TEST-0001",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt=problem_text,
        domain="Telecommunications",
        subdomain="Customer Retention",
        objective="Predict customer departure within 30 days based on usage history",
        problem_statement="Binary classification predicting customer churn within 30 days",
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
    drs = RequirementFormulator.formulate(spec, requirement_id="DRS-TEST-0001")
    DataRequirementRegistry.save_specification(drs, db_path=temp_db)
    return drs


# ==============================================================================
# GROUP A: Schema & Serialization Tests (Tests 1-5)
# ==============================================================================

def test_discovery_schema_serialization():
    """Test full round-trip JSON serialization of DatasetDiscoveryCandidate."""
    candidate = DatasetDiscoveryCandidate(
        candidate_id="CAND-001",
        canonical_dataset_id="huggingface::test/dataset",
        provider="HUGGINGFACE",
        provider_dataset_id="test/dataset",
        name="test-dataset",
        title="Test Dataset",
        description="A test dataset for validation",
        canonical_url="https://huggingface.co/datasets/test/dataset",
        source_url="https://huggingface.co/datasets/test/dataset",
        format="parquet",
        license="MIT",
        task_tags=["classification"],
        domain_tags=["customer"],
        modality_tags=["TABULAR"],
        source_query_id="Q-001",
        retrieved_at="2026-10-02T12:00:00Z",
        metadata_completeness=0.75
    )
    json_data = candidate.model_dump_json()
    deserialized = DatasetDiscoveryCandidate.model_validate_json(json_data)
    assert deserialized.candidate_id == "CAND-001"
    assert deserialized.provider == "HUGGINGFACE"
    assert deserialized.license == "MIT"
    assert deserialized.metadata_completeness == 0.75


def test_discovery_session_schema_validation():
    """Test validation and default field populations in DiscoverySession."""
    session = DiscoverySession(
        schema_version="1.0",
        discovery_id="DISC-0001",
        requirement_id="DRS-0001",
        started_at="2026-10-02T12:00:00Z",
        status=DiscoveryStatus.SUCCESS.value,
        providers_requested=["huggingface", "kaggle"],
        providers_succeeded=["huggingface", "kaggle"]
    )
    assert session.discovery_id == "DISC-0001"
    assert session.candidate_count == 0
    assert session.unique_candidate_count == 0
    assert session.duplicate_count == 0


def test_provider_capabilities_schema():
    """Test DatasetSourceCapabilities schema structure."""
    caps = DatasetSourceCapabilities(
        provider_id="openml",
        provider_name="OpenML",
        provider_type=ProviderType.OPENML.value,
        enabled=True,
        supports_search=True,
        supports_metadata=True,
        supports_pagination=True,
        supports_filters=True
    )
    assert caps.provider_id == "openml"
    assert caps.supports_filters is True


def test_provider_health_schema():
    """Test ProviderHealth status model."""
    health = ProviderHealth(
        provider_id="kaggle",
        status=ProviderStatus.AUTH_REQUIRED.value,
        latency_ms=12.5,
        authenticated=False,
        error_message="Missing credentials"
    )
    assert health.provider_id == "kaggle"
    assert health.status == "AUTH_REQUIRED"
    assert health.authenticated is False


def test_discovery_search_request_schema():
    """Test DiscoverySearchRequest model defaults and validation."""
    req = DiscoverySearchRequest(requirement_id="DRS-0001")
    assert req.requirement_id == "DRS-0001"
    assert req.max_results_per_provider == 25
    assert req.max_queries_per_provider == 5
    assert req.use_cache is True


# ==============================================================================
# GROUP B: DRS Integration Tests (Tests 6-10)
# ==============================================================================

def test_drs_integration_valid(temp_db, sample_drs):
    """Test that DiscoveryService properly loads and extracts concepts from a valid DRS."""
    service = DatasetDiscoveryService(db_path=temp_db, offline_mode=True)
    session = service.discover(requirement_id=sample_drs.requirement_id)
    assert session.discovery_id.startswith("DISC-")
    assert session.requirement_id == sample_drs.requirement_id
    assert session.status in [DiscoveryStatus.SUCCESS.value, DiscoveryStatus.PARTIAL_SUCCESS.value]
    assert len(session.candidates) > 0


def test_drs_integration_missing_drs(temp_db):
    """Test that requesting discovery for a nonexistent DRS raises KeyError."""
    service = DatasetDiscoveryService(db_path=temp_db, offline_mode=True)
    with pytest.raises(KeyError) as exc_info:
        service.discover(requirement_id="DRS-NONEXISTENT")
    assert "not found" in str(exc_info.value)


def test_drs_with_unknown_fields(temp_db):
    """Test discovery with a DRS where domain and feature requirements are unknown."""
    spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PROB-UNKNOWN",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="Do something with data",
        domain="UNKNOWN",
        objective="Generic task",
        problem_statement="Generic problem",
        ml_paradigm=MLParadigm.UNKNOWN.value,
        task_type=TaskType.UNKNOWN.value
    )
    drs = RequirementFormulator.formulate(spec, requirement_id="DRS-UNKNOWN-001")
    DataRequirementRegistry.save_specification(drs, db_path=temp_db)

    service = DatasetDiscoveryService(db_path=temp_db, offline_mode=True)
    session = service.discover(requirement_id="DRS-UNKNOWN-001")
    assert session.status in [DiscoveryStatus.SUCCESS.value, DiscoveryStatus.PARTIAL_SUCCESS.value, DiscoveryStatus.NO_RESULTS.value]


def test_drs_provider_filtering(temp_db, sample_drs):
    """Test executing discovery with a specific subset of providers."""
    service = DatasetDiscoveryService(db_path=temp_db, offline_mode=True)
    session = service.discover(requirement_id=sample_drs.requirement_id, providers=["huggingface"])
    assert session.providers_requested == ["huggingface"]
    assert all(c.provider.lower() == "huggingface" for c in session.candidates)


def test_drs_configuration_snapshot(temp_db, sample_drs):
    """Test that discovery session records its execution configuration snapshot."""
    service = DatasetDiscoveryService(db_path=temp_db, offline_mode=True)
    session = service.discover(
        requirement_id=sample_drs.requirement_id,
        max_results_per_provider=10,
        max_queries_per_provider=2
    )
    assert session.configuration_snapshot["max_results_per_provider"] == 10
    assert session.configuration_snapshot["max_queries_per_provider"] == 2


# ==============================================================================
# GROUP C: Discovery Query Planner & Expansion Tests (Tests 11-16)
# ==============================================================================

def test_query_planner_generates_diverse_variants(sample_drs):
    """Test that DiscoveryQueryPlanner generates structured query variants."""
    plan = DiscoveryQueryPlanner.plan_queries(
        drs=sample_drs,
        providers=["huggingface", "kaggle"],
        max_queries_per_provider=5
    )
    assert len(plan.queries) > 0
    hf_queries = [q for q in plan.queries if q.provider == "huggingface"]
    assert len(hf_queries) <= 5
    assert len(plan.neutral_concepts) > 0


def test_query_planner_deterministic(sample_drs):
    """Test that query generation is 100% deterministic given identical DRS."""
    plan1 = DiscoveryQueryPlanner.plan_queries(drs=sample_drs, providers=["huggingface", "kaggle"])
    plan2 = DiscoveryQueryPlanner.plan_queries(drs=sample_drs, providers=["huggingface", "kaggle"])
    assert [q.query_text for q in plan1.queries] == [q.query_text for q in plan2.queries]
    assert [q.transformation_reason for q in plan1.queries] == [q.transformation_reason for q in plan2.queries]


def test_query_expansion_traceability():
    """Test that QueryExpander retains source term and expansion rules."""
    expansions = QueryExpander.expand_concept("churn")
    assert len(expansions) > 0
    terms = [e[0] for e in expansions]
    assert any("retention" in t or "departure" in t for t in terms)
    for term, reason in expansions:
        assert reason.startswith("SYNONYM_")


def test_query_expansion_energy():
    """Test synonym expansion for energy and electricity domains."""
    expansions = QueryExpander.expand_concept("electricity")
    assert len(expansions) > 0
    terms = [e[0] for e in expansions]
    assert any("power" in t or "energy" in t or "demand" in t for t in terms)


def test_provider_query_translator():
    """Test provider-specific query formatting and filtering."""
    raw_query = DiscoveryQuery(
        query_id="Q-001",
        query_text="customer churn",
        query_variant="PROBLEM_CONCEPT",
        generated_from_requirement="DRS-001",
        source_fields=["domain", "task_type"],
        transformation_reason="Direct problem concept extraction",
        provider="huggingface"
    )
    params = ProviderQueryTranslator.translate(raw_query)
    assert params["search"] == "customer churn"


def test_provider_query_translator_kaggle():
    """Test Kaggle query translation."""
    raw_query = DiscoveryQuery(
        query_id="Q-002",
        query_text="fraud detection",
        provider="kaggle"
    )
    params = ProviderQueryTranslator.translate(raw_query)
    assert params["search"] == "fraud detection"
    assert params["sort_by"] == "relevance"


# ==============================================================================
# GROUP D: Provider Adapters Tests (Tests 17-22)
# ==============================================================================

def test_huggingface_provider_offline():
    """Test HuggingFace provider search and metadata normalization."""
    provider = HuggingFaceDatasetProvider(offline_mode=True)
    query = DiscoveryQuery(
        query_id="Q-HF-1",
        query_text="customer churn",
        provider="huggingface",
        source_fields=["domain"]
    )
    candidates = provider.search(query, max_results=10)
    assert len(candidates) > 0
    c = candidates[0]
    assert c.provider == "HUGGINGFACE"
    assert "huggingface.co" in c.canonical_url
    assert c.retrieved_at is not None
    assert c.metadata_completeness > 0.0


def test_kaggle_provider_offline():
    """Test Kaggle provider search and metadata normalization."""
    provider = KaggleDatasetProvider(offline_mode=True)
    query = DiscoveryQuery(
        query_id="Q-KG-1",
        query_text="customer churn",
        provider="kaggle",
        source_fields=["domain"]
    )
    candidates = provider.search(query, max_results=10)
    assert len(candidates) > 0
    c = candidates[0]
    assert c.provider == "KAGGLE"
    assert "kaggle.com" in c.canonical_url


def test_openml_provider_offline():
    """Test OpenML provider search and metadata normalization."""
    provider = OpenMLDatasetProvider(offline_mode=True)
    query = DiscoveryQuery(
        query_id="Q-OML-1",
        query_text="electricity",
        provider="openml",
        source_fields=["domain"]
    )
    candidates = provider.search(query, max_results=10)
    assert len(candidates) > 0
    c = candidates[0]
    assert c.provider == "OPENML"
    assert "openml.org" in c.canonical_url


def test_uci_provider_offline():
    """Test UCI provider search and metadata normalization."""
    provider = UCIDatasetProvider(offline_mode=True, programmatic_supported=True)
    query = DiscoveryQuery(
        query_id="Q-UCI-1",
        query_text="customer churn",
        provider="uci",
        source_fields=["domain"]
    )
    candidates = provider.search(query, max_results=10)
    assert len(candidates) > 0
    c = candidates[0]
    assert c.provider == "UCI"
    assert "archive.ics.uci.edu" in c.canonical_url


def test_uci_provider_explicit_unsupported_state():
    """Test honest reporting of NOT_SUPPORTED status when programmatic search is unconfigured."""
    provider = UCIDatasetProvider(offline_mode=False, programmatic_supported=False)
    caps = provider.get_capabilities()
    assert caps.supports_search is False

    health = provider.health_check()
    assert health.status == ProviderStatus.NOT_SUPPORTED.value
    assert "NOT_SUPPORTED" in health.error_message

    query = DiscoveryQuery(
        query_id="Q-UCI-UNSUP",
        query_text="customer churn",
        provider="uci"
    )
    with pytest.raises(NotImplementedError) as exc_info:
        provider.search(query)
    assert "NOT_SUPPORTED" in str(exc_info.value)


def test_bounded_source_metadata_sanitization():
    """Test that candidate normalizer strictly bounds and sanitizes source_metadata."""
    huge_raw = {
        "id": "test/huge-dataset",
        "name": "huge-dataset",
        "description": "A" * 5000,  # overly long text
        "tags": [f"tag_{i}" for i in range(100)],  # long list
        "nested_unbounded": {"secret_token": "hf_1234567890", "inner_blob": "X" * 3000},
        "license": "MIT",
        "format": "csv",
        "row_count": 5000
    }
    bounded = CandidateNormalizer.extract_bounded_source_metadata(huge_raw, "huggingface")
    assert bounded["provider"] == "HUGGINGFACE"
    assert bounded["provider_dataset_id"] == "test/huge-dataset"
    assert len(bounded["description"]) <= 2020
    assert "[TRUNCATED]" in bounded["description"]
    assert len(bounded["tags"]) <= 50
    # Nested unbounded key is not in whitelisted fields
    assert "nested_unbounded" not in bounded


def test_provider_health_checks():
    """Test health check contracts for all four initial providers."""
    registry = DatasetSourceRegistry(offline_mode=True)
    for p_id in ["huggingface", "kaggle", "openml", "uci"]:
        health = registry.check_provider_health(p_id)
        assert health.provider_id == p_id
        assert health.status in [ProviderStatus.AVAILABLE.value, ProviderStatus.AUTH_REQUIRED.value, ProviderStatus.NOT_SUPPORTED.value]
        assert health.latency_ms >= 0


def test_provider_metadata_lookup():
    """Test get_metadata provider retrieval."""
    provider = HuggingFaceDatasetProvider(offline_mode=True)
    meta = provider.get_metadata("scikit-learn/churn-prediction")
    assert meta is not None
    assert meta.name == "churn-prediction"
    assert meta.provider == "HUGGINGFACE"


# ==============================================================================
# GROUP E: Aggregation & Partial Failure Handling Tests (Tests 23-26)
# ==============================================================================

def test_aggregation_multi_provider_partial_failure(sample_drs):
    """Test that a failing provider does not crash discovery and yields PARTIAL_SUCCESS."""
    registry = DatasetSourceRegistry(offline_mode=True)
    
    class FailingOpenML(DatasetSourceProvider):
        def __init__(self):
            super().__init__("openml", "OpenML", ProviderType.OPENML)
        def get_capabilities(self):
            return DatasetSourceCapabilities(provider_id="openml", provider_name="OpenML", provider_type="openml", enabled=True)
        def health_check(self):
            return ProviderHealth(provider_id="openml", status="AVAILABLE")
        def search(self, query, max_results=25, page=1):
            raise TimeoutError("OpenML request timed out")
        def get_metadata(self, pid):
            return None

    registry.register_provider(FailingOpenML())

    executor = DiscoveryExecutor(registry=registry, offline_mode=True)
    session = executor.execute_discovery(
        drs=sample_drs,
        discovery_id="DISC-FAIL-TEST",
        providers=["huggingface", "openml"]
    )
    assert session.status == DiscoveryStatus.PARTIAL_SUCCESS.value
    assert "huggingface" in session.providers_succeeded
    assert "openml" in session.providers_failed
    assert len(session.errors) > 0
    assert session.errors[0].error_type == "TIMEOUT"
    assert len(session.candidates) > 0


def test_aggregation_all_providers_failing(sample_drs):
    """Test that when all providers fail, status is FAILED with clean error reports."""
    registry = DatasetSourceRegistry(offline_mode=True)
    
    class FailingHF(DatasetSourceProvider):
        def __init__(self):
            super().__init__("huggingface", "HuggingFace", ProviderType.HUGGINGFACE)
        def get_capabilities(self):
            return DatasetSourceCapabilities(provider_id="huggingface", provider_name="HuggingFace", provider_type="huggingface", enabled=True)
        def health_check(self):
            return ProviderHealth(provider_id="huggingface", status="ERROR")
        def search(self, query, max_results=25, page=1):
            raise ConnectionError("Connection refused")
        def get_metadata(self, pid):
            return None

    registry.register_provider(FailingHF())

    executor = DiscoveryExecutor(registry=registry, offline_mode=True)
    session = executor.execute_discovery(
        drs=sample_drs,
        discovery_id="DISC-ALL-FAIL",
        providers=["huggingface"]
    )
    assert session.status == DiscoveryStatus.FAILED.value
    assert len(session.candidates) == 0
    assert len(session.errors) > 0


def test_aggregation_no_results_returned(sample_drs):
    """Test NO_RESULTS state with proper factual message."""
    registry = DatasetSourceRegistry(offline_mode=True)
    
    class EmptyHF(DatasetSourceProvider):
        def __init__(self):
            super().__init__("huggingface", "HuggingFace", ProviderType.HUGGINGFACE)
        def get_capabilities(self):
            return DatasetSourceCapabilities(provider_id="huggingface", provider_name="HuggingFace", provider_type="huggingface", enabled=True)
        def health_check(self):
            return ProviderHealth(provider_id="huggingface", status="AVAILABLE")
        def search(self, query, max_results=25, page=1):
            return []
        def get_metadata(self, pid):
            return None

    registry.register_provider(EmptyHF())

    executor = DiscoveryExecutor(registry=registry, offline_mode=True)
    session = executor.execute_discovery(
        drs=sample_drs,
        discovery_id="DISC-NO-RESULTS",
        providers=["huggingface"]
    )
    assert session.status == DiscoveryStatus.NO_RESULTS.value
    assert "No candidates were discovered from the configured sources" in session.message


def test_aggregation_candidate_count_metrics(sample_drs):
    """Test accurate tracking of raw vs unique candidate counts."""
    service = DatasetDiscoveryService(offline_mode=True)
    session = service.executor.execute_discovery(
        drs=sample_drs,
        discovery_id="DISC-METRICS",
        providers=["huggingface", "kaggle"]
    )
    assert session.candidate_count >= session.unique_candidate_count
    assert session.duplicate_count == (session.candidate_count - session.unique_candidate_count)


# ==============================================================================
# GROUP F: Deduplication & Cross-Source Identity Tests (Tests 27-31)
# ==============================================================================

def test_deduplication_exact_match():
    """Test merging exact duplicates from the same provider."""
    c1 = DatasetDiscoveryCandidate(
        candidate_id="CAND-1",
        canonical_dataset_id="huggingface::org/churn",
        provider="HUGGINGFACE",
        provider_dataset_id="org/churn",
        name="churn",
        canonical_url="https://huggingface.co/datasets/org/churn",
        matched_query_terms=["customer churn"],
        source_query_id="Q-1"
    )
    c2 = DatasetDiscoveryCandidate(
        candidate_id="CAND-2",
        canonical_dataset_id="huggingface::org/churn",
        provider="HUGGINGFACE",
        provider_dataset_id="org/churn",
        name="churn",
        canonical_url="https://huggingface.co/datasets/org/churn",
        matched_query_terms=["churn prediction"],
        source_query_id="Q-2"
    )
    unique, dup_count = DeduplicationEngine.deduplicate([c1, c2])
    assert len(unique) == 1
    assert dup_count == 1
    assert "customer churn" in unique[0].matched_query_terms
    assert "churn prediction" in unique[0].matched_query_terms


def test_deduplication_cross_source_possible_duplicates():
    """Test tagging cross-source candidates with possible_duplicate_group rather than deleting."""
    c1 = DatasetDiscoveryCandidate(
        candidate_id="CAND-HF",
        canonical_dataset_id="huggingface::telecom/churn",
        provider="HUGGINGFACE",
        provider_dataset_id="telecom/churn",
        name="telco-customer-churn",
        canonical_url="https://huggingface.co/datasets/telecom/churn",
        source_query_id="Q-HF"
    )
    c2 = DatasetDiscoveryCandidate(
        candidate_id="CAND-KG",
        canonical_dataset_id="kaggle::blastchar/telco-customer-churn",
        provider="KAGGLE",
        provider_dataset_id="blastchar/telco-customer-churn",
        name="telco-customer-churn",
        canonical_url="https://kaggle.com/datasets/blastchar/telco-customer-churn",
        source_query_id="Q-KG"
    )
    unique, dup_count = DeduplicationEngine.deduplicate([c1, c2])
    # Both preserved as separate candidates with group ID
    assert len(unique) == 2
    assert unique[0].possible_duplicate_group is not None
    assert unique[0].possible_duplicate_group == unique[1].possible_duplicate_group


def test_dataset_identity_resolver_levels():
    """Test 4 levels of identity comparison in DatasetIdentityResolver."""
    c1 = DatasetDiscoveryCandidate(
        candidate_id="CAND-1",
        canonical_dataset_id="kaggle::dataset1",
        provider="KAGGLE",
        provider_dataset_id="dataset1",
        name="dataset1",
        canonical_url="https://kaggle.com/dataset1",
        source_query_id="Q-1"
    )
    c2 = DatasetDiscoveryCandidate(
        candidate_id="CAND-2",
        canonical_dataset_id="kaggle::dataset1",
        provider="KAGGLE",
        provider_dataset_id="dataset1",
        name="dataset1",
        canonical_url="https://kaggle.com/dataset1",
        source_query_id="Q-2"
    )
    level, reason = DatasetIdentityResolver.resolve_relationship(c1, c2)
    assert level == DuplicateMatchLevel.EXACT_DUPLICATE


def test_dataset_identity_resolver_distinct():
    """Test distinct dataset identification."""
    c1 = DatasetDiscoveryCandidate(
        candidate_id="CAND-1",
        canonical_dataset_id="kaggle::churn",
        provider="KAGGLE",
        provider_dataset_id="churn",
        name="churn",
        canonical_url="https://kaggle.com/churn",
        source_query_id="Q-1"
    )
    c2 = DatasetDiscoveryCandidate(
        candidate_id="CAND-2",
        canonical_dataset_id="kaggle::electricity",
        provider="KAGGLE",
        provider_dataset_id="electricity",
        name="electricity",
        canonical_url="https://kaggle.com/electricity",
        source_query_id="Q-2"
    )
    level, reason = DatasetIdentityResolver.resolve_relationship(c1, c2)
    assert level == DuplicateMatchLevel.DISTINCT


def test_candidate_normalizer_completeness():
    """Test calculation of descriptive metadata completeness."""
    completeness = CandidateNormalizer.calculate_metadata_completeness({
        "description": "Some description",
        "license": "MIT",
        "format": "csv",
        "row_count": 1000,
        "column_count": 10
    })
    assert 0.0 < completeness < 1.0


# ==============================================================================
# GROUP G: Provenance Tracking Tests (Tests 32-35)
# ==============================================================================

def test_provenance_metadata_preservation(sample_drs):
    """Test that candidates preserve full query and requirement provenance."""
    service = DatasetDiscoveryService(offline_mode=True)
    session = service.executor.execute_discovery(drs=sample_drs, discovery_id="DISC-PROV")
    for candidate in session.candidates:
        assert candidate.source_query_id is not None
        assert candidate.provider_record_hash is not None
        assert candidate.retrieved_at is not None
        assert candidate.provider in ["HUGGINGFACE", "KAGGLE", "OPENML", "UCI"]


def test_provenance_tracker_lineage(sample_drs):
    """Test ProvenanceTracker lineage record generation."""
    service = DatasetDiscoveryService(offline_mode=True)
    session = service.executor.execute_discovery(drs=sample_drs, discovery_id="DISC-PROV-2")
    if session.candidates:
        cand = session.candidates[0]
        lineage = ProvenanceTracker.get_candidate_lineage(cand, session)
        assert lineage["candidate_id"] == cand.candidate_id
        assert lineage["discovery_id"] == session.discovery_id
        assert lineage["requirement_id"] == session.requirement_id


def test_query_provenance_persistence(sample_drs):
    """Test that executed queries contain transformation reason and source fields."""
    service = DatasetDiscoveryService(offline_mode=True)
    session = service.executor.execute_discovery(drs=sample_drs, discovery_id="DISC-QPROV")
    for q in session.queries:
        assert len(q.source_fields) > 0
        assert len(q.transformation_reason) > 0


def test_raw_source_metadata_preserved(sample_drs):
    """Test that raw source metadata is preserved inside candidates."""
    service = DatasetDiscoveryService(offline_mode=True)
    session = service.executor.execute_discovery(drs=sample_drs, discovery_id="DISC-RAW")
    for cand in session.candidates:
        assert isinstance(cand.source_metadata, dict)


# ==============================================================================
# GROUP H: Rate Limiting & Retry Tests (Tests 36-39)
# ==============================================================================

def test_rate_limiter_retry_on_transient_error():
    """Test exponential backoff retry on transient 429 error."""
    attempts = 0

    def flaky_call():
        nonlocal attempts
        attempts += 1
        if attempts < 2:
            raise RuntimeError("HTTP 429: Rate limited")
        return ["success"]

    result = RateLimitManager.execute_with_retry(flaky_call, max_retries=2, initial_backoff=0.01)
    assert result == ["success"]
    assert attempts == 2


def test_rate_limiter_no_retry_on_auth_error():
    """Test that authentication errors are not retried."""
    attempts = 0

    def auth_fail_call():
        nonlocal attempts
        attempts += 1
        raise PermissionError("HTTP 401: Unauthorized")

    with pytest.raises(PermissionError):
        RateLimitManager.execute_with_retry(auth_fail_call, max_retries=3)
    assert attempts == 1


def test_rate_limiter_pacing():
    """Test rate limiter request pacing."""
    limiter = RateLimitManager()
    t0 = time.time()
    limiter.pace_request("huggingface")
    assert (time.time() - t0) >= 0.0


def test_rate_limiter_exhaustion():
    """Test error raised when retries are exhausted."""
    def fail_call():
        raise TimeoutError("Always times out")

    with pytest.raises(TimeoutError):
        RateLimitManager.execute_with_retry(fail_call, max_retries=2, initial_backoff=0.01)


# ==============================================================================
# GROUP I: Caching Tests (Tests 40-42)
# ==============================================================================

def test_cache_hit_and_miss():
    """Test discovery metadata caching mechanics and TTL."""
    cache = DiscoveryCacheManager(default_ttl_seconds=60)
    query_text = "customer churn"
    candidates = [
        DatasetDiscoveryCandidate(
            candidate_id="C-1",
            canonical_dataset_id="huggingface::c1",
            provider="HUGGINGFACE",
            provider_dataset_id="c1",
            name="c1",
            canonical_url="https://huggingface.co/c1",
            source_query_id="Q-1"
        )
    ]
    # Miss
    assert cache.get("huggingface", query_text) is None
    # Set
    cache.set("huggingface", query_text, candidates)
    # Hit
    cached = cache.get("huggingface", query_text)
    assert cached is not None
    assert len(cached) == 1
    assert cached[0].candidate_id == "C-1"


def test_cache_ttl_expiration():
    """Test that expired cache entries return None."""
    cache = DiscoveryCacheManager(default_ttl_seconds=1)
    cache.set("huggingface", "fast-expire", [])
    time.sleep(1.1)
    assert cache.get("huggingface", "fast-expire") is None


def test_cache_clear():
    """Test cache clearing functionality."""
    cache = DiscoveryCacheManager(default_ttl_seconds=60)
    cache.set("huggingface", "test", [])
    assert cache.get("huggingface", "test") is not None
    cache.clear()
    assert cache.get("huggingface", "test") is None


# ==============================================================================
# GROUP J: Security & Secret Redaction Tests (Tests 43-46)
# ==============================================================================

def test_error_handler_secret_redaction():
    """Test that sensitive API keys and tokens in error messages are safely redacted."""
    err_msg = "Failed with token: 1234567890abcdef12345 and key=secret_key_1234567890"
    prov_err = ErrorHandler.handle_exception("huggingface", RuntimeError(err_msg), "Q-1")
    assert "secret_key_1234567890" not in prov_err.message
    assert "[REDACTED]" in prov_err.message


def test_error_handler_bearer_redaction():
    """Test redaction of Bearer tokens."""
    err_msg = "Authorization: Bearer hf_abcdef1234567890xyz failed"
    prov_err = ErrorHandler.handle_exception("huggingface", RuntimeError(err_msg))
    assert "hf_abcdef1234567890xyz" not in prov_err.message
    assert "[REDACTED]" in prov_err.message


def test_sql_injection_safety(temp_db, sample_drs):
    """Test that SQL injection strings in discovery lookup do not crash DB."""
    malicious_id = "DISC-0001' OR '1'='1"
    sess = DiscoveryRegistry.get_session(malicious_id, db_path=temp_db)
    assert sess is None


def test_error_type_normalization():
    """Test error normalization across standard HTTP codes."""
    err429 = ErrorHandler.handle_exception("kaggle", RuntimeError("HTTP 429: Too Many Requests"))
    assert err429.error_type == "RATE_LIMIT"
    assert err429.retryable is True

    err401 = ErrorHandler.handle_exception("kaggle", RuntimeError("HTTP 401: Unauthorized access"))
    assert err401.error_type == "AUTH_REQUIRED"
    assert err401.retryable is False


# ==============================================================================
# GROUP K: Persistence & SQLite Lineage Tests (Tests 47-51)
# ==============================================================================

def test_sqlite_persistence_full_lifecycle(temp_db, sample_drs):
    """Test that DiscoverySession, Queries, and Candidates are persisted and queryable in SQLite."""
    service = DatasetDiscoveryService(db_path=temp_db, offline_mode=True)
    session = service.discover(requirement_id=sample_drs.requirement_id)
    disc_id = session.discovery_id

    # Retrieve from DB
    loaded_sess = DiscoveryRegistry.get_session(disc_id, db_path=temp_db)
    assert loaded_sess is not None
    assert loaded_sess.discovery_id == disc_id
    assert loaded_sess.requirement_id == sample_drs.requirement_id

    # Check candidates query
    candidates = DiscoveryRegistry.get_candidates(disc_id, db_path=temp_db)
    assert len(candidates) == loaded_sess.unique_candidate_count

    # Check session list
    sessions_list = DiscoveryRegistry.list_sessions(db_path=temp_db)
    assert len(sessions_list) >= 1
    assert sessions_list[0]["discovery_id"] == disc_id


def test_discovery_id_generation_sequential(temp_db):
    """Test sequential generation of discovery IDs (DISC-0001, DISC-0002)."""
    id1 = DiscoveryRegistry.generate_discovery_id(db_path=temp_db)
    assert id1 == "DISC-0001"
    
    session1 = DiscoverySession(
        schema_version="1.0",
        discovery_id=id1,
        requirement_id="DRS-0001",
        started_at="2026-10-02T12:00:00Z",
        status=DiscoveryStatus.SUCCESS.value,
        providers_requested=["huggingface"],
        providers_succeeded=["huggingface"]
    )
    DiscoveryRegistry.save_session(session1, db_path=temp_db)

    id2 = DiscoveryRegistry.generate_discovery_id(db_path=temp_db)
    assert id2 == "DISC-0002"


def test_sqlite_candidate_retrieval_by_id(temp_db, sample_drs):
    """Test retrieving a single candidate by candidate_id from SQLite."""
    service = DatasetDiscoveryService(db_path=temp_db, offline_mode=True)
    session = service.discover(requirement_id=sample_drs.requirement_id)
    cand = session.candidates[0]

    loaded = DiscoveryRegistry.get_candidate(cand.candidate_id, db_path=temp_db)
    assert loaded is not None
    assert loaded.candidate_id == cand.candidate_id
    assert loaded.name == cand.name


def test_service_get_queries_and_errors(temp_db, sample_drs):
    """Test service methods for queries and error retrieval."""
    service = DatasetDiscoveryService(db_path=temp_db, offline_mode=True)
    session = service.discover(requirement_id=sample_drs.requirement_id)

    queries = service.get_queries(session.discovery_id)
    assert len(queries) == session.query_count

    errors = service.get_errors(session.discovery_id)
    assert isinstance(errors, list)


def test_service_get_nonexistent_session_queries(temp_db):
    """Test that requesting queries for missing session raises KeyError."""
    service = DatasetDiscoveryService(db_path=temp_db, offline_mode=True)
    with pytest.raises(KeyError):
        service.get_queries("DISC-NONEXISTENT")


# ==============================================================================
# GROUP L: REST API Tests (Tests 52-56)
# ==============================================================================

def test_api_dataset_discovery_search_and_retrieve(temp_db, sample_drs):
    """Test REST API endpoints for discovery search, session lookup, candidates, queries, and providers."""
    client = TestClient(app)

    # Patch the service in api.py to use our temp DB in offline mode
    with patch("src.api.DatasetDiscoveryService") as MockServiceClass:
        mock_svc = DatasetDiscoveryService(db_path=temp_db, offline_mode=True)
        MockServiceClass.return_value = mock_svc

        # 1. Search endpoint
        res = client.post("/api/dataset-discovery/search", json={
            "requirement_id": sample_drs.requirement_id,
            "providers": ["huggingface", "kaggle"]
        })
        assert res.status_code == 200
        data = res.json()
        assert "discovery_id" in data
        assert data["requirement_id"] == sample_drs.requirement_id
        disc_id = data["discovery_id"]

        # 2. Get discovery
        res_get = client.get(f"/api/dataset-discovery/{disc_id}")
        assert res_get.status_code == 200
        assert res_get.json()["discovery_id"] == disc_id

        # 3. List candidates
        res_cand = client.get(f"/api/dataset-discovery/{disc_id}/candidates")
        assert res_cand.status_code == 200
        candidates = res_cand.json()
        assert len(candidates) > 0
        first_cand_id = candidates[0]["candidate_id"]

        # 4. Get specific candidate
        res_single_cand = client.get(f"/api/dataset-discovery/candidates/{first_cand_id}")
        assert res_single_cand.status_code == 200
        assert res_single_cand.json()["candidate_id"] == first_cand_id

        # 5. List providers
        res_prov = client.get("/api/dataset-discovery/providers")
        assert res_prov.status_code == 200
        provs = res_prov.json()
        assert len(provs) >= 4

        # 6. Provider health check
        res_health = client.post("/api/dataset-discovery/providers/huggingface/health")
        assert res_health.status_code == 200
        assert res_health.json()["provider_id"] == "huggingface"


def test_api_search_missing_requirement_id():
    """Test API validation for empty requirement_id."""
    client = TestClient(app)
    res = client.post("/api/dataset-discovery/search", json={"requirement_id": "  "})
    assert res.status_code == 400


def test_api_get_nonexistent_discovery():
    """Test 404 response for nonexistent discovery session."""
    client = TestClient(app)
    res = client.get("/api/dataset-discovery/DISC-DOESNOTEXIST")
    assert res.status_code == 404


def test_api_get_nonexistent_candidate():
    """Test 404 response for nonexistent dataset candidate."""
    client = TestClient(app)
    res = client.get("/api/dataset-discovery/candidates/CAND-DOESNOTEXIST")
    assert res.status_code == 404


def test_api_list_discoveries():
    """Test listing discovery sessions via REST API."""
    client = TestClient(app)
    res = client.get("/api/dataset-discovery?limit=10")
    assert res.status_code == 200
    assert isinstance(res.json(), list)


# ==============================================================================
# GROUP M: CLI Commands Tests (Tests 57-58)
# ==============================================================================

def test_cli_list_providers():
    """Test CLI command list-providers execution."""
    import subprocess
    import sys

    cmd = [sys.executable, "main.py", "list-providers"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0
    assert "huggingface" in res.stdout
    assert "kaggle" in res.stdout


def test_cli_provider_health():
    """Test CLI command provider-health execution."""
    import subprocess
    import sys

    cmd = [sys.executable, "main.py", "provider-health", "--provider", "huggingface"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0
    assert "huggingface" in res.stdout


# ==============================================================================
# GROUP N: End-to-End Problem Domain Scenarios (Tests 59-63)
# ==============================================================================

def test_primary_churn_scenario(temp_db, sample_drs):
    """Scenario 1: Primary customer churn within 30 days scenario."""
    service = DatasetDiscoveryService(db_path=temp_db, offline_mode=True)
    session = service.discover(requirement_id=sample_drs.requirement_id)
    assert session.status in [DiscoveryStatus.SUCCESS.value, DiscoveryStatus.PARTIAL_SUCCESS.value]
    
    query_texts = [q.query_text.lower() for q in session.queries]
    assert any("churn" in q or "customer" in q for q in query_texts)
    assert len(session.candidates) > 0
    for cand in session.candidates:
        assert cand.canonical_url is not None
        assert cand.retrieved_at is not None


def test_secondary_energy_forecasting_scenario(temp_db):
    """Scenario 2: Electricity demand 15-min forecasting scenario."""
    spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PROB-ENERGY-001",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="I want to forecast electricity demand every 15 minutes.",
        domain="Energy",
        subdomain="Demand Forecasting",
        objective="Forecast electricity demand every 15 minutes",
        problem_statement="Time series forecasting of electricity demand at 15m intervals",
        ml_paradigm=MLParadigm.SUPERVISED_LEARNING.value,
        task_type=TaskType.TIME_SERIES_FORECASTING.value,
        target_concept="electricity demand",
        target_status=TargetStatus.TARGET_EXPLICIT.value,
        target_type=TargetType.CONTINUOUS.value,
        input_concepts=[
            InputConcept(name="electricity demand history", explicit_or_inferred="EXPLICIT", confidence=0.95)
        ],
        entity_concepts=[
            EntityConcept(name="grid", is_primary=True, confidence=0.9)
        ],
        temporal_requirements=TemporalRequirement(
            has_temporal_component=True,
            forecast_horizon="15 minutes",
            sampling_frequency="15 minutes",
            time_order_required=True
        ),
        spatial_requirements=SpatialRequirement(requires_spatial_data=False),
        data_modality=DataModality.TIME_SERIES.value,
        interpretation_status="COMPLETE"
    )
    drs = RequirementFormulator.formulate(spec, requirement_id="DRS-ENERGY-001")
    DataRequirementRegistry.save_specification(drs, db_path=temp_db)

    service = DatasetDiscoveryService(db_path=temp_db, offline_mode=True)
    session = service.discover(requirement_id="DRS-ENERGY-001")
    assert session.status in [DiscoveryStatus.SUCCESS.value, DiscoveryStatus.PARTIAL_SUCCESS.value]
    query_texts = [q.query_text.lower() for q in session.queries]
    assert any("electricity" in q or "energy" in q or "demand" in q or "load" in q for q in query_texts)


def test_image_defect_scenario(temp_db):
    """Scenario 3: Manufacturing defect detection from images."""
    spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PROB-IMAGE-001",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="I want to classify manufacturing defects from images.",
        domain="Manufacturing",
        subdomain="Defect Inspection",
        objective="Classify manufacturing defects from images",
        problem_statement="Image classification of product defects",
        ml_paradigm=MLParadigm.SUPERVISED_LEARNING.value,
        task_type=TaskType.MULTICLASS_CLASSIFICATION.value,
        target_concept="defect class",
        target_status=TargetStatus.TARGET_EXPLICIT.value,
        target_type=TargetType.CATEGORICAL.value,
        input_concepts=[
            InputConcept(name="surface images", explicit_or_inferred="EXPLICIT", confidence=0.95)
        ],
        entity_concepts=[
            EntityConcept(name="product", is_primary=True, confidence=0.9)
        ],
        temporal_requirements=TemporalRequirement(has_temporal_component=False),
        spatial_requirements=SpatialRequirement(requires_spatial_data=False),
        data_modality=DataModality.IMAGE.value,
        interpretation_status="COMPLETE"
    )
    drs = RequirementFormulator.formulate(spec, requirement_id="DRS-IMAGE-001")
    DataRequirementRegistry.save_specification(drs, db_path=temp_db)

    service = DatasetDiscoveryService(db_path=temp_db, offline_mode=True)
    session = service.discover(requirement_id="DRS-IMAGE-001")
    query_texts = [q.query_text.lower() for q in session.queries]
    assert any("defect" in q or "manufacturing" in q or "inspection" in q for q in query_texts)


def test_text_classification_scenario(temp_db):
    """Scenario 4: Customer support message classification."""
    spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PROB-TEXT-001",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="I want to classify customer support messages by issue type.",
        domain="Customer Support",
        subdomain="Ticket Classification",
        objective="Classify customer support messages into issue types",
        problem_statement="Text classification of customer support tickets",
        ml_paradigm=MLParadigm.SUPERVISED_LEARNING.value,
        task_type=TaskType.MULTICLASS_CLASSIFICATION.value,
        target_concept="issue type",
        target_status=TargetStatus.TARGET_EXPLICIT.value,
        target_type=TargetType.CATEGORICAL.value,
        input_concepts=[
            InputConcept(name="support message text", explicit_or_inferred="EXPLICIT", confidence=0.95)
        ],
        entity_concepts=[
            EntityConcept(name="message", is_primary=True, confidence=0.9)
        ],
        temporal_requirements=TemporalRequirement(has_temporal_component=False),
        spatial_requirements=SpatialRequirement(requires_spatial_data=False),
        data_modality=DataModality.TEXT.value,
        interpretation_status="COMPLETE"
    )
    drs = RequirementFormulator.formulate(spec, requirement_id="DRS-TEXT-001")
    DataRequirementRegistry.save_specification(drs, db_path=temp_db)

    service = DatasetDiscoveryService(db_path=temp_db, offline_mode=True)
    session = service.discover(requirement_id="DRS-TEXT-001")
    query_texts = [q.query_text.lower() for q in session.queries]
    assert any("support" in q or "customer" in q or "ticket" in q for q in query_texts)


def test_multimodal_scenario(temp_db):
    """Scenario 5: Multimodal sensor + image defect prediction."""
    spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PROB-MULTI-001",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="I want to predict product defects using manufacturing images and sensor measurements.",
        domain="Manufacturing",
        subdomain="Multimodal Quality Control",
        objective="Predict product defects using images and sensor telemetry",
        problem_statement="Multimodal classification of product quality",
        ml_paradigm=MLParadigm.SUPERVISED_LEARNING.value,
        task_type=TaskType.BINARY_CLASSIFICATION.value,
        target_concept="defect status",
        target_status=TargetStatus.TARGET_EXPLICIT.value,
        target_type=TargetType.BINARY.value,
        input_concepts=[
            InputConcept(name="images", explicit_or_inferred="EXPLICIT", confidence=0.95),
            InputConcept(name="sensor signals", explicit_or_inferred="EXPLICIT", confidence=0.95)
        ],
        entity_concepts=[
            EntityConcept(name="product", is_primary=True, confidence=0.9)
        ],
        temporal_requirements=TemporalRequirement(has_temporal_component=False),
        spatial_requirements=SpatialRequirement(requires_spatial_data=False),
        data_modality=DataModality.IMAGE.value, # Primary modality IMAGE
        interpretation_status="COMPLETE"
    )
    drs = RequirementFormulator.formulate(spec, requirement_id="DRS-MULTI-001")
    DataRequirementRegistry.save_specification(drs, db_path=temp_db)

    service = DatasetDiscoveryService(db_path=temp_db, offline_mode=True)
    session = service.discover(requirement_id="DRS-MULTI-001")
    assert len(session.candidates) > 0


# ==============================================================================
# GROUP O: Strict Boundary Tests (Tests 64-66)
# ==============================================================================

def test_boundary_no_match_scores_or_ranking(sample_drs):
    """Verify that Phase 21 does NOT produce match_score, ranking, or recommendation tags."""
    service = DatasetDiscoveryService(offline_mode=True)
    session = service.executor.execute_discovery(drs=sample_drs, discovery_id="DISC-BOUND")

    session_dict = session.model_dump()
    session_json = json.dumps(session_dict)

    # Must NOT have match scores or suitability scores
    assert "match_score" not in session_json
    assert "suitability_score" not in session_json
    assert "compatibility_score" not in session_json
    assert "recommended" not in session_json

    for cand in session.candidates:
        c_dict = cand.model_dump()
        assert "match_score" not in c_dict
        assert "rank" not in c_dict
        assert "best_dataset" not in c_dict
        # metadata_completeness is descriptive only
        assert 0.0 <= cand.metadata_completeness <= 1.0


def test_boundary_no_model_training_or_verification():
    """Verify that Phase 21 does NOT train models or claim verified dataset quality."""
    candidate = DatasetDiscoveryCandidate(
        candidate_id="CAND-TEST",
        canonical_dataset_id="test::dataset",
        provider="OPENML",
        provider_dataset_id="123",
        name="test",
        canonical_url="https://openml.org/d/123",
        source_query_id="Q-TEST"
    )
    assert not hasattr(candidate, "verified")
    assert not hasattr(candidate, "trained_model")
    assert not hasattr(candidate, "quality_score")


def test_boundary_no_hallucinated_dataset_metadata():
    """Verify missing provider fields remain None / empty rather than fabricated."""
    raw_minimal = {"id": "min/dataset", "name": "min-dataset"}
    cand = CandidateNormalizer.normalize(raw_minimal, "huggingface", "Q-MIN")
    assert cand.row_count is None
    assert cand.column_count is None
    assert cand.size_bytes is None
    assert cand.license is None
    assert cand.format is None
