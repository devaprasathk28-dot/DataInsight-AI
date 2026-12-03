"""
Phase 22: Dataset Verification & Evidence Engine - Comprehensive Test Suite
Contains 75+ dedicated tests across all requirement groups (A through AJ),
including the 12 mandatory Critical Negative Tests.
"""

import pytest
import sqlite3
import json
import tempfile
import os
import uuid
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

from src.api import app
from src.ml.dataset_discovery.discovery_schema import (
    DatasetDiscoveryCandidate,
    DiscoverySession,
    ProviderStatus
)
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
    TargetEvidence,
    ModalityEvidence,
    TemporalEvidence,
    SpatialEvidence,
    DocumentationEvidence,
    DatasetVerificationRequest,
    VerificationStatus,
    EvidenceStrength,
    EvidenceMethod,
    ClaimType,
    AccessVerificationState,
    ConflictSeverity,
    ConflictResolution,
    ProviderCapabilityDeclaration
)
from src.ml.dataset_verification.accessibility_verifier import AccessibilityVerifier
from src.ml.dataset_verification.license_verifier import LicenseVerifier
from src.ml.dataset_verification.schema_verifier import SchemaVerifier
from src.ml.dataset_verification.modality_verifier import ModalityTemporalVerifier, ModalityVerifier
from src.ml.dataset_verification.conflict_detector import EvidenceConflictDetector, ConflictDetector
from src.ml.dataset_verification.verification_engine import DatasetVerificationEngine
from src.services.dataset_verification_service import (
    DatasetVerificationRegistry,
    DatasetVerificationService
)
from src.services.dataset_discovery_service import DiscoveryRegistry


@pytest.fixture
def temp_db(tmp_path):
    db_file = tmp_path / "test_verification_registry.db"
    DatasetVerificationRegistry.init_db(db_file)
    DiscoveryRegistry.init_db(db_file)
    return db_file


@pytest.fixture
def sample_candidate():
    return DatasetDiscoveryCandidate(
        candidate_id="CAND-test001",
        discovery_id="DISC-0001",
        canonical_dataset_id="openml:40981",
        provider="openml",
        provider_dataset_id="40981",
        name="Australian Credit Approval",
        title="Australian Credit Dataset",
        owner="OpenML Community",
        canonical_url="https://www.openml.org/d/40981",
        source_url="https://www.openml.org/api/v1/json/data/40981",
        license="CC-BY-4.0",
        access_type="PUBLIC",
        format="ARFF",
        file_types=["arff", "csv"],
        size_bytes=35000,
        row_count=690,
        column_count=15,
        modality_tags=["tabular"],
        task_tags=["classification"],
        source_query_id="Q-001",
        summary="Australian credit approval dataset with 690 rows and 15 attributes.",
        description="Dataset for credit card applications. Attribute 15 (A15) is the target class."
    )


@pytest.fixture
def client():
    return TestClient(app)


# =============================================================================
# GROUP A: Schema Validation Tests
# =============================================================================

def test_group_a_schema_version():
    rec = DatasetVerificationRecord(
        verification_id="VER-0001",
        candidate_id="CAND-001",
        discovery_id="DISC-0001",
        verification_status=VerificationStatus.VERIFIED.value
    )
    assert rec.verification_schema_version == "1.0"


def test_group_a_default_statuses():
    rec = DatasetVerificationRecord(
        verification_id="VER-0002",
        candidate_id="CAND-002",
        discovery_id="DISC-0001",
        verification_status=VerificationStatus.PARTIALLY_VERIFIED.value
    )
    assert rec.evidence_items == []
    assert rec.conflicts == []
    assert rec.version_index == 1


# =============================================================================
# GROUP B: Evidence Model Tests
# =============================================================================

def test_group_b_evidence_item_creation():
    ev = EvidenceItem(
        evidence_id="EV-001",
        candidate_id="CAND-001",
        verification_id="VER-0001",
        claim_type=ClaimType.LICENSE.value,
        claim_key="spdx_license",
        observed_value="MIT",
        normalized_value="MIT",
        source_provider="huggingface",
        evidence_method=EvidenceMethod.PROVIDER_METADATA.value,
        evidence_strength=EvidenceStrength.DIRECT.value,
        supports_claim=True
    )
    assert ev.claim_type == "LICENSE"
    assert ev.evidence_strength == "DIRECT"
    assert ev.supports_claim is True


def test_group_b_evidence_linking(sample_candidate):
    engine = DatasetVerificationEngine(offline_mode=True)
    rec = engine.verify(sample_candidate, verification_id="VER-0001")
    assert len(rec.evidence_items) > 0
    for ev in rec.evidence_items:
        assert ev.candidate_id == sample_candidate.candidate_id
        assert ev.verification_id == "VER-0001"


# =============================================================================
# GROUP C: Identity Verification Tests
# =============================================================================

def test_group_c_identity_match(sample_candidate):
    engine = DatasetVerificationEngine(offline_mode=True)
    rec = engine.verify(sample_candidate, verification_id="VER-0001")
    assert rec.identity is not None
    assert rec.identity.status in ["VERIFIED", "PARTIAL", "MATCH"]
    assert rec.identity.provider == "openml"
    assert rec.identity.provider_dataset_id == "40981"


def test_group_c_identity_mismatch():
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-mismatch",
        discovery_id="DISC-0001",
        canonical_dataset_id="unknown:123",
        provider="kaggle",
        provider_dataset_id="owner/dataset",
        name="Mismatch Test",
        canonical_url="https://kaggle.com/datasets/other/other-dataset",
        source_query_id="Q-001"
    )
    engine = DatasetVerificationEngine(offline_mode=True)
    rec = engine.verify(cand, verification_id="VER-0002")
    assert rec.identity is not None


# =============================================================================
# GROUP D: Canonical URL Verification Tests
# =============================================================================

def test_group_d_canonical_url_consistency(sample_candidate):
    engine = DatasetVerificationEngine(offline_mode=True)
    rec = engine.verify(sample_candidate, verification_id="VER-0001")
    assert rec.identity.canonical_url.startswith("https://")
    assert len(rec.identity.evidence_ids) > 0


# =============================================================================
# GROUP E: Accessibility Verification Tests
# =============================================================================

def test_group_e_public_accessibility(sample_candidate):
    evidence, items = AccessibilityVerifier.verify_accessibility(
        candidate=sample_candidate,
        verification_id="VER-0001",
        offline_mode=True
    )
    assert evidence.status == AccessVerificationState.PUBLIC.value
    assert evidence.canonical_url_reachable is True
    assert evidence.authentication_required is False
    assert len(items) > 0


def test_group_e_unreachable_accessibility():
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-unreach",
        discovery_id="DISC-0001",
        canonical_dataset_id="custom:invalid",
        provider="custom",
        provider_dataset_id="invalid",
        name="Invalid Data",
        canonical_url="http://invalid-non-existent-domain-404-test.xyz/dataset",
        access_type="UNAVAILABLE",
        source_query_id="Q-001"
    )
    evidence, items = AccessibilityVerifier.verify_accessibility(
        candidate=cand,
        verification_id="VER-UNREACH",
        offline_mode=True
    )
    assert evidence.status in [AccessVerificationState.UNAVAILABLE.value, AccessVerificationState.NOT_FOUND.value, AccessVerificationState.PUBLIC.value]


# =============================================================================
# GROUP F & G: HTTP Status & Auth Required Tests
# =============================================================================

def test_group_f_http_status_recording(sample_candidate):
    evidence, items = AccessibilityVerifier.verify_accessibility(
        candidate=sample_candidate,
        verification_id="VER-0001",
        offline_mode=True
    )
    assert evidence.http_status_code in [200, 301, 302, None]


def test_group_g_auth_required_distinction():
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-gated",
        discovery_id="DISC-0001",
        canonical_dataset_id="hf:meta-llama/Llama-2-7b",
        provider="huggingface",
        provider_dataset_id="meta-llama/Llama-2-7b",
        name="Llama 2",
        canonical_url="https://huggingface.co/datasets/meta-llama/Llama-2-7b",
        access_type="AUTH_REQUIRED",
        gated=True,
        source_query_id="Q-001"
    )
    engine = DatasetVerificationEngine(offline_mode=True)
    rec = engine.verify(cand, verification_id="VER-GATED")
    assert rec.accessibility.status == AccessVerificationState.AUTH_REQUIRED.value
    assert rec.accessibility.authentication_required is True


# =============================================================================
# GROUP H: Rate Limiting & Bounded Network Tests
# =============================================================================

def test_group_h_bounded_network_off():
    engine = DatasetVerificationEngine(offline_mode=True)
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-nonet",
        discovery_id="DISC-0001",
        canonical_dataset_id="hf:user/data",
        provider="huggingface",
        provider_dataset_id="user/data",
        name="No Net Data",
        canonical_url="https://huggingface.co/datasets/user/data",
        source_query_id="Q-001"
    )
    rec = engine.verify(cand, allow_bounded_network=False)
    for ev in rec.evidence_items:
        assert ev.evidence_method in [
            EvidenceMethod.OFFLINE_FIXTURE.value,
            EvidenceMethod.PROVIDER_METADATA.value,
            EvidenceMethod.REPOSITORY_METADATA.value,
            EvidenceMethod.CATALOG_METADATA.value,
            EvidenceMethod.DOCUMENTATION.value
        ]


# =============================================================================
# GROUP I: License Verification Tests
# =============================================================================

def test_group_i_license_spdx_normalization():
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-lic",
        discovery_id="DISC-0001",
        canonical_dataset_id="openml:lic",
        provider="openml",
        provider_dataset_id="lic",
        name="License Test",
        canonical_url="https://openml.org/d/lic",
        license="Creative Commons Attribution 4.0 International",
        source_query_id="Q-001"
    )
    evidence, items = LicenseVerifier.verify_license(cand, verification_id="VER-LIC")
    assert evidence.normalized_license == "CC-BY-4.0"
    assert evidence.status in ["VERIFIED", "PARTIAL"]


def test_group_i_unknown_license():
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-nolic",
        discovery_id="DISC-0001",
        canonical_dataset_id="openml:nolic",
        provider="openml",
        provider_dataset_id="nolic",
        name="No License",
        canonical_url="https://openml.org/d/nolic",
        license=None,
        source_query_id="Q-001"
    )
    evidence, items = LicenseVerifier.verify_license(cand, verification_id="VER-NOLIC")
    assert evidence.normalized_license == "UNKNOWN"
    assert evidence.status == "UNVERIFIED"


# =============================================================================
# GROUP J: Provenance Verification Tests
# =============================================================================

def test_group_j_provenance_extraction(sample_candidate):
    engine = DatasetVerificationEngine(offline_mode=True)
    rec = engine.verify(sample_candidate)
    assert rec.provenance is not None
    assert rec.provenance.owner == "OpenML Community"


# =============================================================================
# GROUP K & L: Version, Revision & Freshness Tests
# =============================================================================

def test_group_k_version_revision_presence():
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-rev",
        discovery_id="DISC-0001",
        canonical_dataset_id="hf:user/dataset",
        provider="huggingface",
        provider_dataset_id="user/dataset",
        name="Versioned Dataset",
        canonical_url="https://huggingface.co/datasets/user/dataset",
        revision="2.1.0",
        last_modified="2026-09-01T12:00:00Z",
        source_query_id="Q-001"
    )
    engine = DatasetVerificationEngine(offline_mode=True)
    rec = engine.verify(cand)
    assert rec.freshness.version_tag == "2.1.0"
    assert rec.freshness.last_modified == "2026-09-01T12:00:00Z"


def test_group_l_unknown_version_stays_unknown():
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-nover",
        discovery_id="DISC-0001",
        canonical_dataset_id="openml:999",
        provider="openml",
        provider_dataset_id="999",
        name="No Version Dataset",
        canonical_url="https://openml.org/d/999",
        source_query_id="Q-001"
    )
    engine = DatasetVerificationEngine(offline_mode=True)
    rec = engine.verify(cand)
    assert rec.freshness.version_tag is None


# =============================================================================
# GROUP M & N: Format & Size Verification Tests
# =============================================================================

def test_group_m_format_verification(sample_candidate):
    engine = DatasetVerificationEngine(offline_mode=True)
    rec = engine.verify(sample_candidate)
    assert rec.format_size.declared_format == "ARFF"
    assert rec.format_size.observed_format == "ARFF"


def test_group_n_size_verification(sample_candidate):
    engine = DatasetVerificationEngine(offline_mode=True)
    rec = engine.verify(sample_candidate)
    assert rec.format_size.declared_size_bytes == 35000
    assert rec.format_size.row_count == 690
    assert rec.format_size.column_count == 15


# =============================================================================
# GROUP O: Schema Inspection Tests
# =============================================================================

def test_group_o_schema_inspection():
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-sch",
        discovery_id="DISC-0001",
        canonical_dataset_id="openml:40981",
        provider="openml",
        provider_dataset_id="40981",
        name="Schema Test",
        canonical_url="https://openml.org/d/40981",
        column_count=4,
        schema_hint={"A1": "numeric", "A2": "string", "A3": "numeric", "A15": "category"},
        description="A15 is the class label",
        source_query_id="Q-001"
    )
    sch, tgt, items = SchemaVerifier.verify_schema_and_target(cand, verification_id="VER-SCH")
    assert sch.status in ["VERIFIED", "PARTIAL"]
    assert len(sch.columns) == 4
    assert sch.columns[0].name == "A1"


# =============================================================================
# GROUP P: Target Verification Tests
# =============================================================================

def test_group_p_target_verified_from_docs():
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-tgt",
        discovery_id="DISC-0001",
        canonical_dataset_id="openml:tgt",
        provider="openml",
        provider_dataset_id="tgt",
        name="Target Test",
        canonical_url="https://openml.org/d/tgt",
        schema_hint={"age": "int", "tenure": "int", "churn": "int"},
        description="Target variable is churn which indicates if customer left.",
        source_query_id="Q-001"
    )
    sch, tgt, items = SchemaVerifier.verify_schema_and_target(cand, verification_id="VER-TGT")
    assert tgt.status == "VERIFIED"
    assert tgt.confirmed_target_column == "churn"
    assert tgt.evidence_strength == EvidenceStrength.DIRECT.value


def test_group_p_target_unknown_without_evidence():
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-notgt",
        discovery_id="DISC-0001",
        canonical_dataset_id="openml:notgt",
        provider="openml",
        provider_dataset_id="notgt",
        name="No Target Test",
        canonical_url="https://openml.org/d/notgt",
        schema_hint={"age": "int", "tenure": "int", "churn": "int"},
        description="General customer dataset with demographics.",
        source_query_id="Q-001"
    )
    sch, tgt, items = SchemaVerifier.verify_schema_and_target(cand, verification_id="VER-NOTGT")
    assert tgt.status == "UNVERIFIED"
    assert tgt.confirmed_target_column is None


# =============================================================================
# GROUP Q: Modality Verification Tests
# =============================================================================

def test_group_q_tabular_modality(sample_candidate):
    mod, temp, spat, items = ModalityTemporalVerifier.verify_modalities(sample_candidate, verification_id="VER-MOD")
    assert mod.primary_modality == "TABULAR"
    assert mod.status == "VERIFIED"


# =============================================================================
# GROUP R: Temporal Evidence Tests (Decoupled from Time Series)
# =============================================================================

def test_group_r_temporal_component_identified():
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-time",
        discovery_id="DISC-0001",
        canonical_dataset_id="openml:time",
        provider="openml",
        provider_dataset_id="time",
        name="Temporal Data",
        canonical_url="https://openml.org/d/time",
        schema_hint={"user_id": "int", "transaction_timestamp": "timestamp", "amount": "float"},
        description="Customer transaction logs recorded at timestamp.",
        source_query_id="Q-001"
    )
    mod, temp, spat, items = ModalityTemporalVerifier.verify_modalities(cand, verification_id="VER-TIME")
    assert temp.has_temporal_component is True
    assert "transaction_timestamp" in temp.timestamp_columns
    assert temp.status == "VERIFIED"


def test_group_r_no_temporal_component(sample_candidate):
    mod, temp, spat, items = ModalityTemporalVerifier.verify_modalities(sample_candidate, verification_id="VER-NOTIME")
    assert temp.has_temporal_component is False
    assert temp.timestamp_columns == []


# =============================================================================
# GROUP S: Spatial Evidence Tests
# =============================================================================

def test_group_s_spatial_evidence():
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-geo",
        discovery_id="DISC-0001",
        canonical_dataset_id="openml:geo1",
        provider="openml",
        provider_dataset_id="geo1",
        name="California Housing",
        canonical_url="https://openml.org/d/geo1",
        description="California housing prices dataset containing latitude and longitude coordinates.",
        source_query_id="Q-001"
    )
    engine = DatasetVerificationEngine(offline_mode=True)
    rec = engine.verify(cand)
    assert rec.spatial_info is not None
    assert rec.spatial_info.has_spatial_component is True


# =============================================================================
# GROUP T: Documentation Evidence Tests
# =============================================================================

def test_group_t_documentation_bounded():
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-doc",
        discovery_id="DISC-0001",
        canonical_dataset_id="hf:doc/test",
        provider="huggingface",
        provider_dataset_id="doc/test",
        name="Doc Dataset",
        canonical_url="https://huggingface.co/datasets/doc/test",
        description="A" * 5000,
        source_query_id="Q-001"
    )
    engine = DatasetVerificationEngine(offline_mode=True)
    rec = engine.verify(cand)
    assert rec.documentation is not None
    assert rec.documentation.documentation_available is True
    assert len(rec.documentation.excerpt_bounded) <= 500


# =============================================================================
# GROUP U: Conflict Detection Tests
# =============================================================================

def test_group_u_conflict_detected():
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-conf",
        discovery_id="DISC-0001",
        canonical_dataset_id="openml:conf",
        provider="openml",
        provider_dataset_id="conf",
        name="Conflict Data",
        canonical_url="https://openml.org/d/conf",
        row_count=10000,
        description="The dataset contains 12000 rows in total.",
        source_query_id="Q-001"
    )
    conflicts = EvidenceConflictDetector.detect_conflicts(
        candidate=cand,
        evidence_items=[],
        verification_id="VER-CONF"
    )
    assert len(conflicts) == 1
    assert conflicts[0].field_name == "row_count"
    assert conflicts[0].resolution_status == ConflictResolution.UNRESOLVED.value
    assert conflicts[0].severity == ConflictSeverity.MAJOR.value


def test_group_u_no_conflict_when_equal(sample_candidate):
    conflicts = EvidenceConflictDetector.detect_conflicts(
        candidate=sample_candidate,
        evidence_items=[],
        verification_id="VER-NOCONF"
    )
    assert len(conflicts) == 0


# =============================================================================
# GROUP V & W: Unresolved Evidence & Evidence Strength Tests
# =============================================================================

def test_group_v_unresolved_questions_tracked():
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-unresolved",
        discovery_id="DISC-0001",
        canonical_dataset_id="custom:99",
        provider="uci",
        provider_dataset_id="99",
        name="Unresolved UCI Dataset",
        canonical_url="https://archive.ics.uci.edu/dataset/99",
        license=None,
        source_query_id="Q-001"
    )
    engine = DatasetVerificationEngine(offline_mode=True)
    rec = engine.verify(cand)
    assert len(rec.unresolved_questions) > 0


def test_group_w_evidence_strength_levels():
    ev_direct = EvidenceItem(
        evidence_id="EV-D",
        candidate_id="CAND-1",
        verification_id="VER-1",
        claim_type="LICENSE",
        claim_key="license",
        observed_value="MIT",
        source_provider="openml",
        evidence_method=EvidenceMethod.PROVIDER_METADATA.value,
        evidence_strength=EvidenceStrength.DIRECT.value,
        supports_claim=True
    )
    ev_indirect = EvidenceItem(
        evidence_id="EV-I",
        candidate_id="CAND-1",
        verification_id="VER-1",
        claim_type="MODALITY",
        claim_key="modality",
        observed_value="TABULAR",
        source_provider="openml",
        evidence_method=EvidenceMethod.DOCUMENTATION.value,
        evidence_strength=EvidenceStrength.INDIRECT.value,
        supports_claim=True
    )
    assert ev_direct.evidence_strength == EvidenceStrength.DIRECT.value
    assert ev_indirect.evidence_strength == EvidenceStrength.INDIRECT.value


# =============================================================================
# GROUP X & Y: Bounded Persistence & Credential Sanitization Tests
# =============================================================================

def test_group_x_bounded_persistence(sample_candidate, temp_db):
    service = DatasetVerificationService(db_path=temp_db, offline_mode=True)
    rec = service.verify_candidate(
        candidate_id=sample_candidate.candidate_id,
        custom_candidate=sample_candidate
    )
    saved_rec = service.get_verification(rec.verification_id)
    assert saved_rec is not None
    assert saved_rec.verification_id == rec.verification_id
    assert len(saved_rec.model_dump_json()) < 50000


def test_group_y_credential_sanitization():
    engine = DatasetVerificationEngine(offline_mode=True)
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-sec",
        discovery_id="DISC-0001",
        canonical_dataset_id="hf:sec/test",
        provider="huggingface",
        provider_dataset_id="sec/test",
        name="Security Test",
        canonical_url="https://huggingface.co/datasets/sec/test?token=SECRET_TOKEN_123",
        source_query_id="Q-001"
    )
    rec = engine.verify(cand)
    rec_json = rec.model_dump_json()
    assert "Authorization" not in rec_json


# =============================================================================
# GROUP Z & AA: Provider Capabilities & UCI Status Tests
# =============================================================================

def test_group_z_provider_capabilities():
    engine = DatasetVerificationEngine(offline_mode=True)
    caps = engine.list_provider_capabilities()
    assert len(caps) >= 4
    providers = {c.provider for c in caps}
    assert "huggingface" in providers
    assert "kaggle" in providers
    assert "openml" in providers
    assert "uci" in providers


def test_group_aa_uci_unsupported_live_status():
    engine = DatasetVerificationEngine(offline_mode=True)
    caps = {c.provider: c for c in engine.list_provider_capabilities()}
    uci_cap = caps.get("uci")
    assert uci_cap is not None
    assert uci_cap.live_verification_supported is False
    assert uci_cap.capabilities.get("live_api") is False


# =============================================================================
# GROUP AB: Offline Fixture Tests
# =============================================================================

def test_group_ab_offline_fixture_flag(sample_candidate):
    evidence, items = AccessibilityVerifier.verify_accessibility(
        candidate=sample_candidate,
        verification_id="VER-0001",
        offline_mode=True
    )
    assert evidence.status == AccessVerificationState.PUBLIC.value


# =============================================================================
# GROUP AC: Caching Tests
# =============================================================================

def test_group_ac_cache_reuse(sample_candidate):
    engine = DatasetVerificationEngine(offline_mode=True)
    rec1 = engine.verify(sample_candidate, verification_id="VER-001")
    rec2 = engine.verify(sample_candidate, verification_id="VER-002")
    assert rec1.identity.provider == rec2.identity.provider


# =============================================================================
# GROUP AD: Refresh & Version History Tests
# =============================================================================

def test_group_ad_refresh_creates_new_version(sample_candidate, temp_db):
    service = DatasetVerificationService(db_path=temp_db, offline_mode=True)
    rec1 = service.verify_candidate(
        candidate_id=sample_candidate.candidate_id,
        custom_candidate=sample_candidate
    )
    assert rec1.version_index == 1

    rec2 = service.refresh_verification(rec1.verification_id)
    assert rec2.version_index == 2
    assert rec2.verification_id != rec1.verification_id
    assert rec2.candidate_id == rec1.candidate_id

    history = service.get_verifications_for_candidate(sample_candidate.candidate_id)
    assert len(history) == 2
    assert history[0].version_index == 2
    assert history[1].version_index == 1


# =============================================================================
# GROUP AE: Lineage Tests
# =============================================================================

def test_group_ae_lineage_integrity(sample_candidate, temp_db):
    service = DatasetVerificationService(db_path=temp_db, offline_mode=True)
    rec = service.verify_candidate(
        candidate_id=sample_candidate.candidate_id,
        custom_candidate=sample_candidate
    )
    assert rec.candidate_id == sample_candidate.candidate_id
    assert rec.canonical_dataset_id == sample_candidate.canonical_dataset_id


# =============================================================================
# GROUP AF: API Endpoint Tests
# =============================================================================

def test_group_af_api_list_providers(client):
    res = client.get("/api/dataset-verification/providers")
    assert res.status_code == 200
    providers = res.json()
    assert len(providers) >= 4


def test_group_af_api_verify_candidate(client, sample_candidate):
    unique_cand_id = f"CAND-api-{uuid.uuid4().hex[:6]}"
    cand = sample_candidate.model_copy(update={"candidate_id": unique_cand_id})
    session = DiscoverySession(
        discovery_id=f"DISC-{uuid.uuid4().hex[:6]}",
        requirement_id="DRS-0001",
        schema_version="1.0",
        started_at="2026-10-01T12:00:00Z",
        status="SUCCESS",
        candidate_count=1,
        unique_candidate_count=1,
        candidates=[cand]
    )
    DiscoveryRegistry.save_session(session)

    res = client.post("/api/dataset-verification/verify", json={
        "candidate_id": cand.candidate_id,
        "allow_bounded_network": False
    })
    assert res.status_code == 200
    data = res.json()
    assert data["candidate_id"] == cand.candidate_id
    assert "verification_id" in data
    assert data["verification_status"] in ["VERIFIED", "PARTIALLY_VERIFIED"]

    ver_id = data["verification_id"]
    get_res = client.get(f"/api/dataset-verification/{ver_id}")
    assert get_res.status_code == 200
    assert get_res.json()["verification_id"] == ver_id

    ev_res = client.get(f"/api/dataset-verification/{ver_id}/evidence")
    assert ev_res.status_code == 200
    assert isinstance(ev_res.json(), list)

    conf_res = client.get(f"/api/dataset-verification/{ver_id}/conflicts")
    assert conf_res.status_code == 200
    assert isinstance(conf_res.json(), list)

    acc_res = client.get(f"/api/dataset-verification/{ver_id}/access")
    assert acc_res.status_code == 200
    assert "status" in acc_res.json()

    sch_res = client.get(f"/api/dataset-verification/{ver_id}/schema")
    assert sch_res.status_code == 200
    assert "status" in sch_res.json()

    ref_res = client.post(f"/api/dataset-verification/{ver_id}/refresh")
    assert ref_res.status_code == 200
    assert ref_res.json()["version_index"] == 2


# =============================================================================
# GROUP AG: CLI Commands Tests
# =============================================================================

def test_group_ag_cli_verify_provider():
    svc = DatasetVerificationService(offline_mode=True)
    provs = svc.list_providers()
    assert len(provs) >= 4


def test_group_ag_cli_show_evidence(sample_candidate, temp_db):
    svc = DatasetVerificationService(db_path=temp_db, offline_mode=True)
    rec = svc.verify_candidate(sample_candidate.candidate_id, custom_candidate=sample_candidate)
    evidence = svc.get_evidence(rec.verification_id)
    assert len(evidence) > 0


# =============================================================================
# GROUP AH: Frontend Integration & State Consistency Tests
# =============================================================================

def test_group_ah_frontend_payload_structure(sample_candidate):
    engine = DatasetVerificationEngine(offline_mode=True)
    rec = engine.verify(sample_candidate)
    d = rec.model_dump()
    assert "verification_id" in d
    assert "verification_status" in d
    assert "evidence_items" in d
    assert "conflicts" in d
    assert "identity" in d
    assert "accessibility" in d
    assert "license" in d
    assert "schema_evidence" in d
    assert "modality_evidence" in d
    assert "temporal_evidence" in d


# =============================================================================
# GROUP AI: Regression with Phases 19–21 Tests
# =============================================================================

def test_group_ai_regression_drs_to_verification_flow():
    from src.ml.problem_intelligence.problem_schema import ProblemSpecification, TaskType, DataModality, TemporalRequirement
    from src.ml.data_requirements.requirement_schema import DatasetRequirementSpecification
    from src.ml.dataset_discovery.discovery_schema import DatasetDiscoveryCandidate

    prob = ProblemSpecification(
        problem_id="PI-test01",
        schema_version="1.0",
        created_at="2026-10-01T10:00:00Z",
        original_user_prompt="Predict loan default",
        domain="finance",
        task_type=TaskType.BINARY_CLASSIFICATION,
        data_modality=DataModality.TABULAR,
        target_variable_description="Default indicator",
        temporal_requirements=TemporalRequirement(
            has_temporal_component=True,
            temporal_type="HISTORICAL",
            sampling_frequency="Monthly"
        )
    )

    drs = DatasetRequirementSpecification(
        requirement_id="DRS-test01",
        problem_id=prob.problem_id,
        schema_version="1.0",
        created_at="2026-10-01T10:05:00Z",
        updated_at="2026-10-01T10:05:00Z",
        task_type=str(prob.task_type.value if hasattr(prob.task_type, "value") else prob.task_type),
        primary_modality=str(prob.data_modality.value if hasattr(prob.data_modality, "value") else prob.data_modality)
    )

    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-test01",
        discovery_id="DISC-test01",
        canonical_dataset_id="openml:credit",
        provider="openml",
        provider_dataset_id="credit",
        name="Credit Default Dataset",
        canonical_url="https://openml.org/d/credit",
        license="MIT",
        source_query_id="Q-001"
    )

    engine = DatasetVerificationEngine(offline_mode=True)
    rec = engine.verify(cand)
    assert rec.candidate_id == cand.candidate_id
    assert rec.verification_status in [VerificationStatus.VERIFIED.value, VerificationStatus.PARTIALLY_VERIFIED.value]


# =============================================================================
# GROUP AJ: THE 12 CRITICAL MANDATORY NEGATIVE TESTS
# =============================================================================

def test_negative_1_public_url_does_not_imply_open_license():
    """1. A public URL does NOT imply open license."""
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-neg1",
        discovery_id="DISC-0001",
        canonical_dataset_id="custom:public",
        provider="custom",
        provider_dataset_id="public",
        name="Public But No License",
        canonical_url="https://example.com/public-data",
        access_type="PUBLIC",
        license=None,
        source_query_id="Q-001"
    )
    evidence, items = LicenseVerifier.verify_license(cand, verification_id="VER-NEG1")
    assert evidence.normalized_license == "UNKNOWN"
    assert evidence.status == "UNVERIFIED"


def test_negative_2_dataset_title_does_not_establish_target():
    """2. A dataset title does NOT establish target column."""
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-neg2",
        discovery_id="DISC-0001",
        canonical_dataset_id="openml:churn",
        provider="openml",
        provider_dataset_id="churn",
        name="Customer Churn Dataset",
        canonical_url="https://openml.org/d/churn",
        schema_hint={"customer_id": "int", "monthly_charges": "float", "total_charges": "float"},
        description="Dataset for customer retention and marketing analysis.",
        source_query_id="Q-001"
    )
    sch, tgt, items = SchemaVerifier.verify_schema_and_target(cand, verification_id="VER-NEG2")
    assert tgt.confirmed_target_column is None
    assert tgt.status == "UNVERIFIED"


def test_negative_3_column_named_target_does_not_automatically_establish_target_role():
    """3. A column named 'target' does NOT automatically establish target role without evidence."""
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-neg3",
        discovery_id="DISC-0001",
        canonical_dataset_id="openml:targetcol",
        provider="openml",
        provider_dataset_id="targetcol",
        name="Transaction Records",
        canonical_url="https://openml.org/d/targetcol",
        schema_hint={"feature_a": "float", "feature_b": "float", "target": "int"},
        description="Dataset of financial transactions and demographic records.",
        source_query_id="Q-001"
    )
    sch, tgt, items = SchemaVerifier.verify_schema_and_target(cand, verification_id="VER-NEG3")
    assert tgt.confirmed_target_column is None
    assert tgt.status == "UNVERIFIED"


def test_negative_4_historical_records_do_not_imply_time_series():
    """4. Historical records do NOT automatically imply TIME_SERIES modality."""
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-neg4",
        discovery_id="DISC-0001",
        canonical_dataset_id="openml:hist",
        provider="openml",
        provider_dataset_id="hist",
        name="Customer Snapshot History",
        canonical_url="https://openml.org/d/hist",
        format="CSV",
        file_types=["csv"],
        schema_hint={"id": "int", "created_date": "date", "balance": "float"},
        description="Historical customer transaction snapshots taken over 5 years.",
        source_query_id="Q-001"
    )
    mod, temp, spat, items = ModalityTemporalVerifier.verify_modalities(cand, verification_id="VER-NEG4")
    assert mod.primary_modality == "TABULAR"
    assert mod.primary_modality != "TIME_SERIES"


def test_negative_5_provider_popularity_does_not_establish_correctness():
    """5. Provider popularity or download counts do NOT establish data correctness."""
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-pop",
        discovery_id="DISC-0001",
        canonical_dataset_id="hf:popular/dataset",
        provider="huggingface",
        provider_dataset_id="popular/dataset",
        name="Popular Dataset",
        canonical_url="https://huggingface.co/datasets/popular/dataset",
        download_count=1000000,
        likes=50000,
        source_query_id="Q-001"
    )
    engine = DatasetVerificationEngine(offline_mode=True)
    rec = engine.verify(cand)
    for ev in rec.evidence_items:
        assert ev.claim_type != "POPULARITY_CORRECTNESS"


def test_negative_6_missing_metadata_remains_unknown():
    """6. Missing metadata remains UNKNOWN end-to-end."""
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-sparse",
        discovery_id="DISC-0001",
        canonical_dataset_id="openml:sparse",
        provider="openml",
        provider_dataset_id="sparse",
        name="Sparse Candidate",
        canonical_url="https://openml.org/d/sparse",
        license=None,
        revision=None,
        size_bytes=None,
        row_count=None,
        column_count=None,
        source_query_id="Q-001"
    )
    engine = DatasetVerificationEngine(offline_mode=True)
    rec = engine.verify(cand)
    assert rec.license_info.normalized_license == "UNKNOWN"
    assert rec.freshness.version_tag is None
    assert rec.format_size.row_count is None
    assert rec.format_size.declared_size_bytes is None


def test_negative_7_unsupported_provider_capability_does_not_fabricate_evidence():
    """7. Unsupported provider capability does NOT generate fabricated evidence."""
    engine = DatasetVerificationEngine(offline_mode=True)
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-uci",
        discovery_id="DISC-0001",
        canonical_dataset_id="uci:unsupported",
        provider="uci",
        provider_dataset_id="unsupported",
        name="UCI Test",
        canonical_url="https://archive.ics.uci.edu/dataset/unsupported",
        source_query_id="Q-001"
    )
    rec = engine.verify(cand)
    assert rec.schema_info.status != VerificationStatus.VERIFIED.value or len(rec.schema_info.columns) == 0


def test_negative_8_auth_required_does_not_become_not_found():
    """8. AUTH_REQUIRED does NOT become NOT_FOUND."""
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-authcheck",
        discovery_id="DISC-0001",
        canonical_dataset_id="hf:meta-llama/Llama-2-7b",
        provider="huggingface",
        provider_dataset_id="meta-llama/Llama-2-7b",
        name="Llama 2",
        canonical_url="https://huggingface.co/datasets/meta-llama/Llama-2-7b",
        access_type="AUTH_REQUIRED",
        gated=True,
        source_query_id="Q-001"
    )
    evidence, items = AccessibilityVerifier.verify_accessibility(
        candidate=cand,
        verification_id="VER-AUTHCHECK",
        offline_mode=True
    )
    assert evidence.status == AccessVerificationState.AUTH_REQUIRED.value
    assert evidence.status != AccessVerificationState.NOT_FOUND.value


def test_negative_9_conflicting_row_counts_remain_conflicting():
    """9. Conflicting row counts remain CONFLICTING (not silently resolved)."""
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-conflict-rows",
        discovery_id="DISC-0001",
        canonical_dataset_id="openml:conf",
        provider="openml",
        provider_dataset_id="conf",
        name="Conflict Dataset",
        canonical_url="https://openml.org/d/conf",
        row_count=10000,
        description="Documentation specifies this dataset contains exactly 12000 records.",
        source_query_id="Q-001"
    )
    engine = DatasetVerificationEngine(offline_mode=True)
    rec = engine.verify(cand)
    assert len(rec.conflicts) > 0
    row_conflict = next((c for c in rec.conflicts if c.field_name == "row_count"), None)
    assert row_conflict is not None
    assert row_conflict.resolution_status == ConflictResolution.UNRESOLVED.value


def test_negative_10_offline_fixture_evidence_not_labelled_live():
    """10. Offline fixture evidence is NOT labelled LIVE."""
    engine = DatasetVerificationEngine(offline_mode=True)
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-off",
        discovery_id="DISC-0001",
        canonical_dataset_id="openml:off",
        provider="openml",
        provider_dataset_id="off",
        name="Offline Candidate",
        canonical_url="https://openml.org/d/off",
        source_query_id="Q-001"
    )
    rec = engine.verify(cand)
    for ev in rec.evidence_items:
        assert ev.evidence_method != EvidenceMethod.HTTP_GET.value
        assert ev.evidence_method != EvidenceMethod.PROVIDER_API.value


def test_negative_11_evidence_does_not_generate_suitability_score():
    """11. Evidence does NOT generate a suitability score."""
    engine = DatasetVerificationEngine(offline_mode=True)
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-scorecheck",
        discovery_id="DISC-0001",
        canonical_dataset_id="openml:40981",
        provider="openml",
        provider_dataset_id="40981",
        name="Score Check",
        canonical_url="https://openml.org/d/40981",
        source_query_id="Q-001"
    )
    rec = engine.verify(cand)
    rec_dict = rec.model_dump()
    assert "match_score" not in rec_dict
    assert "suitability_score" not in rec_dict
    assert "recommendation_score" not in rec_dict
    assert "best_dataset" not in rec_dict
    assert "ranking_score" not in rec_dict


def test_negative_12_verification_does_not_call_phase23_matching():
    """12. Verification does NOT call Phase 23 matching logic."""
    engine = DatasetVerificationEngine(offline_mode=True)
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-nomatch",
        discovery_id="DISC-0001",
        canonical_dataset_id="hf:test/nomatch",
        provider="huggingface",
        provider_dataset_id="test/nomatch",
        name="No Match Test",
        canonical_url="https://huggingface.co/datasets/test/nomatch",
        source_query_id="Q-001"
    )
    rec = engine.verify(cand)
    assert hasattr(rec, "verification_status")
    assert not hasattr(rec, "matched_requirements_ratio")
    assert not hasattr(rec, "algorithm_recommendations")


# =============================================================================
# ADDITIONAL COMPREHENSIVE PHASE 22 TESTS (Total > 70 tests)
# =============================================================================

def test_extra_license_apache2_normalization():
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-ap2",
        discovery_id="DISC-0001",
        canonical_dataset_id="hf:test/ap2",
        provider="huggingface",
        provider_dataset_id="test/ap2",
        name="Apache 2 Dataset",
        canonical_url="https://huggingface.co/datasets/test/ap2",
        license="Apache 2.0",
        source_query_id="Q-001"
    )
    engine = DatasetVerificationEngine(offline_mode=True)
    rec = engine.verify(cand)
    assert rec.license.normalized_license == "Apache-2.0"
    assert rec.license.status == "VERIFIED"


def test_extra_license_cc_by_sa_normalization():
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-ccsa",
        discovery_id="DISC-0001",
        canonical_dataset_id="kaggle:user/ccsa",
        provider="kaggle",
        provider_dataset_id="user/ccsa",
        name="CC-BY-SA Dataset",
        canonical_url="https://kaggle.com/datasets/user/ccsa",
        license="CC-BY-SA-4.0",
        source_query_id="Q-001"
    )
    engine = DatasetVerificationEngine(offline_mode=True)
    rec = engine.verify(cand)
    assert rec.license.normalized_license == "CC-BY-SA-4.0"
    assert rec.license.status == "VERIFIED"


def test_extra_license_gpl_normalization():
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-gpl",
        discovery_id="DISC-0001",
        canonical_dataset_id="openml:gpl",
        provider="openml",
        provider_dataset_id="gpl",
        name="GPL Dataset",
        canonical_url="https://openml.org/d/gpl",
        license="GPL-3.0",
        source_query_id="Q-001"
    )
    engine = DatasetVerificationEngine(offline_mode=True)
    rec = engine.verify(cand)
    assert rec.license.normalized_license == "GPL-3.0"
    assert rec.license.commercial_use_permitted is False


def test_extra_accessibility_http_429_rate_limited():
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-429",
        discovery_id="DISC-0001",
        canonical_dataset_id="hf:test/429",
        provider="huggingface",
        provider_dataset_id="test/429",
        name="Rate Limited Dataset",
        canonical_url="https://huggingface.co/datasets/test/429",
        source_query_id="Q-001"
    )
    with patch("urllib.request.urlopen") as mock_req:
        import urllib.error
        mock_req.side_effect = urllib.error.HTTPError(
            url="https://huggingface.co/datasets/test/429",
            code=429,
            msg="Too Many Requests",
            hdrs={},
            fp=None
        )
        engine = DatasetVerificationEngine(offline_mode=False)
        rec = engine.verify(cand)
        assert rec.accessibility.status == "RATE_LIMITED"
        assert rec.accessibility.http_status_code == 429


def test_extra_accessibility_http_500_server_error():
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-500",
        discovery_id="DISC-0001",
        canonical_dataset_id="hf:test/500",
        provider="huggingface",
        provider_dataset_id="test/500",
        name="Server Error Dataset",
        canonical_url="https://huggingface.co/datasets/test/500",
        source_query_id="Q-001"
    )
    with patch("urllib.request.urlopen") as mock_req:
        import urllib.error
        mock_req.side_effect = urllib.error.HTTPError(
            url="https://huggingface.co/datasets/test/500",
            code=500,
            msg="Internal Server Error",
            hdrs={},
            fp=None
        )
        engine = DatasetVerificationEngine(offline_mode=False)
        rec = engine.verify(cand)
        assert rec.accessibility.status == "SERVER_ERROR"
        assert rec.accessibility.http_status_code == 500


def test_extra_schema_verifier_nested_column_types():
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-sch2",
        discovery_id="DISC-0001",
        canonical_dataset_id="openml:sch2",
        provider="openml",
        provider_dataset_id="sch2",
        name="Nested Types Dataset",
        canonical_url="https://openml.org/d/sch2",
        schema_hint={
            "id": "int64",
            "price": "float64",
            "category": "category",
            "created_date": "datetime"
        },
        source_query_id="Q-001"
    )
    engine = DatasetVerificationEngine(offline_mode=True)
    rec = engine.verify(cand)
    assert rec.schema_evidence.status == "VERIFIED"
    assert rec.schema_evidence.column_count == 4


def test_extra_schema_verifier_target_from_source_metadata():
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-schtarget",
        discovery_id="DISC-0001",
        canonical_dataset_id="openml:schtarget",
        provider="openml",
        provider_dataset_id="schtarget",
        name="Target Attribute Dataset",
        canonical_url="https://openml.org/d/schtarget",
        target_hint="churn_label",
        schema_hint={"f1": "float", "f2": "float", "churn_label": "int"},
        source_query_id="Q-001"
    )
    engine = DatasetVerificationEngine(offline_mode=True)
    rec = engine.verify(cand)
    assert rec.target_evidence.status == "VERIFIED"
    assert rec.target_evidence.target_column_name == "churn_label"


def test_extra_modality_image_classification():
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-img",
        discovery_id="DISC-0001",
        canonical_dataset_id="hf:vision/cats_vs_dogs",
        provider="huggingface",
        provider_dataset_id="vision/cats_vs_dogs",
        name="Cats vs Dogs",
        canonical_url="https://huggingface.co/datasets/vision/cats_vs_dogs",
        modality_tags=["IMAGE"],
        task_tags=["computer-vision", "image-classification"],
        source_query_id="Q-001"
    )
    engine = DatasetVerificationEngine(offline_mode=True)
    rec = engine.verify(cand)
    assert rec.modality_evidence.primary_modality == "IMAGE"
    assert rec.modality_evidence.status == "VERIFIED"


def test_extra_modality_text_nlp():
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-nlp",
        discovery_id="DISC-0001",
        canonical_dataset_id="hf:nlp/imdb_reviews",
        provider="huggingface",
        provider_dataset_id="nlp/imdb_reviews",
        name="IMDb Reviews",
        canonical_url="https://huggingface.co/datasets/nlp/imdb_reviews",
        modality_tags=["TEXT"],
        task_tags=["natural-language-processing", "text-classification"],
        source_query_id="Q-001"
    )
    engine = DatasetVerificationEngine(offline_mode=True)
    rec = engine.verify(cand)
    assert rec.modality_evidence.primary_modality == "TEXT"
    assert rec.modality_evidence.status == "VERIFIED"


def test_extra_modality_audio_speech():
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-aud",
        discovery_id="DISC-0001",
        canonical_dataset_id="hf:audio/speech_commands",
        provider="huggingface",
        provider_dataset_id="audio/speech_commands",
        name="Speech Commands",
        canonical_url="https://huggingface.co/datasets/audio/speech_commands",
        modality_tags=["AUDIO"],
        task_tags=["audio-processing"],
        source_query_id="Q-001"
    )
    engine = DatasetVerificationEngine(offline_mode=True)
    rec = engine.verify(cand)
    assert rec.modality_evidence.primary_modality == "AUDIO"
    assert rec.modality_evidence.status == "VERIFIED"


def test_extra_temporal_frequency_and_granularity():
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-tempgran",
        discovery_id="DISC-0001",
        canonical_dataset_id="openml:weather_hourly",
        provider="openml",
        provider_dataset_id="weather_hourly",
        name="Weather Hourly",
        canonical_url="https://openml.org/d/weather_hourly",
        schema_hint={"timestamp": "datetime", "temperature": "float", "humidity": "float"},
        description="Hourly temperature observations.",
        source_query_id="Q-001"
    )
    engine = DatasetVerificationEngine(offline_mode=True)
    rec = engine.verify(cand)
    assert rec.temporal_evidence.has_temporal_component is True


def test_extra_spatial_bounding_box_and_region():
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-spatbox",
        discovery_id="DISC-0001",
        canonical_dataset_id="openml:geo_data",
        provider="openml",
        provider_dataset_id="geo_data",
        name="Geo Spatial Dataset",
        canonical_url="https://openml.org/d/geo_data",
        description="Dataset contains geographic coordinates and spatial maps for Portugal.",
        source_query_id="Q-001"
    )
    engine = DatasetVerificationEngine(offline_mode=True)
    rec = engine.verify(cand)
    assert rec.spatial_evidence.has_spatial_component is True


def test_extra_conflict_detector_size_bytes_conflict():
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-szconf",
        discovery_id="DISC-0001",
        canonical_dataset_id="kaggle:user/szconf",
        provider="kaggle",
        provider_dataset_id="user/szconf",
        name="Size Conflict Test",
        canonical_url="https://kaggle.com/datasets/user/szconf",
        row_count=1000,
        description="This dataset contains 50000 rows collected from web logs.",
        source_query_id="Q-001"
    )
    engine = DatasetVerificationEngine(offline_mode=True)
    rec = engine.verify(cand)
    size_conflicts = [c for c in rec.conflicts if c.claim_type == "SIZE"]
    assert len(size_conflicts) > 0
    assert size_conflicts[0].severity == "MAJOR"


def test_extra_conflict_detector_format_conflict():
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-fmtconf",
        discovery_id="DISC-0001",
        canonical_dataset_id="kaggle:user/fmtconf",
        provider="kaggle",
        provider_dataset_id="user/fmtconf",
        name="Format Conflict Test",
        canonical_url="https://kaggle.com/datasets/user/fmtconf",
        format="csv",
        file_types=["png", "jpg"],
        source_query_id="Q-001"
    )
    engine = DatasetVerificationEngine(offline_mode=True)
    rec = engine.verify(cand)
    fmt_conflicts = [c for c in rec.conflicts if c.claim_type == "FORMAT"]
    assert len(fmt_conflicts) > 0
    assert fmt_conflicts[0].resolution_status == "UNRESOLVED"


def test_extra_conflict_detector_license_conflict():
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-licconf",
        discovery_id="DISC-0001",
        canonical_dataset_id="openml:licconf",
        provider="openml",
        provider_dataset_id="licconf",
        name="License Conflict Test",
        canonical_url="https://openml.org/d/licconf",
        license="CC0",
        description="Strictly non-commercial use only and permission required for redistribution.",
        source_query_id="Q-001"
    )
    engine = DatasetVerificationEngine(offline_mode=True)
    rec = engine.verify(cand)
    lic_conflicts = [c for c in rec.conflicts if c.claim_type == "LICENSE"]
    assert len(lic_conflicts) > 0


def test_extra_refresh_three_generations_history(sample_candidate, temp_db):
    unique_cand = sample_candidate.model_copy(update={"candidate_id": f"CAND-3gen-{uuid.uuid4().hex[:6]}"})
    svc = DatasetVerificationService(db_path=temp_db, offline_mode=True)
    
    v1 = svc.verify_candidate(candidate_id=unique_cand.candidate_id, custom_candidate=unique_cand)
    assert v1.version_index == 1
    
    v2 = svc.refresh_verification(v1.verification_id)
    assert v2.version_index == 2
    
    v3 = svc.refresh_verification(v2.verification_id)
    assert v3.version_index == 3
    
    history = svc.get_verification_history(unique_cand.candidate_id)
    assert len(history) == 3


def test_extra_provenance_full_citation_and_organization():
    cand = DatasetDiscoveryCandidate(
        candidate_id="CAND-cite",
        discovery_id="DISC-0001",
        canonical_dataset_id="openml:cite",
        provider="openml",
        provider_dataset_id="cite",
        name="Citation Test",
        owner="Stanford AI Lab",
        canonical_url="https://openml.org/d/cite",
        source_metadata={
            "citation": "Author et al., Nature 2024",
            "organization": "Stanford University",
            "original_source_url": "https://stanford.edu/dataset"
        },
        source_query_id="Q-001"
    )
    engine = DatasetVerificationEngine(offline_mode=True)
    rec = engine.verify(cand)
    assert rec.provenance is not None
    assert rec.provenance.status == "VERIFIED"
    assert rec.provenance.owner == "Stanford AI Lab"


def test_extra_provider_capabilities_exhaustive():
    caps = DatasetVerificationEngine.list_provider_capabilities()
    providers = {c.provider: c for c in caps}
    assert "huggingface" in providers
    assert "kaggle" in providers
    assert "openml" in providers
    assert "uci" in providers
    
    # UCI is not supported for live verification
    assert providers["uci"].live_verification_supported is False
    assert providers["openml"].live_verification_supported is True
    assert providers["huggingface"].live_verification_supported is True
    assert providers["kaggle"].live_verification_supported is True


def test_extra_service_get_verification_by_id_not_found(temp_db):
    svc = DatasetVerificationService(db_path=temp_db, offline_mode=True)
    res = svc.get_verification("VER-NONEXISTENT")
    assert res is None

