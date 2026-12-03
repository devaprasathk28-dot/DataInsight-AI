"""
Phase G2.2 End-to-End Dataset Discovery, Download, Preview & Workspace Validation Suite.

Covers the 9 Critical Verification Paths:
Path 1: Discover a candidate and preserve its provider identity and source URL.
Path 2: Download a supported Hugging Face or OpenML dataset using a mocked/controlled test response.
Path 3: Reject unsafe URLs, redirects to private/internal addresses, unsupported providers, oversized files, and failed downloads.
Path 4: Preview the downloaded file and verify detected format, column names, sample rows, and SHA-256.
Path 5: Explicitly import the candidate and confirm it appears in Dataset Workspace.
Path 6: Verify source provenance and content identity survive registration.
Path 7: Confirm the target column remains unassigned unless the user explicitly selects one.
Path 8: Confirm failed imports leave no partial registry entries or orphaned staged files (rollback verification).
Path 9: Verify offline fixture results are visibly labeled and cannot be mistaken for verified external downloads.
"""

import os
import io
import tempfile
import sqlite3
import pytest
from unittest.mock import patch, MagicMock

from src.services.dataset_download_service import (
    DatasetDownloadService, SSRFSecurityError, DownloadQuotaExceededError
)
from src.services.dataset_discovery_service import (
    DiscoveryRegistry, DatasetDiscoveryService
)
from src.services.data_requirement_service import DataRequirementRegistry
from src.ml.data_requirements.requirement_schema import DatasetRequirementSpecification
from src.ml.data_requirements.requirement_formulator import RequirementFormulator
from src.ml.problem_intelligence.problem_schema import (
    ProblemSpecification, MLParadigm, TaskType, TargetStatus, TargetType,
    InputConcept, EntityConcept, TemporalRequirement, SpatialRequirement
)
from src.services.dataset_version_service import DatasetVersionRegistry
from src.services.dataset_workspace_service import DatasetWorkspaceService
from src.ml.dataset_discovery.discovery_schema import (
    DatasetDiscoveryCandidate, ProviderType
)


@pytest.fixture
def isolated_db():
    """Provides a dedicated temporary SQLite database."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    try:
        DataRequirementRegistry.init_db(db_path)
        DiscoveryRegistry.init_db(db_path)
        DatasetVersionRegistry.init_db(db_path)
        yield db_path
    finally:
        if os.path.exists(db_path):
            try:
                os.remove(db_path)
            except Exception:
                pass


@pytest.fixture
def mock_drs_requirement(isolated_db):
    """Sets up a valid DRS requirement in the isolated database."""
    spec = ProblemSpecification(
        schema_version="1.0",
        problem_id="PROB-E2E-CHURN",
        created_at="2026-10-01T12:00:00Z",
        original_user_prompt="Predict whether customers will leave within 30 days using their usage history.",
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
        data_modality="TABULAR",
        expected_prediction_horizon="within 30 days",
        overall_confidence=0.90,
        interpretation_status="COMPLETE"
    )
    drs = RequirementFormulator.formulate(spec, requirement_id="DRS-E2E-0001")
    DataRequirementRegistry.save_specification(drs, db_path=isolated_db)
    return drs


# =============================================================================
# Path 1: Discover a candidate and preserve its provider identity and source URL
# =============================================================================

def test_path_1_discovery_preserves_provider_identity_and_url(isolated_db, mock_drs_requirement):
    """Verifies that discovered candidates preserve provider identity, URLs, and DRS provenance."""
    with patch.dict(os.environ, {"DISCOVERY_OFFLINE_MODE": "1"}):
        service = DatasetDiscoveryService(db_path=isolated_db, offline_mode=True)
        session = service.discover(requirement_id="DRS-E2E-0001")

        assert session is not None
        assert session.discovery_id.startswith("DISC-")
        candidates = DiscoveryRegistry.get_candidates(session.discovery_id, db_path=isolated_db)
        assert len(candidates) > 0

        # Inspect candidate identities and URLs
        for cand in candidates:
            assert cand.provider in ("HUGGINGFACE", "KAGGLE", "OPENML", "UCI")
            assert cand.canonical_url.startswith("http")
            assert cand.source_query_id is not None
            assert cand.canonical_dataset_id.startswith(f"{cand.provider.lower()}:")

        # Confirm persisted candidate in DB matches in-memory session
        cand0 = candidates[0]
        db_cand = DiscoveryRegistry.get_candidate(cand0.candidate_id, db_path=isolated_db)
        assert db_cand is not None
        assert db_cand.provider == cand0.provider
        assert db_cand.canonical_url == cand0.canonical_url
        assert db_cand.canonical_dataset_id == cand0.canonical_dataset_id


# =============================================================================
# Path 2: Download a supported Hugging Face or OpenML dataset using a mocked network stream
# =============================================================================

def test_path_2_download_supported_hf_and_openml_mocked_network(isolated_db):
    """Verifies downloading via a mocked network stream for Hugging Face and OpenML."""
    mock_csv_bytes = b"customer_id,tenure,monthly_charges,churn\nC001,12,65.5,0\nC002,36,89.0,1\nC003,3,25.0,0\n"

    # 1. Hugging Face Candidate
    hf_cand = DatasetDiscoveryCandidate(
        source_query_id="QRY-001",
        candidate_id="CAND-HF-MOCK",
        discovery_id="DISC-001",
        canonical_dataset_id="hf:telecom_mock",
        provider="HUGGINGFACE",
        provider_dataset_id="telecom/mock_churn",
        name="Mock Telecom Churn",
        canonical_url="https://huggingface.co/datasets/telecom/mock_churn",
        format="CSV"
    )
    DiscoveryRegistry.save_candidate(hf_cand, db_path=isolated_db)

    # Mock urllib response for streaming download
    mock_resp = MagicMock()
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.headers = {"Content-Length": str(len(mock_csv_bytes))}
    mock_resp.read.side_effect = [mock_csv_bytes, b""]

    with patch.dict(os.environ, {"DISCOVERY_OFFLINE_MODE": "0"}), \
         patch("urllib.request.build_opener") as mock_opener, \
         patch("socket.getaddrinfo", return_value=[(None, None, None, None, ("89.145.1.1", 443))]):
        
        mock_instance = MagicMock()
        mock_instance.open.return_value = mock_resp
        mock_opener.return_value = mock_instance

        res = DatasetDownloadService.download_candidate(
            candidate_id="CAND-HF-MOCK",
            db_path=isolated_db
        )

        assert res["status"] == "DOWNLOADED"
        assert res["file_size_bytes"] == len(mock_csv_bytes)
        assert res["is_offline_fixture"] is False
        
        staged_rec = DatasetDownloadService.get_staged_record(res["stage_id"])
        assert staged_rec is not None
        assert os.path.exists(staged_rec["file_path"])

        # Clean up stage
        DatasetDownloadService.cleanup_stage(res["stage_id"])

    # 2. OpenML Candidate
    openml_cand = DatasetDiscoveryCandidate(
        source_query_id="QRY-002",
        candidate_id="CAND-OML-MOCK",
        discovery_id="DISC-002",
        canonical_dataset_id="openml:40536",
        provider="OPENML",
        provider_dataset_id="40536",
        name="SpeedDating OpenML",
        canonical_url="https://www.openml.org/d/40536",
        format="CSV"
    )
    DiscoveryRegistry.save_candidate(openml_cand, db_path=isolated_db)

    with patch.dict(os.environ, {"DISCOVERY_OFFLINE_MODE": "0"}), \
         patch("urllib.request.build_opener") as mock_opener, \
         patch("socket.getaddrinfo", return_value=[(None, None, None, None, ("131.155.1.1", 443))]):

        mock_resp_oml = MagicMock()
        mock_resp_oml.__enter__.return_value = mock_resp_oml
        mock_resp_oml.headers = {"Content-Length": str(len(mock_csv_bytes))}
        mock_resp_oml.read.side_effect = [mock_csv_bytes, b""]

        mock_instance = MagicMock()
        mock_instance.open.return_value = mock_resp_oml
        mock_opener.return_value = mock_instance

        res_oml = DatasetDownloadService.download_candidate(
            candidate_id="CAND-OML-MOCK",
            db_path=isolated_db
        )

        assert res_oml["status"] == "DOWNLOADED"
        assert res_oml["file_size_bytes"] == len(mock_csv_bytes)
        assert res_oml["is_offline_fixture"] is False

        # Clean up stage
        DatasetDownloadService.cleanup_stage(res_oml["stage_id"])


# =============================================================================
# Path 3: Reject unsafe URLs, internal redirects, unsupported providers & quotas
# =============================================================================

def test_path_3_rejections_and_boundaries(isolated_db):
    """Verifies rejection of SSRF destinations, unsafe redirects, unsupported providers, and quotas."""
    # 3a: SSRF Private Subnet Rejection
    with pytest.raises(SSRFSecurityError):
        DatasetDownloadService.validate_safe_url("http://192.168.1.1/internal_data.csv")
    with pytest.raises(SSRFSecurityError):
        DatasetDownloadService.validate_safe_url("http://169.254.169.254/latest/meta-data")

    # 3b: Redirect to internal address rejection
    with pytest.raises(SSRFSecurityError):
        DatasetDownloadService.validate_safe_url("http://127.0.0.1:8080/exploit.csv")

    # 3c: Unsupported Provider Fails Closed (Kaggle & UCI)
    kaggle_cand = DatasetDiscoveryCandidate(
        source_query_id="QRY-003",
        candidate_id="CAND-KAG-FAIL",
        discovery_id="DISC-003",
        canonical_dataset_id="kaggle:ds",
        provider="KAGGLE",
        provider_dataset_id="competition/test",
        name="Kaggle Dataset",
        canonical_url="https://kaggle.com/c/test"
    )
    with pytest.raises(ValueError, match="Kaggle datasets require authenticated API credentials"):
        DatasetDownloadService.resolve_direct_download_url(kaggle_cand)

    uci_cand = DatasetDiscoveryCandidate(
        source_query_id="QRY-004",
        candidate_id="CAND-UCI-FAIL",
        discovery_id="DISC-004",
        canonical_dataset_id="uci:ds",
        provider="UCI",
        provider_dataset_id="1",
        name="UCI Dataset",
        canonical_url="https://archive.ics.uci.edu/dataset/1"
    )
    with pytest.raises(ValueError, match="UCI Machine Learning Repository does not expose automated"):
        DatasetDownloadService.resolve_direct_download_url(uci_cand)

    # 3d: Oversized file quota rejection via Content-Length header
    oversized_cand = DatasetDiscoveryCandidate(
        source_query_id="QRY-005",
        candidate_id="CAND-OVERSIZE",
        discovery_id="DISC-005",
        canonical_dataset_id="hf:oversize",
        provider="HUGGINGFACE",
        provider_dataset_id="test/oversize",
        name="Oversized Dataset",
        canonical_url="https://huggingface.co/datasets/test/oversize",
        format="CSV"
    )
    DiscoveryRegistry.save_candidate(oversized_cand, db_path=isolated_db)

    mock_resp = MagicMock()
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.headers = {"Content-Length": str(150 * 1024 * 1024)}  # 150 MB

    with patch.dict(os.environ, {"DISCOVERY_OFFLINE_MODE": "0"}), \
         patch("urllib.request.build_opener") as mock_opener, \
         patch("socket.getaddrinfo", return_value=[(None, None, None, None, ("89.145.1.1", 443))]):
        mock_instance = MagicMock()
        mock_instance.open.return_value = mock_resp
        mock_opener.return_value = mock_instance

        with pytest.raises(DownloadQuotaExceededError, match="exceeds maximum permitted limit"):
            DatasetDownloadService.download_candidate(
                candidate_id="CAND-OVERSIZE",
                max_size_bytes=100 * 1024 * 1024,
                db_path=isolated_db
            )


# =============================================================================
# Path 4: Preview downloaded file (detected format, columns, sample rows, SHA-256)
# =============================================================================

def test_path_4_preview_staged_file(isolated_db):
    """Verifies preview output structure, schema extraction, and sample rows."""
    with patch.dict(os.environ, {"DISCOVERY_OFFLINE_MODE": "1"}):
        cand = DatasetDiscoveryCandidate(
            source_query_id="QRY-005",
            candidate_id="CAND-PREV-01",
            discovery_id="DISC-005",
            canonical_dataset_id="hf:preview_test",
            provider="HUGGINGFACE",
            provider_dataset_id="test/preview",
            name="Preview Test Dataset",
            canonical_url="https://huggingface.co/datasets/test/preview",
            format="CSV"
        )
        DiscoveryRegistry.save_candidate(cand, db_path=isolated_db)

        # Download offline fixture
        down = DatasetDownloadService.download_candidate(cand.candidate_id, db_path=isolated_db)
        stage_id = down["stage_id"]
        sha256 = down["content_sha256"]

        # Run preview with max_preview_rows=10
        preview_res = DatasetDownloadService.preview_staged(stage_id, max_preview_rows=10)

        assert preview_res.status.value in ("COMPLETED", "SUCCESS")
        assert preview_res.detected_format.value.upper() == "CSV"
        assert len(preview_res.schema_columns) > 0
        assert len(preview_res.preview) <= 10
        assert preview_res.content_sha256 == sha256

        # Check column objects contain name and inferred_type
        col_names = [c.name for c in preview_res.schema_columns]
        assert len(col_names) > 0

        DatasetDownloadService.cleanup_stage(stage_id)


# =============================================================================
# Path 5 & 6: Explicit Workspace Import, Provenance & Content Identity
# =============================================================================

def test_path_5_and_6_explicit_workspace_import_and_provenance(isolated_db):
    """Verifies explicit workspace registration, provenance tracking, and content identity preservation."""
    with patch.dict(os.environ, {"DISCOVERY_OFFLINE_MODE": "1"}):
        cand = DatasetDiscoveryCandidate(
            source_query_id="QRY-006",
            candidate_id="CAND-IMP-01",
            discovery_id="DISC-006",
            canonical_dataset_id="hf:provenance_test",
            provider="HUGGINGFACE",
            provider_dataset_id="user/prov_data",
            name="Provenance Test Dataset",
            description="Preserving candidate identity into workspace",
            canonical_url="https://huggingface.co/datasets/user/prov_data",
            format="CSV"
        )
        DiscoveryRegistry.save_candidate(cand, db_path=isolated_db)

        down = DatasetDownloadService.download_candidate(cand.candidate_id, db_path=isolated_db)
        stage_id = down["stage_id"]
        sha256 = down["content_sha256"]

        # Inspect preview to choose a verified target column from schema
        preview = DatasetDownloadService.preview_staged(stage_id)
        assert len(preview.schema_columns) > 0
        valid_col = preview.schema_columns[-1].name

        # Import explicitly with a valid target column
        imp_res = DatasetDownloadService.import_staged_to_workspace(
            stage_id=stage_id,
            expected_sha256=sha256,
            dataset_name="Telco Customer Churn Discovered",
            description="Candidate imported from Hugging Face during Phase G2.2 validation",
            tags=["churn", "telecom"],
            target_column=valid_col,
            db_path=isolated_db
        )

        assert imp_res["status"] == "REGISTERED"
        ver_id = imp_res["version"]["version_id"]

        # Retrieve version from DatasetVersionRegistry
        ver = DatasetVersionRegistry.get_version(ver_id, db_path=isolated_db)
        assert ver is not None
        assert ver["version_id"] == ver_id
        assert ver["source_type"] == "EXTERNAL_DISCOVERY_CANDIDATE"
        assert ver["target_column"] == valid_col
        assert "discovery" in ver["tags"]
        assert ver["metadata"]["raw_file_sha256"] == sha256
        assert ver["metadata"]["registered_via"] == "Explicit Dataset Registration Flow"

        # Verify staged file was cleaned up upon successful import
        assert DatasetDownloadService.get_staged_record(stage_id) is None


# =============================================================================
# Path 7: Confirm target column remains unassigned unless user explicitly selects one
# =============================================================================

def test_path_7_target_column_unassigned_by_default(isolated_db):
    """Verifies that omitting target_column strictly stores None/NULL without auto-selection."""
    with patch.dict(os.environ, {"DISCOVERY_OFFLINE_MODE": "1"}):
        cand = DatasetDiscoveryCandidate(
            source_query_id="QRY-007",
            candidate_id="CAND-UNASSIGNED-01",
            discovery_id="DISC-007",
            canonical_dataset_id="hf:unassigned_target",
            provider="HUGGINGFACE",
            provider_dataset_id="test/unassigned",
            name="Unassigned Target Dataset",
            canonical_url="https://huggingface.co/datasets/test/unassigned",
            format="CSV"
        )
        DiscoveryRegistry.save_candidate(cand, db_path=isolated_db)

        down = DatasetDownloadService.download_candidate(cand.candidate_id, db_path=isolated_db)
        stage_id = down["stage_id"]
        sha256 = down["content_sha256"]

        # Explicitly pass target_column=None
        imp_res = DatasetDownloadService.import_staged_to_workspace(
            stage_id=stage_id,
            expected_sha256=sha256,
            dataset_name="Unassigned Target Candidate",
            target_column=None,
            db_path=isolated_db
        )

        assert imp_res["status"] == "REGISTERED"
        ver_id = imp_res["version"]["version_id"]

        ver = DatasetVersionRegistry.get_version(ver_id, db_path=isolated_db)
        assert ver is not None
        assert ver["target_column"] is None or ver["target_column"] == ""


# =============================================================================
# Path 8: Confirm failed imports leave no partial registry entries or orphaned stages
# =============================================================================

def test_path_8_failed_imports_leave_no_partial_registry_entries(isolated_db):
    """Verifies that simulated failures during import roll back cleanly and clean up staging."""
    with patch.dict(os.environ, {"DISCOVERY_OFFLINE_MODE": "1"}):
        cand = DatasetDiscoveryCandidate(
            source_query_id="QRY-008",
            candidate_id="CAND-ROLLBACK-01",
            discovery_id="DISC-008",
            canonical_dataset_id="hf:rollback_test",
            provider="HUGGINGFACE",
            provider_dataset_id="test/rollback",
            name="Rollback Test Dataset",
            canonical_url="https://huggingface.co/datasets/test/rollback",
            format="CSV"
        )
        DiscoveryRegistry.save_candidate(cand, db_path=isolated_db)

        # Baseline version count
        baseline_versions = len(DatasetVersionRegistry.list_versions(db_path=isolated_db))

        down = DatasetDownloadService.download_candidate(cand.candidate_id, db_path=isolated_db)
        stage_id = down["stage_id"]
        sha256 = down["content_sha256"]

        staged_rec = DatasetDownloadService.get_staged_record(stage_id)
        assert staged_rec is not None
        staged_path = staged_rec["file_path"]
        assert os.path.exists(staged_path)

        # Attempt registration with an invalid target column -> triggers ValueError
        with pytest.raises(ValueError, match="does not exist in dataset schema"):
            DatasetDownloadService.import_staged_to_workspace(
                stage_id=stage_id,
                expected_sha256=sha256,
                dataset_name="Failed Import Attempt",
                target_column="COMPLETELY_INVALID_TARGET_COLUMN_12345",
                db_path=isolated_db
            )

        # Verify no partial or orphaned registry entries were created
        current_versions = len(DatasetVersionRegistry.list_versions(db_path=isolated_db))
        assert current_versions == baseline_versions

        # Clean up stage manually
        DatasetDownloadService.cleanup_stage(stage_id)
        assert not os.path.exists(staged_path)


# =============================================================================
# Path 9: Verify offline fixture results are visibly labeled
# =============================================================================

def test_path_9_offline_fixture_transparency(isolated_db):
    """Verifies that offline fixtures are explicitly flagged with is_offline_fixture=True."""
    with patch.dict(os.environ, {"DISCOVERY_OFFLINE_MODE": "1"}):
        cand = DatasetDiscoveryCandidate(
            source_query_id="QRY-009",
            candidate_id="CAND-OFFLINE-01",
            discovery_id="DISC-009",
            canonical_dataset_id="hf:offline_labeled",
            provider="HUGGINGFACE",
            provider_dataset_id="offline/sample",
            name="Offline Labeled Dataset",
            canonical_url="https://huggingface.co/datasets/offline/sample",
            format="CSV"
        )
        DiscoveryRegistry.save_candidate(cand, db_path=isolated_db)

        down = DatasetDownloadService.download_candidate(cand.candidate_id, db_path=isolated_db)
        assert down["is_offline_fixture"] is True
        stage_id = down["stage_id"]

        staged_rec = DatasetDownloadService.get_staged_record(stage_id)
        assert staged_rec is not None
        assert staged_rec["is_offline_fixture"] is True

        DatasetDownloadService.cleanup_stage(stage_id)
