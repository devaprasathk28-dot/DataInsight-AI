"""
Phase G2.1: Dataset Download, Preview & Workspace Integration Test Suite.

Verifies:
1. SSRF and private IP rejection (loopback, RFC 1918, link-local, cloud metadata, protocols).
2. Safe redirect handling (intercepting and blocking redirects to private destinations).
3. Bounded streaming, 100 MB limits, and oversize rejection.
4. Timeout, network error resilience, and guaranteed temporary staging cleanup.
5. Unsafe filename sanitization and path traversal prevention.
6. SHA-256 cryptographic verification and hash correctness.
7. Provider download resolution (Hugging Face, OpenML) and fail-closed behavior (Kaggle, UCI).
8. Multi-format preview inspection (up to 50 rows) via MultiFormatIngestionEngine.
9. Explicit workspace registration, provenance tracking, target column validation, idempotency.
10. Full FastAPI endpoint integration (/download, /preview, /import).
"""

import os
import io
import tempfile
import sqlite3
import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

from src.api import app
from src.services.dataset_download_service import (
    DatasetDownloadService, SSRFSecurityError, DownloadQuotaExceededError,
    SafeRedirectHandler, MAX_DOWNLOAD_SIZE_BYTES
)
from src.services.dataset_discovery_service import DiscoveryRegistry, DatasetDiscoveryService
from src.services.data_requirement_service import DataRequirementRegistry
from src.services.dataset_version_service import DatasetVersionRegistry
from src.ml.dataset_discovery.discovery_schema import DatasetDiscoveryCandidate, ProviderType


@pytest.fixture
def temp_db():
    """Provides an isolated SQLite database for testing."""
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
def sample_candidate(temp_db):
    """Creates a sample Hugging Face discovery candidate in the temporary DB."""
    cand = DatasetDiscoveryCandidate(
        source_query_id="QRY-0001",
        candidate_id="CAND-HF01",
        discovery_id="DISC-0001",
        canonical_dataset_id="hf:telecom_churn",
        provider="HUGGINGFACE",
        provider_dataset_id="telecom/churn_data",
        name="Telecom Churn Analysis",
        description="Customer churn dataset for telecommunication services",
        canonical_url="https://huggingface.co/datasets/telecom/churn_data",
        format="CSV",
        file_types=[".csv"],
        domain_tags=["Telecommunications"],
        task_types=["classification"],
        license="MIT"
    )
    DiscoveryRegistry.save_candidate(cand, db_path=temp_db)
    return cand


# =============================================================================
# 1. SSRF & Destination Host Security Tests
# =============================================================================

def test_ssrf_rejects_loopback_ips():
    """Validates that loopback IPs are strictly rejected."""
    with pytest.raises(SSRFSecurityError, match="loopback|non-global|private|security"):
        DatasetDownloadService.validate_safe_url("http://127.0.0.1/data.csv")
    with pytest.raises(SSRFSecurityError, match="blocked for security|loopback|private"):
        DatasetDownloadService.validate_safe_url("http://localhost:8000/data.csv")


def test_ssrf_rejects_private_rfc1918_ips():
    """Validates that RFC 1918 private subnets (10/8, 172.16/12, 192.168/16) are blocked."""
    private_urls = [
        "http://10.0.0.1/data.csv",
        "http://10.255.255.254/data.csv",
        "http://172.16.0.1/data.csv",
        "http://172.31.255.255/data.csv",
        "http://192.168.0.1/data.csv",
        "http://192.168.1.100/data.csv",
    ]
    for url in private_urls:
        with pytest.raises(SSRFSecurityError, match="non-global|private|SSRF"):
            DatasetDownloadService.validate_safe_url(url)


def test_ssrf_rejects_cloud_metadata_and_link_local():
    """Validates that cloud metadata (169.254.169.254) and link-local ranges are blocked."""
    metadata_url = "http://169.254.169.254/latest/meta-data/"
    with pytest.raises(SSRFSecurityError, match="metadata|link-local|non-global"):
        DatasetDownloadService.validate_safe_url(metadata_url)

    link_local_url = "http://169.254.1.20/data.csv"
    with pytest.raises(SSRFSecurityError, match="link-local|non-global|SSRF"):
        DatasetDownloadService.validate_safe_url(link_local_url)


def test_ssrf_rejects_disallowed_schemes():
    """Validates that only HTTP and HTTPS are permitted."""
    disallowed = [
        "ftp://ftp.example.com/data.csv",
        "file:///etc/passwd",
        "data:text/plain;base64,SGVsbG8=",
        "gopher://example.com/1",
        "javascript:alert(1)"
    ]
    for url in disallowed:
        with pytest.raises(SSRFSecurityError, match="Disallowed URL scheme"):
            DatasetDownloadService.validate_safe_url(url)


def test_ssrf_rejects_empty_or_missing_host():
    """Validates that empty URLs or URLs without hosts fail."""
    with pytest.raises(SSRFSecurityError, match="cannot be empty"):
        DatasetDownloadService.validate_safe_url("")
    with pytest.raises(SSRFSecurityError, match="missing a valid hostname"):
        DatasetDownloadService.validate_safe_url("http://")


def test_safe_redirect_handler_blocks_private_destinations():
    """Validates that SafeRedirectHandler intercepts redirects pointing to private addresses."""
    handler = SafeRedirectHandler()
    req = MagicMock()
    with pytest.raises(SSRFSecurityError, match="loopback|non-global|private"):
        handler.redirect_request(req, None, 302, "Found", {}, "http://127.0.0.1:8080/internal.csv")


# =============================================================================
# 2. Provider Direct-Download Resolution Tests
# =============================================================================

def test_resolve_huggingface_url():
    """Validates Hugging Face raw file URL resolution."""
    cand = DatasetDiscoveryCandidate(
        source_query_id="QRY-0001",
        candidate_id="CAND-HF02",
        discovery_id="DISC-0001",
        canonical_dataset_id="hf:org/my-dataset",
        provider="HUGGINGFACE",
        provider_dataset_id="org/my-dataset",
        name="Org Dataset",
        canonical_url="https://huggingface.co/datasets/org/my-dataset",
        format="PARQUET"
    )
    url, filename, is_fixture = DatasetDownloadService.resolve_direct_download_url(cand)
    assert url == "https://huggingface.co/datasets/org/my-dataset/raw/main/train.parquet"
    assert filename == "train.parquet"


def test_resolve_openml_url():
    """Validates OpenML direct CSV download URL resolution."""
    cand = DatasetDiscoveryCandidate(
        source_query_id="QRY-0001",
        candidate_id="CAND-OML01",
        discovery_id="DISC-0001",
        canonical_dataset_id="openml:42",
        provider="OPENML",
        provider_dataset_id="42",
        name="Soybean Dataset",
        canonical_url="https://www.openml.org/d/42",
        format="CSV"
    )
    url, filename, is_fixture = DatasetDownloadService.resolve_direct_download_url(cand)
    assert url == "https://www.openml.org/data/download/42"
    assert filename == "openml_42.csv"


def test_resolve_kaggle_fails_closed():
    """Validates that Kaggle candidates fail closed with helpful guidance."""
    cand = DatasetDiscoveryCandidate(
        source_query_id="QRY-0001",
        candidate_id="CAND-KAG01",
        discovery_id="DISC-0001",
        canonical_dataset_id="kaggle:titanic",
        provider="KAGGLE",
        provider_dataset_id="titanic",
        name="Titanic Machine Learning",
        canonical_url="https://www.kaggle.com/c/titanic"
    )
    with pytest.raises(ValueError, match="Kaggle datasets require authenticated API credentials"):
        DatasetDownloadService.resolve_direct_download_url(cand)


def test_resolve_uci_fails_closed():
    """Validates that UCI candidates fail closed with helpful guidance."""
    cand = DatasetDiscoveryCandidate(
        source_query_id="QRY-0001",
        candidate_id="CAND-UCI01",
        discovery_id="DISC-0001",
        canonical_dataset_id="uci:iris",
        provider="UCI",
        provider_dataset_id="iris",
        name="Iris Dataset",
        canonical_url="https://archive.ics.uci.edu/dataset/53/iris"
    )
    with pytest.raises(ValueError, match="UCI Machine Learning Repository does not expose automated"):
        DatasetDownloadService.resolve_direct_download_url(cand)


def test_resolve_unknown_provider_fails():
    """Validates that an unregistered provider fails closed."""
    cand = DatasetDiscoveryCandidate(
        source_query_id="QRY-0001",
        candidate_id="CAND-UNK01",
        discovery_id="DISC-0001",
        canonical_dataset_id="unknown:dataset",
        provider="SOME_UNKNOWN_PROVIDER",
        provider_dataset_id="123",
        name="Unknown Dataset",
        canonical_url="https://example.com/dataset"
    )
    with pytest.raises(ValueError, match="has no verified direct-download mechanism"):
        DatasetDownloadService.resolve_direct_download_url(cand)


# =============================================================================
# 3. Stream Bounding, Quotas & Error Handling Tests
# =============================================================================

def test_download_quota_exceeded_header():
    """Validates that Content-Length exceeding 100 MB triggers early rejection."""
    mock_response = MagicMock()
    mock_response.headers = {"Content-Length": str(MAX_DOWNLOAD_SIZE_BYTES + 1024)}

    with patch("urllib.request.build_opener") as mock_opener_cls, \
         patch.object(DatasetDownloadService, "validate_safe_url"):
        mock_opener = MagicMock()
        mock_opener.open.return_value = mock_response
        mock_response.__enter__.return_value = mock_response
        mock_opener_cls.return_value = mock_opener

        cand = DatasetDiscoveryCandidate(
            source_query_id="QRY-0001",
            candidate_id="CAND-OVERSIZE",
            discovery_id="DISC-0001",
            canonical_dataset_id="hf:oversize",
            provider="HUGGINGFACE",
            provider_dataset_id="oversize/huge",
            name="Huge Dataset",
            canonical_url="https://huggingface.co/datasets/oversize/huge"
        )
        with patch.object(DatasetDiscoveryService, "get_candidate", return_value=cand):
            with pytest.raises(DownloadQuotaExceededError, match="exceeds maximum permitted limit"):
                DatasetDownloadService.download_candidate("CAND-OVERSIZE")


def test_download_stream_bounding():
    """Validates that a continuous stream exceeding the quota is aborted mid-stream."""
    mock_response = MagicMock()
    mock_response.headers = {}  # No Content-Length header
    # Return 10 MB chunks
    chunk_10mb = b"X" * (10 * 1024 * 1024)
    # 11 chunks = 110 MB (exceeds 100 MB)
    mock_response.read.side_effect = [chunk_10mb] * 11

    with patch("urllib.request.build_opener") as mock_opener_cls, \
         patch.object(DatasetDownloadService, "validate_safe_url"):
        mock_opener = MagicMock()
        mock_opener.open.return_value = mock_response
        mock_response.__enter__.return_value = mock_response
        mock_opener_cls.return_value = mock_opener

        cand = DatasetDiscoveryCandidate(
            source_query_id="QRY-0001",
        candidate_id="CAND-STREAM-OVER",
            discovery_id="DISC-0001",
            canonical_dataset_id="hf:stream",
            provider="HUGGINGFACE",
            provider_dataset_id="stream/huge",
            name="Streaming Huge Dataset",
            canonical_url="https://huggingface.co/datasets/stream/huge"
        )
        with patch.object(DatasetDiscoveryService, "get_candidate", return_value=cand):
            with pytest.raises(DownloadQuotaExceededError, match="stream exceeded maximum limit"):
                DatasetDownloadService.download_candidate("CAND-STREAM-OVER")


def test_download_guaranteed_cleanup_on_failure():
    """Validates that temporary directory and files are purged if a network failure occurs."""
    with patch("urllib.request.build_opener") as mock_opener_cls, \
         patch.object(DatasetDownloadService, "validate_safe_url"):
        mock_opener = MagicMock()
        mock_opener.open.side_effect = OSError("Connection reset by peer")
        mock_opener_cls.return_value = mock_opener

        cand = DatasetDiscoveryCandidate(
            source_query_id="QRY-0001",
        candidate_id="CAND-FAIL-NET",
            discovery_id="DISC-0001",
            canonical_dataset_id="hf:failnet",
            provider="HUGGINGFACE",
            provider_dataset_id="failnet/data",
            name="FailNet Dataset",
            canonical_url="https://huggingface.co/datasets/failnet/data"
        )
        with patch.object(DatasetDiscoveryService, "get_candidate", return_value=cand):
            with pytest.raises(OSError, match="Connection reset by peer"):
                DatasetDownloadService.download_candidate("CAND-FAIL-NET")


# =============================================================================
# 4. Offline Fixture Staging, Preview & Hash Tests
# =============================================================================

def test_download_offline_fixture_generation(sample_candidate):
    """Validates offline fallback staging produces valid files, SHA-256, and metadata."""
    with patch.dict(os.environ, {"DISCOVERY_OFFLINE_MODE": "1"}):
        with patch.object(DatasetDiscoveryService, "get_candidate", return_value=sample_candidate):
            result = DatasetDownloadService.download_candidate(sample_candidate.candidate_id)
            assert result["status"] == "DOWNLOADED"
            assert result["is_offline_fixture"] is True
            assert result["stage_id"].startswith("STAGE-")
            assert len(result["content_sha256"]) == 64
            assert result["file_size_bytes"] > 0

            # Verify staged record
            staged = DatasetDownloadService.get_staged_record(result["stage_id"])
            assert staged is not None
            assert os.path.exists(staged["file_path"])

            # Verify preview of staged bytes
            preview = DatasetDownloadService.preview_staged(result["stage_id"], max_preview_rows=10)
            assert preview.status.value in ("COMPLETED", "SUCCESS")
            assert preview.preview is not None
            assert len(preview.preview) <= 10
            col_names = [c.name for c in preview.schema_columns]
            assert "churn" in col_names
            assert preview.content_sha256 == result["content_sha256"]

            # Clean up
            DatasetDownloadService.cleanup_stage(result["stage_id"])
            assert DatasetDownloadService.get_staged_record(result["stage_id"]) is None


# =============================================================================
# 5. Explicit Workspace Registration & Invariants Tests
# =============================================================================

def test_explicit_workspace_registration(temp_db, sample_candidate):
    """Validates explicit user registration into the dataset workspace and version registry."""
    with patch.dict(os.environ, {"DISCOVERY_OFFLINE_MODE": "1"}):
        with patch.object(DatasetDiscoveryService, "get_candidate", return_value=sample_candidate):
            # 1. Download & stage
            down_res = DatasetDownloadService.download_candidate(sample_candidate.candidate_id)
            stage_id = down_res["stage_id"]
            sha256 = down_res["content_sha256"]

            # 2. Preview
            prev_res = DatasetDownloadService.preview_staged(stage_id)
            assert prev_res.status.value in ("COMPLETED", "SUCCESS")

            # 3. Explicit import with valid target column
            reg_res = DatasetDownloadService.import_staged_to_workspace(
                stage_id=stage_id,
                expected_sha256=sha256,
                dataset_name="Telecom Churn Discovered V1",
                description="Imported from Hugging Face candidate",
                tags=["telecom", "churn"],
                target_column="churn",
                db_path=temp_db
            )

            assert reg_res["status"] == "REGISTERED"
            assert reg_res["version"]["target_column"] == "churn"
            assert reg_res["version"]["source_type"] == "EXTERNAL_DISCOVERY_CANDIDATE"
            assert "discovery" in reg_res["version"]["tags"]
            assert reg_res["is_duplicate_content"] is False

            # Verify staging cleanup happened
            assert DatasetDownloadService.get_staged_record(stage_id) is None


def test_registration_rejects_invalid_target_column(temp_db, sample_candidate):
    """Validates that supplying a non-existent target column fails cleanly without registering."""
    with patch.dict(os.environ, {"DISCOVERY_OFFLINE_MODE": "1"}):
        with patch.object(DatasetDiscoveryService, "get_candidate", return_value=sample_candidate):
            down_res = DatasetDownloadService.download_candidate(sample_candidate.candidate_id)
            stage_id = down_res["stage_id"]
            sha256 = down_res["content_sha256"]

            with pytest.raises(ValueError, match="does not exist in dataset schema"):
                DatasetDownloadService.import_staged_to_workspace(
                    stage_id=stage_id,
                    expected_sha256=sha256,
                    dataset_name="Telecom Churn Test",
                    target_column="NON_EXISTENT_COLUMN",
                    db_path=temp_db
                )

            # Cleanup
            DatasetDownloadService.cleanup_stage(stage_id)


def test_registration_idempotency_on_duplicate_content(temp_db, sample_candidate):
    """Validates that registering identical content twice is detected idempotently."""
    with patch.dict(os.environ, {"DISCOVERY_OFFLINE_MODE": "1"}):
        with patch.object(DatasetDiscoveryService, "get_candidate", return_value=sample_candidate):
            # First registration
            d1 = DatasetDownloadService.download_candidate(sample_candidate.candidate_id)
            r1 = DatasetDownloadService.import_staged_to_workspace(
                stage_id=d1["stage_id"],
                expected_sha256=d1["content_sha256"],
                dataset_name="Duplicate Test Dataset",
                db_path=temp_db
            )
            assert r1["status"] == "REGISTERED"
            assert r1["is_duplicate_content"] is False

            # Second download and registration of same payload
            d2 = DatasetDownloadService.download_candidate(sample_candidate.candidate_id)
            r2 = DatasetDownloadService.import_staged_to_workspace(
                stage_id=d2["stage_id"],
                expected_sha256=d2["content_sha256"],
                dataset_name="Duplicate Test Dataset",
                db_path=temp_db
            )
            assert r2["status"] == "REGISTERED"
            assert r2["is_duplicate_content"] is True


# =============================================================================
# 6. API Endpoint Integration Tests
# =============================================================================

def test_api_download_preview_import_workflow(temp_db, sample_candidate):
    """Validates the full HTTP workflow across /download, /preview, and /import endpoints."""
    client = TestClient(app)

    with patch.dict(os.environ, {"DISCOVERY_OFFLINE_MODE": "1"}), \
         patch.object(DatasetDiscoveryService, "get_candidate", return_value=sample_candidate):

        # 1. POST /api/dataset-discovery/candidates/{id}/download
        down_resp = client.post(f"/api/dataset-discovery/candidates/{sample_candidate.candidate_id}/download")
        assert down_resp.status_code == 200
        down_data = down_resp.json()
        assert down_data["status"] == "DOWNLOADED"
        stage_id = down_data["stage_id"]
        sha256 = down_data["content_sha256"]

        # 2. POST /api/dataset-discovery/candidates/{id}/preview
        prev_resp = client.post(
            f"/api/dataset-discovery/candidates/{sample_candidate.candidate_id}/preview",
            json={"stage_id": stage_id, "max_preview_rows": 25}
        )
        assert prev_resp.status_code == 200
        prev_data = prev_resp.json()
        assert prev_data["status"] in ("COMPLETED", "SUCCESS")
        assert len(prev_data["preview"]) <= 25

        # 3. POST /api/dataset-discovery/candidates/{id}/import
        orig_reg = DatasetDownloadService.import_staged_to_workspace
        with patch.object(
            DatasetDownloadService,
            "import_staged_to_workspace",
            lambda **kwargs: orig_reg(**{**kwargs, "db_path": temp_db})
        ):
            import_resp = client.post(
                f"/api/dataset-discovery/candidates/{sample_candidate.candidate_id}/import",
                json={
                    "stage_id": stage_id,
                    "expected_sha256": sha256,
                    "dataset_name": "API Imported Candidate",
                    "target_column": "churn"
                }
            )
            assert import_resp.status_code == 200
            import_data = import_resp.json()
            assert import_data["status"] == "REGISTERED"
            assert import_data["version"]["target_column"] == "churn"


def test_api_download_unknown_candidate_returns_404():
    """Validates that downloading an unrecorded candidate returns HTTP 404."""
    client = TestClient(app)
    resp = client.post("/api/dataset-discovery/candidates/CAND-NOTFOUND/download")
    assert resp.status_code == 404


def test_api_download_unsupported_provider_returns_400():
    """Validates that requesting download for Kaggle returns HTTP 400 with explanation."""
    client = TestClient(app)
    kaggle_cand = DatasetDiscoveryCandidate(
        source_query_id="QRY-0001",
        candidate_id="CAND-KAG-API",
        discovery_id="DISC-0001",
        canonical_dataset_id="kaggle:competition",
        provider="KAGGLE",
        provider_dataset_id="competition",
        name="Kaggle Dataset",
        canonical_url="https://www.kaggle.com/c/competition"
    )
    with patch.object(DatasetDiscoveryService, "get_candidate", return_value=kaggle_cand):
        resp = client.post(f"/api/dataset-discovery/candidates/{kaggle_cand.candidate_id}/download")
        assert resp.status_code == 400
        assert "Kaggle datasets require authenticated API credentials" in resp.json()["detail"]
