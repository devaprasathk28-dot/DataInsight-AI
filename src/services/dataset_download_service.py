"""
Phase G2.1: Safe Dataset Download, Preview & Workspace Staging Service.

Provides secure, SSRF-protected, stream-bounded downloading of discovered dataset candidates,
bridges downloaded payloads to the MultiFormatIngestionEngine for 50-row previews, and supports
explicit user-confirmed registration into DatasetVersionRegistry.
"""

import os
import io
import time
import socket
import urllib.parse
import urllib.request
import urllib.error
import http.client
import ipaddress
import hashlib
import tempfile
import uuid
from typing import Dict, Any, Optional, List, Tuple

from src.services.ingestion.engine import MultiFormatIngestionEngine
from src.services.ingestion.schemas import (
    IngestionConfig, IngestionLimits, IngestionResult, IngestionStatus
)
from src.services.dataset_workspace_service import DatasetWorkspaceService
from src.services.dataset_discovery_service import DatasetDiscoveryService
from src.ml.dataset_discovery.discovery_schema import DatasetDiscoveryCandidate

# Maximum file size ceiling for downloaded external datasets (100 MB)
MAX_DOWNLOAD_SIZE_BYTES = 100 * 1024 * 1024
DEFAULT_DOWNLOAD_TIMEOUT_SECONDS = 30.0

# In-memory registry of actively staged candidate downloads
# stage_id -> dict with stage details, temp_path, candidate_id, sha256, etc.
_STAGED_DOWNLOADS: Dict[str, Dict[str, Any]] = {}


class SSRFSecurityError(ValueError):
    """Raised when a download URL attempts to connect to a private, loopback, or reserved destination."""
    pass


class DownloadQuotaExceededError(ValueError):
    """Raised when a downloaded stream exceeds the maximum file size limit."""
    pass


class SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler that validates each redirection target against SSRF safety rules."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Validate target redirect URL before following
        DatasetDownloadService.validate_safe_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class DatasetDownloadService:
    """Production service orchestrating safe candidate downloading, previewing, and workspace import."""

    @classmethod
    def validate_safe_url(cls, url: str) -> None:
        """
        Validates that a URL uses safe protocols (HTTP/HTTPS) and resolves ONLY to public IP addresses.
        Rejects loopback (127.0.0.0/8, ::1), private RFC 1918 (10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16),
        link-local (169.254.0.0/16, fe80::/10), multicast, broadcast, and cloud metadata (169.254.169.254).
        """
        if not url or not isinstance(url, str):
            raise SSRFSecurityError("Download URL cannot be empty.")

        parsed = urllib.parse.urlparse(url)
        scheme = (parsed.scheme or "").lower()
        if scheme not in ("http", "https"):
            raise SSRFSecurityError(f"Disallowed URL scheme '{scheme}'. Only HTTP and HTTPS are permitted.")

        hostname = parsed.hostname
        if not hostname:
            raise SSRFSecurityError("Download URL is missing a valid hostname.")

        clean_host = hostname.strip().lower().strip("[]")

        # Immediate name-level rejection
        if clean_host in ("localhost", "0.0.0.0", "::1", "metadata.google.internal"):
            raise SSRFSecurityError(f"Access to host '{clean_host}' is blocked for security (SSRF prevention).")

        port = parsed.port or (443 if scheme == "https" else 80)

        # Resolve IP addresses via DNS
        try:
            addr_info = socket.getaddrinfo(clean_host, port, socket.AF_UNSPEC, socket.SOCK_STREAM)
        except socket.gaierror as ge:
            raise SSRFSecurityError(f"DNS resolution failed for host '{clean_host}': {str(ge)}")
        except Exception as e:
            raise SSRFSecurityError(f"Failed to resolve host '{clean_host}': {str(e)}")

        if not addr_info:
            raise SSRFSecurityError(f"No IP addresses resolved for host '{clean_host}'.")

        # Validate every resolved IP address
        for family, socktype, proto, canonname, sockaddr in addr_info:
            ip_str = sockaddr[0]
            try:
                ip_obj = ipaddress.ip_address(ip_str)
            except ValueError:
                raise SSRFSecurityError(f"Invalid resolved IP address: '{ip_str}'.")

            # Check for non-public IP ranges
            if not ip_obj.is_global:
                raise SSRFSecurityError(f"Resolved destination IP '{ip_str}' is non-global/private (SSRF blocked).")
            if ip_obj.is_loopback:
                raise SSRFSecurityError(f"Resolved destination IP '{ip_str}' is a loopback address (SSRF blocked).")
            if ip_obj.is_private:
                raise SSRFSecurityError(f"Resolved destination IP '{ip_str}' is a private RFC 1918 address (SSRF blocked).")
            if ip_obj.is_link_local:
                raise SSRFSecurityError(f"Resolved destination IP '{ip_str}' is a link-local address (SSRF blocked).")
            if ip_obj.is_multicast:
                raise SSRFSecurityError(f"Resolved destination IP '{ip_str}' is a multicast address (SSRF blocked).")
            if ip_obj.is_reserved or ip_obj.is_unspecified:
                raise SSRFSecurityError(f"Resolved destination IP '{ip_str}' is a reserved/unspecified address (SSRF blocked).")
            if str(ip_obj) == "169.254.169.254":
                raise SSRFSecurityError(f"Access to cloud metadata address '{ip_str}' is strictly prohibited.")

    @classmethod
    def resolve_direct_download_url(cls, candidate: DatasetDiscoveryCandidate) -> Tuple[str, str, bool]:
        """
        Resolves direct file download URL and default filename for a candidate.
        Returns tuple: (direct_download_url, default_filename, is_offline_fixture).
        Fails closed if the provider has no verified direct download mechanism.
        """
        provider = candidate.provider.upper()

        # Check if candidate is an offline / demo fixture
        is_fixture = (
            candidate.discovery_method == "OFFLINE_FIXTURE" or
            os.environ.get("DISCOVERY_OFFLINE_MODE") == "1" or
            "fixture" in str(candidate.canonical_url).lower()
        )

        if provider == "HUGGINGFACE":
            prov_id = candidate.provider_dataset_id.strip()
            # Determine primary file to download
            primary_file = "dataset.csv"
            if candidate.format and candidate.format.lower() in ("parquet", "json", "jsonl"):
                primary_file = f"train.{candidate.format.lower()}"
            elif candidate.file_types and len(candidate.file_types) > 0:
                ext = candidate.file_types[0].lstrip(".")
                primary_file = f"dataset.{ext}"

            # Direct Hugging Face raw file URL
            raw_url = f"https://huggingface.co/datasets/{prov_id}/raw/main/{primary_file}"
            return raw_url, primary_file, is_fixture

        elif provider == "OPENML":
            prov_id = candidate.provider_dataset_id.strip()
            # OpenML direct CSV download URL endpoint
            direct_url = f"https://www.openml.org/data/download/{prov_id}"
            return direct_url, f"openml_{prov_id}.csv", is_fixture

        elif provider == "KAGGLE":
            raise ValueError(
                "Kaggle datasets require authenticated API credentials and acceptance of competition/dataset licenses. "
                "Direct automated downloading is disabled. Please use 'Open Source' to access this dataset on Kaggle."
            )

        elif provider == "UCI":
            raise ValueError(
                "UCI Machine Learning Repository does not expose automated single-file REST endpoints for this candidate. "
                "Direct automated downloading is disabled. Please use 'Open Source' to access the UCI repository portal."
            )

        else:
            raise ValueError(f"Provider '{provider}' has no verified direct-download mechanism.")

    @classmethod
    def download_candidate(
        cls,
        candidate_id: str,
        max_size_bytes: int = MAX_DOWNLOAD_SIZE_BYTES,
        timeout_seconds: float = DEFAULT_DOWNLOAD_TIMEOUT_SECONDS,
        db_path: Optional[Any] = None
    ) -> Dict[str, Any]:
        """
        Securely downloads and stages a discovered candidate dataset.
        Validates SSRF boundaries, streams bytes with size quota, computes SHA-256 fingerprint,
        and records staged details. Arbitrary URLs are strictly rejected.
        """
        svc = DatasetDiscoveryService(db_path=db_path)
        candidate = svc.get_candidate(candidate_id)
        if not candidate:
            raise KeyError(f"Candidate '{candidate_id}' not found in discovery registry.")

        # Resolve download URL and target filename (never accept arbitrary user-supplied URLs)
        direct_url, default_filename, is_fixture = cls.resolve_direct_download_url(candidate)
        safe_filename = MultiFormatIngestionEngine.sanitize_filename(default_filename, default_name="dataset.csv")

        # If offline mode or fixture candidate, generate deterministic safe fixture bytes without network call
        if is_fixture or os.environ.get("DISCOVERY_OFFLINE_MODE") == "1":
            return cls._stage_offline_fixture_payload(candidate, safe_filename)

        # Online download with SSRF and size bounds
        cls.validate_safe_url(direct_url)

        stage_id = f"STAGE-{uuid.uuid4().hex[:12]}"
        temp_dir = tempfile.mkdtemp(prefix="datainsight_stage_")
        staged_path = os.path.join(temp_dir, safe_filename)

        hasher = hashlib.sha256()
        total_bytes = 0
        chunk_size = 64 * 1024

        opener = urllib.request.build_opener(SafeRedirectHandler())
        req = urllib.request.Request(
            direct_url,
            headers={"User-Agent": "DataInsightAI-DatasetFinder/1.0"}
        )

        try:
            with opener.open(req, timeout=timeout_seconds) as response:
                # Content-Length header early check if provided
                clength = None
                if hasattr(response, "headers") and hasattr(response.headers, "get"):
                    clength = response.headers.get("Content-Length")
                if not clength and hasattr(response, "getheader"):
                    clength = response.getheader("Content-Length")

                if clength:
                    try:
                        clength_int = int(clength)
                    except (ValueError, TypeError):
                        clength_int = None

                    if clength_int is not None and clength_int > max_size_bytes:
                        raise DownloadQuotaExceededError(
                            f"Dataset size ({clength_int} bytes) exceeds maximum permitted limit ({max_size_bytes} bytes)."
                        )

                with open(staged_path, "wb") as out_f:
                    while True:
                        chunk = response.read(chunk_size)
                        if not chunk:
                            break
                        total_bytes += len(chunk)
                        if total_bytes > max_size_bytes:
                            raise DownloadQuotaExceededError(
                                f"Downloaded dataset stream exceeded maximum limit of {max_size_bytes} bytes."
                            )
                        hasher.update(chunk)
                        out_f.write(chunk)

            content_sha256 = hasher.hexdigest()

        except urllib.error.HTTPError as he:
            # Guaranteed cleanup on HTTP error
            if os.path.exists(staged_path):
                try:
                    os.remove(staged_path)
                except Exception:
                    pass
            if os.path.exists(temp_dir):
                try:
                    os.rmdir(temp_dir)
                except Exception:
                    pass
            raise ValueError(
                f"Remote provider returned HTTP {he.code}: {he.reason}. "
                f"The direct download target at '{direct_url}' could not be retrieved. "
                "The repository may structure files differently or require manual retrieval. "
                "Please use 'Open Source' to inspect the dataset repository."
            )
        except urllib.error.URLError as ue:
            # Guaranteed cleanup on network error
            if os.path.exists(staged_path):
                try:
                    os.remove(staged_path)
                except Exception:
                    pass
            if os.path.exists(temp_dir):
                try:
                    os.rmdir(temp_dir)
                except Exception:
                    pass
            raise ValueError(
                f"Network connection to remote provider failed: {ue.reason}. "
                "Please verify connectivity or use 'Open Source' to download manually."
            )
        except Exception:
            # Guaranteed cleanup on failure
            if os.path.exists(staged_path):
                try:
                    os.remove(staged_path)
                except Exception:
                    pass
            if os.path.exists(temp_dir):
                try:
                    os.rmdir(temp_dir)
                except Exception:
                    pass
            raise

        stage_record = {
            "stage_id": stage_id,
            "candidate_id": candidate.candidate_id,
            "canonical_dataset_id": candidate.canonical_dataset_id,
            "provider": candidate.provider,
            "filename": safe_filename,
            "file_path": staged_path,
            "temp_dir": temp_dir,
            "file_size_bytes": total_bytes,
            "content_sha256": content_sha256,
            "direct_download_url": direct_url,
            "source_url": candidate.canonical_url,
            "is_offline_fixture": False,
            "created_at": time.time()
        }
        _STAGED_DOWNLOADS[stage_id] = stage_record

        return {
            "status": "DOWNLOADED",
            "stage_id": stage_id,
            "candidate_id": candidate.candidate_id,
            "name": candidate.name,
            "filename": safe_filename,
            "file_size_bytes": total_bytes,
            "content_sha256": content_sha256,
            "is_offline_fixture": False,
            "direct_download_url": direct_url,
            "source_url": candidate.canonical_url
        }

    @classmethod
    def _stage_offline_fixture_payload(
        cls,
        candidate: DatasetDiscoveryCandidate,
        safe_filename: str
    ) -> Dict[str, Any]:
        """Stages a deterministic tabular payload for demonstration and testing without network access."""
        stage_id = f"STAGE-{uuid.uuid4().hex[:12]}"
        temp_dir = tempfile.mkdtemp(prefix="datainsight_stage_fixture_")
        staged_path = os.path.join(temp_dir, safe_filename)

        # Generate realistic domain-aligned sample CSV
        domain = candidate.domain_tags[0] if candidate.domain_tags else "General"
        if "Telecommunications" in domain or "churn" in candidate.name.lower():
            csv_content = (
                "customer_id,tenure_months,monthly_charges,total_charges,contract_type,tech_support,churn\n"
                "CUST-001,12,65.50,786.00,Month-to-Month,No,Yes\n"
                "CUST-002,36,89.20,3211.20,Two-Year,Yes,No\n"
                "CUST-003,5,45.00,225.00,Month-to-Month,No,Yes\n"
                "CUST-004,48,105.75,5076.00,One-Year,Yes,No\n"
                "CUST-005,24,70.10,1682.40,Month-to-Month,Yes,No\n"
                "CUST-006,2,55.30,110.60,Month-to-Month,No,Yes\n"
                "CUST-007,60,112.00,6720.00,Two-Year,Yes,No\n"
                "CUST-008,18,60.00,1080.00,One-Year,No,No\n"
            )
        elif "Energy" in domain or "electric" in candidate.name.lower():
            csv_content = (
                "timestamp,grid_id,megawatt_demand,temperature_c,is_holiday,load_spike\n"
                "2026-01-01 00:00:00,GRID-NORTH,1420.5,12.3,1,0\n"
                "2026-01-01 01:00:00,GRID-NORTH,1380.0,11.8,1,0\n"
                "2026-01-01 02:00:00,GRID-NORTH,1350.2,11.2,1,0\n"
                "2026-01-01 03:00:00,GRID-NORTH,1365.8,10.9,1,0\n"
                "2026-01-01 04:00:00,GRID-NORTH,1410.1,10.5,1,0\n"
                "2026-01-01 05:00:00,GRID-NORTH,1550.4,11.0,1,1\n"
            )
        else:
            csv_content = (
                "record_id,feature_alpha,feature_beta,feature_gamma,target_class\n"
                "REC-001,1.45,23.4,low,0\n"
                "REC-002,2.89,45.1,medium,1\n"
                "REC-003,0.92,12.0,low,0\n"
                "REC-004,4.12,78.9,high,1\n"
                "REC-005,3.25,56.2,medium,1\n"
            )

        payload_bytes = csv_content.encode("utf-8")
        hasher = hashlib.sha256(payload_bytes)
        content_sha256 = hasher.hexdigest()

        with open(staged_path, "wb") as f:
            f.write(payload_bytes)

        stage_record = {
            "stage_id": stage_id,
            "candidate_id": candidate.candidate_id,
            "canonical_dataset_id": candidate.canonical_dataset_id,
            "provider": candidate.provider,
            "filename": safe_filename,
            "file_path": staged_path,
            "temp_dir": temp_dir,
            "file_size_bytes": len(payload_bytes),
            "content_sha256": content_sha256,
            "direct_download_url": f"local://offline_fixtures/{safe_filename}",
            "source_url": candidate.canonical_url,
            "is_offline_fixture": True,
            "created_at": time.time()
        }
        _STAGED_DOWNLOADS[stage_id] = stage_record

        return {
            "status": "DOWNLOADED",
            "stage_id": stage_id,
            "candidate_id": candidate.candidate_id,
            "name": candidate.name,
            "filename": safe_filename,
            "file_size_bytes": len(payload_bytes),
            "content_sha256": content_sha256,
            "is_offline_fixture": True,
            "direct_download_url": f"local://offline_fixtures/{safe_filename}",
            "source_url": candidate.canonical_url
        }

    @classmethod
    def get_staged_record(cls, stage_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves details of a staged download record."""
        return _STAGED_DOWNLOADS.get(stage_id)

    @classmethod
    def preview_staged(cls, stage_id: str, max_preview_rows: int = 50) -> IngestionResult:
        """
        Bridges the staged download into the MultiFormatIngestionEngine.
        Inspects format, extracts schema columns, checks resource limits, and generates up to 50 preview rows.
        Does NOT register or mutate database.
        """
        record = cls.get_staged_record(stage_id)
        if not record or not os.path.exists(record.get("file_path", "")):
            raise KeyError(f"Staged download '{stage_id}' not found or staging file expired.")

        file_path = record["file_path"]
        filename = record["filename"]

        limits = IngestionLimits(preview_rows=max(1, min(max_preview_rows, 100)))
        config = IngestionConfig(max_preview_rows=limits.preview_rows)

        engine = MultiFormatIngestionEngine(default_limits=limits)
        res = engine.assess_file(
            file_path=file_path,
            filename=filename,
            config=config,
            limits=limits
        )

        return res

    @classmethod
    def import_staged_to_workspace(
        cls,
        stage_id: str,
        expected_sha256: str,
        dataset_name: Optional[str] = None,
        description: Optional[str] = None,
        tags: Optional[List[str]] = None,
        target_column: Optional[str] = None,
        db_path: Optional[Any] = None
    ) -> Dict[str, Any]:
        """
        Explicitly registers a staged, previewed candidate dataset into the immutable version registry.
        Uses DatasetWorkspaceService.register_dataset_explicitly() to preserve all invariants.
        Sets source_type="EXTERNAL_DISCOVERY_CANDIDATE".
        Preserves candidate provenance and candidate_id.
        Cleans up staged files upon successful registration.
        """
        record = cls.get_staged_record(stage_id)
        if not record or not os.path.exists(record.get("file_path", "")):
            raise KeyError(f"Staged download '{stage_id}' not found or staging file expired.")

        file_path = record["file_path"]
        with open(file_path, "rb") as f:
            file_bytes = f.read()

        resolved_name = dataset_name or record.get("filename") or "imported_candidate.csv"
        candidate_id = record.get("candidate_id")

        tag_list = list(tags or [])
        if "discovery" not in tag_list:
            tag_list.append("discovery")
        if record.get("provider"):
            tag_list.append(f"provider:{record['provider'].lower()}")

        extended_desc = description or ""
        if candidate_id:
            extended_desc = f"[Discovered from {record.get('provider')} ({candidate_id})] {extended_desc}".strip()

        try:
            reg_result = DatasetWorkspaceService.register_dataset_explicitly(
                file_bytes=file_bytes,
                filename=record["filename"],
                expected_sha256=expected_sha256,
                dataset_name=resolved_name,
                description=extended_desc,
                tags=tag_list,
                target_column=target_column,
                source_type="EXTERNAL_DISCOVERY_CANDIDATE",
                db_path=db_path
            )

            # Cleanup staging after successful registration
            cls.cleanup_stage(stage_id)

            return {
                "status": "REGISTERED",
                "stage_id": stage_id,
                "candidate_id": candidate_id,
                "version": reg_result.get("version"),
                "is_duplicate_content": bool(reg_result.get("is_duplicate") or reg_result.get("is_duplicate_content", False)),
                "message": f"Candidate successfully imported as dataset version {reg_result.get('version', {}).get('version_id')}"
            }
        except Exception:
            # Leave staged file intact on failure so user can retry or inspect error
            raise

    @classmethod
    def cleanup_stage(cls, stage_id: str) -> bool:
        """Cleans up temporary file and directory for a staged download."""
        record = _STAGED_DOWNLOADS.pop(stage_id, None)
        if not record:
            return False

        file_path = record.get("file_path")
        temp_dir = record.get("temp_dir")

        cleaned = True
        if file_path and os.path.exists(file_path):
            try:
                os.remove(file_path)
            except Exception:
                cleaned = False

        if temp_dir and os.path.exists(temp_dir):
            try:
                os.rmdir(temp_dir)
            except Exception:
                cleaned = False

        return cleaned

    @classmethod
    def clear_all_stages(cls) -> int:
        """Utility method to clean up all active staged downloads."""
        stage_ids = list(_STAGED_DOWNLOADS.keys())
        cleaned_count = 0
        for sid in stage_ids:
            if cls.cleanup_stage(sid):
                cleaned_count += 1
        return cleaned_count
