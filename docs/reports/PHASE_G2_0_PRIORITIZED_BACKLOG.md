# Phase G2.0 — Prioritized Engineering Backlog

**Audit Date**: 2026-10-17  
**Auditor**: Antigravity Quality & Release Architecture Auditor  
**Scope**: Dataset Discovery, Candidate Management, Data Finder & Workspace Integration  
**Mode**: READ-ONLY AUDIT · Evidence-Backed Prioritization  

---

## Backlog Priority Definitions
- **P0 (Blocker / Security / Data Integrity)**: Confirmed vulnerabilities, SSRF risks, uncontrolled resource exhaustion, or unhandled exceptions that jeopardize system stability or data integrity. Must be resolved before live network operations.
- **P1 (Core Functional Workflow Gaps)**: Broken or missing product journeys preventing the Data Finder from completing its core purpose: discovering, downloading, previewing, and importing datasets into the workspace.
- **P2 (Usability, Reliability & Transparency)**: High-value UX and operational improvements, including free-form search, explicit demo/fixture labeling, and pagination.
- **P3 (Future Polish & Extended Integrations)**: Non-blocking enhancements, third-party scraper automation, and advanced batch workflows.

---

## P0 — Security, Resource Protection & Correctness Blockers

### [P0-1] Server-Side Request Forgery (SSRF) & Private Address Blocking
- **Category**: Security Vulnerability Prevention
- **Location**: Future download service (`src/services/dataset_download_service.py` to be added) and provider HTTP adapters
- **Confirmed Finding**: Currently, providers make outgoing HTTP calls using `urllib.request.urlopen`. If a candidate direct-download URL or custom provider URL is introduced, there is no validation preventing requests to internal networks (`127.0.0.1`, `localhost`, RFC 1918 addresses `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`, or cloud metadata endpoints `169.254.169.254`).
- **Acceptance Criteria**:
  1. All download/fetch requests must resolve IP addresses before connecting.
  2. Requests resolving to loopback, private, multicast, link-local, or cloud metadata addresses must be immediately rejected with `400 Bad Request: Disallowed network destination`.
  3. Only `http` and `https` schemes permitted; `file://`, `ftp://`, `gopher://` rejected.
  4. Redirects must be re-validated against SSRF filters at every hop.

### [P0-2] Stream-Bounded Download & Size Quota Enforcement
- **Category**: Denial of Service (DoS) & Memory Exhaustion Prevention
- **Location**: Download handling service
- **Confirmed Finding**: Loading arbitrary dataset candidates into memory can exhaust server RAM if a provider serves multi-gigabyte files.
- **Acceptance Criteria**:
  1. Downloads must be streamed in chunks (e.g. 64 KB).
  2. Maximum download size limit strictly enforced (`limits.max_file_size_bytes = 100 MB`).
  3. If streamed bytes exceed limit, connection aborted immediately, temporary chunks deleted, and `RESOURCE_LIMIT_EXCEEDED` returned.
  4. Per-request download timeout enforced (30 seconds max).

### [P0-3] Untrusted Filename & Path Traversal Sanitization
- **Category**: Local File Inclusion & Traversal Prevention
- **Location**: Candidate staging & temporary file management
- **Confirmed Finding**: Candidate filenames received from external providers (`cand.name`, URL path components) may contain path separators (`../`, `..\`) or control characters.
- **Acceptance Criteria**:
  1. Must route all candidate filenames through `MultiFormatIngestionEngine.sanitize_filename()` before staging.
  2. Files stored only in temporary scratch directories with unguessable temp prefixes.
  3. Cleanup guaranteed via `try/finally` context managers to prevent disk leakage.

---

## P1 — Essential Data Finder Functional Workflow Gaps

### [P1-1] Direct Download URL Resolution by Provider
- **Category**: Provider Integration Gap (Requirement REQ-04)
- **Files**: `src/ml/dataset_discovery/providers/` (`huggingface_provider.py`, `openml_provider.py`, etc.)
- **Confirmed Finding**: `DatasetDiscoveryCandidate.canonical_url` and `access_url` point exclusively to HTML repository landing pages (e.g. `https://huggingface.co/datasets/scikit-learn/churn-prediction`). No direct file download URL (e.g., CSV or Parquet URL) is extracted or constructed.
- **Acceptance Criteria**:
  1. Hugging Face provider resolves raw file URLs (e.g., `https://huggingface.co/datasets/{id}/raw/main/{file}.csv` or Parquet download link).
  2. OpenML provider resolves direct data download URL (`https://www.openml.org/data/download/{file_id}`).
  3. Direct download URLs marked with `is_direct_download: bool = True` or stored in `direct_download_url`.

### [P1-2] Candidate Download & Staging Service
- **Category**: Backend Service Gap (Requirement REQ-04)
- **Target File**: `src/services/dataset_download_service.py` & `src/api.py` (`POST /api/dataset-discovery/candidates/{candidate_id}/download`)
- **Confirmed Finding**: No backend endpoint or service exists to download a candidate dataset.
- **Acceptance Criteria**:
  1. Service fetches candidate by `candidate_id` from `DiscoveryRegistry`.
  2. Safely streams file to isolated scratch staging directory with SSRF & size protections.
  3. Computes SHA-256 fingerprint of downloaded payload.
  4. Returns download status, staged file token, file size, detected content type, and SHA-256.

### [P1-3] Ingestion Pipeline Bridge: "Import to Workspace"
- **Category**: Architecture Bridge (Requirements REQ-05, REQ-06)
- **Target Files**: `src/services/dataset_discovery_service.py`, `src/services/ingestion/engine.py`, `src/api.py` (`POST /api/dataset-discovery/candidates/{candidate_id}/import`)
- **Confirmed Finding**: Discovered candidates cannot be imported into the active workspace. No bridge exists between discovery and `MultiFormatIngestionEngine`.
- **Acceptance Criteria**:
  1. Staged download file bytes passed to `MultiFormatIngestionEngine.assess_bytes()`.
  2. Shared engine inspects file format (CSV, TSV, XLSX, Parquet, JSON, JSONL), parses columns, and produces `IngestionResult` with bounded 50-row preview.
  3. Returns parsed schema, sample rows, and readiness status to frontend.

### [P1-4] Explicit Dataset Registration from Discovery Candidate
- **Category**: Workspace Persistence (Requirements REQ-06, REQ-07)
- **Target Files**: `src/services/dataset_version_service.py`, `src/api.py`
- **Confirmed Finding**: `DatasetVersionRegistry.register_version()` supports `source_type="EXTERNAL_DISCOVERY_CANDIDATE"`, but there is no API endpoint or UI action to register a candidate into `dataset_versions`.
- **Acceptance Criteria**:
  1. User explicitly initiates registration with user-selected target column (no automatic target assignment).
  2. Staged dataframe registered into `dataset_versions` with assigned `DS-XXXX` ID.
  3. Candidate metadata, provenance (`canonical_dataset_id`, provider URL), and SHA-256 hash stored in `dataset_versions.metadata_json`.
  4. Lineage tracked cleanly from `DISC-XXXX` and `CAND-XXXX` to `DS-XXXX`.

### [P1-5] Data Finder UI Actions: "Download" & "Import to Workspace"
- **Category**: Frontend UX Gap (Requirement REQ-04)
- **Target File**: `frontend/src/App.jsx` (Candidate card action bar lines 9051–9098)
- **Confirmed Finding**: Candidate cards only have "Inspect", "Verify Dataset", and "Match Dataset" buttons. Users cannot download or import candidates from the UI.
- **Acceptance Criteria**:
  1. Add "Download Dataset" button on candidate card; triggers download service and displays download progress/status.
  2. Add "Import to Workspace" button; loads preview into Dataset Workspace view, switches active tab, and prompts user for explicit registration and target selection.
  3. Show clear error states if candidate is gated or requires authentication.

---

## P2 — Usability, Reliability & Transparency Improvements

### [P2-1] Direct Free-Text Search Mode (DRS-Independent)
- **Category**: Discovery Usability (Requirement REQ-01)
- **Target Files**: `src/ml/dataset_discovery/discovery_query_planner.py`, `frontend/src/App.jsx`
- **Confirmed Finding**: Discovery currently requires a pre-existing `DatasetRequirementSpecification` (`discoveryReqId`). Users cannot simply type "diabetes patient records" to search across repositories.
- **Acceptance Criteria**:
  1. Allow users to enter direct search terms without selecting a DRS.
  2. Query planner generates standard query variants from the search phrase.
  3. Automatically creates an ad-hoc or lightweight discovery session.

### [P2-2] Explicit "Demo / Offline Fixture" Transparency Badge
- **Category**: Provenance Transparency (Requirement REQ-09)
- **Target Files**: `src/ml/dataset_discovery/providers/`, `frontend/src/App.jsx`
- **Confirmed Finding**: When external APIs fail or are offline, providers silently return hardcoded fixtures without labeling them as demo/fixture data.
- **Acceptance Criteria**:
  1. Provider adapters set `candidate.discovery_method = "OFFLINE_FIXTURE"` when serving fallback fixtures.
  2. UI displays an explicit amber "Demo Fixture / Offline Data" badge on such candidate cards.
  3. Discovery session summary notes when offline fallback occurred.

### [P2-3] Candidate List Pagination / Virtual Scrolling
- **Category**: Frontend Performance (Requirement REQ-01)
- **Target File**: `frontend/src/App.jsx`
- **Confirmed Finding**: All candidates in a session (up to 100) are rendered in a flat DOM list, creating rendering lag on large discovery sessions.
- **Acceptance Criteria**:
  1. Implement client-side pagination (10/25/50 per page) or virtual scrolling.
  2. Display page controls and candidate index range ("Showing 1–10 of 42 candidates").

---

## P3 — Future Polish & Extended Integrations

### [P3-1] Kaggle Credential Onboarding Modal
- **Category**: User Configuration
- **Finding**: Kaggle requires `KAGGLE_USERNAME` and `KAGGLE_KEY`. If absent, provider returns `AUTH_REQUIRED`.
- **Recommendation**: Provide a modal in Data Finder allowing users to configure session credentials or link to Kaggle API documentation.

### [P3-2] UCI ML Repository Programmatic Scraper Integration
- **Category**: Provider Capability Expansion
- **Finding**: UCI provider currently operates in offline fixture mode because live programmatic search is unconfigured.
- **Recommendation**: Evaluate modern `ucimlrepo` Python package or stable REST API when available.

### [P3-3] Multi-Dataset Batch Import into Dataset Bundles
- **Category**: Advanced Workflow
- **Finding**: Phase 24 bundle evaluation supports multiple candidates, but importing all bundle members into the workspace requires multiple manual steps.
- **Recommendation**: Add a "Batch Import Bundle" action that stages all bundle members in one coordinated transaction.

---

## Backlog Execution Plan & Dependencies

```
[Phase G2.0: Audit & Architecture Verification] (Current)
                       │
                       ▼
[Phase G2.1: P0 Security & P1 Download/Import Engine]
  ├─ P0-1 (SSRF filter) & P0-2 (Stream bounding) & P0-3 (Filename sanitization)
  ├─ P1-1 (Direct URL resolver) & P1-2 (Download service)
  ├─ P1-3 (Ingestion bridge) & P1-4 (DatasetVersion registration)
  └─ P1-5 (UI Download & Import to Workspace buttons)
                       │
                       ▼
[Phase G2.2: P2 Usability, Transparency & Workspace Validation]
  ├─ P2-1 (Free-text search mode)
  ├─ P2-2 (Offline fixture transparency badge)
  ├─ P2-3 (Pagination)
  └─ End-to-end integration validation from Discovery -> Workspace -> Ingestion
```
