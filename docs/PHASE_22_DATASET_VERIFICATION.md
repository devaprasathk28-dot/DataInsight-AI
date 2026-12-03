# Phase 22 — Dataset Verification & Evidence Engine

## 1. Primary Objective

The **Dataset Verification & Evidence Engine** implements a deterministic, factual, auditable evidence verification system for machine learning dataset candidates discovered during Phase 21.

The engine answers one fundamental scientific question:
> **"What facts about this dataset candidate can we verify, from which specific sources, using what method, and with what level of confidence?"**

Phase 22 is strictly positioned after **Dataset Discovery (Phase 21)** and before **Problem–Dataset Matching (Phase 23)**:

$$\text{Problem (Phase 19)} \longrightarrow \text{Requirements (Phase 20)} \longrightarrow \text{Discovery (Phase 21)} \longrightarrow \text{Candidates} \longrightarrow \mathbf{\text{Verification (Phase 22)}} \longrightarrow \text{Evidence Record} \longrightarrow \text{Matching (Phase 23)}$$

---

## 2. Strict Architectural Boundary & Non-Goals

Phase 22 does **NOT**:
1. Calculate match scores, suitability scores, or compatibility indexes.
2. Rank dataset candidates or select "best", "recommended", or "optimal" datasets.
3. Recommend ML algorithms, model families, architectures, or loss functions.
4. Download entire bulk dataset files or perform automated ETL / data cleaning.
5. Infer claims without empirical or authoritative source backing ($Unknown \to Unknown$).
6. Conflate public URL accessibility with open license rights or commercial usability.
7. Conflate historical timestamped records with time-series modality.
8. Silently resolve contradictory evidence across providers.

---

## 3. Core Data Model (`verification_schema_version = "1.0"`)

### `DatasetVerificationRecord`
The root canonical artifact for Phase 22:
- `verification_id`: `VER-XXXX` (sequential, auditable identifier)
- `candidate_id`: `CAND-XXXX` (lineage link to Phase 21 candidate)
- `discovery_id`: `DISC-XXXX` (lineage link to Phase 21 discovery session)
- `version_index`: Integer version tracking (starts at 1, increments monotonically upon refresh)
- `verification_status`: Aggregate status (`NOT_VERIFIED`, `PARTIALLY_VERIFIED`, `VERIFIED`, `VERIFICATION_BLOCKED`, `CONFLICTING_EVIDENCE`, `SOURCE_UNAVAILABLE`)
- `verification_summary`: Human-readable factual summary
- **Domain-Specific Evidence Sub-Records**:
  - `identity`: Canonical URL, provider dataset ID, name match, owner match
  - `accessibility`: Reachability, HTTP status code, final URL, auth requirement, download link
  - `license`: Raw text, SPDX normalized tag, commercial use allowed, open domain flag
  - `provenance`: Creator, author, organization, citation, original repository URL
  - `version_freshness`: Release tag, commit/revision hash, created date, last modified date
  - `format_size`: Declared format, observed format, size bytes, row count, column count
  - `schema_evidence`: List of `SchemaColumnItem` (name, data type, nullable, unique count)
  - `target_evidence`: Documented target column name, target role confirmation
  - `modality_evidence`: Primary modality (`TABULAR`, `TEXT`, `IMAGE`, `AUDIO`, `TIME_SERIES`, `MULTIMODAL`), components
  - `temporal_evidence`: Timestamp columns, sampling frequency, temporal granularity, time-ordering
  - `spatial_evidence`: Coordinate columns, bounding box, geographic granularity
  - `documentation_evidence`: README presence, data dictionary, citations, bounded summary excerpt
- `evidence_items`: List of fine-grained, auditable `EvidenceItem` records
- `conflicts`: List of `ConflictRecord` contradictions
- `unresolved_questions`: List of open factual ambiguities
- `verified_at`: ISO 8601 UTC timestamp
- `verification_methods`: Methods executed (`PROVIDER_METADATA`, `HTTP_HEAD`, `DOCUMENTATION`, `OFFLINE_FIXTURE`)
- `provenance_chain`: Full cryptographic and operational lineage

---

## 4. Evidence Item Model & Evidence Strength

Every verified claim creates an atomic `EvidenceItem`:
- `evidence_id`: `EV-XXX-XXXXXX`
- `claim_type`: `IDENTITY`, `ACCESSIBILITY`, `LICENSE`, `PROVENANCE`, `FRESHNESS`, `FORMAT`, `SIZE`, `SCHEMA`, `TARGET`, `MODALITY`, `TEMPORAL`, `SPATIAL`, `DOCUMENTATION`
- `claim_key`: Specific attribute tested (e.g. `spdx_license`, `row_count`, `primary_modality`)
- `observed_value`: Exact raw claim observed from provider or headers
- `normalized_value`: Standardized value (e.g. SPDX identifier, ISO timestamp)
- `source_provider`: `huggingface`, `kaggle`, `openml`, `uci`, etc.
- `source_url`: Canonical URL where evidence was extracted
- `evidence_method`: `PROVIDER_METADATA`, `PROVIDER_API`, `HTTP_HEAD`, `HTTP_GET`, `DOCUMENTATION`, `OFFLINE_FIXTURE`
- `evidence_strength`:
  - `DIRECT`: Explicitly stated by the authoritative provider/source
  - `CORROBORATED`: Multiple independent sources confirm the exact same value
  - `INDIRECT`: Inferred from secondary properties without explicit claim
  - `UNVERIFIED`: Missing or unavailable evidence
  - `CONFLICTING`: Contradictory values observed across reliable sources
- `supports_claim`: Boolean indicating positive or negative verification outcome

---

## 5. Conflict Detection & Preservation Engine

When independent sources present contradictory factual information, the engine creates an auditable `ConflictRecord`:
- `conflict_id`: `CONF-XXXXXX-XX`
- `claim_type`: `SIZE`, `FORMAT`, `LICENSE`, etc.
- `field_name`: Contested attribute
- `source_a` vs `source_b`: Conflicting sources (e.g., `PROVIDER_METADATA` vs `DATASET_DESCRIPTION`)
- `value_a` vs `value_b`: Conflicting values (e.g., `10,000 rows` vs `50,000 rows`)
- `severity`: `MINOR`, `MAJOR`, `CRITICAL`
- `resolution_status`: `UNRESOLVED` (never silently resolved or overwritten)
- `resolution_notes`: Detailed explanation of the contradiction

---

## 6. Provider Verification Capabilities & UCI Policy

Provider capability matrix:
| Provider | Live Metadata API | Live Schema Inspection | License Verification | Revision Tracking | Live Accessibility Check |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Hugging Face** | ✅ Supported | ✅ Supported (Dataset Viewer) | ✅ Supported | ✅ Supported (Commit hash) | ✅ Supported |
| **Kaggle** | ✅ Supported | ⚠️ Bounded Metadata | ✅ Supported | ✅ Supported (Version tag) | ✅ Supported |
| **OpenML** | ✅ Supported | ✅ Supported (Data features) | ✅ Supported | ✅ Supported (Version int) | ✅ Supported |
| **UCI ML Repo** | ⚠️ Documented Catalog Only | ⚠️ Fixture Only | ⚠️ Fixture Only | ⚠️ Fixture Only | ❌ **NOT_SUPPORTED (Live)** |

> **UCI Programmatic Disclosure**: UCI Machine Learning Repository live programmatic discovery and dynamic verification remain strictly `NOT_SUPPORTED`. Controlled verification is performed exclusively via offline curated fixtures. Unsupported capabilities explicitly declare `NOT_SUPPORTED` and never fabricate live verification evidence.

---

## 7. Versioning & Refresh Lifecycle

- **Snapshot Immutability**: Refreshing a dataset verification (`POST /api/dataset-verification/{id}/refresh`) creates a brand-new `DatasetVerificationRecord` with `version_index = previous.version_index + 1`.
- **Historical Preservation**: All previous verification snapshots and evidence records remain fully queryable in SQLite for historical reproducibility and audit compliance.
- **Lineage Integrity**: Full verification chain is maintained:
  $$\text{Discovery Session} \to \text{Candidate} \to \text{Verification Snapshot (v1, v2, ...)} \to \text{Evidence Items} + \text{Conflicts}$$

---

## 8. Database Architecture

SQLite Registry schema (`data/registry.db`):
- `dataset_verifications`: Primary versioned verification records (`verification_id`, `candidate_id`, `discovery_id`, `version_index`, `verification_status`, `verification_record_json`)
- `verification_evidence`: Individual atomic evidence items (`evidence_id`, `verification_id`, `candidate_id`, `claim_type`, `evidence_strength`, `evidence_json`)
- `verification_conflicts`: Contradiction records (`conflict_id`, `verification_id`, `candidate_id`, `claim_type`, `severity`, `resolution_status`, `conflict_json`)
- `verification_access_checks`: Reachability and HTTP check snapshots
- `verification_schema_snapshots`: Extracted column and feature structures

---

## 9. API & CLI Specification

### REST API Endpoints
- `POST /api/dataset-verification/verify`: Run verification on a candidate ID.
- `GET /api/dataset-verification`: List verification records with pagination.
- `GET /api/dataset-verification/{verification_id}`: Retrieve full verification record.
- `GET /api/dataset-verification/candidate/{candidate_id}`: List all version snapshots for a candidate.
- `GET /api/dataset-verification/{verification_id}/evidence`: List evidence items.
- `GET /api/dataset-verification/{verification_id}/conflicts`: List detected conflicts.
- `GET /api/dataset-verification/{verification_id}/access`: Retrieve accessibility check.
- `GET /api/dataset-verification/{verification_id}/schema`: Retrieve schema snapshot.
- `POST /api/dataset-verification/{verification_id}/refresh`: Refresh metadata and generate next version snapshot.
- `GET /api/dataset-verification/providers`: List provider verification capability declarations.

### CLI Subcommands
```bash
python main.py verify-dataset --candidate CAND-0001
python main.py list-verifications --limit 20
python main.py show-verification --id VER-0001
python main.py show-evidence --id VER-0001
python main.py show-verification-conflicts --id VER-0001
python main.py refresh-verification --id VER-0001
python main.py verify-provider
```

---

## 10. Frontend Implementation

- **Location**: Deeply integrated into the Dataset Discovery workflow (`frontend/src/App.jsx`).
- **Interactive Triggers**: "Verify Dataset" action on every discovery candidate card.
- **Visual Auditing**:
  - Verification Status Badge (`VERIFIED`, `PARTIALLY_VERIFIED`, `CONFLICTING_EVIDENCE`, `UNAVAILABLE`)
  - Full Evidence Inspector Drawer with claim-by-claim drill-down (Observed value, Source provider, Evidence method, Strength, Timestamp)
  - Conflicting Evidence Warning Panel with side-by-side claim comparison
  - Verification History & Version Selector (v1, v2, ...)
- **Strict Boundary Check**: NO suitability scores, match percentages, or recommendation badges appear anywhere in the verification UI.

---

## 11. Testing & Verification

Comprehensive test suite in `tests/test_dataset_verification.py`:
- **Requirement Groups Tested**:
  - Group A: Schema validation & default statuses
  - Group B: Evidence item creation & linking
  - Group C: Identity match & mismatch detection
  - Group D: Canonical URL consistency
  - Group E: Accessibility reachability & offline handling
  - Group F: HTTP status code recording
  - Group G: Authentication-required distinction (`AUTH_REQUIRED != NOT_FOUND`)
  - Group H: Bounded network enforcement
  - Group I: License SPDX normalization & unknown handling
  - Group J: Provenance extraction
  - Group K: Version & revision tracking
  - Group L: Unknown version preservation
  - Group M: Format verification
  - Group N: Size & row count verification
  - Group O: Schema inspection
  - Group P: Target role verification from documentation
  - Group Q: Modality classification & decoupling
  - Group R: Temporal component identification
  - Group S: Spatial coordinate & region extraction
  - Group T: Bounded documentation excerpting
  - Group U: Contradiction & conflict detection
  - Group V: Unresolved questions logging
  - Group W: Evidence strength levels
  - Group X: Bounded evidence persistence
  - Group Y: Credential & header sanitization
  - Group Z: Provider capability declaration
  - Group AA: UCI unsupported live status verification
  - Group AB: Offline fixture attribution
  - Group AC: Cache reuse
  - Group AD: Versioning & refresh history
  - Group AE: Lineage integrity
  - Group AF: REST API endpoints
  - Group AG: CLI commands
  - Group AH: Frontend state & payload schema
  - Group AI: Regression with Phases 19–21
  - Group AJ: The 12 Critical Negative Tests

### The 12 Critical Negative Tests
1. `test_negative_1_public_url_does_not_imply_open_license`: Verified that public accessibility does not default to open license.
2. `test_negative_2_dataset_title_does_not_establish_target`: Verified dataset titles do not infer target columns.
3. `test_negative_3_column_named_target_does_not_automatically_establish_target_role`: Verified column named "target" is not confirmed target without evidence.
4. `test_negative_4_historical_records_do_not_imply_time_series`: Verified historical timestamps do not alter tabular modality to time series.
5. `test_negative_5_provider_popularity_does_not_establish_correctness`: Verified download counts do not upgrade evidence strength.
6. `test_negative_6_missing_metadata_remains_unknown`: Verified missing properties remain `UNKNOWN`.
7. `test_negative_7_unsupported_provider_capability_does_not_fabricate_evidence`: Verified unsupported operations return `NOT_SUPPORTED`.
8. `test_negative_8_auth_required_does_not_become_not_found`: Verified 401/403 status is mapped to `AUTH_REQUIRED` or `BLOCKED`, not `NOT_FOUND`.
9. `test_negative_9_conflicting_row_counts_remain_conflicting`: Verified contradicting values are recorded as `CONFLICTING_EVIDENCE` and `UNRESOLVED`.
10. `test_negative_10_offline_fixture_evidence_not_labelled_live`: Verified offline fixtures are explicitly tagged `OFFLINE_FIXTURE`.
11. `test_negative_11_evidence_does_not_generate_suitability_score`: Verified absence of match or suitability scores.
12. `test_negative_12_verification_does_not_call_phase23_matching`: Verified isolation from Phase 23 matching routines.

---

## 12. Limitations & Privacy

1. **Natural Limitations**: Schema inspection is bounded by public provider endpoints and file headers; full data distributions require Phase 24 ingestion.
2. **Network Boundaries**: Live network checks are opt-in and strictly bounded (timeout $\le 5$s, HEAD / limited GET only).
3. **Security & Privacy**: Zero persistence of API keys, Bearer tokens, or cookies. Raw provider JSON payloads are sanitized and bounded.

---

## 13. Phase 23 Handoff Contract

Phase 23 (Problem–Dataset Matching) receives:
- `candidate_id` & `verification_id`
- Verified facts (normalized format, size, schema, confirmed target, modality, temporal/spatial components)
- Evidence items with verified strengths (`DIRECT`, `CORROBORATED`, `INDIRECT`)
- Open conflicts (`ConflictRecord`) and unresolved factual questions
- Full provenance chain and version indexes

Phase 23 may then safely compute compatibility and requirement-to-evidence matching without guessing or re-verifying facts.

---

## 14. Phase 22 Completion Report

```text
============================================================
PHASE 22 COMPLETION REPORT — DATASET VERIFICATION & EVIDENCE
============================================================

PHASE_22_TESTS:
76 / 76 PASSED

PHASE_19_22_TESTS:
243 / 243 PASSED

FULL_REPOSITORY_TESTS:
490 / 490 PASSED

FRONTEND_BUILD:
PASS (2,759 modules transformed, 0 errors)

LIVE_PROVIDER_VERIFICATION:
NOT RUN (Default offline test suite runs 100% offline with zero external network / API key dependencies)

UCI_PROGRAMMATIC_STATUS:
NOT_SUPPORTED (Controlled curated fixtures only; unconfigured live discovery declared NOT_SUPPORTED)

RAW_PROVIDER_PAYLOAD_PERSISTENCE:
BOUNDED

MATCHING_IMPLEMENTED:
NO

RANKING_IMPLEMENTED:
NO

RECOMMENDATION_IMPLEMENTED:
NO

FINAL_STATUS:
READY_FOR_PHASE_23
============================================================
```
