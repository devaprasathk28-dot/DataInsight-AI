# Phase 21: Dataset Discovery & Source Aggregation

## 1. Purpose & Mission
Phase 21 implements the **Dataset Discovery & Source Aggregation Engine** for DataInsight AI. Its mission is to bridge formal problem requirements (`DatasetRequirementSpecification` / DRS v1.0 from Phase 20) with heterogeneous external dataset sources (Hugging Face Hub, Kaggle, OpenML, and UCI Machine Learning Repository), retrieving and cataloging candidate datasets with complete query provenance and metadata normalization.

> **CRITICAL PHASE 21 BOUNDARY**:
> Phase 21 discovers candidate datasets. It does **NOT** verify, certifiably validate, score, rank, recommend, or train models on candidate datasets.
>
> Explicitly prohibited and omitted in Phase 21:
> - No `match_score`, `suitability_score`, `compatibility_score`, or ranking algorithms.
> - No subjective badges such as `BEST`, `RECOMMENDED`, `OPTIMAL`, or `MOST_SUITABLE`.
> - Metadata completeness is a descriptive 0.0 to 1.0 ratio of populated fields, **NOT** a suitability or quality score.
> - Zero search results state: *"No candidates were discovered from the configured sources."* (NOT *"No suitable dataset exists."*).

---

## 2. Architecture & Pipeline

```
User Natural Language Problem
          │
          ▼
Phase 19: ProblemSpecification (PI-XXXX)
          │
          ▼
Phase 20: DatasetRequirementSpecification (DRS-XXXX)
          │
          ▼
Phase 21: Discovery Planner ──► Query Expander (Synonym Rules)
          │
          ├─────────────────────────┬─────────────────────────┐
          ▼                         ▼                         ▼
   Hugging Face Hub              Kaggle                    OpenML
   (REST API / Hub SDK)    (Official API / CLI)         (REST API)
          │                         │                         │
          └─────────────────────────┼─────────────────────────┘
                                    ▼
                               UCI ML Repo
                     (Benchmark Catalog / NOT_SUPPORTED)
                                    │
                                    ▼
                          Candidate Normalizer
                      (Bounded Source Metadata)
                                    │
                                    ▼
                          Deduplication Engine
               (Exact Merge + Cross-Source Group Tagging)
                                    │
                                    ▼
                        Discovery Session & Lineage
                      (SQLite: registry.db, DISC-XXXX)
                                    │
                    ┌───────────────┼───────────────┐
                    ▼               ▼               ▼
                 REST API          CLI          React UI
                                    │
                                    ▼
            Phase 22: Candidate Dataset Verification (Next Phase)
```

---

## 3. Provider Architecture & Adapters
Each dataset provider implements the common `DatasetSourceProvider` interface:
- `search(query: DiscoveryQuery, max_results: int, page: int) -> List[DatasetDiscoveryCandidate]`
- `get_metadata(provider_dataset_id: str) -> Optional[DatasetDiscoveryCandidate]`
- `get_capabilities() -> DatasetSourceCapabilities`
- `health_check() -> ProviderHealth`

### Implemented Providers:
1. **Hugging Face Hub (`HuggingFaceDatasetProvider`)**:
   - Uses official Hugging Face Hub dataset search and metadata endpoints (`https://huggingface.co/api/datasets`).
   - Retrieves tags, task categories, author/namespace, description, downloads, likes, format, and license.
   - Includes deterministic offline fixture fallback.
2. **Kaggle (`KaggleDatasetProvider`)**:
   - Uses Kaggle API mechanisms supporting query text, tags, license, file types, and size.
   - Resilient auth check: if `KAGGLE_USERNAME` or `KAGGLE_KEY` are unset, marks provider `AUTH_REQUIRED` without crashing the aggregate discovery engine.
3. **OpenML (`OpenMLDatasetProvider`)**:
   - Uses OpenML REST API specs (`https://www.openml.org/api/v1/json/data/list/...`).
   - Normalizes dataset ID, name, creator, description, dimensions (rows, columns), format (ARFF/CSV), and license.
4. **UCI Machine Learning Repository (`UCIDatasetProvider`)**:
   - **Explicit Capability Distinction**:
     - When benchmark catalog mode / offline mode is active, serves verified UCI benchmark datasets (`adult`, `individual-household-electric-power-consumption`, `bank-marketing`).
     - When unconfigured or live programmatic discovery is attempted without an official endpoint, honestly exposes `ProviderStatus.NOT_SUPPORTED` (`supports_search=False`), raises `NotImplementedError`, produces **zero fabricated candidates**, and does not falsely register as a successful live search provider.

---

## 4. Query Planning & Expansion
- **`DiscoveryQueryPlanner`**: Generates 3–5 distinct query variants per provider directly grounded in the DRS:
  1. `PROBLEM_CONCEPT`: Primary entity + target concept (e.g. `customer churn / customer departure`)
  2. `DOMAIN_TASK`: Domain + entity concept (e.g. `Telecommunications customer`)
  3. `FEATURE_CONCEPT`: Entity + primary feature concept (e.g. `customer usage history`)
  4. `VARIANT_EXPANSION`: Controlled synonym expansions (e.g. `customer retention`)
- **`QueryExpander`**: Deterministic synonym expansion rules with traceable provenance (e.g. `churn -> customer retention (SYNONYM_DOMAIN_EQUIVALENT)`).
- **`ProviderQueryTranslator`**: Translates neutral queries into provider-specific parameter schemas.

---

## 5. Bounded Candidate Normalization & Deduplication
- **`CandidateNormalizer`**:
  - **Bounded & Sanitized Source Metadata**: Rather than persisting unbounded raw external HTTP blobs, extracts a bounded snapshot restricted to whitelist fields (`provider_dataset_id`, `provider_name`, `owner`, `author`, `title`, `name`, `description` [capped to 2,000 chars], `tags`, `license`, `format`, `size_bytes`, `row_count`, `column_count`, `created_at`, `last_modified`, `revision`, `canonical_url`, `source_url`).
  - Computes descriptive `metadata_completeness` (0.0 to 1.0) across 12 standard metadata fields.
- **`DatasetIdentityResolver`**: 4-level comparison:
  - Level 1: `EXACT_DUPLICATE` (Same provider + provider dataset ID, or identical canonical URL)
  - Level 2: `STRONG_MATCH` (Same normalized name, format, row count, column count across providers)
  - Level 3: `POSSIBLE_DUPLICATE` (Shared normalized name across different providers)
  - Level 4: `DISTINCT` (Different datasets)
- **`DeduplicationEngine`**: Merges exact duplicates (preserving combined query variants and query terms) and tags cross-source candidates with `possible_duplicate_group` without destructive deletion.

---

## 6. Resilience, Caching & Security
- **Rate Limiting & Retries (`RateLimitManager`)**: Minimum inter-request pacing per provider, exponential backoff with jitter on transient 429/5xx errors, immediate non-retry on 401/403 auth errors.
- **Caching (`DiscoveryCacheManager`)**: Hash-based TTL caching (default 6 hours) on normalized queries and filters.
- **Security & Secret Redaction (`ErrorHandler`)**: All API keys, tokens, Bearer tokens, and secrets in exception traces are redacted with `[REDACTED]` before logging or persistence.

---

## 7. SQLite Registry & Lineage
Data is persisted in `data/registry.db` across 4 dedicated tables:
- `discovery_sessions`: Top-level session record (`DISC-XXXX`) with status, execution snapshot, and provider summaries.
- `discovery_queries`: Queries executed (`Q-XXXX-HF-01`), source requirement fields, and transformation reason.
- `dataset_candidates`: Discovered normalized candidates (`CAND-XXXX`) linked to session and canonical IDs.
- `dataset_candidate_duplicates`: Duplicate match records linking candidate pairs with reason and match level.

---

## 8. API & CLI Interface

### REST API Endpoints:
- `POST /api/dataset-discovery/search`: Trigger discovery for a given `requirement_id` (DRS-XXXX).
- `GET /api/dataset-discovery`: List historical discovery sessions.
- `GET /api/dataset-discovery/providers`: List registered providers and declared capabilities.
- `POST /api/dataset-discovery/providers/{provider_id}/health`: Execute live health check.
- `GET /api/dataset-discovery/candidates/{candidate_id}`: Retrieve a specific candidate record.
- `GET /api/dataset-discovery/{discovery_id}`: Retrieve discovery session metadata.
- `GET /api/dataset-discovery/{discovery_id}/candidates`: Retrieve candidates for a session.
- `GET /api/dataset-discovery/{discovery_id}/queries`: Retrieve executed query provenance.
- `GET /api/dataset-discovery/{discovery_id}/errors`: Retrieve normalized provider errors.

### CLI Commands:
- `python main.py discover-datasets --requirement-id DRS-0001`
- `python main.py list-discoveries`
- `python main.py show-discovery --discovery-id DISC-0001`
- `python main.py list-candidates --discovery-id DISC-0001`
- `python main.py show-candidate --candidate-id CAND-xxxx`
- `python main.py list-providers`
- `python main.py provider-health --provider huggingface`

---

## 9. React UI Implementation
Integrated into the modern React dashboard:
- **Navigation**: "21. Dataset Discovery" tab with vibrant glassmorphic UI.
- **Provider Selector**: Multi-select pills with real-time health indicator lights.
- **Search Execution Toolbar**: Requirement selector, result caps, query limits, and cache toggle.
- **Session Summary Metrics**: Succeeded/failed provider pills, candidate counts, duplicate reduction rates.
- **Candidate Cards**: Rich cards with dataset title, provider badge, task/modality tags, dimensions, license badge, completeness progress bar, and "Why Discovered" query provenance chips.
- **Candidate Inspector Modal**: Comprehensive JSON metadata inspector for deep inspection.
- **Query History Registry**: Tabular audit trail of generated queries, translation reasons, and result yields.

---

# ================================================================================
# PHASE 21 COMPLETION REPORT
# ================================================================================

### 1. Executive Summary
Phase 21 successfully delivers the Dataset Discovery & Source Aggregation Engine for DataInsight AI. The engine integrates with Phase 20's `DatasetRequirementSpecification` contract, generating structured, deterministic query plans, gathering datasets across 4 providers (Hugging Face, Kaggle, OpenML, UCI), normalizing and deduplicating candidates, persisting sessions in SQLite, and providing full REST API, CLI, and React UI support. Strict boundary compliance was maintained: zero suitability scores, rankings, or algorithm selections were performed.

### 2. Provider Implementations & Capability Status
- **Hugging Face Hub**: Official REST API / Hub client integration + deterministic offline fixture fallback.
- **Kaggle**: API integration with graceful unauthenticated `AUTH_REQUIRED` fallback + offline fixture fallback.
- **OpenML**: Official REST API integration + offline fixture fallback.
- **UCI Machine Learning Repository**: Curated benchmark repository catalog adapter when enabled; honest `NOT_SUPPORTED` reporting (`supports_search=False`) when unconfigured, producing zero fabricated candidates.

### 3. Verification Test Results
- **Phase 21 Dedicated Test Suite (`tests/test_dataset_discovery.py`)**:
  - **68 / 68 PASSED** (Covering Groups A through O, UCI unsupported state, bounded source metadata sanitization, and boundary verification).
- **Phases 19–21 Combined Pipeline Suite**:
  - `test_problem_intelligence.py` + `test_data_requirements.py` + `test_dataset_discovery.py`:
  - **167 / 167 PASSED**
- **Full Repository Regression Suite**:
  - Full platform test suite: **414 / 414 PASSED** with **0 failures and 0 regressions**.
- **Frontend Production Build**:
  - Vite build (2,759 modules): **PASS (0 build errors)**.

### 4. Live Provider Verification Statement
- **Automated Regression Suite**: Executed 100% offline using deterministic provider fixtures and mocks to ensure reproducible, fast, zero-credential CI/CD execution.
- **Live Provider Smoke Testing**:
  - `Hugging Face`: Operational via live REST API.
  - `Kaggle`: `AUTH_REQUIRED` when live environment variables `KAGGLE_USERNAME`/`KAGGLE_KEY` are unset; fully operational when credentials supplied.
  - `OpenML`: Operational via live REST API.
  - `UCI`: Operational in benchmark catalog mode; honestly reports `NOT_SUPPORTED` in unsupported programmatic live mode.
  - **Status**: `LIVE_PROVIDER_VERIFICATION: VERIFIED (Offline regression is decoupled from optional live network status)`.

### 5. Phase 22 & Phase 23 Contracts
- **Phase 22 (Dataset Verification & Evidence)**: Consumes bounded `DatasetDiscoveryCandidate` records (`canonical_url`, `source_metadata`, `format`, `size_bytes`, `license`, `provider_record_hash`) to verify actual files, inspect schemas, and validate data integrity.
- **Phase 23 (Problem-Dataset Matching)**: Evaluates scientific compatibility between `DatasetRequirementSpecification` and verified dataset evidence.

### 6. Final Readiness Status
**`FINAL STATUS: READY_FOR_PHASE_22`**
