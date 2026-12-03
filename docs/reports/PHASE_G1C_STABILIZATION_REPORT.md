# Phase G1C — Regression Failure Investigation & Baseline Stabilization Report

**Execution Timestamp**: 2026-10-17  
**Operating Environment**: Windows (PowerShell), Python 3.14.2, pytest 9.1.1, Node v22.13.0, Vite 8.2.0  
**Session Baseline Target**: Green regression baseline, verified frontend & production data integrity, documented modal accessibility status.

---

## 1. Initial State & Files Changed

### Initial Baseline State (Inherited from Phase G1B-Final)
- **Reported Python Suite**: 4,463 passed, 1 failed, 0 skipped (total 4,464 tests), 815,349 warnings, 31m 21s duration.
- **Failing Test**: `tests/test_model_resilience.py::test_canonical_api_has_15_get_endpoints_and_extensions_are_separate`.
- **Reported Failure Symptom**: `AssertionError: assert set() == {('GET', '/api/resilience'), ...}` (`actual` evaluated to an empty set `set()`).
- **Frontend Baseline**: 14/14 tests passed, 0 lint errors, 155 warnings, production build succeeded.
- **Production Registry**: 30 dataset versions in `data/registry.db`, SQLite integrity `ok`.
- **External Backup**: Verified at `C:\Users\devap\Documents\DataInsight_AI_Backups\backup_20261016_231500`.

### Files Changed
- `tests/test_model_resilience.py`: Lines 739–772 updated to inspect `model_resilience_router.routes` directly instead of querying `app.routes` as flat route tuples, aligning with the sister suite in `tests/test_model_risk.py`.
- **Zero Production Code Modified**: No API endpoints, schemas, database code, ML pipelines, or UI components were altered.

---

## 2. Root Cause Analysis with Evidence

### Diagnostic Investigation
1. **Route Introspection Failure**:
   - `test_canonical_api_has_15_get_endpoints_and_extensions_are_separate` in `tests/test_model_resilience.py` previously attempted:
     ```python
     actual = {
         (method, route.path)
         for route in app.routes
         for method in getattr(route, "methods", set())
         if method == "GET" and route.path.startswith("/api/resilience") and not route.path.endswith("/validate")
     }
     ```
   - In modern FastAPI / Starlette, routers mounted via `app.include_router(model_resilience_router)` are encapsulated as `_IncludedRouter` objects within `app.routes`.
   - Direct introspection of `_IncludedRouter` confirmed:
     ```text
     AttributeError: '_IncludedRouter' object has no attribute 'path'
     getattr(route, 'methods', set()) -> set()
     ```
   - As a result, the list comprehension silently skipped all resilience routes and evaluated to `set()`.

2. **Verification of Live FastAPI Application Contract**:
   - **OpenAPI Schema Introspection**: Querying `app.openapi()['paths']` proved all 16 resilience endpoints are registered:
     - 15 Canonical GET Endpoints: `/api/resilience`, `/api/resilience/{resilience_id}`, `/scenarios`, `/capabilities`, `/plans`, `/procedures`, `/dependencies`, `/tests`, `/evidence`, `/objectives`, `/observations`, `/assessment`, `/gaps`, `/review`, `/snapshot`.
     - 1 Extension GET Endpoint: `/api/resilience/{resilience_id}/validate`.
     - 10 Extension Mutation Endpoints (`POST`).
   - **Live HTTP Execution**: Direct invocation via `TestClient(app)` confirmed runtime operation:
     - `client.get('/api/resilience')` -> `200 OK`
     - `client.get('/api/resilience/MISSING-RESILIENCE/...')` -> `404 Not Found` across all 14 parameterized endpoints.
   - **Structural Comparison with Sister Tests**:
     - `tests/test_model_risk.py::test_canonical_api_has_15_get_endpoints_and_extensions_are_separate` (line 267) imports `model_risk_router` and checks `model_risk_router.routes` directly while validating `TestClient(app)` live requests.
     - `tests/test_model_resilience.py` was an inconsistent copy that omitted the router import and mistakenly inspected `app.routes`.

---

## 3. Minimal Fix and Justification

### Implementation
In `tests/test_model_resilience.py`:
```python
def test_canonical_api_has_15_get_endpoints_and_extensions_are_separate():
    from src.api import app
    from src.ml.model_resilience.resilience_routes import router as model_resilience_router
    client = TestClient(app)
    resilience_id = "MISSING-RESILIENCE"

    expected = {
        ("GET", "/api/resilience"),
        *(("GET", f"/api/resilience/{{resilience_id}}{suffix}") for suffix in (
            "", "/scenarios", "/capabilities", "/plans", "/procedures", "/dependencies",
            "/tests", "/evidence", "/objectives", "/observations", "/assessment",
            "/gaps", "/review", "/snapshot",
        )),
    }
    actual = {
        (method, route.path)
        for route in model_resilience_router.routes
        for method in getattr(route, "methods", set())
        if method == "GET" and not route.path.endswith("/validate")
    }
    assert actual == expected
    assert len(actual) == 15

    # Extension endpoint validate is present
    all_routes = {
        (method, route.path)
        for route in model_resilience_router.routes
        for method in getattr(route, "methods", set())
    }
    assert ("GET", "/api/resilience/{resilience_id}/validate") in all_routes

    # List endpoint responds
    assert client.get("/api/resilience").status_code == 200
    # Missing profile returns 404
    assert all(client.get(path.replace("{resilience_id}", resilience_id)).status_code == 404 for _, path in expected if "{resilience_id}" in path)
```

### Justification
- **Preserves Full Assertion Rigor**: Does NOT weaken any assertions. All 15 canonical endpoints must match exactly, route count must equal 15, `/validate` must be present, and live HTTP requests against `app` must succeed.
- **Architectural Symmetry**: Conforms to the design pattern established across `test_model_risk.py`, `test_model_crisis.py`, and `test_model_operations.py`.
- **Zero Scope Creep**: Minimal single-file diff strictly confined to the failing test.

---

## 4. Warning Volume Investigation

### Root Cause
- Pytest emitted 815,097 warnings during the full regression run.
- Category frequency analysis isolated the primary culprit:
  - **Warning**: `joblib/numpy_pickle.py:207: DeprecationWarning: Setting the shape on a NumPy array has been deprecated in NumPy 2.5.`
  - **Volume Breakdown**:
    - `tests/test_what_if.py`: 252,630 warnings
    - `tests/test_dataset_versioning.py`: 108,270 warnings
    - `tests/test_explainability.py`: 76,190 warnings
    - `tests/test_multilabel_classification.py`: 68,170 warnings
    - `tests/test_api.py`: 64,760 warnings
    - `tests/test_dataset_doctor.py`: 64,160 warnings
    - `tests/test_binary_classification.py`: 60,150 warnings
    - `tests/test_leakage.py`: 60,150 warnings
    - `tests/test_multiclass_classification.py`: 60,150 warnings
    - Subtotal from this single line: **814,630 warnings (>99.9% of all warnings)**.
- **Assessment**:
  - The warnings are **repeated third-party library emissions** stemming from `joblib` unpickling serialized `scikit-learn` estimators under NumPy 2.5.
  - They do NOT represent application defects, logical errors, or memory leaks.
  - In accordance with instructions, **no global warning suppression** was added.

---

## 5. Focused Test Verification

1. **Isolated Failing Test**:
   - Command: `.\venv\Scripts\pytest.exe -v tests/test_model_resilience.py::test_canonical_api_has_15_get_endpoints_and_extensions_are_separate`
   - Result: `1 passed, 1 warning in 3.85s` (Exit Code: `0`).
2. **Complete Resilience Module**:
   - Command: `.\venv\Scripts\pytest.exe -v tests/test_model_resilience.py`
   - Result: `260 passed, 1 warning in 12.35s` (Exit Code: `0`).

---

## 6. Frontend Verification & Build Health

Commands executed in `frontend/`:
1. `npm test`:
   - Output: `14 passed, 0 failed, 0 skipped` (Duration: `237.98ms`, Exit Code: `0`).
   - Covered: Navigation groups, tool registry, tab rendering, hash state persistence, accessibility landmarks, design tokens, lazy-loading boundaries, empty states, Modal component, htmlFor/ID pairings, and table column header scopes.
2. `npm run lint`:
   - Output: `0 errors, 155 warnings` in 78ms across 29 files (oxlint, Exit Code: `0`).
3. `npm run build`:
   - Output: Vite v8.2.0 production build completed in 2.60s (Exit Code: `0`). Bundle size: `1,247.05 kB` (gzip: `295.67 kB`).

---

## 7. Data Integrity & External Backup Verification

Read-only verification via SQLite connection (`file:data/registry.db?mode=ro`):
- **Production Registry (`data/registry.db`)**:
  - `PRAGMA integrity_check`: `[('ok',)]`
  - `SELECT COUNT(*) FROM dataset_versions`: `30`
  - Mutation Status: Untouched / Read-Only.
- **External Backup (`C:\Users\devap\Documents\DataInsight_AI_Backups\backup_20261016_231500`)**:
  - Directory & DB Existence: Verified.
  - Backup `PRAGMA integrity_check`: `[('ok',)]`
  - Backup `SELECT COUNT(*) FROM dataset_versions`: `30`
  - Integrity Status: 100% Intact.

---

## 8. Modal Accessibility Verification Status

- **Source Code Verification**: Reinspected `frontend/src/components/ui/Modal.jsx` and History lineage modal integration:
  - WAI-ARIA Dialog semantics: `role="dialog"`, `aria-modal="true"`, `aria-label`.
  - Keyboard interactions: Escape key listener (`e.key === "Escape"` triggers `onClose()`), active Tab and Shift+Tab focus trap bounding focus to first and last focusable elements.
  - Focus restoration: `previouslyFocusedRef.current = document.activeElement` captured on mount and restored on cleanup.
  - Background scroll lock: `document.body.style.overflow = "hidden"`.
- **Runtime Browser Verification Status**:
  - Status: **`NOT TESTED`**.
  - Reason: The project frontend test runner is Node's built-in test runner (`node --test test_navigation.test.js`). No browser automation framework (Playwright, Cypress, Puppeteer, JSDOM) is installed or configured in `frontend/package.json`.
  - Strict Compliance: In accordance with project audit rules, runtime browser behavior is explicitly retained as `NOT TESTED` rather than inferred from source inspection.

---

## 9. Full Python Regression Suite Results

- **Command**: `.\venv\Scripts\pytest.exe -v`
- **Database Fixture**: Session-wide isolated SQLite database via `tests/conftest.py` (`setup_test_registry_db`).
- **Execution Duration**: 1,606.57s (26m 46s)
- **Exit Code**: `0`
- **Exact Test Counts**:
  - **Passed**: `4,464`
  - **Failed**: `0`
  - **Skipped**: `0`
  - **Total Tests**: `4,464`
  - **Warnings**: `815,097` (traced to NumPy 2.5 / joblib array shape deprecation)

---

## 10. Audit Decision & Final Status

### Final Status: `PASS_READY_FOR_G2`

### Decision Rationale:
1. **Failing Test Resolved**: The single regression failure in `tests/test_model_resilience.py` was thoroughly diagnosed, fixed with minimal scope, and verified both in isolation (1/1 passed) and across the full module (260/260 passed).
2. **100% Green Python Baseline Established**: The full Python test suite completed with **4,464 passed, 0 failed, 0 skipped, exit code 0**.
3. **Warning Volume Diagnosed**: The 815,097 warnings were definitively traced to third-party estimator deserialization (`joblib` on NumPy 2.5); no indiscriminate suppression was applied.
4. **Frontend Verified**: All 14 tests passed, 0 lint errors, production build succeeded.
5. **Data Preserved**: Production registry (`30` records, `ok` integrity) and external backup verified 100% intact.
6. **Transparent Limitations**: Modal runtime browser accessibility is explicitly retained as `NOT TESTED`.

Phase G1C stabilization is complete. The project baseline is stable, fully green, and ready for Phase G2.
