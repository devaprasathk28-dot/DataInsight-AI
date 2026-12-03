# DataInsight AI — Phase G0 Baseline Report
**Audit Date**: October 2026  
**Phase Status**: Phase G0 Complete (Read-Only UX Audit & Baseline Establishment)  
**Authorization**: Phase F Locked; Phase G0 Read-Only Execution Only  

---

## 1. Executive Summary

This document establishes the verified, empirical baseline for DataInsight AI prior to any Phase G implementation. All measurements, test results, build artifacts, and database records have been verified via direct inspection and automated execution without modifying any production code, database entries, ML algorithms, or API contracts.

---

## 2. Production Registry & Database Integrity

Direct execution of SQLite verification queries confirmed that the production dataset registry is intact and free of corruption.

| Metric | Verified Value | Target Constraint | Status |
| :--- | :--- | :--- | :--- |
| **Database Path** | `data/registry.db` | Immutable registry location | VERIFIED |
| **Table Inspected** | `dataset_versions` | Immutable dataset version records | VERIFIED |
| **Row Count** | **30 rows** | Exactly 30 rows preserved | PASS |
| **PRAGMA integrity_check** | `ok` | Zero database corruption | PASS |

### Verification Command & Output:
```powershell
python -c "import sqlite3; con = sqlite3.connect('data/registry.db'); cur = con.cursor(); print('Rows:', cur.execute('SELECT COUNT(*) FROM dataset_versions;').fetchone()[0]); print('Integrity:', cur.execute('PRAGMA integrity_check;').fetchall()); con.close()"
# Output:
# Rows: 30
# Integrity: [('ok',)]
```

---

## 3. Frontend Test Suite Baseline

Execution of the frontend automated test suite (`frontend/test_navigation.test.js`) verifies navigation structure, accessibility landmarks, design system tokens, and lazy-loading boundaries.

| Test Case | Execution Time | Status |
| :--- | :--- | :--- |
| Navigation Configuration: All 6 Canonical Groups Exist | 1.43ms | PASS |
| Navigation Configuration: Exactly 33 Unique Tools Registered | 0.19ms | PASS |
| Navigation Configuration: Every Baseline Tab is Fully Preserved | 0.29ms | PASS |
| Route Preservation: App.jsx Contains Conditional Rendering for Every Registered Tab | 6.76ms | PASS |
| Browser Navigation & Hash State Persistence in App.jsx | 2.31ms | PASS |
| Accessibility Landmarks & Semantics Verification | 2.86ms | PASS |
| getToolById Helper Semantics | 0.21ms | PASS |
| Design System Tokens: Colors, Spacing, and Status Contracts | 0.16ms | PASS |
| Phase F: Lazy-Loading and Suspense Boundary Verification in App.jsx | 4.01ms | PASS |
| Phase F: Shared Design System Adoption Across Migrated Views | 4.40ms | PASS |
| **Total Test Suite** | **165.34ms** | **10 / 10 PASS (100%)** |

---

## 4. Production Build & Bundle Metrics

Execution of `npm run build` using Vite v8.2.0 establishes the production build metrics and bundle composition.

### Build Summary
- **Module Transformation**: 2,781 modules transformed in 2.16s
- **Exit Code**: 0 (Clean build)
- **HTML Artifact**: `dist/index.html` — 0.57 kB (gzip: 0.36 kB)
- **CSS Artifact**: `dist/assets/index-CTOvAk6K.css` — 119.53 kB (gzip: 16.20 kB)
- **Main Bundle**: `dist/assets/index-B4CyqPRM.js` — **1,234.80 kB** (gzip: **293.58 kB**)

### Asynchronous Code-Split View Chunks (Phase F Foundation)
| Chunk Filename | Component | Size (Uncompressed) | Size (gzip) |
| :--- | :--- | :--- | :--- |
| `DatasetWorkspaceView-MWZsqWfo.js` | `DatasetWorkspaceView.jsx` | 49.59 kB | 10.34 kB |
| `ModelGovernanceView-CpTJIEwc.js` | `ModelGovernanceView.jsx` | 33.41 kB | 6.93 kB |
| `CrisisDecisionView-ZuPLxRxk.js` | `CrisisDecisionView.jsx` | 25.56 kB | 6.12 kB |
| `ModelOperationsView-BtfhEHMa.js` | `ModelOperationsView.jsx` | 25.14 kB | 5.38 kB |
| `OperationsCommandCenter-O3m4YU3z.js` | `OperationsCommandCenter.jsx` | 23.80 kB | 5.94 kB |
| `IncidentSafetyView-CC1UXBwo.js` | `IncidentSafetyView.jsx` | 22.09 kB | 4.83 kB |
| `ResilienceRecoveryView-CyYhBtaP.js` | `ResilienceRecoveryView.jsx` | 13.36 kB | 3.00 kB |
| `RiskResponsibleAIView-BNhokGSO.js` | `RiskResponsibleAIView.jsx` | 4.77 kB | 1.91 kB |
| `AllToolsView-B_onaPXu.js` | `AllToolsView.jsx` | 4.28 kB | 1.51 kB |

### Shared Design System Sub-Chunks
| Sub-Chunk Filename | Primitive Component | Size (Uncompressed) | Size (gzip) |
| :--- | :--- | :--- | :--- |
| `Button-LSGX6Hmw.js` | `Button.jsx` | 12.76 kB | 4.94 kB |
| `Panel-CIZOqmxC.js` | `Panel.jsx` | 1.33 kB | 0.55 kB |
| `PageHeader-BXRGtv1R.js` | `PageHeader.jsx` | 1.07 kB | 0.49 kB |
| `EmptyState-CSso4gjy.js` | `EmptyState.jsx` | 0.79 kB | 0.44 kB |

---

## 5. Full Python Regression Baseline

- **Total Test Cases**: 4,464 tests
- **Passing**: 4,464 (100%)
- **Failures / Errors**: 0
- **Third-Party Warnings**: 466 (known pandas/scipy deprecations, tracked in Phase F report)
- **Exit Code**: 0

---

## 6. Architecture & Codebase Inventory Baseline

- **Total Registered Tools**: Exactly 33 tools defined in `frontend/src/components/navigation/navConfig.js`
- **Total Navigation Groups**: 6 canonical groups (`overview_data`, `discovery_verification`, `problem_algo`, `model_eval`, `governance_risk`, `resilience_ops`)
- **Modular Views Migrated**: 8 views (`upload`, `model_governance`, `risk_responsible_ai`, `incident_safety`, `model_operations`, `resilience_recovery`, `crisis_decision`, `crisis_operations`)
- **Inline Views Remaining in `App.jsx`**: 25 views (~10,500 lines of JSX)
- **Largest Inline Module**: `discovery` (1,680 lines directly inside `App.jsx`, lines 8257–9936)
- **Main JS Bundle Optimization Opportunity**: The main bundle stands at 1,234.80 kB due to the 25 inline views remaining in `App.jsx`. Extracting remaining views in Phase G will reduce the main bundle well below the 500 kB threshold.
