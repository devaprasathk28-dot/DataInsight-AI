# DataInsight AI — Phase G0 Comprehensive UX Audit & Architecture Gap Matrix
**Audit Date**: October 2026  
**Auditor**: Antigravity AI Pair Programmer  
**Authorization**: Phase F Locked; Phase G0 Read-Only Execution Only  
**Scope**: All 33 platform tools across 6 canonical enterprise intelligence groups  

---

## 1. Executive Summary & Audit Mandate

Phase G0 was authorized as a strictly read-only inspection phase to establish the baseline and produce an evidence-backed UX and architectural gap matrix covering all 33 tools registered in DataInsight AI.

### Core Governance Constraints Maintained
- **Zero Production Mutations**: Application production code, backend APIs, ML algorithms, database contents, schemas, and migrations remain unmodified.
- **Contract Preservation**: All 33 tool IDs, 6 navigation groups, hash-based URL routing, dataset ingestion/preview/registration contracts, parent lineage rules, and human authorization boundaries were treated as immutable.
- **Evidence Quality**: Every finding is classified as `CONFIRMED`, `SUSPECTED`, or `NOT VERIFIED` with explicit source code paths and line numbers.

### Key Audit Highlights
1. **Design System Bifurcation**:
   - The platform exhibits a stark architectural split: **8 modular views** (migrated in Phase F) successfully leverage the shared design system (`PageHeader`, `Panel`, `Badge`, `Button`), whereas **25 inline views** remaining in `frontend/src/App.jsx` have **0% adoption** of shared primitives, relying on ad-hoc Tailwind classes, inconsistent card surfaces, and raw unstyled buttons.
2. **Critical Workflow Finding (P1)**:
   - 10 tools that require an active dataset profile (`requiresData: true`) render a completely blank main viewport when deep-linked or refreshed in a fresh session due to strict compound JSX conditionals lacking fallback empty states.
3. **Accessibility Findings (P1 & P2)**:
   - Form controls across inline views lack `id`/`htmlFor` associations.
   - The Version History lineage modal lacks ESC dismissal, focus trapping, and ARIA dialog semantics.
   - 45+ data tables across the platform lack `scope="col"` header attributes.
4. **Bundle Performance (P2)**:
   - The main JavaScript bundle stands at **1,234.80 kB** (exceeding the 500 kB production threshold), largely driven by the 1,680-line inline `discovery` view inside `App.jsx`.

---

## 2. Platform Architecture & Navigation Topology

The platform architecture organizes 33 tools into 6 canonical navigation groups defined in [`frontend/src/components/navigation/navConfig.js`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/components/navigation/navConfig.js):

```mermaid
graph TD
    App[DataInsight AI Shell] --> G1[1. Overview & Data Workspace (4 Tools)]
    App --> G2[2. Data Discovery & Monitoring (4 Tools)]
    App --> G3[3. Problem & Algorithm Intelligence (7 Tools)]
    App --> G4[4. Model Evaluation & Reliability (11 Tools)]
    App --> G5[5. Governance, Risk & Safety (3 Tools)]
    App --> G6[6. Resilience, Crisis & Operations (4 Tools)]
    
    subgraph Modular [Code-Split Lazy Views (8)]
        V_upload[upload]
        V_gov[model_governance]
        V_risk[risk_responsible_ai]
        V_inc[incident_safety]
        V_ops[model_operations]
        V_res[resilience_recovery]
        V_crisis_d[crisis_decision]
        V_crisis_o[crisis_operations]
    end

    subgraph Inline [Inline in App.jsx (25)]
        I_g1[dashboard, analysis, history]
        I_g2[discovery, data-requirements, leakage, drift]
        I_g3[problem, algorithms, pda, decisions, decision_intelligence, algo_experiments, experiments]
        I_g4[binary, multiclass, multilabel, xai, doctor, what_if, performance, robustness, benchmarks, calibration, selective]
    end
```

---

## 3. Detailed Group-by-Group UX Audit

### Group 1: Overview & Data Workspace (4 Tools)
Canonical Group ID: `overview_data`  
Focus: Ingestion, readiness scoring, schema inspection, and immutable version registry.

#### 1. `upload` — Dataset Workspace
- **Location**: [`frontend/src/components/DatasetWorkspaceView.jsx`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/components/DatasetWorkspaceView.jsx) (1,414 lines)
- **Architecture**: Modular, code-split lazy chunk (`DatasetWorkspaceView-MWZsqWfo.js`, 49.59 kB).
- **Design System Adoption**: High. Uses `PageHeader`, `Button`, `Badge`, `Input`, `Select`, `Modal`.
- **Headers & Containers**: Standard `PageHeader` with Phase D badge; structured section panels with clean borders.
- **State Handling**: Comprehensive loading spinners during file upload/parsing; detailed validation error banners for invalid formats; structured preview table for bounded inspection.
- **Accessibility**: Includes `aria-label` attributes on primary controls. Table headers lack `scope="col"` on 4 tables.
- **Workflow & Next Actions**: Highly clear. After ingestion, offers explicit "Select for Analysis" and "Register Dataset" buttons.
- **Gaps & Remediation**: Standardize 15 residual raw `<button>` filter tags to `<Button>` and add `scope="col"` to preview tables (P3).
- **Finding Status**: `CONFIRMED`.

#### 2. `dashboard` — Readiness Dashboard
- **Location**: [`frontend/src/App.jsx:L2007-L2235`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/App.jsx#L2007-L2235) (229 lines)
- **Architecture**: Inline in `App.jsx`.
- **Design System Adoption**: 0%. Uses raw `bg-gray-900 border-gray-800` cards.
- **Headers & Containers**: Ad-hoc grid of 4 metric summary cards (`Total Samples`, `Features`, `Memory Size`, `Sparsity`) followed by custom gauge card. No `PageHeader`.
- **State Handling**: **P1 Issue**: `{selectedTab === "dashboard" && data && (` causes a completely blank screen if `data` is null (direct deep-link `#dashboard`).
- **Accessibility**: Missing heading hierarchy (`<h1>`/`<h2>`); no ARIA attributes.
- **Workflow & Next Actions**: Static metric display without direct links to detailed analytics or modeling tabs.
- **Finding Status**: `CONFIRMED` (P1 on blank screen; P2 on lack of design system).

#### 3. `analysis` — Detailed Analytics
- **Location**: [`frontend/src/App.jsx:L2236-L2332`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/App.jsx#L2236-L2332) (97 lines)
- **Architecture**: Inline in `App.jsx`.
- **Design System Adoption**: 0%.
- **Headers & Containers**: Uses raw `bg-gray-900` card wrapping a Recharts Polar Map and correlation matrix.
- **State Handling**: **P1 Issue**: Blank screen if `data` is null (`selectedTab === "analysis" && data && (`).
- **Accessibility**: Recharts SVG elements lack accessible titles and descriptions for screen readers.
- **Workflow & Next Actions**: No next action provided.
- **Finding Status**: `CONFIRMED` (P1).

#### 4. `history` — Version History
- **Location**: [`frontend/src/App.jsx:L3491-L3848`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/App.jsx#L3491-L3848) (358 lines)
- **Architecture**: Inline in `App.jsx`.
- **Design System Adoption**: 0%.
- **Headers & Containers**: Custom header card with blurred purple glow; raw table of versions.
- **State Handling**: Displays spinner during `fetchVersions()`.
- **Accessibility**: **P1 Issue**: Custom `versionDetailsModal` (`L3760-L3840`) does not support ESC dismissal, does not trap focus, and lacks ARIA dialog role. Dropdowns for comparison lack `id`/`htmlFor`.
- **Workflow & Next Actions**: Allows comparing Version A and Version B with schema diff.
- **Finding Status**: `CONFIRMED` (P1 on modal; P2 on form controls and design system).

---

### Group 2: Data Discovery & Monitoring (4 Tools)
Canonical Group ID: `discovery_verification`  
Focus: Multi-source discovery, data requirements, target leakage, and drift monitoring.

#### 5. `discovery` — Dataset Discovery
- **Location**: [`frontend/src/App.jsx:L8257-L9936`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/App.jsx#L8257-L9936) (1,680 lines)
- **Architecture**: Massive inline module inside `App.jsx`. Primary contributor to bundle bloat.
- **Design System Adoption**: 0%. Uses custom cyan gradient banners (`bg-gradient-to-r from-cyan-950/40 via-blue-950/20 to-gray-900`).
- **Headers & Containers**: 29 raw buttons, 9 raw tables, multiple embedded modals and sub-panels.
- **State Handling**: Has active query spinner, empty candidate state, and error banners.
- **Accessibility**: 9 tables lack `scope="col"`; inputs lack `id`/`htmlFor` pairings; modals lack focus trap.
- **Workflow & Next Actions**: Generates candidate datasets across HuggingFace, Kaggle, OpenML, UCI. After candidate discovery, lacks direct button to ingest candidate into Dataset Workspace.
- **Finding Status**: `CONFIRMED` (P2 Architectural & Performance Defect).

#### 6. `data-requirements` — Data Requirements
- **Location**: [`frontend/src/App.jsx:L7772-L8256`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/App.jsx#L7772-L8256) (485 lines)
- **Architecture**: Inline in `App.jsx`.
- **Design System Adoption**: 0%.
- **Headers & Containers**: Custom emerald banner; raw cards.
- **State Handling**: Has specification generation spinner and schema validator.
- **Accessibility**: Tables lack header scope; raw buttons lack focus rings.
- **Workflow & Next Actions**: Derives requirements from Problem Specification (Phase 19). Missing direct link to launch Multi-Source Discovery (Phase 21).
- **Finding Status**: `CONFIRMED` (P2).

#### 7. `leakage` — Leakage Guardian
- **Location**: [`frontend/src/App.jsx:L3403-L3490`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/App.jsx#L3403-L3490) (88 lines)
- **Architecture**: Inline in `App.jsx`.
- **Design System Adoption**: 0%.
- **State Handling**: **P1 Issue**: Blank screen when `data` is null (`selectedTab === "leakage" && data && data.leakage_guardian && (`).
- **Accessibility**: Missing ARIA risk level labels.
- **Finding Status**: `CONFIRMED` (P1).

#### 8. `drift` — Drift Monitor
- **Location**: [`frontend/src/App.jsx:L3849-L4278`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/App.jsx#L3849-L4278) (430 lines)
- **Architecture**: Inline in `App.jsx`.
- **Design System Adoption**: 0%.
- **Headers & Containers**: Custom amber banner; 4 raw buttons; 2 raw tables.
- **State Handling**: Has PSI calculation spinner and KS test error banner.
- **Accessibility**: Select controls for Baseline/Target versions lack `id`/`htmlFor` labels.
- **Finding Status**: `CONFIRMED` (P2).

---

### Group 3: Problem & Algorithm Intelligence (7 Tools)
Canonical Group ID: `problem_algo`  
Focus: Task formulation, algorithm capability matching, empirical trials, and decision audits.

#### 9. `problem` — Problem Intelligence
- **Location**: [`frontend/src/App.jsx:L7181-L7771`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/App.jsx#L7181-L7771) (591 lines)
- **Architecture**: Inline in `App.jsx`.
- **Design System Adoption**: 0%.
- **Headers & Containers**: Custom indigo header; 8 raw buttons (preset pills, clear, analyze, load).
- **Accessibility**: **P1 Issue**: Textarea (`L7244-L7250`) and `<label>` lack `id`/`htmlFor` binding. History table lacks `scope="col"`.
- **Workflow & Next Actions**: Formulates natural-language objective into structured problem spec. Missing "Next: Generate Data Requirements" button.
- **Finding Status**: `CONFIRMED` (P1 Accessibility; P2 Consistency).

#### 10. `algorithms` — Algorithm Registry
- **Location**: [`frontend/src/App.jsx:L9937-L10354`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/App.jsx#L9937-L10354) (418 lines)
- **Architecture**: Inline in `App.jsx`.
- **Design System Adoption**: 0%.
- **Headers & Containers**: Custom blue header; filter pills; 2 raw tables.
- **Accessibility**: Search input lacks accessible label binding; table headers lack `scope="col"`.
- **Finding Status**: `CONFIRMED` (P2).

#### 11. `pda` — PDA Intelligence
- **Location**: [`frontend/src/App.jsx:L10355-L10927`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/App.jsx#L10355-L10927) (573 lines)
- **Architecture**: Inline in `App.jsx`.
- **Design System Adoption**: 0%.
- **Headers & Containers**: Custom pink/purple gradient banner; 7 raw buttons.
- **Accessibility**: **P1 Issue**: 9 form inputs have labels without `htmlFor` and inputs without `id` (`L10411-L10425`).
- **Workflow & Next Actions**: Solves three-way compatibility. Missing direct link to Decision Intelligence (Phase 27).
- **Finding Status**: `CONFIRMED` (P1 Accessibility; P2 Consistency).

#### 12. `decisions` — Decision Intelligence
- **Location**: [`frontend/src/App.jsx:L10928-L11528`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/App.jsx#L10928-L11528) (601 lines)
- **Architecture**: Inline in `App.jsx`.
- **Design System Adoption**: 0%.
- **State Handling**: Has suitability ranking calculation spinner and error alerts.
- **Accessibility**: Sliders for criteria weighting lack `aria-valuemin`, `aria-valuemax`, and accessible labels.
- **Finding Status**: `CONFIRMED` (P2).

#### 13. `decision_intelligence` — Decision Intelligence Hub
- **Location**: [`frontend/src/App.jsx:L11969-L12422`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/App.jsx#L11969-L12422) (454 lines)
- **Architecture**: Inline in `App.jsx`.
- **Design System Adoption**: 0%.
- **Finding Status**: `CONFIRMED` (P2).

#### 14. `algo_experiments` — Experiment Intelligence
- **Location**: [`frontend/src/App.jsx:L11529-L11968`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/App.jsx#L11529-L11968) (440 lines)
- **Architecture**: Inline in `App.jsx`.
- **Design System Adoption**: 0%.
- **Finding Status**: `CONFIRMED` (P2).

#### 15. `experiments` — ML Experiment Lab
- **Location**: [`frontend/src/App.jsx:L3249-L3402`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/App.jsx#L3249-L3402) (154 lines)
- **Architecture**: Inline in `App.jsx`.
- **Design System Adoption**: 0%.
- **State Handling**: **P1 Issue**: Blank screen if `data` is null (`selectedTab === "experiments" && data && (`).
- **Finding Status**: `CONFIRMED` (P1).

---

### Group 4: Model Evaluation & Reliability (11 Tools)
Canonical Group ID: `model_eval`  
Focus: Classification paradigms, explainability, stress testing, calibration, and selective prediction.

#### 16–21. Classification & Diagnostics (`binary`, `multiclass`, `multilabel`, `xai`, `doctor`, `what_if`)
- **Locations**:
  - `binary`: [`App.jsx:L2333-L2433`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/App.jsx#L2333-L2433) (101 lines)
  - `multiclass`: [`App.jsx:L2434-L2572`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/App.jsx#L2434-L2572) (139 lines)
  - `multilabel`: [`App.jsx:L2573-L2776`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/App.jsx#L2573-L2776) (204 lines)
  - `xai`: [`App.jsx:L2777-L2927`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/App.jsx#L2777-L2927) (151 lines)
  - `doctor`: [`App.jsx:L2928-L3080`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/App.jsx#L2928-L3080) (153 lines)
  - `what_if`: [`App.jsx:L3081-L3248`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/App.jsx#L3081-L3248) (168 lines)
- **State Handling**: **P1 Issue Across All 6 Views**: Each tab enforces compound prerequisites (e.g. `data && data.binary_classification`). If the dataset does not have binary classification targets or is null, React renders nothing inside `<main>`.
- **Accessibility**: 8 tables lack `scope="col"`; unstyled button tabs in `xai`.
- **Finding Status**: `CONFIRMED` (P1).

#### 22–26. Evaluation & Stress Testing (`performance`, `robustness`, `benchmarks`, `calibration`, `selective`)
- **Locations**:
  - `performance`: [`App.jsx:L4279-L4775`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/App.jsx#L4279-L4775) (497 lines)
  - `robustness`: [`App.jsx:L4776-L5348`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/App.jsx#L4776-L5348) (573 lines)
  - `benchmarks`: [`App.jsx:L5349-L5974`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/App.jsx#L5349-L5974) (626 lines)
  - `calibration`: [`App.jsx:L5975-L6587`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/App.jsx#L5975-L6587) (613 lines)
  - `selective`: [`App.jsx:L6588-L7180`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/App.jsx#L6588-L7180) (593 lines)
- **Architecture**: Inline in `App.jsx` (~2,900 lines total).
- **Design System Adoption**: 0%.
- **State Handling**: If `versionsList` is empty (no datasets registered), select dropdowns are empty with no guidance warning to register datasets.
- **Accessibility**: Over 20 orphaned `<label>` and `<input>` elements; 15 tables lack `scope="col"`.
- **Finding Status**: `CONFIRMED` (P2).

---

### Group 5: Governance, Risk & Safety (3 Tools)
Canonical Group ID: `governance_risk`  
Focus: Enterprise model registry, sign-off gates, audit logs, fairness oversight, and incident postmortems.

#### 27. `model_governance` — Model Governance
- **Location**: [`frontend/src/components/ModelGovernanceView.jsx`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/components/ModelGovernanceView.jsx) (1,010 lines)
- **Architecture**: Modular, code-split lazy chunk (`ModelGovernanceView-CpTJIEwc.js`, 33.41 kB).
- **Design System Adoption**: High. Uses `PageHeader`, `Panel`, `Button`, `Badge`.
- **State Handling**: Comprehensive sign-off workflow, audit logs, and approval modal.
- **Gaps & Remediation**: 10 residual raw buttons used for sub-navigation pills; table header scope attribute missing (P3).
- **Finding Status**: `CONFIRMED`.

#### 28. `risk_responsible_ai` — Risk & Responsible AI
- **Location**: [`frontend/src/components/RiskResponsibleAIView.jsx`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/components/RiskResponsibleAIView.jsx) (174 lines)
- **Architecture**: Modular, code-split lazy chunk (`RiskResponsibleAIView-BNhokGSO.js`, 4.77 kB).
- **Design System Adoption**: **Exemplary (100%)**. Uses `PageHeader`, `Panel`, `Button`, `Badge`, `EmptyState`.
- **Accessibility**: Includes `scope="col"` on table headers and full ARIA landmarks.
- **Finding Status**: `CONFIRMED` (Clean baseline reference).

#### 29. `incident_safety` — Incident & Safety
- **Location**: [`frontend/src/components/IncidentSafetyView.jsx`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/components/IncidentSafetyView.jsx) (650 lines)
- **Architecture**: Modular, code-split lazy chunk (`IncidentSafetyView-CC1UXBwo.js`, 22.09 kB).
- **Design System Adoption**: High. Uses `PageHeader`, `Panel`, `Button`, `Badge`.
- **Accessibility**: Includes ARIA severity alerts.
- **Gaps & Remediation**: 4 residual raw buttons to standardize (P3).
- **Finding Status**: `CONFIRMED`.

---

### Group 6: Resilience, Crisis & Operations (4 Tools)
Canonical Group ID: `resilience_ops`  
Focus: Fleet deployment pipelines, automated failover, emergency circuit breakers, and operational command.

#### 30. `model_operations` — Model Operations
- **Location**: [`frontend/src/components/ModelOperationsView.jsx`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/components/ModelOperationsView.jsx) (769 lines)
- **Architecture**: Modular, code-split lazy chunk (`ModelOperationsView-BtfhEHMa.js`, 25.14 kB).
- **Design System Adoption**: High. Uses `PageHeader`, `Panel`, `Button`, `Badge`.
- **Finding Status**: `CONFIRMED`.

#### 31. `resilience_recovery` — Resilience & Recovery
- **Location**: [`frontend/src/components/ResilienceRecoveryView.jsx`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/components/ResilienceRecoveryView.jsx) (343 lines)
- **Architecture**: Modular, code-split lazy chunk (`ResilienceRecoveryView-CyYhBtaP.js`, 13.36 kB).
- **Design System Adoption**: Moderate. Uses `PageHeader`, `Badge`.
- **Gaps**: Several internal sub-sections still use raw `div bg-gray-900` instead of `Panel` (P3).
- **Finding Status**: `CONFIRMED`.

#### 32. `crisis_decision` — Crisis & Decision
- **Location**: [`frontend/src/components/CrisisDecisionView.jsx`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/components/CrisisDecisionView.jsx) (565 lines)
- **Architecture**: Modular, code-split lazy chunk (`CrisisDecisionView-ZuPLxRxk.js`, 25.56 kB).
- **Design System Adoption**: Moderate. Uses `PageHeader`, `Badge`.
- **Finding Status**: `CONFIRMED`.

#### 33. `crisis_operations` — Crisis Operations Center
- **Location**: [`frontend/src/components/OperationsCommandCenter.jsx`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/frontend/src/components/OperationsCommandCenter.jsx) (590 lines)
- **Architecture**: Modular, code-split lazy chunk (`OperationsCommandCenter-O3m4YU3z.js`, 23.80 kB).
- **Design System Adoption**: High. Uses `PageHeader`, `Button`, `Badge`.
- **Finding Status**: `CONFIRMED`.

---

## 4. Evidence-Based Defect Classification

| Finding ID | Classification | Confidence | Evidence Source | Core Defect | User Impact |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **F-01** | **P1 (Workflow)** | `CONFIRMED` | `App.jsx:L2007, 2236, 2333, 2434, 2573, 2777, 2928, 3081, 3249, 3403` | Compound conditional renders blank viewport when `!data` | User sees empty screen without feedback or navigation assistance |
| **F-02** | **P1 (Accessibility)** | `CONFIRMED` | `App.jsx:L7244, 10411, 3529, 4316, 5360` | Form controls lack `id` and labels lack `htmlFor` | Screen readers cannot announce or bind form field descriptions |
| **F-03** | **P1 (Accessibility)** | `CONFIRMED` | `App.jsx:L3760-L3840` | Custom Version Lineage modal lacks ESC dismiss, focus trap, and ARIA dialog semantics | Keyboard users become trapped behind modal overlay |
| **F-04** | **P2 (Design System)** | `CONFIRMED` | `App.jsx:L2007-L12422` (25 inline views) | 25 inline views bypass `PageHeader`, `Panel`, `Button`, `Badge` | Severe visual inconsistency, arbitrary colors, unstyled buttons |
| **F-05** | **P2 (Performance)** | `CONFIRMED` | `App.jsx:L8257-L9936` (1,680 lines) | Monolithic `discovery` view bundled directly into `index.js` | Main JS bundle bloated at 1,234.80 kB with Vite warning |
| **F-06** | **P2 (Accessibility)** | `CONFIRMED` | 45+ `<table>` instances across inline views and `DatasetWorkspaceView` | `<th>` header cells lack `scope="col"` | Assistive technologies cannot determine table column associations |
| **F-07** | **P2 (Workflow)** | `CONFIRMED` | `App.jsx:L7753, 10410` (Phases 19→20→21→25→26) | Missing forward progression buttons between sequential pipeline stages | User must manually navigate and re-type upstream IDs |
| **F-08** | **P3 (Cosmetic)** | `CONFIRMED` | `App.jsx:L2343, 3093, 3414` | Non-standard badge colors and arbitrary font/spacing tokens | Minor cosmetic styling inconsistencies |
| **F-09** | **P3 (Refinement)** | `CONFIRMED` | Modular views (`DatasetWorkspaceView`, `ModelGovernanceView`, etc.) | Residual raw `<button>` elements (37 total across 5 modular views) | Incomplete button primitive standardization |

---

## 5. Verification of Non-Functional Baselines

| Baseline Check | Execution Result | Contract Requirement | Compliance |
| :--- | :--- | :--- | :--- |
| **Database Row Count** | 30 rows in `dataset_versions` | Exactly 30 rows preserved | PASS |
| **SQLite Integrity** | `[('ok',)]` | Zero database corruption | PASS |
| **Frontend Tests** | 10 / 10 passed in 165ms | Zero regressions | PASS |
| **Production Build** | Exit code 0, 2,781 modules | Clean production build | PASS |
| **Backend Contracts** | Phase C/D/E/F immutability | Zero API / schema / ML changes | PASS |

---

## 6. Known Limitations & Unverified Items

1. **Physical Screen-Reader Verification**:
   - Automated testing verifies ARIA attributes, semantic HTML tags, and role landmarks. Physical audio-output testing with JAWS, NVDA, or VoiceOver hardware was not executed in this headless audit environment.
2. **Third-Party Python Deprecation Warnings**:
   - 466 warnings remain in the full Python regression suite, originating from upstream scientific libraries (`scipy`, `pandas`). These are tracked limitations from Phase F and do not affect application functionality.
3. **Live API Network Responses for Discovered Datasets**:
   - External provider catalog searches (HuggingFace, OpenML, Kaggle, UCI) require valid network connectivity or mock responses; rate limiting under heavy live load remains unverified in this offline audit.

---

## 7. Recommended Next Steps

Phase G0 is complete. Antigravity recommends proceeding to **Phase G1: Workflow & Prerequisite Resilience**, focusing strictly on P1 issues:
1. Implement universal `<EmptyState>` fallbacks for all data-dependent tabs in `App.jsx`.
2. Migrate the Version History lineage modal to `Modal.jsx`.
3. Standardize form control accessibility bindings (`id`/`htmlFor`) in problem, PDA, and history views.

**STOP**: All audit activities are concluded. Antigravity will make no further changes and awaits explicit authorization before Phase G1 implementation.
