# DataInsight AI — Phase G0 Prioritized Backlog
**Audit Date**: October 2026  
**Status**: Approved Baseline & Read-Only Audit Findings  
**Scope**: All 33 platform tools across 6 canonical navigation groups  

---

## 1. Prioritization Framework

All issues identified during Phase G0 are categorized according to user impact, accessibility standards (WCAG 2.1 AA), and architectural integrity:

- **P0 — Critical Defect**: Data loss, security compromise, authorization bypass, or catastrophic workflow failure.
- **P1 — Major Workflow & Accessibility Defect**: Blocked user journeys, materially misleading empty states, or severe assistive-technology barriers.
- **P2 — Consistency & Usability Issue**: Significant visual inconsistency, layout fragmentation, bundle bloat, or missing navigation continuum.
- **P3 — Cosmetic & Refinement**: Minor token variance, residual raw buttons, or styling polish.

---

## 2. P0 Findings (Critical Defects)

> **Status: NONE CONFIRMED (0 Defects)**  
> **Confidence: CONFIRMED**  
> **Verification**:
> - Dataset integrity: SQLite integrity `ok`, exactly 30 registry records preserved.
> - Data immutability: SHA-256 fingerprinting and parent-lineage validation contracts are strictly observed.
> - Operational safety: All kill switches, rollback operations, and approval gates enforce explicit human authorization.
> - Security: No credential exposure, unauthenticated mutations, or SQL injection vectors detected.

---

## 3. P1 Findings (Major Workflow & Accessibility Defects)

### Finding P1.1: Blank Viewport Failure on Direct Deep-Linking to Data-Dependent Views
- **Confidence**: `CONFIRMED`
- **Severity**: P1 (Major Workflow Defect)
- **User Impact**: A user navigating directly to a bookmarked or shared URL (e.g., `#dashboard`, `#analysis`, `#binary`, `#multiclass`, `#xai`, `#doctor`) in a fresh session sees a completely blank screen inside `<main>` with zero explanation, zero error banner, and zero actionable direction.
- **Concrete Evidence**:
  - `frontend/src/App.jsx:L2007`: `{selectedTab === "dashboard" && data && (`
  - `frontend/src/App.jsx:L2236`: `{selectedTab === "analysis" && data && (`
  - `frontend/src/App.jsx:L2333`: `{selectedTab === "binary" && data && data.binary_classification && (`
  - `frontend/src/App.jsx:L2434`: `{selectedTab === "multiclass" && data && data.multiclass_classification && (`
  - `frontend/src/App.jsx:L2573`: `{selectedTab === "multilabel" && data && data.multilabel_classification && (`
  - `frontend/src/App.jsx:L2777`: `{selectedTab === "xai" && data && data.explainability && (`
  - `frontend/src/App.jsx:L2928`: `{selectedTab === "doctor" && data && data.dataset_doctor && (`
  - `frontend/src/App.jsx:L3081`: `{selectedTab === "what_if" && data && data.what_if && (`
  - `frontend/src/App.jsx:L3249`: `{selectedTab === "experiments" && data && (`
  - `frontend/src/App.jsx:L3403`: `{selectedTab === "leakage" && data && data.leakage_guardian && (`
- **Reproducible Explanation**:
  When `data` is `null` (the initial state on page load in `frontend/src/App.jsx:L106`), any hash navigation or direct link matching one of these 10 tabs evaluates the JSX conditional to `false`. Because there is no fallback clause or `<EmptyState>`, React renders nothing inside `<main>`.
- **Recommended Remediation**:
  Implement a standardized data prerequisite check in `App.jsx` or per-tool container. When `item.requiresData && !data`, render the shared `<EmptyState>` component with:
  - Title: "Dataset Analysis Required"
  - Description: "This tool requires an active dataset profile. Ingest a new dataset or load a registered version from the Dataset Workspace."
  - Primary Action Button: "Go to Dataset Workspace" (navigating to `#upload`).

---

### Finding P1.2: Inaccessible Form Controls with Broken Label/Input Bindings
- **Confidence**: `CONFIRMED`
- **Severity**: P1 (Accessibility Barrier — WCAG 2.1 SC 1.3.1 & 4.1.2)
- **User Impact**: Screen reader users and users with speech-input tools cannot identify or focus text fields and dropdowns because inputs lack `id` attributes and labels lack `htmlFor` associations.
- **Concrete Evidence**:
  - `frontend/src/App.jsx:L10411-L10420` (PDA tab):
    ```jsx
    <label className="text-[10px] text-gray-500 font-mono uppercase block mb-1">Problem ID (Phase 19) *</label>
    <input type="text" value={pdaFormProblemId} ... />
    ```
  - `frontend/src/App.jsx:L7237-L7250` (Problem tab):
    ```jsx
    <label className="text-sm font-semibold text-gray-200 ...">What real-world problem are you trying to solve?</label>
    <textarea rows={4} value={problemPrompt} ... />
    ```
  - `frontend/src/App.jsx:L3529-L3540` (History tab):
    ```jsx
    <label className="block text-[11px] font-bold text-gray-400 uppercase tracking-wider mb-1.5">Version A (Base)</label>
    <select value={compareVersionA} ... />
    ```
  - `frontend/src/App.jsx:L4316-L4370` (Performance tab): 4 select/input fields with orphaned `<label>` elements.
  - `frontend/src/App.jsx:L5360-L5390` (Benchmarks tab): 4 input fields with orphaned labels.
- **Reproducible Explanation**:
  Form controls in these inline tabs use raw `<input>`, `<select>`, and `<textarea>` elements without unique IDs, bypassing the design system's `<Input>` and `<Select>` components which automatically ensure accessible label binding via `useId`.
- **Recommended Remediation**:
  Migrate form controls in these tabs to the shared `Input.jsx` and `Select.jsx` components, or explicitly bind `id` and `htmlFor` props.

---

### Finding P1.3: Keyboard Focus Trapping & Accessibility Defect in History Lineage Modal
- **Confidence**: `CONFIRMED`
- **Severity**: P1 (Accessibility & Usability Defect — WCAG 2.1 SC 2.1.2 & 2.4.3)
- **User Impact**: Keyboard users who open the "Downstream Lineage" modal in Version History cannot dismiss it via the ESC key, focus is not trapped within the dialog, and background content remains interactable.
- **Concrete Evidence**:
  - `frontend/src/App.jsx:L3760-L3840`:
    ```jsx
    {versionDetailsModal && (
      <div className="fixed inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-center justify-center p-4">
        <motion.div className="bg-gray-900 border border-gray-800 rounded-2xl ...">
          ...
          <button onClick={() => setVersionDetailsModal(null)}>✕</button>
        </motion.div>
      </div>
    )}
    ```
- **Reproducible Explanation**:
  Unlike the shared `Modal.jsx` primitive (`frontend/src/components/ui/Modal.jsx`), which implements `useEffect` listeners for the `Escape` key, traps focus, locks body scroll, and provides `role="dialog" aria-modal="true"`, this modal is an ad-hoc inline div without keyboard event listeners or dialog semantics.
- **Recommended Remediation**:
  Refactor `versionDetailsModal` to use `<Modal isOpen={!!versionDetailsModal} onClose={() => setVersionDetailsModal(null)} title="...">`.

---

## 4. P2 Findings (Consistency, Performance & Usability Issues)

### Finding P2.1: 25 Inline Views Still Bypass Shared Design Primitives
- **Confidence**: `CONFIRMED`
- **Severity**: P2 (Design System & Consistency Gap)
- **User Impact**: Inconsistent visual hierarchy, varying surface colors (`bg-gray-900`, `bg-slate-900`, `bg-indigo-950`), unstyled buttons lacking focus indicators, and custom header banners across 75% of the platform.
- **Concrete Evidence**:
  - `frontend/src/App.jsx` lines 2007 through 12422 contain 25 separate tab blocks rendered directly inline.
  - Zero adoption of `PageHeader.jsx`, `Panel.jsx`, or `Badge.jsx` across all 25 inline views.
  - Raw `<button>` elements across inline views lack the standardized Tailwind `:focus-visible:ring-2 focus-visible:ring-indigo-500` rings provided by `Button.jsx`.
- **Recommended Remediation**:
  Incrementally extract inline views into modular components in `frontend/src/components/` and adopt shared primitives.

---

### Finding P2.2: Monolithic Bundle Bloat Driven by 1,680-Line Inline Discovery Module
- **Confidence**: `CONFIRMED`
- **Severity**: P2 (Performance & Architecture)
- **User Impact**: Initial JavaScript bundle payload is 1,234.80 kB, exceeding the 500 kB production threshold and triggering build warnings.
- **Concrete Evidence**:
  - `frontend/src/App.jsx:L8257-L9936` (1,680 lines of inline React code for `discovery`).
  - Production build report: `dist/assets/index-B4CyqPRM.js: 1,234.80 kB │ gzip: 293.58 kB`.
  - Vite build warning: `(!) Some chunks are larger than 500 kB after minification.`
- **Recommended Remediation**:
  Extract `discovery` into `frontend/src/components/DatasetDiscoveryView.jsx` and load it via `React.lazy` with a `Suspense` fallback, matching the 8 views successfully modularized in Phase F.

---

### Finding P2.3: Table Header Semantics Missing Across 45+ Tables
- **Confidence**: `CONFIRMED`
- **Severity**: P2 (Accessibility — WCAG 2.1 SC 1.3.1)
- **User Impact**: Screen reader users navigating complex benchmark matrices, lineage tables, and candidate lists cannot determine which column a given cell belongs to.
- **Concrete Evidence**:
  - `frontend/src/App.jsx:L2377-L2383` (`binary` benchmarks table):
    `<th className="px-6 py-4">F1 Score</th>` (missing `scope="col"`).
  - `frontend/src/App.jsx:L7724-L7731` (`problem` history table):
    `<th className="py-2.5 px-3">Problem ID</th>` (missing `scope="col"`).
  - Also observed in `discovery` (9 tables), `pda` (2 tables), `benchmarks` (3 tables), and `upload` (4 tables).
- **Recommended Remediation**:
  Add `scope="col"` to all `<th>` elements and ensure table containers maintain `overflow-x-auto` with clean padding.

---

### Finding P2.4: Broken Workflow Continuum Between Sequential Phases
- **Confidence**: `CONFIRMED`
- **Severity**: P2 (Workflow Friction)
- **User Impact**: After completing an upstream task (e.g., Problem Formulation in Phase 19), the user is given no direct action to proceed to the next logical stage (Data Requirements in Phase 20). The user must deduce the next step, manually open the sidebar, select the next tool, and re-type the upstream ID.
- **Concrete Evidence**:
  - `frontend/src/App.jsx:L7753-L7760`: Problem Formulation history only offers a "Load" button. No "Generate Data Requirements" button.
  - `frontend/src/App.jsx:L10410-L10425`: PDA analysis form requires manual typing of Problem ID, Dataset ID, and Algorithm ID without autocomplete or context hand-off.
- **Recommended Remediation**:
  Add an explicit "Next: [Downstream Step]" action button to completed state headers, pre-populating upstream IDs in shared navigation state.

---

## 5. P3 Findings (Cosmetic & Refinement)

### Finding P3.1: Inconsistent Status Pill & Badge Color Tokens
- **Confidence**: `CONFIRMED`
- **Severity**: P3 (Cosmetic Polish)
- **Evidence**: `binary` uses `bg-blue-950/60 text-blue-400 border-blue-800`; `what_if` uses `bg-emerald-950 text-emerald-400`; `leakage` uses `bg-rose-950 text-rose-400`; whereas Phase F components use `<Badge variant="success|warning|danger|info|purple">`.
- **Remediation**: Standardize all status badges to use `<Badge>`.

### Finding P3.2: Non-Standard Typography and Spacing Tokens
- **Confidence**: `CONFIRMED`
- **Severity**: P3 (Cosmetic Polish)
- **Evidence**: Frequent occurrences of non-standard arbitrary values like `text-[10px]`, `text-[11px]`, `p-2.5`, `p-3.5` mixed with standard Tailwind tokens (`text-xs`, `text-sm`, `p-3`, `p-4`).
- **Remediation**: Normalize typography and padding to the standard design system scale.

### Finding P3.3: Residual Raw `<button>` Tags in Modular Views
- **Confidence**: `CONFIRMED`
- **Severity**: P3 (Refinement)
- **Evidence**: `DatasetWorkspaceView.jsx` contains 15 raw `<button>` elements for small filter pills; `ModelGovernanceView.jsx` contains 10 raw buttons; `ModelOperationsView.jsx` contains 5 raw buttons.
- **Remediation**: Replace residual raw `<button>` tags with `<Button variant="ghost" size="sm">` or `<Button variant="outline">`.

---

## 6. Proposed Phase G Implementation Roadmap

To maintain total stability and avoid wholesale rewrites, Phase G should be executed in 4 bounded, verifiable stages:

```mermaid
graph TD
    G0[Phase G0: Audit & Baseline Verified] --> G1[Phase G1: Workflow & Prerequisite Resilience]
    G1 --> G2[Phase G2: Problem & Algorithm Intelligence Modernization]
    G2 --> G3[Phase G3: Discovery & Monitoring Modular Extraction]
    G3 --> G4[Phase G4: Model Evaluation Suite & WCAG Hardening]
    
    style G0 fill:#1e1b4b,stroke:#6366f1,stroke-width:2px,color:#fff
    style G1 fill:#0f172a,stroke:#3b82f6,stroke-width:2px,color:#fff
    style G2 fill:#0f172a,stroke:#10b981,stroke-width:2px,color:#fff
    style G3 fill:#0f172a,stroke:#f59e0b,stroke-width:2px,color:#fff
    style G4 fill:#0f172a,stroke:#ec4899,stroke-width:2px,color:#fff
```

### Stage G1: Critical Workflow & Prerequisite Resilience (P1 Fixes)
- **Scope**:
  1. Add universal `<EmptyState>` fallback in `App.jsx` for all 10 `requiresData` tools when `!data`.
  2. Refactor Version History lineage details modal to use shared `Modal.jsx`.
  3. Fix broken form control label associations (`id`/`htmlFor`) in `problem`, `pda`, and `history`.
- **Target**: Zero blank viewport failures; zero focus-trap defects.

### Stage G2: Group 3 Intelligence Modernization (Problem & Algorithm Intelligence)
- **Scope**:
  1. Extract modular views:
     - `ProblemIntelligenceView.jsx` (`problem`)
     - `AlgorithmRegistryView.jsx` (`algorithms`)
     - `PdaIntelligenceView.jsx` (`pda`)
     - `DecisionIntelligenceView.jsx` (`decisions`, `decision_intelligence`)
     - `ExperimentIntelligenceView.jsx` (`algo_experiments`, `experiments`)
  2. Implement sequential workflow progression ("Next: Generate Requirements", "Next: Run PDA Analysis").
  3. Adopt `PageHeader`, `Panel`, `Button`, `Badge`.

### Stage G3: Group 2 Data Discovery & Monitoring Extraction
- **Scope**:
  1. Extract `DatasetDiscoveryView.jsx` (1,680 lines) into a code-split lazy chunk.
  2. Extract `DataRequirementsView.jsx` and `DriftMonitorView.jsx`.
  3. Modernize `LeakageGuardianView.jsx`.
  4. Target: Main JS bundle reduced below 800 kB.

### Stage G4: Group 4 Model Evaluation & Reliability Views & WCAG Hardening
- **Scope**:
  1. Extract `ClassificationEvalView.jsx` (`binary`, `multiclass`, `multilabel`).
  2. Extract `ModelReliabilityView.jsx` (`performance`, `robustness`, `benchmarks`, `calibration`, `selective`).
  3. Audit and add `scope="col"` across all data tables.
  4. Verify keyboard focus rings and full WCAG 2.1 AA compliance.
  5. Target: Main bundle under 400 kB; 0 oversized chunk warnings.
