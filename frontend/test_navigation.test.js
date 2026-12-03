import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { NAVIGATION_GROUPS, ALL_TOOLS, getToolById } from "./src/components/navigation/navConfig.js";
import tokens from "./src/design-system/tokens.js";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

test("Navigation Configuration: All 6 Canonical Groups Exist", () => {
  assert.equal(NAVIGATION_GROUPS.length, 6, "Expected exactly 6 canonical navigation groups");
  const groupIds = NAVIGATION_GROUPS.map((g) => g.id);
  assert.deepEqual(groupIds, [
    "overview_data",
    "discovery_verification",
    "problem_algo",
    "model_eval",
    "governance_risk",
    "resilience_ops",
  ]);
});

test("Navigation Configuration: Exactly 33 Unique Tools Registered", () => {
  assert.equal(ALL_TOOLS.length, 33, "Expected exactly 33 tools registered across all groups");

  const ids = ALL_TOOLS.map((t) => t.id);
  const uniqueIds = new Set(ids);
  assert.equal(uniqueIds.size, 33, "All 33 tool IDs must be completely unique");
});

test("Navigation Configuration: Every Baseline Tab is Fully Preserved", () => {
  const expectedTabs = [
    // Group 1: Overview & Data
    "upload",
    "dashboard",
    "analysis",
    "history",
    // Group 2: Discovery & Verification
    "discovery",
    "data-requirements",
    "leakage",
    "drift",
    // Group 3: Problem & Algorithm Intelligence
    "problem",
    "algorithms",
    "pda",
    "decisions",
    "decision_intelligence",
    "algo_experiments",
    "experiments",
    // Group 4: Model Evaluation & Reliability
    "binary",
    "multiclass",
    "multilabel",
    "xai",
    "doctor",
    "what_if",
    "performance",
    "robustness",
    "benchmarks",
    "calibration",
    "selective",
    // Group 5: Governance, Risk & Safety
    "model_governance",
    "risk_responsible_ai",
    "incident_safety",
    // Group 6: Resilience & Operations
    "model_operations",
    "resilience_recovery",
    "crisis_decision",
    "crisis_operations",
  ];

  for (const tabId of expectedTabs) {
    const tool = getToolById(tabId);
    assert.ok(tool, `Missing expected tool: ${tabId}`);
    assert.ok(tool.label, `Tool ${tabId} must have a label`);
    assert.ok(tool.description, `Tool ${tabId} must have a description`);
    assert.ok(tool.icon, `Tool ${tabId} must have an icon`);
  }
});

test("Route Preservation: App.jsx Contains Conditional Rendering for Every Registered Tab", () => {
  const appPath = path.join(__dirname, "src", "App.jsx");
  const appContent = fs.readFileSync(appPath, "utf-8");

  for (const tool of ALL_TOOLS) {
    const pattern = new RegExp(`selectedTab\\s*===?\\s*["']${tool.id}["']`);
    assert.ok(
      pattern.test(appContent),
      `App.jsx is missing rendering conditional block for tool tab "${tool.id}"`
    );
  }

  // Also verify all_tools directory view is present in App.jsx
  assert.ok(
    /selectedTab\s*===?\s*["']all_tools["']/.test(appContent),
    "App.jsx is missing rendering conditional for 'all_tools' catalog"
  );
});

test("Browser Navigation & Hash State Persistence in App.jsx", () => {
  const appPath = path.join(__dirname, "src", "App.jsx");
  const appContent = fs.readFileSync(appPath, "utf-8");

  assert.ok(
    appContent.includes("window.location.hash"),
    "App.jsx must support window.location.hash initialization and tracking"
  );
  assert.ok(
    appContent.includes("hashchange"),
    "App.jsx must listen for hashchange to support browser back/forward buttons"
  );
});

test("Accessibility Landmarks & Semantics Verification", () => {
  const sidebarPath = path.join(__dirname, "src", "components", "navigation", "AppSidebar.jsx");
  const sidebarContent = fs.readFileSync(sidebarPath, "utf-8");
  assert.ok(sidebarContent.includes('role="navigation"'), "AppSidebar must declare role='navigation'");
  assert.ok(sidebarContent.includes("aria-label"), "AppSidebar must provide aria-label for landmarks");
  assert.ok(sidebarContent.includes("aria-expanded"), "AppSidebar accordion must have aria-expanded");

  const headerPath = path.join(__dirname, "src", "components", "navigation", "AppHeader.jsx");
  const headerContent = fs.readFileSync(headerPath, "utf-8");
  assert.ok(headerContent.includes('role="banner"'), "AppHeader must declare role='banner'");

  const modalPath = path.join(__dirname, "src", "components", "ui", "Modal.jsx");
  const modalContent = fs.readFileSync(modalPath, "utf-8");
  assert.ok(modalContent.includes('role="dialog"'), "Modal must declare role='dialog'");
  assert.ok(modalContent.includes('aria-modal="true"'), "Modal must declare aria-modal='true'");
  assert.ok(modalContent.includes("Escape"), "Modal must support Escape key dismissal");

  const cmdPath = path.join(__dirname, "src", "components", "navigation", "CommandPalette.jsx");
  const cmdContent = fs.readFileSync(cmdPath, "utf-8");
  assert.ok(cmdContent.includes('role="combobox"'), "CommandPalette must declare role='combobox'");
  assert.ok(cmdContent.includes('role="listbox"'), "CommandPalette results must declare role='listbox'");
  assert.ok(cmdContent.includes('role="option"'), "CommandPalette results must declare role='option'");
  assert.ok(cmdContent.includes("aria-selected"), "CommandPalette results must announce aria-selected");
});

test("getToolById Helper Semantics", () => {
  const valid = getToolById("upload");
  assert.equal(valid.id, "upload");
  assert.equal(valid.label, "Dataset Workspace");

  const invalid = getToolById("nonexistent_unknown_tab");
  assert.equal(invalid, null);
});

test("Design System Tokens: Colors, Spacing, and Status Contracts", () => {
  assert.ok(tokens.colors.background.primary, "Must have background primary");
  assert.ok(tokens.colors.accent.primary, "Must have accent primary");
  assert.ok(tokens.colors.status.success.text, "Must have status success text");
  assert.ok(tokens.colors.status.warning.text, "Must have status warning text");
  assert.ok(tokens.colors.status.error.text, "Must have status error text");
  assert.ok(tokens.spacing.md, "Must have spacing md");
  assert.ok(tokens.radii.lg, "Must have radii lg");
});

test("Phase F: Lazy-Loading and Suspense Boundary Verification in App.jsx", () => {
  const appPath = path.join(__dirname, "src", "App.jsx");
  const appContent = fs.readFileSync(appPath, "utf-8");

  assert.ok(
    appContent.includes("React.lazy"),
    "App.jsx must declare React.lazy to code-split views"
  );
  assert.ok(
    appContent.includes("React.Suspense"),
    "App.jsx must wrap lazy components in React.Suspense"
  );
  assert.ok(
    appContent.includes("ViewLoadingFallback"),
    "App.jsx must define accessible ViewLoadingFallback component"
  );
  assert.ok(
    appContent.includes('role="status"'),
    "ViewLoadingFallback must declare role='status' for accessibility"
  );
});

test("Phase F: Shared Design System Adoption Across Migrated Views", () => {
  const workspacePath = path.join(__dirname, "src", "components", "DatasetWorkspaceView.jsx");
  const workspaceContent = fs.readFileSync(workspacePath, "utf-8");
  assert.ok(workspaceContent.includes("./ui/Modal"), "DatasetWorkspaceView must import Modal from ./ui/Modal");
  assert.ok(workspaceContent.includes("./ui/Input"), "DatasetWorkspaceView must import Input from ./ui/Input");
  assert.ok(workspaceContent.includes("./ui/Select"), "DatasetWorkspaceView must import Select from ./ui/Select");
  assert.ok(workspaceContent.includes("./ui/PageHeader"), "DatasetWorkspaceView must import PageHeader");

  const riskPath = path.join(__dirname, "src", "components", "RiskResponsibleAIView.jsx");
  const riskContent = fs.readFileSync(riskPath, "utf-8");
  assert.ok(riskContent.includes("./ui/PageHeader"), "RiskResponsibleAIView must import PageHeader");
  assert.ok(riskContent.includes("./ui/Panel"), "RiskResponsibleAIView must import Panel");
  assert.ok(riskContent.includes("./ui/Button"), "RiskResponsibleAIView must import Button");

  const incidentPath = path.join(__dirname, "src", "components", "IncidentSafetyView.jsx");
  const incidentContent = fs.readFileSync(incidentPath, "utf-8");
  assert.ok(incidentContent.includes("./ui/PageHeader"), "IncidentSafetyView must import PageHeader");
  assert.ok(incidentContent.includes("./ui/Panel"), "IncidentSafetyView must import Panel");

  const govPath = path.join(__dirname, "src", "components", "ModelGovernanceView.jsx");
  const govContent = fs.readFileSync(govPath, "utf-8");
  assert.ok(govContent.includes("./ui/PageHeader"), "ModelGovernanceView must import PageHeader");

  const opsPath = path.join(__dirname, "src", "components", "ModelOperationsView.jsx");
  const opsContent = fs.readFileSync(opsPath, "utf-8");
  assert.ok(opsContent.includes("./ui/PageHeader"), "ModelOperationsView must import PageHeader");
});

test("Phase G1B: Data-Dependent Empty States Verification for Direct Tool Access", () => {
  const appPath = path.join(__dirname, "src", "App.jsx");
  const appContent = fs.readFileSync(appPath, "utf-8");

  const requiredDataTabs = [
    "dashboard",
    "analysis",
    "binary",
    "multiclass",
    "multilabel",
    "xai",
    "doctor",
    "what_if",
    "experiments",
    "leakage",
  ];

  for (const tabId of requiredDataTabs) {
    // Each data-dependent tab must guard with !data or !hasData and render an EmptyState / DatasetRequiredEmptyState
    const tabMatch = new RegExp(`selectedTab\\s*===?\\s*["']${tabId}["'][\\s\\S]*?(!data|!hasData)[\\s\\S]*?(DatasetRequiredEmptyState|EmptyState)`);
    assert.ok(
      tabMatch.test(appContent),
      `Tool tab "${tabId}" must contain a dataset prerequisite guard rendering an empty state`
    );
  }
});

test("Phase G1B: History Lineage Modal uses accessible Modal component", () => {
  const appPath = path.join(__dirname, "src", "App.jsx");
  const appContent = fs.readFileSync(appPath, "utf-8");

  // Modal must be used for versionDetailsModal
  assert.ok(
    /<Modal\s+isOpen=\{!!versionDetailsModal\}/.test(appContent),
    "History lineage modal must use the accessible shared Modal component"
  );
  assert.ok(
    appContent.includes("ariaLabel={`Dataset Version Lineage: ${versionDetailsModal.version_id}`}") ||
    appContent.includes('ariaLabel="Dataset Version Lineage'),
    "History lineage modal must specify an explicit accessible ariaLabel"
  );
});

test("Phase G1B: Form Controls Accessibility (htmlFor and ID Pairings)", () => {
  const appPath = path.join(__dirname, "src", "App.jsx");
  const appContent = fs.readFileSync(appPath, "utf-8");

  const expectedPairings = [
    // History comparison
    { label: 'htmlFor="history-compare-version-a"', id: 'id="history-compare-version-a"' },
    { label: 'htmlFor="history-compare-version-b"', id: 'id="history-compare-version-b"' },
    // Problem prompt
    { label: 'htmlFor="problem-formulation-prompt"', id: 'id="problem-formulation-prompt"' },
    // Drift
    { label: 'htmlFor="drift-ref-version"', id: 'id="drift-ref-version"' },
    { label: 'htmlFor="drift-cur-version"', id: 'id="drift-cur-version"' },
    { label: 'htmlFor="drift-target-col"', id: 'id="drift-target-col"' },
    // Performance
    { label: 'htmlFor="perf-ref-version"', id: 'id="perf-ref-version"' },
    { label: 'htmlFor="perf-cur-version"', id: 'id="perf-cur-version"' },
    { label: 'htmlFor="perf-experiment-id"', id: 'id="perf-experiment-id"' },
    { label: 'htmlFor="perf-target-col"', id: 'id="perf-target-col"' },
    // Robustness
    { label: 'htmlFor="robustness-ref-version"', id: 'id="robustness-ref-version"' },
    { label: 'htmlFor="robustness-eval-version"', id: 'id="robustness-eval-version"' },
    { label: 'htmlFor="robustness-model"', id: 'id="robustness-model"' },
    { label: 'htmlFor="robustness-task"', id: 'id="robustness-task"' },
    // Benchmarks
    { label: 'htmlFor="benchmark-ref-version"', id: 'id="benchmark-ref-version"' },
    { label: 'htmlFor="benchmark-task"', id: 'id="benchmark-task"' },
    { label: 'htmlFor="benchmark-target-col"', id: 'id="benchmark-target-col"' },
    // Calibration
    { label: 'htmlFor="calibration-ref-version"', id: 'id="calibration-ref-version"' },
    { label: 'htmlFor="calibration-model-name"', id: 'id="calibration-model-name"' },
    // Selective
    { label: 'htmlFor="selective-ref-version"', id: 'id="selective-ref-version"' },
    { label: 'htmlFor="selective-model-name"', id: 'id="selective-model-name"' },
    // Algorithms
    { label: 'htmlFor="alg-search-query"', id: 'id="alg-search-query"' },
    { label: 'htmlFor="alg-family-filter"', id: 'id="alg-family-filter"' },
    { label: 'htmlFor="alg-paradigm-filter"', id: 'id="alg-paradigm-filter"' },
    { label: 'htmlFor="alg-task-filter"', id: 'id="alg-task-filter"' },
    { label: 'htmlFor="alg-status-filter"', id: 'id="alg-status-filter"' },
    // PDA
    { label: 'htmlFor="pda-form-problem-id"', id: 'id="pda-form-problem-id"' },
    { label: 'htmlFor="pda-form-req-id"', id: 'id="pda-form-req-id"' },
    { label: 'htmlFor="pda-form-cand-id"', id: 'id="pda-form-cand-id"' },
    { label: 'htmlFor="pda-form-ver-id"', id: 'id="pda-form-ver-id"' },
    { label: 'htmlFor="pda-form-match-id"', id: 'id="pda-form-match-id"' },
    { label: 'htmlFor="pda-form-algo-id"', id: 'id="pda-form-algo-id"' },
    { label: 'htmlFor="pda-form-snapshot-id"', id: 'id="pda-form-snapshot-id"' },
    { label: 'htmlFor="pda-form-bundle-id"', id: 'id="pda-form-bundle-id"' },
    // Decisions
    { label: 'htmlFor="dec-form-problem-id"', id: 'id="dec-form-problem-id"' },
    { label: 'htmlFor="dec-form-dataset-id"', id: 'id="dec-form-dataset-id"' },
    { label: 'htmlFor="dec-form-algorithms"', id: 'id="dec-form-algorithms"' },
    // Algo Experiments
    { label: 'htmlFor="exp-form-problem-id"', id: 'id="exp-form-problem-id"' },
    { label: 'htmlFor="exp-form-dataset-id"', id: 'id="exp-form-dataset-id"' },
    { label: 'htmlFor="exp-form-algorithm-id"', id: 'id="exp-form-algorithm-id"' },
    { label: 'htmlFor="exp-form-task-type"', id: 'id="exp-form-task-type"' },
    { label: 'htmlFor="exp-form-split-strategy"', id: 'id="exp-form-split-strategy"' },
    { label: 'htmlFor="exp-form-fold-count"', id: 'id="exp-form-fold-count"' },
    { label: 'htmlFor="exp-form-target-col"', id: 'id="exp-form-target-col"' },
    // Decision Intelligence
    { label: 'htmlFor="eda-form-problem-id"', id: 'id="eda-form-problem-id"' },
    { label: 'htmlFor="eda-form-dataset-id"', id: 'id="eda-form-dataset-id"' },
    { label: 'htmlFor="eda-form-dataset-version"', id: 'id="eda-form-dataset-version"' },
    { label: 'htmlFor="eda-form-experiments"', id: 'id="eda-form-experiments"' },
    { label: 'htmlFor="eda-form-profile-id"', id: 'id="eda-form-profile-id"' },
  ];

  for (const pairing of expectedPairings) {
    assert.ok(appContent.includes(pairing.label), `Missing label with ${pairing.label}`);
    assert.ok(appContent.includes(pairing.id), `Missing control with ${pairing.id}`);
  }
});

test("Phase G1B: Table Column Header Accessibility (scope='col')", () => {
  const appPath = path.join(__dirname, "src", "App.jsx");
  const appContent = fs.readFileSync(appPath, "utf-8");

  // Ensure tables in App.jsx specify scope="col" on <th>
  const binaryTableHeaders = appContent.includes('<th scope="col" className="px-6 py-4 rounded-tl-lg">Model</th>');
  assert.ok(binaryTableHeaders, "Binary benchmarks table must use scope='col' on headers");

  const whatIfTableHeaders = appContent.includes('<th scope="col" className="px-6 py-4 rounded-tl-lg">Remediation Scenario</th>');
  assert.ok(whatIfTableHeaders, "What-If matrix table must use scope='col' on headers");

  const historyTableHeaders = appContent.includes('<th scope="col" className="p-3.5">Version ID</th>');
  assert.ok(historyTableHeaders, "History canonical table must use scope='col' on headers");
});

test("Phase G2.1: Dataset Discovery Actions, Download, Preview & Workspace Modal Verification", () => {
  const appPath = path.join(__dirname, "src", "App.jsx");
  const appContent = fs.readFileSync(appPath, "utf-8");

  // 1. Open Source link and button
  assert.ok(
    appContent.includes("Open Source") && appContent.includes("Open verified source landing page"),
    "Candidate cards must include a labeled 'Open Source' action link"
  );

  // 2. Download Dataset button
  assert.ok(
    appContent.includes("Download Dataset") && appContent.includes("handleDownloadCandidate"),
    "Candidate cards must include 'Download Dataset' action button and handler"
  );

  // 3. Provider transparency & unsupported handling
  assert.ok(
    appContent.includes("Download Unavailable") && appContent.includes("Open Source Only"),
    "Unsupported providers (Kaggle/UCI) must explicitly indicate download is unavailable and link to Open Source"
  );

  // 4. Demo / Offline Fixture transparency badge
  assert.ok(
    appContent.includes("Demo / Offline Fixture"),
    "Offline fixtures must render an explicit 'Demo / Offline Fixture' badge"
  );

  // 5. Accessible Modal for Candidate Preview & Workspace Registration
  assert.ok(
    appContent.includes("candidatePreviewModal") && appContent.includes("ariaLabel=\"Candidate Dataset Preview and Workspace Registration Dialog\""),
    "Candidate preview and registration must use the accessible shared Modal component"
  );

  // 6. Explicit target column selection: never auto-assign
  assert.ok(
    appContent.includes("-- None / Unassigned (Do not auto-select) --"),
    "Target column selector must default to unassigned and never auto-select a target"
  );

  // 7. Explicit registration confirmation button
  assert.ok(
    appContent.includes("Confirm Import & Register in Workspace") && appContent.includes("handleConfirmCandidateImport"),
    "Workspace registration requires an explicit user confirmation button"
  );
});

test("Phase G3: Release Candidate Polish & Accessibility Verification", () => {
  const appPath = path.join(__dirname, "src", "App.jsx");
  const appContent = fs.readFileSync(appPath, "utf-8");

  // 1. Explicit Form Control Pairings in Preview Modal
  const expectedModalPairings = [
    { label: 'htmlFor="preview-modal-dataset-name"', id: 'id="preview-modal-dataset-name"' },
    { label: 'htmlFor="preview-modal-target-column"', id: 'id="preview-modal-target-column"' },
    { label: 'htmlFor="preview-modal-description"', id: 'id="preview-modal-description"' },
  ];
  for (const pairing of expectedModalPairings) {
    assert.ok(appContent.includes(pairing.label), `Missing label with ${pairing.label}`);
    assert.ok(appContent.includes(pairing.id), `Missing control with ${pairing.id}`);
  }

  // 2. Table Column Header Scopes in Preview Modal Table
  assert.ok(
    appContent.includes('<th scope="col" className="py-2 px-3 text-gray-500 font-mono text-[10px]">#</th>'),
    "Preview modal table row index header must specify scope='col'"
  );

  // 3. Provider Capabilities Transparency Badges
  assert.ok(
    appContent.includes("Direct Raw Download") && appContent.includes("Direct CSV Download") && appContent.includes("Open Source Only (Auth Required)"),
    "Provider selection must transparently distinguish direct download capabilities from manual open source access"
  );

  // 4. Invariant Preservation: All 33 Tool IDs registered
  assert.equal(ALL_TOOLS.length, 33, "All 33 tool IDs must remain registered");
  assert.equal(NAVIGATION_GROUPS.length, 6, "All 6 canonical navigation groups must remain intact");
});



