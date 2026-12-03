import json
import re
from pathlib import Path
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = REPO_ROOT / "frontend"


def test_nav_config_has_33_tools_in_6_groups():
    """Verifies navConfig.js defines all 6 canonical groups and exactly 33 tools."""
    nav_config_path = FRONTEND_DIR / "src" / "components" / "navigation" / "navConfig.js"
    assert nav_config_path.exists(), "navConfig.js must exist"

    content = nav_config_path.read_text(encoding="utf-8")

    # Extract all item ids: id: "xyz"
    items = re.findall(r'id:\s*["\']([a-zA-Z0-9_\-]+)["\']', content)
    # The groups themselves have ids, so separate group ids from item ids
    group_ids = ["overview_data", "discovery_verification", "problem_algo", "model_eval", "governance_risk", "resilience_ops"]
    for gid in group_ids:
        assert f'id: "{gid}"' in content or f"id: '{gid}'" in content, f"Group {gid} missing in navConfig.js"

    # Tool items
    tool_ids = [i for i in items if i not in group_ids]
    assert len(tool_ids) == 33, f"Expected exactly 33 tools, found {len(tool_ids)}: {tool_ids}"
    assert len(set(tool_ids)) == 33, "All 33 tool IDs must be unique"


def test_all_33_tools_have_rendering_blocks_in_app_jsx():
    """Verifies that every single tool from navConfig.js has a corresponding rendering conditional in App.jsx."""
    app_jsx_path = FRONTEND_DIR / "src" / "App.jsx"
    assert app_jsx_path.exists(), "App.jsx must exist"
    app_content = app_jsx_path.read_text(encoding="utf-8")

    expected_33_tools = [
        "upload", "dashboard", "analysis", "history",
        "discovery", "data-requirements", "leakage", "drift",
        "problem", "algorithms", "pda", "decisions", "decision_intelligence",
        "algo_experiments", "experiments", "binary", "multiclass", "multilabel",
        "xai", "doctor", "what_if", "performance", "robustness", "benchmarks",
        "calibration", "selective", "model_governance", "risk_responsible_ai",
        "incident_safety", "model_operations", "resilience_recovery",
        "crisis_decision", "crisis_operations"
    ]

    for tool_id in expected_33_tools:
        pattern = re.compile(rf'selectedTab\s*===?\s*["\']{tool_id}["\']')
        assert pattern.search(app_content), f"App.jsx missing conditional rendering for tool '{tool_id}'"

    # Also verify all_tools directory view is wired in App.jsx
    assert re.search(r'selectedTab\s*===?\s*["\']all_tools["\']', app_content), "App.jsx missing all_tools directory view"


def test_design_system_tokens_and_css_variables():
    """Verifies presence of centralized tokens.js and index.css CSS variables."""
    tokens_path = FRONTEND_DIR / "src" / "design-system" / "tokens.js"
    assert tokens_path.exists(), "tokens.js must exist"

    tokens_content = tokens_path.read_text(encoding="utf-8")
    assert "background:" in tokens_content
    assert "accent:" in tokens_content
    assert "status:" in tokens_content
    assert "spacing:" in tokens_content
    assert "radii:" in tokens_content

    index_css_path = FRONTEND_DIR / "src" / "index.css"
    assert index_css_path.exists(), "index.css must exist"
    css_content = index_css_path.read_text(encoding="utf-8")
    assert "--bg-primary:" in css_content
    assert "--bg-card:" in css_content
    assert "--accent-primary:" in css_content
    assert "--status-success:" in css_content
    assert ":focus-visible" in css_content


def test_reusable_ui_components_exist():
    """Verifies all reusable design system components exist in components/ui/."""
    ui_dir = FRONTEND_DIR / "src" / "components" / "ui"
    assert ui_dir.is_dir(), "components/ui must be a directory"

    expected_components = [
        "Button.jsx",
        "Badge.jsx",
        "Panel.jsx",
        "Input.jsx",
        "Select.jsx",
        "Modal.jsx",
        "EmptyState.jsx",
        "StatusIndicator.jsx",
        "PageHeader.jsx"
    ]

    for comp in expected_components:
        comp_file = ui_dir / comp
        assert comp_file.exists(), f"Reusable component {comp} is missing"


def test_dataset_workspace_preserves_phase_d_integrity():
    """Verifies DatasetWorkspaceView maintains Phase D preview, registration, and versioning interfaces."""
    workspace_path = FRONTEND_DIR / "src" / "components" / "DatasetWorkspaceView.jsx"
    assert workspace_path.exists(), "DatasetWorkspaceView.jsx must exist"
    ws_content = workspace_path.read_text(encoding="utf-8")

    assert "/api/ingest/assess" in ws_content
    assert "/api/datasets/register" in ws_content
    assert "/api/datasets/versions" in ws_content
    assert "/api/datasets/compare" in ws_content
    assert "/api/ingest/capabilities" in ws_content
