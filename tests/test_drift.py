"""
Phase 13: Comprehensive Test Suite for Dataset Drift & Monitoring Engine.
Covers:
1. Identical datasets -> NO_DRIFT, score 0.0
2. Shifted numerical distribution -> KS & PSI drift
3. Categorical distribution shift -> Chi-Square & JS divergence
4. New category appearance
5. Disappeared category detection
6. Missingness increase detection
7. Missingness decrease detection
8. Cardinality change & category explosion
9. Correlation structure shift
10. Binary target drift
11. Multiclass target drift
12. Regression target drift
13. Schema addition
14. Schema removal
15. Dtype modification
16. Small sample protection (< 30) -> INSUFFICIENT_DATA
17. Benjamini-Hochberg FDR multiple testing correction
18. Drift score bounds & determinism
19. Severity calculation thresholds
20. Evidence-based recommendations
21. Drift registry persistence
22. Drift report retrieval
23. Reference & current lineage tracking
24. API endpoints (POST /api/drift/analyze, GET /api/drift, GET /api/drift/{id})
25. CLI commands (analyze-drift, list-drift, show-drift)
26. Edge cases (all null, constant values, single class target)
"""

import os
import io
import re
import sys
import subprocess
import pytest
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.ml.drift.drift_schema import (
    STATUS_NO_DRIFT,
    STATUS_LOW,
    STATUS_MODERATE,
    STATUS_HIGH,
    STATUS_CRITICAL,
    STATUS_INSUFFICIENT_DATA,
    SEVERITY_LOW,
    SEVERITY_MODERATE,
    SEVERITY_HIGH,
    SEVERITY_CRITICAL
)
from src.ml.drift.drift_metrics import (
    compute_psi,
    run_ks_test,
    run_chi2_test,
    compute_js_divergence,
    benjamini_hochberg_correction
)
from src.ml.drift.drift_detector import DriftDetector
from src.ml.drift.drift_aggregator import DriftAggregator
from src.services.drift_service import DriftService, DriftRegistry
from src.services.dataset_version_service import DatasetVersionRegistry
from src.api import app

client = TestClient(app)


# ---------------------------------------------------------------------------
# 1. Identical Datasets & Baseline
# ---------------------------------------------------------------------------

def test_identical_datasets_no_drift():
    np.random.seed(42)
    df = pd.DataFrame({
        "num1": np.random.randn(100),
        "num2": np.random.uniform(10, 50, size=100),
        "cat1": np.random.choice(["A", "B", "C"], size=100)
    })

    raw = DriftDetector.detect_drift(df, df.copy(), reference_version_id="DS-0001", current_version_id="DS-0001")
    agg = DriftAggregator.aggregate(raw)

    assert agg["drift_score"] == 0.0
    assert agg["severity"] == SEVERITY_LOW
    assert agg["alert_level"] == "NO_ALERT"
    assert agg["statistics"]["features_with_drift"] == 0
    for f in raw["feature_results"]:
        assert f["status"] == STATUS_NO_DRIFT


# ---------------------------------------------------------------------------
# 2. Numerical Drift (KS & PSI)
# ---------------------------------------------------------------------------

def test_shifted_numerical_distribution():
    np.random.seed(42)
    ref = pd.Series(np.random.normal(loc=0.0, scale=1.0, size=200))
    # Substantial distribution shift (mean shifted by 3 standard deviations)
    cur = pd.Series(np.random.normal(loc=3.0, scale=1.5, size=200))

    ks = run_ks_test(ref, cur)
    psi = compute_psi(ref, cur)

    assert ks is not None
    assert ks["p_value"] < 0.001
    assert ks["statistic"] > 0.40
    assert psi is not None
    assert psi > 0.25

    df_ref = pd.DataFrame({"value": ref})
    df_cur = pd.DataFrame({"value": cur})
    res = DriftDetector.detect_drift(df_ref, df_cur)
    f_res = res["feature_results"][0]

    assert f_res["status"] == STATUS_HIGH
    assert "Kolmogorov-Smirnov" in f_res["primary_metric"]


# ---------------------------------------------------------------------------
# 3. Categorical Drift & Divergence
# ---------------------------------------------------------------------------

def test_categorical_distribution_shift():
    ref = pd.Series(["red"] * 100 + ["blue"] * 100 + ["green"] * 100)
    cur = pd.Series(["red"] * 10 + ["blue"] * 200 + ["green"] * 90)

    chi2 = run_chi2_test(ref, cur)
    js = compute_js_divergence(ref, cur)

    assert chi2 is not None
    assert chi2["p_value"] < 0.001
    assert js is not None
    assert js > 0.10

    df_ref = pd.DataFrame({"color": ref})
    df_cur = pd.DataFrame({"color": cur})
    res = DriftDetector.detect_drift(df_ref, df_cur)
    f_res = res["feature_results"][0]

    assert f_res["status"] in [STATUS_MODERATE, STATUS_HIGH]


def test_new_category_detected():
    ref = pd.Series(["apple", "banana"] * 50)
    cur = pd.Series(["apple", "banana"] * 40 + ["mango", "papaya", "kiwi"] * 10)

    df_ref = pd.DataFrame({"fruit": ref})
    df_cur = pd.DataFrame({"fruit": cur})
    res = DriftDetector.detect_drift(df_ref, df_cur)
    f_res = res["feature_results"][0]

    assert len(f_res["new_categories"]) >= 3
    assert "mango" in f_res["new_categories"]
    assert f_res["status"] == STATUS_HIGH


def test_disappeared_category_detected():
    ref = pd.Series(["apple", "banana", "orange"] * 50)
    cur = pd.Series(["apple", "banana"] * 60)

    df_ref = pd.DataFrame({"fruit": ref})
    df_cur = pd.DataFrame({"fruit": cur})
    res = DriftDetector.detect_drift(df_ref, df_cur)
    f_res = res["feature_results"][0]

    assert "orange" in f_res["disappeared_categories"]


# ---------------------------------------------------------------------------
# 4. Missingness & Cardinality Drift
# ---------------------------------------------------------------------------

def test_missingness_increase_detected():
    ref = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0] * 20)  # 0% null
    cur = pd.Series([1.0, np.nan, 3.0, np.nan, 5.0] * 20)  # 40% null

    df_ref = pd.DataFrame({"val": ref})
    df_cur = pd.DataFrame({"val": cur})
    res = DriftDetector.detect_drift(df_ref, df_cur)
    f_res = res["feature_results"][0]

    assert f_res["missingness"]["reference_pct"] == 0.0
    assert f_res["missingness"]["current_pct"] == 40.0
    assert f_res["missingness"]["delta_pct"] == 40.0
    assert res["missingness_drift"]["delta_pct"] == 40.0


def test_missingness_decrease_detected():
    ref = pd.Series([np.nan, np.nan, 1.0, 2.0] * 25)  # 50% null
    cur = pd.Series([1.0, 2.0, 3.0, 4.0] * 25)  # 0% null

    df_ref = pd.DataFrame({"val": ref})
    df_cur = pd.DataFrame({"val": cur})
    res = DriftDetector.detect_drift(df_ref, df_cur)

    assert res["missingness_drift"]["delta_pct"] == -50.0


def test_cardinality_change_and_explosion():
    ref = pd.Series(["category_A", "category_B"] * 50)  # unique: 2
    cur = pd.Series([f"unique_id_{i}" for i in range(100)])  # unique: 100

    df_ref = pd.DataFrame({"id_field": ref})
    df_cur = pd.DataFrame({"id_field": cur})
    res = DriftDetector.detect_drift(df_ref, df_cur)

    f_res = res["feature_results"][0]
    assert f_res["cardinality"]["category_explosion"] is True
    assert res["cardinality_drift"]["category_explosions_count"] >= 1


# ---------------------------------------------------------------------------
# 5. Correlation Structure Drift
# ---------------------------------------------------------------------------

def test_correlation_structure_change():
    np.random.seed(42)
    x = np.linspace(0, 10, 100)
    # Strongly positively correlated in ref
    y_ref = 2.5 * x + np.random.normal(0, 0.5, 100)
    # Strongly negatively correlated in cur
    y_cur = -2.5 * x + np.random.normal(0, 0.5, 100)

    df_ref = pd.DataFrame({"x": x, "y": y_ref})
    df_cur = pd.DataFrame({"x": x, "y": y_cur})

    res = DriftDetector.detect_drift(df_ref, df_cur)
    corr_drift = res["correlation_drift"]

    assert corr_drift["correlation_drift_detected"] is True
    assert corr_drift["shifted_pairs_count"] >= 1
    assert corr_drift["max_correlation_delta"] > 1.5


# ---------------------------------------------------------------------------
# 6. Target Drift (Binary, Multiclass, Regression)
# ---------------------------------------------------------------------------

def test_binary_target_drift():
    ref = pd.DataFrame({"feat": range(100), "target": [0] * 50 + [1] * 50})
    cur = pd.DataFrame({"feat": range(100), "target": [0] * 90 + [1] * 10})

    res = DriftDetector.detect_drift(ref, cur, target_column="target")
    td = res["target_drift"]

    assert td["drift_detected"] is True
    assert td["task_category"] == "binary"
    assert td["status"] in [STATUS_MODERATE, STATUS_HIGH]


def test_multiclass_target_drift():
    ref = pd.DataFrame({"feat": range(120), "label": ["cat", "dog", "bird"] * 40})
    cur = pd.DataFrame({"feat": range(120), "label": ["cat"] * 100 + ["dog"] * 10 + ["bird"] * 10})

    res = DriftDetector.detect_drift(ref, cur, target_column="label")
    td = res["target_drift"]

    assert td["drift_detected"] is True
    assert td["task_category"] == "multiclass"


def test_regression_target_drift():
    np.random.seed(42)
    ref = pd.DataFrame({"feat": range(100), "target_val": np.random.normal(10, 2, 100)})
    cur = pd.DataFrame({"feat": range(100), "target_val": np.random.normal(25, 4, 100)})

    res = DriftDetector.detect_drift(ref, cur, target_column="target_val")
    td = res["target_drift"]

    assert td["drift_detected"] is True
    assert td["task_category"] == "regression"
    assert abs(td["mean_delta"]) > 10.0


# ---------------------------------------------------------------------------
# 7. Schema Drift (Added, Removed, Dtype Changes)
# ---------------------------------------------------------------------------

def test_schema_addition_detected():
    ref = pd.DataFrame({"col_a": [1, 2, 3], "col_b": [4, 5, 6]})
    cur = pd.DataFrame({"col_a": [1, 2, 3], "col_b": [4, 5, 6], "col_new": [7, 8, 9]})

    res = DriftDetector.detect_drift(ref, cur)
    sd = res["schema_drift"]

    assert sd["schema_changed"] is True
    assert "col_new" in sd["added_columns"]
    assert len(sd["removed_columns"]) == 0


def test_schema_removal_detected():
    ref = pd.DataFrame({"col_a": [1, 2, 3], "col_b": [4, 5, 6]})
    cur = pd.DataFrame({"col_a": [1, 2, 3]})

    res = DriftDetector.detect_drift(ref, cur)
    sd = res["schema_drift"]

    assert sd["schema_changed"] is True
    assert "col_b" in sd["removed_columns"]


def test_dtype_change_detected():
    ref = pd.DataFrame({"col_mixed": [1, 2, 3]})
    cur = pd.DataFrame({"col_mixed": ["1", "2", "3"]})

    res = DriftDetector.detect_drift(ref, cur)
    sd = res["schema_drift"]

    assert "col_mixed" in sd["changed_dtypes"]


# ---------------------------------------------------------------------------
# 8. Small Sample Protection & Multiple Testing
# ---------------------------------------------------------------------------

def test_insufficient_sample_size_protection():
    # Only 10 samples (below DEFAULT_MIN_SAMPLES = 30)
    ref = pd.DataFrame({"val": range(10)})
    cur = pd.DataFrame({"val": range(10, 20)})

    res = DriftDetector.detect_drift(ref, cur)
    f_res = res["feature_results"][0]

    assert f_res["status"] == STATUS_INSUFFICIENT_DATA
    assert "Insufficient usable samples" in f_res["evidence"][0]


def test_multiple_testing_correction_fdr():
    # P-values ranging from significant to non-significant
    raw_p = {
        "feat1": 0.001,
        "feat2": 0.008,
        "feat3": 0.039,
        "feat4": 0.048,
        "feat5": 0.850
    }
    adj_p = benjamini_hochberg_correction(raw_p)

    assert adj_p["feat1"] >= raw_p["feat1"]
    assert adj_p["feat2"] >= raw_p["feat2"]
    # Verify monotonicity
    assert adj_p["feat1"] <= adj_p["feat2"] <= adj_p["feat3"] <= adj_p["feat4"] <= adj_p["feat5"]
    assert adj_p["feat5"] == 0.850


# ---------------------------------------------------------------------------
# 9. Drift Score Bounds, Determinism, & Severity
# ---------------------------------------------------------------------------

def test_drift_score_bounds_and_determinism():
    np.random.seed(123)
    df_ref = pd.DataFrame({"num": np.random.randn(100), "cat": np.random.choice(["a", "b"], 100)})
    df_cur = pd.DataFrame({"num": np.random.randn(100) + 1.0, "cat": np.random.choice(["a", "b"], 100)})

    raw1 = DriftDetector.detect_drift(df_ref, df_cur)
    raw2 = DriftDetector.detect_drift(df_ref, df_cur)

    agg1 = DriftAggregator.aggregate(raw1)
    agg2 = DriftAggregator.aggregate(raw2)

    assert 0.0 <= agg1["drift_score"] <= 100.0
    assert agg1["drift_score"] == agg2["drift_score"]


def test_severity_calculation_thresholds():
    # Helper to test severity mapping
    res = {"schema_drift": {}, "feature_results": [], "correlation_drift": {}, "missingness_drift": {}, "cardinality_drift": {}, "target_drift": {}}
    agg = DriftAggregator.aggregate(res)
    assert agg["severity"] == SEVERITY_LOW
    assert agg["alert_level"] == "NO_ALERT"


def test_evidence_based_recommendations():
    ref = pd.DataFrame({"col_a": [1, 2, 3] * 20, "col_b": [4, 5, 6] * 20})
    cur = pd.DataFrame({"col_a": [1, 2, 3] * 20})  # col_b removed

    res = DriftDetector.detect_drift(ref, cur)
    agg = DriftAggregator.aggregate(res)

    recs = agg["recommendations"]
    assert len(recs) >= 1
    types = [r["type"] for r in recs]
    assert "SCHEMA_COMPATIBILITY" in types


# ---------------------------------------------------------------------------
# 10. Registry Persistence & Lineage Tracking
# ---------------------------------------------------------------------------

def test_drift_registry_persistence_and_lineage(tmp_path):
    db_path = tmp_path / "drift_test.db"

    df_ref = pd.DataFrame({"feat": np.random.randn(50)})
    df_cur = pd.DataFrame({"feat": np.random.randn(50) + 2.0})

    ver_ref = DatasetVersionRegistry.register_version(df_ref, source_filename="ref.csv", db_path=db_path)
    ver_cur = DatasetVersionRegistry.register_version(df_cur, source_filename="cur.csv", db_path=db_path)

    report = DriftService.run_drift_analysis(
        df_ref=df_ref,
        df_cur=df_cur,
        reference_version_id=ver_ref["version_id"],
        current_version_id=ver_cur["version_id"],
        db_path=db_path,
        persist=True
    )

    assert "report_id" in report
    assert report["report_id"].startswith("DRIFT-")

    # Retrieve from registry
    retrieved = DriftRegistry.get_report(report["report_id"], db_path=db_path)
    assert retrieved is not None
    assert retrieved["report_id"] == report["report_id"]
    assert retrieved["drift_score"] == report["drift_score"]
    assert retrieved["reference_version_id"] == ver_ref["version_id"]
    assert retrieved["current_version_id"] == ver_cur["version_id"]

    # Verify lineage links
    lineage_ref = DatasetVersionRegistry.get_lineage(ver_ref["version_id"], db_path=db_path)
    links = [l for l in lineage_ref["all_links"] if l["target_id"] == report["report_id"]]
    assert len(links) >= 1
    assert links[0]["relationship"] == "ANALYZED_DRIFT"


# ---------------------------------------------------------------------------
# 11. API Endpoints
# ---------------------------------------------------------------------------

def test_api_drift_endpoints():
    csv_ref = "feat1,feat2\n10,0.1\n20,0.2\n30,0.3\n40,0.4\n50,0.5\n" * 10
    csv_cur = "feat1,feat2\n15,0.8\n25,0.9\n35,0.9\n45,0.9\n55,0.9\n" * 10

    # POST /api/drift/analyze with files
    resp = client.post(
        "/api/drift/analyze",
        files={
            "reference_file": ("ref.csv", io.BytesIO(csv_ref.encode("utf-8")), "text/csv"),
            "current_file": ("cur.csv", io.BytesIO(csv_cur.encode("utf-8")), "text/csv")
        }
    )
    assert resp.status_code == 200
    report = resp.json()
    assert "report_id" in report
    assert "drift_score" in report
    assert "severity" in report
    report_id = report["report_id"]

    # GET /api/drift
    resp_list = client.get("/api/drift")
    assert resp_list.status_code == 200
    reports = resp_list.json()
    assert any(r["report_id"] == report_id for r in reports)

    # GET /api/drift/{report_id}
    resp_get = client.get(f"/api/drift/{report_id}")
    assert resp_get.status_code == 200
    assert resp_get.json()["report_id"] == report_id

    # 404 on nonexistent report
    resp_404 = client.get("/api/drift/DRIFT-999999")
    assert resp_404.status_code == 404


# ---------------------------------------------------------------------------
# 12. CLI Commands Smoke Tests
# ---------------------------------------------------------------------------

def test_cli_drift_commands(tmp_path):
    csv_file = tmp_path / "drift_cli_test.csv"
    pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [10, 20, 30, 40, 50]}).to_csv(csv_file, index=False)

    env = os.environ.copy()
    env["DATASET_REGISTRY_DB_PATH"] = str(tmp_path / "drift_cli_registry.db")

    # Register isolated dataset version first so CLI test works on clean clones
    res_ver = subprocess.run(
        [sys.executable, "main.py", "version", "--file", str(csv_file)],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res_ver.returncode == 0
    match = re.search(r"Version ID\s*:\s*(DS-\d+)", res_ver.stdout)
    assert match, f"Expected Version ID in stdout, got: {res_ver.stdout}"
    version_id = match.group(1)

    # main.py list-drift
    res_list = subprocess.run(
        [sys.executable, "main.py", "list-drift"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res_list.returncode == 0
    assert "DATASET DRIFT REPORTS REGISTRY" in res_list.stdout

    # main.py analyze-drift
    res_analyze = subprocess.run(
        [sys.executable, "main.py", "analyze-drift", "--reference", version_id, "--current", version_id],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res_analyze.returncode == 0
    assert "DATASET DRIFT & MONITORING REPORT" in res_analyze.stdout


# ---------------------------------------------------------------------------
# 13. Edge Cases
# ---------------------------------------------------------------------------

def test_edge_cases_handling():
    # All null, constant value, single category
    df_ref = pd.DataFrame({
        "all_null": [np.nan] * 50,
        "constant": [42.0] * 50,
        "single_cat": ["SAME"] * 50
    })
    df_cur = pd.DataFrame({
        "all_null": [np.nan] * 50,
        "constant": [42.0] * 50,
        "single_cat": ["SAME"] * 50
    })

    res = DriftDetector.detect_drift(df_ref, df_cur)
    agg = DriftAggregator.aggregate(res)

    assert agg["drift_score"] >= 0.0
    assert agg["severity"] in [SEVERITY_LOW, SEVERITY_MODERATE, SEVERITY_HIGH, SEVERITY_CRITICAL]
