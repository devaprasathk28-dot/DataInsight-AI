"""
Phase 14: Empirical Model Performance Monitoring & Drift Impact Test Suite.
Verifies compatibility checks, multi-task metric shifts, bootstrap uncertainty,
drift-performance joins, impact scoring, registry persistence, lineage, APIs, and CLI.
"""

import os
import sys
import tempfile
import sqlite3
import pytest
import pandas as pd
import numpy as np
from fastapi.testclient import TestClient

from src.api import app
from src.services.dataset_version_service import DatasetVersionRegistry
from src.services.drift_service import DriftService, DriftRegistry
from src.services.performance_monitoring_service import (
    PerformanceMonitoringService, PerformanceRegistry
)
from src.ml.monitoring.monitoring_schema import (
    PerformanceStatus, ImpactLevel, MetricDirection,
    PRIMARY_METRICS_BY_TASK, MANDATORY_MONITORING_LIMITATIONS
)
from src.ml.monitoring.monitoring_evaluator import MonitoringEvaluator
from src.ml.monitoring.monitoring_bootstrap import MonitoringBootstrap
from src.ml.monitoring.impact_analyzer import ImpactAnalyzer
from src.ml.monitoring.model_evaluator_bridge import ModelEvaluatorBridge


@pytest.fixture
def temp_db():
    """Provides an isolated temporary SQLite database for test persistence."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    DatasetVersionRegistry.init_db(path)
    DriftRegistry.init_db(path)
    PerformanceRegistry.init_db(path)
    yield path
    if os.path.exists(path):
        try:
            os.remove(path)
        except Exception:
            pass


@pytest.fixture
def sample_regression_datasets():
    """Generates synthetic reference and current datasets for regression testing."""
    np.random.seed(42)
    n = 100
    x1_ref = np.random.normal(10, 2, n)
    x2_ref = np.random.normal(50, 10, n)
    y_ref = 2.5 * x1_ref - 0.5 * x2_ref + np.random.normal(0, 1, n)
    df_ref = pd.DataFrame({"feat_1": x1_ref, "feat_2": x2_ref, "Quality_Score": y_ref})

    # Shifted current dataset
    x1_cur = np.random.normal(18, 4, n)  # severe shift
    x2_cur = np.random.normal(50, 10, n)
    y_cur = 2.5 * x1_cur - 0.5 * x2_cur + np.random.normal(0, 3, n)
    df_cur = pd.DataFrame({"feat_1": x1_cur, "feat_2": x2_cur, "Quality_Score": y_cur})

    return df_ref, df_cur


@pytest.fixture
def sample_binary_datasets():
    """Generates synthetic reference and current datasets for binary classification testing."""
    np.random.seed(42)
    n = 120
    x1_ref = np.random.normal(0, 1, n)
    x2_ref = np.random.normal(1, 1.5, n)
    prob_ref = 1.0 / (1.0 + np.exp(-(1.5 * x1_ref + 0.8 * x2_ref)))
    y_ref = (prob_ref > 0.5).astype(int)
    df_ref = pd.DataFrame({"feat_a": x1_ref, "feat_b": x2_ref, "target": y_ref})

    # Shifted current dataset
    x1_cur = np.random.normal(2.5, 2, n)
    x2_cur = np.random.normal(-1.5, 1, n)
    prob_cur = 1.0 / (1.0 + np.exp(-(1.5 * x1_cur + 0.8 * x2_cur)))
    y_cur = (prob_cur > 0.5).astype(int)
    df_cur = pd.DataFrame({"feat_a": x1_cur, "feat_b": x2_cur, "target": y_cur})

    return df_ref, df_cur


# -----------------------------------------------------------------------------
# 1. Compatibility & Precondition Tests
# -----------------------------------------------------------------------------

def test_compatible_comparison(sample_binary_datasets):
    df_ref, df_cur = sample_binary_datasets
    is_compat, reason = ModelEvaluatorBridge.validate_compatibility(
        task_type_ref="binary",
        task_type_cur="binary",
        target_col="target",
        df_ref=df_ref,
        df_cur=df_cur
    )
    assert is_compat is True
    assert reason is None


def test_incompatible_task_type(sample_binary_datasets):
    df_ref, df_cur = sample_binary_datasets
    is_compat, reason = ModelEvaluatorBridge.validate_compatibility(
        task_type_ref="binary",
        task_type_cur="multiclass",
        target_col="target",
        df_ref=df_ref,
        df_cur=df_cur
    )
    assert is_compat is False
    assert "Incompatible task types" in reason


def test_incompatible_target_column(sample_binary_datasets):
    df_ref, df_cur = sample_binary_datasets
    is_compat, reason = ModelEvaluatorBridge.validate_compatibility(
        task_type_ref="binary",
        task_type_cur="binary",
        target_col="non_existent_col",
        df_ref=df_ref,
        df_cur=df_cur
    )
    assert is_compat is False
    assert "missing from Reference dataset" in reason


def test_missing_feature_in_current(sample_binary_datasets):
    df_ref, df_cur = sample_binary_datasets
    df_cur_dropped = df_cur.drop(columns=["feat_a"])
    is_compat, reason = ModelEvaluatorBridge.validate_compatibility(
        task_type_ref="binary",
        task_type_cur="binary",
        target_col="target",
        df_ref=df_ref,
        df_cur=df_cur_dropped
    )
    assert is_compat is False
    assert "missing required model features" in reason


def test_unseen_classes_in_current():
    df_ref = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6], "target": ["A", "B", "A", "B", "A", "B"]})
    df_cur = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6], "target": ["A", "B", "C", "A", "B", "C"]})
    is_compat, reason = ModelEvaluatorBridge.validate_compatibility(
        task_type_ref="binary",
        task_type_cur="binary",
        target_col="target",
        df_ref=df_ref,
        df_cur=df_cur
    )
    assert is_compat is False
    assert "unseen target classes" in reason


# -----------------------------------------------------------------------------
# 2. Multi-Task Evaluation & Direction Tests
# -----------------------------------------------------------------------------

def test_regression_metric_monitoring():
    y_true = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    y_pred = np.array([11.0, 19.0, 31.0, 39.0, 51.0])
    res = MonitoringEvaluator.evaluate_regression(y_true, y_pred)
    assert "MAE" in res
    assert "RMSE" in res
    assert "R2" in res
    assert res["MAE"] == 1.0
    assert res["R2"] > 0.95


def test_binary_classification_monitoring():
    y_true = np.array([1, 0, 1, 1, 0, 0, 1, 0])
    y_pred = np.array([1, 0, 1, 0, 0, 0, 1, 1])
    res = MonitoringEvaluator.evaluate_binary(y_true, y_pred)
    assert "Accuracy" in res
    assert "F1" in res
    assert "Precision" in res
    assert "Recall" in res
    assert "ROC-AUC" in res


def test_multiclass_monitoring_and_class_breakdown():
    y_true = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 1, 1, 0, 1, 2, 0, 1, 2])
    res = MonitoringEvaluator.evaluate_multiclass(y_true, y_pred)
    assert "Macro F1" in res
    assert "Weighted F1" in res
    assert "class_metrics" in res
    assert "0" in res["class_metrics"]


def test_multilabel_monitoring_and_label_breakdown():
    y_true = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
    y_pred = np.array([[1, 0], [0, 1], [1, 0], [0, 0]])
    res = MonitoringEvaluator.evaluate_multilabel(y_true, y_pred, label_names=["Risk_A", "Risk_B"])
    assert "Micro F1" in res
    assert "Hamming Loss" in res
    assert "Subset Accuracy" in res
    assert "label_metrics" in res
    assert "Risk_A" in res["label_metrics"]


def test_metric_direction_handling():
    # Lower is better (MAE): error increase = DEGRADED
    m_ref = {"MAE": 1.0, "R2": 0.90}
    m_cur_degraded = {"MAE": 2.5, "R2": 0.60}  # MAE increased (+1.5), R2 dropped (-0.30)
    res = MonitoringEvaluator.compare_metrics(m_ref, m_cur_degraded, primary_metric_key="R2")
    assert res["overall_status"] == PerformanceStatus.CRITICALLY_DEGRADED.value

    # Higher is better (F1): score increase = IMPROVED
    m_ref_bin = {"F1": 0.70, "Accuracy": 0.72}
    m_cur_improved = {"F1": 0.85, "Accuracy": 0.88}
    res_bin = MonitoringEvaluator.compare_metrics(m_ref_bin, m_cur_improved, primary_metric_key="F1")
    assert res_bin["overall_status"] == PerformanceStatus.IMPROVED.value


def test_metric_delta_and_relative_pct():
    m_ref = {"F1": 0.80}
    m_cur = {"F1": 0.70}
    res = MonitoringEvaluator.compare_metrics(m_ref, m_cur, primary_metric_key="F1")
    item = res["metric_comparisons"][0]
    assert item["delta"] == -0.10
    assert item["relative_delta_pct"] == -12.5


# -----------------------------------------------------------------------------
# 3. Bootstrap Uncertainty Tests
# -----------------------------------------------------------------------------

def test_bootstrap_reproducibility():
    np.random.seed(42)
    y_true = np.random.randint(0, 2, 60)
    y_pred = np.random.randint(0, 2, 60)

    res1 = MonitoringBootstrap.estimate_uncertainty(
        task_type="binary",
        metric_name="F1",
        y_ref_true=y_true,
        y_ref_pred=y_pred,
        y_cur_true=y_true,
        y_cur_pred=y_pred,
        n_bootstrap=100,
        random_seed=42
    )

    res2 = MonitoringBootstrap.estimate_uncertainty(
        task_type="binary",
        metric_name="F1",
        y_ref_true=y_true,
        y_ref_pred=y_pred,
        y_cur_true=y_true,
        y_cur_pred=y_pred,
        n_bootstrap=100,
        random_seed=42
    )

    assert res1["confidence_interval"] == res2["confidence_interval"]
    assert res1["median_delta"] == res2["median_delta"]
    assert res1["uncertainty_status"] == "COMPUTED"


def test_small_sample_size_guard():
    y_small = np.array([1, 0, 1, 0])
    res = MonitoringBootstrap.estimate_uncertainty(
        task_type="binary",
        metric_name="F1",
        y_ref_true=y_small,
        y_ref_pred=y_small,
        y_cur_true=y_small,
        y_cur_pred=y_small,
        n_bootstrap=50
    )
    assert res["uncertainty_status"] == "INSUFFICIENT_EVIDENCE"
    assert res["confidence_interval"] is None


# -----------------------------------------------------------------------------
# 4. Drift + Performance Join & Impact Assessment Tests
# -----------------------------------------------------------------------------

def test_impact_score_stable_performance_high_drift():
    # When performance is stable, drift alone should NOT produce a critical or high impact score!
    impact = ImpactAnalyzer.compute_impact(
        task_type="binary",
        primary_metric="F1",
        reference_metric=0.85,
        current_metric=0.85,
        metric_delta=0.0,
        relative_delta_pct=0.0,
        performance_status=PerformanceStatus.STABLE.value,
        drift_score=85.0,  # High statistical drift
        drift_severity="HIGH",
        sample_count_cur=100
    )
    assert impact["impact_score"] <= 35.0
    assert impact["impact_level"] in [ImpactLevel.NO_EVIDENCE.value, ImpactLevel.LOW.value]
    assert impact["empirical_robustness_indicator"] >= 70.0


def test_impact_score_degraded_performance_high_drift():
    # Both high drift and performance degradation -> HIGH or CRITICAL impact
    impact = ImpactAnalyzer.compute_impact(
        task_type="binary",
        primary_metric="F1",
        reference_metric=0.85,
        current_metric=0.60,
        metric_delta=-0.25,
        relative_delta_pct=-29.41,
        performance_status=PerformanceStatus.CRITICALLY_DEGRADED.value,
        drift_score=78.0,
        drift_severity="HIGH",
        target_drift_detected=True,
        uncertainty_info={"uncertainty_status": "COMPUTED", "is_significant": True},
        sample_count_cur=100
    )
    assert impact["impact_score"] >= 65.0
    assert impact["impact_level"] in [ImpactLevel.HIGH.value, ImpactLevel.CRITICAL.value]
    assert impact["empirical_robustness_indicator"] < 50.0


def test_feature_drift_importance_overlap():
    top_drifted = [
        {"feature": "income", "status": "HIGH"},
        {"feature": "age", "status": "MODERATE"},
        {"feature": "zip_code", "status": "LOW"}
    ]
    importances = {"income": 0.45, "age": 0.25, "balance": 0.20, "tenure": 0.10}

    overlap = ImpactAnalyzer._compute_feature_overlap(top_drifted, importances)
    assert overlap["overlap_count"] == 2
    feats = [f["feature"] for f in overlap["overlapping_features"]]
    assert "income" in feats
    assert "age" in feats


def test_recommendation_generation():
    recs = ImpactAnalyzer._generate_recommendations(
        performance_status=PerformanceStatus.DEGRADED.value,
        drift_severity="HIGH",
        target_drift_detected=True,
        overlap_count=2,
        primary_metric="F1",
        metric_delta=-0.12
    )
    categories = [r["category"] for r in recs]
    assert "FEATURE_INVESTIGATION" in categories
    assert "TARGET_ALIGNMENT" in categories
    assert "CONTROLLED_EVALUATION" in categories


# -----------------------------------------------------------------------------
# 5. Service & Registry End-to-End Tests
# -----------------------------------------------------------------------------

def test_full_performance_monitoring_pipeline(temp_db, sample_binary_datasets):
    df_ref, df_cur = sample_binary_datasets

    # Register dataset versions
    ver_ref = DatasetVersionRegistry.register_version(
        df_ref, source_filename="data_v1.csv", db_path=temp_db
    )
    ver_cur = DatasetVersionRegistry.register_version(
        df_cur, source_filename="data_v2.csv", db_path=temp_db
    )

    # Run performance monitoring
    report = PerformanceMonitoringService.run_performance_monitoring(
        df_ref=df_ref,
        df_cur=df_cur,
        reference_version_id=ver_ref["version_id"],
        current_version_id=ver_cur["version_id"],
        model_name="Random Forest",
        target_column="target",
        task_type="binary",
        n_bootstrap=100,
        random_seed=42,
        persist=True,
        db_path=temp_db
    )

    assert report["report_id"].startswith("PM-")
    assert report["reference_version_id"] == ver_ref["version_id"]
    assert report["current_version_id"] == ver_cur["version_id"]
    assert "impact_score" in report
    assert "robustness_indicator" in report
    assert "metric_comparisons" in report
    assert len(report["recommendations"]) > 0

    # Retrieve from registry
    fetched = PerformanceRegistry.get_report(report["report_id"], db_path=temp_db)
    assert fetched is not None
    assert fetched["report_id"] == report["report_id"]
    assert fetched["model_name"] == "Random Forest"

    # List reports
    rep_list = PerformanceRegistry.list_reports(db_path=temp_db)
    assert len(rep_list) == 1
    assert rep_list[0]["report_id"] == report["report_id"]

    # Verify Lineage links
    lineage = DatasetVersionRegistry.get_lineage(ver_ref["version_id"], db_path=temp_db)
    pm_links = [l for l in lineage["all_links"] if l["relationship"] == "EVALUATED_PERFORMANCE"]
    assert len(pm_links) >= 1


def test_sequential_report_id_generation(temp_db):
    conn = PerformanceRegistry.get_db_connection(temp_db)
    id1 = PerformanceRegistry._generate_next_report_id(conn)
    assert id1 == "PM-0001"
    conn.close()


def test_privacy_and_no_raw_predictions(temp_db, sample_regression_datasets):
    df_ref, df_cur = sample_regression_datasets
    report = PerformanceMonitoringService.run_performance_monitoring(
        df_ref=df_ref,
        df_cur=df_cur,
        model_name="Linear Regression",
        target_column="Quality_Score",
        task_type="regression",
        n_bootstrap=50,
        persist=True,
        db_path=temp_db
    )

    # Check that raw individual prediction vectors are not saved to SQLite
    fetched = PerformanceRegistry.get_report(report["report_id"], db_path=temp_db)
    assert "y_ref_pred" not in fetched
    assert "y_cur_pred" not in fetched
    assert "y_ref_true" not in fetched
    assert "y_cur_true" not in fetched


# -----------------------------------------------------------------------------
# 6. REST API & CLI Smoke Tests
# -----------------------------------------------------------------------------

def test_api_performance_monitoring_endpoints(sample_binary_datasets):
    client = TestClient(app)
    df_ref, df_cur = sample_binary_datasets

    ref_csv = df_ref.to_csv(index=False).encode("utf-8")
    cur_csv = df_cur.to_csv(index=False).encode("utf-8")

    response = client.post(
        "/api/monitoring/performance",
        data={
            "model_name": "Random Forest",
            "target_column": "target",
            "task_type": "binary",
            "bootstrap_iterations": 50,
            "random_seed": 42
        },
        files={
            "reference_file": ("ref.csv", ref_csv, "text/csv"),
            "current_file": ("cur.csv", cur_csv, "text/csv")
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert data["report_id"].startswith("PM-")
    assert "impact_score" in data

    # Test GET list
    list_resp = client.get("/api/monitoring/performance")
    assert list_resp.status_code == 200
    assert len(list_resp.json()) >= 1

    # Test GET single
    get_resp = client.get(f"/api/monitoring/performance/{data['report_id']}")
    assert get_resp.status_code == 200
    assert get_resp.json()["report_id"] == data["report_id"]


def test_backward_compatibility():
    """Confirms existing ML components, schemas, and endpoints remain valid."""
    assert len(MANDATORY_MONITORING_LIMITATIONS) >= 6
    assert PRIMARY_METRICS_BY_TASK["regression"] == "R2"
    assert PRIMARY_METRICS_BY_TASK["binary"] == "F1"
    assert PRIMARY_METRICS_BY_TASK["multiclass"] == "Macro F1"
    assert PRIMARY_METRICS_BY_TASK["multilabel"] == "Micro F1"


def test_target_distribution_shift_flagging():
    """Verifies that target drift triggers the appropriate target_drift component contribution."""
    impact = ImpactAnalyzer.compute_impact(
        task_type="binary",
        primary_metric="F1",
        reference_metric=0.80,
        current_metric=0.70,
        metric_delta=-0.10,
        relative_delta_pct=-12.5,
        performance_status=PerformanceStatus.DEGRADED.value,
        drift_score=50.0,
        drift_severity="MODERATE",
        target_drift_detected=True,
        sample_count_cur=100
    )
    assert impact["component_scores"]["target_drift"] == 100.0
    categories = [r["category"] for r in impact["recommendations"]]
    assert "TARGET_ALIGNMENT" in categories


def test_cli_monitor_and_list_performance(temp_db, sample_binary_datasets, monkeypatch):
    """Smoke test running CLI monitor-performance and list-performance."""
    import subprocess
    df_ref, df_cur = sample_binary_datasets

    with tempfile.TemporaryDirectory() as tmpdir:
        ref_p = os.path.join(tmpdir, "ref_cli.csv")
        cur_p = os.path.join(tmpdir, "cur_cli.csv")
        df_ref.to_csv(ref_p, index=False)
        df_cur.to_csv(cur_p, index=False)

        # Register versions in global DB
        ver1 = DatasetVersionRegistry.register_version(df_ref, source_filename=ref_p)
        ver2 = DatasetVersionRegistry.register_version(df_cur, source_filename=cur_p)

        cmd = [
            sys.executable, "main.py", "monitor-performance",
            "--reference", ver1["version_id"],
            "--current", ver2["version_id"],
            "--reference-file", ref_p,
            "--current-file", cur_p,
            "--model", "Logistic Regression",
            "--target", "target",
            "--task", "binary",
            "--bootstrap", "50",
            "--seed", "42"
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        assert result.returncode == 0
        assert "MODEL PERFORMANCE MONITORING & DRIFT IMPACT REPORT" in result.stdout
        assert "Primary Metric" in result.stdout

        # Test list-performance
        cmd_list = [sys.executable, "main.py", "list-performance"]
        res_list = subprocess.run(cmd_list, capture_output=True, text=True)
        assert res_list.returncode == 0
        assert "MODEL PERFORMANCE MONITORING REPORTS REGISTRY" in res_list.stdout

