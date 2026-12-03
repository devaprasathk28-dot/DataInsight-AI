"""
Phase 15: Model Robustness & Resilience Benchmark Test Suite.
Verifies perturbation determinism, non-mutation of baseline datasets, scenario isolation,
multi-scenario stress behavior, metric directionality, scoring logic, worst-case detection,
sample size safety safeguards, SQLite persistence, API endpoints, and CLI commands.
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
from src.services.robustness_service import RobustnessService, RobustnessRegistry
from src.ml.robustness.robustness_schema import (
    RobustnessStatus, PerturbationCategory, DEFAULT_INTENSITIES,
    PRIMARY_METRICS_BY_TASK, MANDATORY_ROBUSTNESS_CAVEATS
)
from src.ml.robustness.perturbation_strategies import PerturbationStrategies
from src.ml.robustness.perturbation_engine import PerturbationEngine
from src.ml.robustness.robustness_evaluator import RobustnessEvaluator
from src.ml.robustness.robustness_scorer import RobustnessScorer
from src.ml.robustness.robustness_recommendations import RobustnessRecommendations
from src.ml.robustness.robustness_runner import RobustnessRunner


@pytest.fixture
def temp_db():
    """Provides an isolated temporary SQLite database for test persistence."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    DatasetVersionRegistry.init_db(path)
    RobustnessRegistry.init_db(path)
    yield path
    if os.path.exists(path):
        try:
            os.remove(path)
        except Exception:
            pass


@pytest.fixture
def sample_classification_df():
    """Generates synthetic dataset for multiclass/binary robustness testing."""
    np.random.seed(42)
    n = 120
    f1 = np.random.normal(10, 2, n)
    f2 = np.random.normal(50, 5, n)
    cat1 = np.random.choice(["type_A", "type_B", "type_C"], size=n)
    # Target with 3 classes
    target = np.random.choice(["Tier_1", "Tier_2", "Tier_3"], size=n, p=[0.5, 0.3, 0.2])
    return pd.DataFrame({
        "feat_num1": f1,
        "feat_num2": f2,
        "feat_cat": cat1,
        "readiness_tier": target
    })


@pytest.fixture
def sample_regression_df():
    """Generates synthetic dataset for regression robustness testing."""
    np.random.seed(42)
    n = 100
    x1 = np.random.normal(10, 2, n)
    x2 = np.random.normal(25, 4, n)
    y = 2.0 * x1 - 0.5 * x2 + np.random.normal(0, 0.5, n)
    return pd.DataFrame({
        "num_a": x1,
        "num_b": x2,
        "Quality_Score": y
    })


# --------------------------------------------------------------------------
# Test 1: Perturbation Determinism & Reproducibility
# --------------------------------------------------------------------------
def test_perturbation_determinism(sample_classification_df):
    df = sample_classification_df.copy()
    pert1, meta1 = PerturbationStrategies.apply_noise(df, intensity=0.5, random_seed=42)
    pert2, meta2 = PerturbationStrategies.apply_noise(df, intensity=0.5, random_seed=42)
    pd.testing.assert_frame_equal(pert1, pert2)
    assert meta1["intensity"] == meta2["intensity"]


# --------------------------------------------------------------------------
# Test 2: Baseline Non-Mutation Guarantee
# --------------------------------------------------------------------------
def test_baseline_non_mutation(sample_classification_df):
    df_original = sample_classification_df.copy(deep=True)
    df_input = sample_classification_df.copy(deep=True)

    # Apply missingness and noise
    PerturbationStrategies.apply_missingness(df_input, intensity=0.5, target_col="readiness_tier", random_seed=42)
    PerturbationStrategies.apply_outliers(df_input, intensity=0.1, target_col="readiness_tier", random_seed=42)
    PerturbationStrategies.apply_noise(df_input, intensity=1.0, target_col="readiness_tier", random_seed=42)

    # Verify original input dataframe remained completely unchanged
    pd.testing.assert_frame_equal(df_input, df_original)


# --------------------------------------------------------------------------
# Test 3: Strict Scenario Isolation
# --------------------------------------------------------------------------
def test_scenario_isolation(sample_classification_df):
    df_base = sample_classification_df.copy(deep=True)

    # Run scenario A (missingness)
    pert_a, _ = PerturbationEngine.run_single_perturbation(
        df_base, category="missingness", intensity=0.3, task_type="multiclass", target_col="readiness_tier"
    )
    assert pert_a["feat_num1"].isna().sum() > 0

    # Run scenario B (noise) on same baseline
    pert_b, _ = PerturbationEngine.run_single_perturbation(
        df_base, category="noise", intensity=0.5, task_type="multiclass", target_col="readiness_tier"
    )
    # Scenario B must NOT contain missing values from scenario A
    assert pert_b["feat_num1"].isna().sum() == 0


# --------------------------------------------------------------------------
# Test 4: Missingness Strategy (Target Protected)
# --------------------------------------------------------------------------
def test_missingness_strategy(sample_classification_df):
    df = sample_classification_df.copy()
    pert, meta = PerturbationStrategies.apply_missingness(
        df, intensity=0.20, target_col="readiness_tier", random_seed=42
    )
    assert meta["applicable"] is True
    assert meta["affected_cells"] > 0
    # Target column must never contain synthetic missing values
    assert pert["readiness_tier"].isna().sum() == 0
    assert pert["feat_num1"].isna().sum() > 0 or pert["feat_num2"].isna().sum() > 0


# --------------------------------------------------------------------------
# Test 5: Outlier Strategy
# --------------------------------------------------------------------------
def test_outlier_strategy(sample_regression_df):
    df = sample_regression_df.copy()
    pert, meta = PerturbationStrategies.apply_outliers(
        df, intensity=0.05, target_col="Quality_Score", random_seed=42
    )
    assert meta["applicable"] is True
    assert meta["affected_cells"] > 0
    # Target column untouched
    pd.testing.assert_series_equal(pert["Quality_Score"], df["Quality_Score"])


# --------------------------------------------------------------------------
# Test 6: Distribution Shift Strategy
# --------------------------------------------------------------------------
def test_distribution_shift_strategy(sample_regression_df):
    df = sample_regression_df.copy()
    pert, meta = PerturbationStrategies.apply_distribution_shift(
        df, intensity=1.0, target_col="Quality_Score", random_seed=42
    )
    assert meta["applicable"] is True
    # Mean of feature should have shifted upward
    assert pert["num_a"].mean() > df["num_a"].mean()


# --------------------------------------------------------------------------
# Test 7: Category Shift Strategy (Unseen Categories)
# --------------------------------------------------------------------------
def test_category_shift_strategy(sample_classification_df):
    df = sample_classification_df.copy()
    pert, meta = PerturbationStrategies.apply_category_shift(
        df, intensity=0.20, target_col="readiness_tier", random_seed=42
    )
    assert meta["applicable"] is True
    assert "__UNSEEN_SYNTHETIC_CATEGORY__" in pert["feat_cat"].values


# --------------------------------------------------------------------------
# Test 8: Class Imbalance Stress Strategy
# --------------------------------------------------------------------------
def test_class_imbalance_strategy(sample_classification_df):
    df = sample_classification_df.copy()
    pert, meta = PerturbationStrategies.apply_class_imbalance(
        df, intensity=0.30, task_type="multiclass", target_col="readiness_tier", random_seed=42
    )
    assert meta["applicable"] is True
    # Subsampling drops minority observations
    assert len(pert) < len(df)
    assert meta["affected_rows"] > 0


# --------------------------------------------------------------------------
# Test 9: NOT_APPLICABLE Handling
# --------------------------------------------------------------------------
def test_not_applicable_scenarios(sample_regression_df):
    df = sample_regression_df.copy()
    # Class imbalance is NOT_APPLICABLE on regression
    _, meta_imb = PerturbationStrategies.apply_class_imbalance(
        df, intensity=0.5, task_type="regression", target_col="Quality_Score"
    )
    assert meta_imb["applicable"] is False
    assert "not applicable" in meta_imb["reason"].lower()

    # Category shift is NOT_APPLICABLE when dataset has no categorical columns
    _, meta_cat = PerturbationStrategies.apply_category_shift(
        df, intensity=0.2, target_col="Quality_Score"
    )
    assert meta_cat["applicable"] is False
    assert "no categorical" in meta_cat["reason"].lower()


# --------------------------------------------------------------------------
# Test 10: Metric Directionality & Normalized Degradation
# --------------------------------------------------------------------------
def test_metric_directionality():
    # Higher is better: F1 score drops from 0.80 to 0.60 (25% degradation)
    deg_higher = RobustnessEvaluator.calculate_degradation(0.80, 0.60, "F1")
    assert deg_higher["direction"] == "HIGHER_IS_BETTER"
    assert deg_higher["absolute_delta"] == -0.20
    assert deg_higher["relative_degradation_pct"] == 25.0
    assert deg_higher["normalized_degradation"] == 25.0
    assert deg_higher["status"] == RobustnessStatus.MODERATE_DEGRADATION.value

    # Higher is better: F1 score improves from 0.80 to 0.85
    imp_higher = RobustnessEvaluator.calculate_degradation(0.80, 0.85, "F1")
    assert imp_higher["status"] == RobustnessStatus.IMPROVED.value
    assert imp_higher["normalized_degradation"] == 0.0

    # Lower is better: MAE increases from 2.0 to 3.0 (50% degradation)
    deg_lower = RobustnessEvaluator.calculate_degradation(2.0, 3.0, "MAE")
    assert deg_lower["direction"] == "LOWER_IS_BETTER"
    assert deg_lower["absolute_delta"] == 1.0
    assert deg_lower["relative_degradation_pct"] == 50.0
    assert deg_lower["status"] == RobustnessStatus.HIGH_DEGRADATION.value


# --------------------------------------------------------------------------
# Test 11: Paired Bootstrap Uncertainty Estimation
# --------------------------------------------------------------------------
def test_paired_bootstrap_uncertainty():
    np.random.seed(42)
    n = 80
    y_true = np.random.choice([0, 1], size=n)
    y_base = y_true.copy()
    # Flip 10 predictions to simulate stress
    y_stressed = y_base.copy()
    y_stressed[:10] = 1 - y_stressed[:10]

    ci = RobustnessEvaluator.estimate_paired_uncertainty(
        task_type="binary",
        metric_name="F1",
        y_true=y_true,
        y_baseline_pred=y_base,
        y_stressed_pred=y_stressed,
        n_bootstrap=200,
        random_seed=42
    )
    assert ci["uncertainty_status"] == "ESTIMATED"
    assert ci["confidence_interval"] is not None
    assert len(ci["confidence_interval"]) == 2
    assert ci["confidence_interval"][0] <= ci["confidence_interval"][1]


# --------------------------------------------------------------------------
# Test 12: Sample Size Safety (< 30 produces INSUFFICIENT_EVIDENCE)
# --------------------------------------------------------------------------
def test_sample_size_safety():
    y_true = np.array([0, 1, 0, 1, 1]) # only 5 samples
    y_pred = np.array([0, 1, 0, 1, 0])
    ci = RobustnessEvaluator.estimate_paired_uncertainty(
        task_type="binary",
        metric_name="F1",
        y_true=y_true,
        y_baseline_pred=y_pred,
        y_stressed_pred=y_pred
    )
    assert ci["uncertainty_status"] == RobustnessStatus.INSUFFICIENT_EVIDENCE.value
    assert ci["confidence_interval"] is None


# --------------------------------------------------------------------------
# Test 13: Robustness Scoring & Worst-Case Detection
# --------------------------------------------------------------------------
def test_robustness_scoring_and_worst_case():
    results = [
        # Scenario 1: Missingness (baseline 0, 10% has 10% deg, 20% has 20% deg -> mean 15%)
        {"scenario_category": "missingness", "intensity": 0.0, "normalized_degradation": 0.0, "status": "ROBUST", "metric_stressed": 0.8},
        {"scenario_category": "missingness", "intensity": 0.1, "normalized_degradation": 10.0, "status": "SLIGHT_DEGRADATION", "metric_stressed": 0.72},
        {"scenario_category": "missingness", "intensity": 0.2, "normalized_degradation": 20.0, "status": "MODERATE_DEGRADATION", "metric_stressed": 0.64},
        # Scenario 2: Noise (baseline 0, 0.5 has 40% deg -> worst case)
        {"scenario_category": "noise", "intensity": 0.0, "normalized_degradation": 0.0, "status": "ROBUST", "metric_stressed": 0.8},
        {"scenario_category": "noise", "intensity": 0.5, "normalized_degradation": 40.0, "status": "HIGH_DEGRADATION", "metric_stressed": 0.48},
        # Scenario 3: NOT_APPLICABLE
        {"scenario_category": "class_imbalance", "intensity": 1.0, "normalized_degradation": 0.0, "status": "NOT_APPLICABLE"}
    ]
    scored = RobustnessScorer.score_benchmark(results, baseline_metric_val=0.8)
    assert scored["robustness_score"] > 0
    assert scored["worst_case"]["scenario"] == "noise"
    assert scored["worst_case"]["max_degradation_pct"] == 40.0
    assert scored["worst_case"]["status"] == "HIGH_DEGRADATION"
    assert scored["scenario_scores"]["class_imbalance"] is None


# --------------------------------------------------------------------------
# Test 14: End-to-End RobustnessRunner (Multiclass)
# --------------------------------------------------------------------------
def test_robustness_runner_multiclass(sample_classification_df):
    report = RobustnessRunner.run_benchmark(
        df_ref=sample_classification_df,
        task_type="multiclass",
        target_column="readiness_tier",
        model_name="Random Forest",
        scenarios=["missingness", "noise"],
        n_bootstrap=100,
        random_seed=42
    )
    assert report["task_type"] == "multiclass"
    assert report["primary_metric"] == "Macro F1"
    assert "robustness_score" in report
    assert report["robustness_score"] >= 0.0
    assert len(report["robustness_curves"]) == 2
    assert "missingness" in report["robustness_curves"]
    assert "noise" in report["robustness_curves"]
    assert len(report["feature_sensitivities"]) > 0
    assert len(report["recommendations"]) > 0


# --------------------------------------------------------------------------
# Test 15: End-to-End RobustnessRunner (Regression)
# --------------------------------------------------------------------------
def test_robustness_runner_regression(sample_regression_df):
    report = RobustnessRunner.run_benchmark(
        df_ref=sample_regression_df,
        task_type="regression",
        target_column="Quality_Score",
        model_name="Random Forest",
        scenarios=["outliers", "distribution_shift", "class_imbalance"],
        n_bootstrap=100,
        random_seed=42
    )
    assert report["task_type"] == "regression"
    assert report["primary_metric"] == "R2"
    assert report["scenario_scores"]["class_imbalance"] is None  # N/A on regression


# --------------------------------------------------------------------------
# Test 16: SQLite Persistence & Sequential ID Generation
# --------------------------------------------------------------------------
def test_sqlite_persistence(temp_db, sample_classification_df):
    report = RobustnessRunner.run_benchmark(
        df_ref=sample_classification_df,
        task_type="multiclass",
        target_column="readiness_tier",
        scenarios=["missingness"],
        n_bootstrap=50,
        random_seed=42
    )
    report["reference_version_id"] = "DS-0001"
    saved = RobustnessRegistry.save_benchmark(report, db_path=temp_db)
    assert saved["benchmark_id"] == "RB-0001"

    # Second benchmark should generate RB-0002
    report2 = report.copy()
    report2["benchmark_id"] = None
    saved2 = RobustnessRegistry.save_benchmark(report2, db_path=temp_db)
    assert saved2["benchmark_id"] == "RB-0002"

    # Query back
    fetched = RobustnessRegistry.get_benchmark("RB-0001", db_path=temp_db)
    assert fetched is not None
    assert fetched["benchmark_id"] == "RB-0001"
    assert fetched["model_name"] == report["model_name"]

    # Check scenarios table
    scenarios = RobustnessRegistry.get_scenarios_for_benchmark("RB-0001", db_path=temp_db)
    assert len(scenarios) > 0


# --------------------------------------------------------------------------
# Test 17: Provenance Lineage Links Integration
# --------------------------------------------------------------------------
def test_lineage_links_integration(temp_db, sample_classification_df):
    report = RobustnessRunner.run_benchmark(
        df_ref=sample_classification_df,
        task_type="multiclass",
        target_column="readiness_tier",
        scenarios=["missingness"],
        n_bootstrap=50
    )
    report["reference_version_id"] = "DS-0001"
    report["evaluation_version_id"] = "DS-0002"
    report["experiment_id"] = "EXP-0001"

    RobustnessRegistry.save_benchmark(report, db_path=temp_db)

    conn = RobustnessRegistry.get_db_connection(temp_db)
    cursor = conn.cursor()
    cursor.execute("SELECT relationship, source_id, target_id FROM lineage_links WHERE target_type = 'robustness_benchmark'")
    links = cursor.fetchall()
    conn.close()

    rel_map = {row["relationship"]: (row["source_id"], row["target_id"]) for row in links}
    assert "ROBUSTNESS_BENCHMARKED" in rel_map
    assert "ROBUSTNESS_STRESS_TESTED" in rel_map


# --------------------------------------------------------------------------
# Test 18: API Endpoints (POST, GET list, GET single, GET scenarios)
# --------------------------------------------------------------------------
def test_api_robustness_endpoints(temp_db, sample_classification_df):
    # Register dataset version first
    ver = DatasetVersionRegistry.register_version(
        df=sample_classification_df,
        source_filename="test_multiclass.csv",
        db_path=temp_db
    )
    ver_id = ver["version_id"]

    client = TestClient(app)

    # POST /api/monitoring/robustness using file upload
    csv_bytes = sample_classification_df.to_csv(index=False).encode("utf-8")
    resp_post = client.post(
        "/api/monitoring/robustness",
        data={
            "model_name": "Random Forest",
            "task_type": "multiclass",
            "target_column": "readiness_tier",
            "scenarios": '["missingness", "noise"]',
            "bootstrap_iterations": "50"
        },
        files={
            "reference_file": ("test_multiclass.csv", csv_bytes, "text/csv")
        }
    )
    assert resp_post.status_code == 200, resp_post.text
    bench = resp_post.json()
    b_id = bench["benchmark_id"]
    assert b_id.startswith("RB-")
    assert "robustness_score" in bench

    # GET /api/monitoring/robustness
    resp_list = client.get("/api/monitoring/robustness")
    assert resp_list.status_code == 200
    bench_list = resp_list.json()
    assert len(bench_list) >= 1

    # GET /api/monitoring/robustness/{b_id}
    resp_get = client.get(f"/api/monitoring/robustness/{b_id}")
    assert resp_get.status_code == 200
    assert resp_get.json()["benchmark_id"] == b_id

    # GET /api/monitoring/robustness/{b_id}/scenarios
    resp_sc = client.get(f"/api/monitoring/robustness/{b_id}/scenarios")
    assert resp_sc.status_code == 200
    assert len(resp_sc.json()) > 0


# --------------------------------------------------------------------------
# Test 19: API Error Handling (404 and missing inputs)
# --------------------------------------------------------------------------
def test_api_error_handling():
    client = TestClient(app)
    # Missing reference dataset
    resp = client.post("/api/monitoring/robustness", data={})
    assert resp.status_code == 400

    # Non-existent benchmark ID
    resp404 = client.get("/api/monitoring/robustness/RB-9999")
    assert resp404.status_code == 404


# --------------------------------------------------------------------------
# Test 20: Feature Sensitivity Rankings
# --------------------------------------------------------------------------
def test_feature_sensitivity_rankings(sample_classification_df):
    report = RobustnessRunner.run_benchmark(
        df_ref=sample_classification_df,
        task_type="multiclass",
        target_column="readiness_tier",
        scenarios=["missingness"],
        n_bootstrap=50,
        random_seed=42
    )
    sens = report["feature_sensitivities"]
    assert isinstance(sens, list)
    assert len(sens) == 3  # feat_num1, feat_num2, feat_cat
    # Ensure descending sort by degradation
    degs = [f["degradation_pct"] for f in sens]
    assert degs == sorted(degs, reverse=True)


# --------------------------------------------------------------------------
# Test 21: Full Reproducibility (Identical runs yield identical scores)
# --------------------------------------------------------------------------
def test_full_reproducibility(sample_classification_df):
    run1 = RobustnessRunner.run_benchmark(
        df_ref=sample_classification_df,
        task_type="multiclass",
        target_column="readiness_tier",
        scenarios=["missingness", "noise"],
        n_bootstrap=50,
        random_seed=42
    )
    run2 = RobustnessRunner.run_benchmark(
        df_ref=sample_classification_df,
        task_type="multiclass",
        target_column="readiness_tier",
        scenarios=["missingness", "noise"],
        n_bootstrap=50,
        random_seed=42
    )
    assert run1["robustness_score"] == run2["robustness_score"]
    assert run1["worst_case"] == run2["worst_case"]
    assert run1["baseline_metric"] == run2["baseline_metric"]


# --------------------------------------------------------------------------
# Test 22: Mandatory Scientific Caveats Presence
# --------------------------------------------------------------------------
def test_mandatory_scientific_caveats(sample_classification_df):
    report = RobustnessRunner.run_benchmark(
        df_ref=sample_classification_df,
        task_type="multiclass",
        target_column="readiness_tier",
        scenarios=["missingness"],
        n_bootstrap=50
    )
    caveats = report.get("caveats", [])
    assert len(caveats) >= 5
    # Must explicitly state it does not guarantee real-world or production reliability
    caveat_text = " ".join(caveats).lower()
    assert "production reliability" in caveat_text
    assert "simulated perturbations" in caveat_text
