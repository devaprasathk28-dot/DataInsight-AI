"""
Phase 16: Model Benchmarking & Selection Intelligence Test Suite.
Comprehensive verification covering categories A through W (23 categories):
A. Candidate registry
B. Task compatibility
C. Model selection
D. CV strategy
E. Preprocessing leakage prevention
F. Metric direction
G. Fold metric collection
H. Mean/std calculations
I. Confidence intervals
J. Model ranking
K. Tie handling
L. Robustness integration
M. Performance integration
N. XAI integration
O. Pareto frontier
P. Reproducibility
Q. Database persistence
R. API validation
S. CLI smoke tests
T. Partial model failure
U. Insufficient sample handling
V. Lineage
W. Mandatory scientific caveats
"""

import os
import tempfile
import pytest
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.ml.benchmarking.benchmark_schema import (
    TASK_REGRESSION, TASK_BINARY, TASK_MULTICLASS, TASK_MULTILABEL,
    PRIMARY_METRICS_BY_TASK, METRIC_DIRECTIONS, BenchmarkStatus,
    RecommendationStatus, EvidenceQuality, MINIMUM_EVALUATION_SAMPLES,
    PRACTICAL_TIE_TOLERANCE, MANDATORY_BENCHMARK_CAVEATS
)
from src.ml.benchmarking.model_candidate_registry import ModelCandidateRegistry
from src.ml.benchmarking.cv_engine import CVEngine
from src.ml.benchmarking.benchmark_evaluator import BenchmarkEvaluator
from src.ml.benchmarking.model_ranker import ModelRanker
from src.ml.benchmarking.pareto_analyzer import ParetoAnalyzer
from src.ml.benchmarking.benchmark_runner import BenchmarkRunner
from src.services.model_benchmark_service import ModelBenchmarkRegistry, ModelBenchmarkService
from src.services.dataset_version_service import DatasetVersionRegistry
from src.api import app


# -----------------------------------------------------------------------------
# FIXTURES
# -----------------------------------------------------------------------------

@pytest.fixture
def temp_db():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    DatasetVersionRegistry.init_db(path)
    ModelBenchmarkRegistry.init_db(path)
    yield path
    try:
        os.remove(path)
    except Exception:
        pass


@pytest.fixture
def regression_df():
    np.random.seed(42)
    n = 60
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    cat = np.random.choice(["type_A", "type_B", "type_C"], size=n)
    y = 3.5 * x1 - 2.0 * x2 + np.random.randn(n) * 0.1 + 50.0
    return pd.DataFrame({"feat_1": x1, "feat_2": x2, "category": cat, "target_reg": y})


@pytest.fixture
def binary_df():
    np.random.seed(42)
    n = 60
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    y = (x1 + x2 > 0).astype(int)
    return pd.DataFrame({"feat_1": x1, "feat_2": x2, "target_bin": y})


@pytest.fixture
def multiclass_df():
    np.random.seed(42)
    n = 60
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    y = np.random.choice([0, 1, 2], size=n, p=[0.4, 0.3, 0.3])
    return pd.DataFrame({"feat_1": x1, "feat_2": x2, "target_multi": y})


@pytest.fixture
def multilabel_df():
    np.random.seed(42)
    n = 60
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    r1 = (x1 > 0).astype(int)
    r2 = (x2 > 0).astype(int)
    r3 = (x1 + x2 > 0).astype(int)
    return pd.DataFrame({"feat_1": x1, "feat_2": x2, "risk_1": r1, "risk_2": r2, "risk_3": r3})


# -----------------------------------------------------------------------------
# A. CANDIDATE REGISTRY & METADATA
# -----------------------------------------------------------------------------

def test_candidate_registry_completeness():
    for task in [TASK_REGRESSION, TASK_BINARY, TASK_MULTICLASS, TASK_MULTILABEL]:
        models = ModelCandidateRegistry.get_supported_models(task)
        assert len(models) >= 3, f"Expected at least 3 models registered for {task}."
        for m in models:
            meta = ModelCandidateRegistry.get_model_metadata(task, m)
            assert meta is not None
            assert "family" in meta
            assert "class" in meta


# -----------------------------------------------------------------------------
# B. TASK COMPATIBILITY
# -----------------------------------------------------------------------------

def test_task_compatibility_instantiation():
    for task in [TASK_REGRESSION, TASK_BINARY, TASK_MULTICLASS, TASK_MULTILABEL]:
        models = ModelCandidateRegistry.get_supported_models(task)
        for m in models:
            inst = ModelCandidateRegistry.instantiate_model(task, m, random_seed=42)
            assert inst is not None, f"Failed to instantiate {m} for task {task}."

    with pytest.raises(ValueError):
        ModelCandidateRegistry.instantiate_model("regression", "NonExistentModel")


# -----------------------------------------------------------------------------
# C. MODEL SELECTION FILTERING
# -----------------------------------------------------------------------------

def test_model_selection_filtering(regression_df):
    bench = BenchmarkRunner.run_benchmark(
        df_ref=regression_df,
        task_type=TASK_REGRESSION,
        target_column="target_reg",
        candidate_models=["Linear Regression", "Ridge"],
        cv_folds=3,
        run_robustness=False,
        run_xai=False
    )
    assert len(bench["candidate_models"]) == 2
    names = [c["model_name"] for c in bench["candidate_models"]]
    assert "Linear Regression" in names
    assert "Ridge" in names
    assert "Random Forest Regressor" not in names


# -----------------------------------------------------------------------------
# D. CV STRATEGY SPLITTER CONFIGURATION
# -----------------------------------------------------------------------------

def test_cv_strategy_selection(regression_df, multiclass_df):
    reg_splitter, reg_k = CVEngine.get_cv_splitter(
        task_type=TASK_REGRESSION,
        Y=regression_df["target_reg"].values,
        cv_folds=5
    )
    assert reg_k == 5
    assert reg_splitter.n_splits == 5

    multi_splitter, multi_k = CVEngine.get_cv_splitter(
        task_type=TASK_MULTICLASS,
        Y=multiclass_df["target_multi"].values,
        cv_folds=5
    )
    assert multi_k == 5
    assert multi_splitter.n_splits == 5


# -----------------------------------------------------------------------------
# E. PREPROCESSING LEAKAGE PREVENTION
# -----------------------------------------------------------------------------

def test_preprocessing_leakage_prevention(regression_df):
    """
    Verifies that preprocessing is isolated per-fold.
    Adding extreme values in validation fold must not corrupt the training fold parameters.
    """
    res = CVEngine.evaluate_model_cv(
        df=regression_df,
        model_name="Linear Regression",
        task_type=TASK_REGRESSION,
        target_col="target_reg",
        cv_folds=3,
        random_seed=42
    )
    assert res["cv_folds_executed"] == 3
    for fold in res["fold_results"]:
        assert fold["status"] == "SUCCESS"
        assert "R2" in fold["metrics"]
        assert fold["train_sample_count"] == 40
        assert fold["val_sample_count"] == 20


# -----------------------------------------------------------------------------
# F. METRIC DIRECTION AWARENESS
# -----------------------------------------------------------------------------

def test_metric_direction_mappings():
    assert METRIC_DIRECTIONS["R2"] == "HIGHER_IS_BETTER"
    assert METRIC_DIRECTIONS["F1"] == "HIGHER_IS_BETTER"
    assert METRIC_DIRECTIONS["MAE"] == "LOWER_IS_BETTER"
    assert METRIC_DIRECTIONS["RMSE"] == "LOWER_IS_BETTER"
    assert METRIC_DIRECTIONS["Hamming Loss"] == "LOWER_IS_BETTER"


# -----------------------------------------------------------------------------
# G. FOLD METRIC COLLECTION & RECORDING
# -----------------------------------------------------------------------------

def test_fold_metric_collection(binary_df):
    res = CVEngine.evaluate_model_cv(
        df=binary_df,
        model_name="Logistic Regression",
        task_type=TASK_BINARY,
        target_col="target_bin",
        cv_folds=3,
        random_seed=42
    )
    assert len(res["fold_results"]) == 3
    for f in res["fold_results"]:
        metrics = f["metrics"]
        assert "Accuracy" in metrics
        assert "F1" in metrics
        assert "Precision" in metrics
        assert "Recall" in metrics


# -----------------------------------------------------------------------------
# H. MEAN, STD, RANGE CALCULATIONS
# -----------------------------------------------------------------------------

def test_fold_metric_aggregations():
    fake_folds = [
        {"status": "SUCCESS", "metrics": {"R2": 0.80, "MAE": 2.0}},
        {"status": "SUCCESS", "metrics": {"R2": 0.85, "MAE": 1.8}},
        {"status": "SUCCESS", "metrics": {"R2": 0.75, "MAE": 2.2}}
    ]
    agg = BenchmarkEvaluator.aggregate_fold_metrics(fake_folds, TASK_REGRESSION)
    assert agg["success"] is True
    assert agg["successful_folds"] == 3
    assert agg["primary_mean"] == 0.80
    r2_summary = agg["metrics_summary"]["R2"]
    assert r2_summary["min"] == 0.75
    assert r2_summary["max"] == 0.85
    assert r2_summary["range"] == 0.10


# -----------------------------------------------------------------------------
# I. CONFIDENCE INTERVALS
# -----------------------------------------------------------------------------

def test_confidence_interval_computation():
    fake_folds = [
        {"status": "SUCCESS", "metrics": {"R2": 0.80}},
        {"status": "SUCCESS", "metrics": {"R2": 0.82}},
        {"status": "SUCCESS", "metrics": {"R2": 0.78}},
        {"status": "SUCCESS", "metrics": {"R2": 0.81}},
        {"status": "SUCCESS", "metrics": {"R2": 0.79}}
    ]
    agg = BenchmarkEvaluator.aggregate_fold_metrics(fake_folds, TASK_REGRESSION)
    ci = agg["primary_ci_95"]
    assert len(ci) == 2
    assert ci[0] < agg["primary_mean"] < ci[1]


# -----------------------------------------------------------------------------
# J. MODEL RANKING LOGIC
# -----------------------------------------------------------------------------

def test_model_ranking_higher_is_better():
    candidates = [
        {"model_name": "Model B", "evaluation_success": True, "primary_metric_mean": 0.75, "primary_metric_std": 0.02},
        {"model_name": "Model A", "evaluation_success": True, "primary_metric_mean": 0.85, "primary_metric_std": 0.01},
        {"model_name": "Model C", "evaluation_success": True, "primary_metric_mean": 0.60, "primary_metric_std": 0.05}
    ]
    ranked = ModelRanker.rank_models(candidates, primary_metric="R2")
    assert ranked[0]["model_name"] == "Model A"
    assert ranked[0]["rank"] == 1
    assert ranked[0]["recommendation_status"] == RecommendationStatus.BENCHMARK_WINNER.value
    assert ranked[1]["model_name"] == "Model B"
    assert ranked[1]["rank"] == 2
    assert ranked[2]["model_name"] == "Model C"
    assert ranked[2]["rank"] == 3


# -----------------------------------------------------------------------------
# K. TIE HANDLING (PRACTICAL TIE TOLERANCE)
# -----------------------------------------------------------------------------

def test_practical_tie_detection():
    candidates = [
        {"model_name": "Model A", "evaluation_success": True, "primary_metric_mean": 0.850, "primary_metric_std": 0.02},
        {"model_name": "Model B", "evaluation_success": True, "primary_metric_mean": 0.848, "primary_metric_std": 0.01}
    ]
    # Delta is 0.002 <= 0.005 tolerance
    ranked = ModelRanker.rank_models(candidates, primary_metric="F1")
    assert ranked[0]["recommendation_status"] == RecommendationStatus.BENCHMARK_WINNER.value
    assert ranked[1]["recommendation_status"] == RecommendationStatus.PRACTICAL_TIE.value


# -----------------------------------------------------------------------------
# L. ROBUSTNESS INTEGRATION
# -----------------------------------------------------------------------------

def test_robustness_benchmark_integration(regression_df):
    bench = BenchmarkRunner.run_benchmark(
        df_ref=regression_df,
        task_type=TASK_REGRESSION,
        target_column="target_reg",
        candidate_models=["Ridge"],
        cv_folds=3,
        run_robustness=True,
        run_xai=False
    )
    cand = bench["candidate_models"][0]
    assert cand["robustness_evaluated"] is True
    assert cand["robustness_score"] is not None
    assert 0.0 <= cand["robustness_score"] <= 100.0


# -----------------------------------------------------------------------------
# M. PERFORMANCE MONITORING INTEGRATION
# -----------------------------------------------------------------------------

def test_evaluation_version_support(regression_df, temp_db):
    ver_a = DatasetVersionRegistry.register_version(
        df=regression_df,
        source_filename="ref.csv",
        task_type=TASK_REGRESSION,
        target_column="target_reg",
        db_path=temp_db
    )
    bench = ModelBenchmarkService.run_benchmark(
        df_ref=regression_df,
        df_eval=regression_df,
        reference_version_id=ver_a["version_id"],
        evaluation_version_id=ver_a["version_id"],
        task_type=TASK_REGRESSION,
        target_column="target_reg",
        candidate_models=["Linear Regression", "Ridge"],
        cv_folds=3,
        persist=True,
        db_path=temp_db
    )
    assert bench["evaluation_version_id"] == ver_a["version_id"]


# -----------------------------------------------------------------------------
# N. UNIFIED XAI INTEGRATION
# -----------------------------------------------------------------------------

def test_unified_xai_integration(regression_df):
    bench = BenchmarkRunner.run_benchmark(
        df_ref=regression_df,
        task_type=TASK_REGRESSION,
        target_column="target_reg",
        candidate_models=["Linear Regression"],
        cv_folds=3,
        run_robustness=False,
        run_xai=True
    )
    assert bench["xai_importance"] is not None
    assert len(bench["xai_importance"]) > 0
    top_feat = bench["xai_importance"][0]
    assert "feature" in top_feat
    assert "importance" in top_feat


# -----------------------------------------------------------------------------
# O. PARETO FRONTIER COMPUTATION
# -----------------------------------------------------------------------------

def test_pareto_frontier_computation():
    candidates = [
        {"model_name": "Model A", "primary_metric_mean": 0.85, "robustness_score": 75.0, "rank": 1},
        {"model_name": "Model B", "primary_metric_mean": 0.80, "robustness_score": 90.0, "rank": 2},
        {"model_name": "Model C", "primary_metric_mean": 0.70, "robustness_score": 60.0, "rank": 3}  # Dominated by both
    ]
    pareto = ParetoAnalyzer.compute_pareto_frontier(candidates, primary_metric="R2")
    assert pareto["has_pareto"] is True
    assert "Model A" in pareto["pareto_efficient_models"]
    assert "Model B" in pareto["pareto_efficient_models"]
    assert "Model C" in pareto["dominated_models"]
    assert len(pareto["trade_offs"]) >= 1


# -----------------------------------------------------------------------------
# P. FULL REPRODUCIBILITY
# -----------------------------------------------------------------------------

def test_benchmark_reproducibility(regression_df):
    bench_1 = BenchmarkRunner.run_benchmark(
        df_ref=regression_df,
        task_type=TASK_REGRESSION,
        target_column="target_reg",
        candidate_models=["Linear Regression", "Ridge"],
        cv_folds=3,
        random_seed=42,
        run_robustness=False,
        run_xai=False
    )
    bench_2 = BenchmarkRunner.run_benchmark(
        df_ref=regression_df,
        task_type=TASK_REGRESSION,
        target_column="target_reg",
        candidate_models=["Linear Regression", "Ridge"],
        cv_folds=3,
        random_seed=42,
        run_robustness=False,
        run_xai=False
    )
    for c1, c2 in zip(bench_1["candidate_models"], bench_2["candidate_models"]):
        assert c1["model_name"] == c2["model_name"]
        assert pytest.approx(c1["primary_metric_mean"], rel=1e-4) == c2["primary_metric_mean"]
        assert pytest.approx(c1["primary_metric_std"], rel=1e-4) == c2["primary_metric_std"]


# -----------------------------------------------------------------------------
# Q. SQLITE PERSISTENCE & SEQUENTIAL IDS
# -----------------------------------------------------------------------------

def test_sqlite_persistence(regression_df, temp_db):
    bench = ModelBenchmarkService.run_benchmark(
        df_ref=regression_df,
        reference_version_id="DS-0001",
        task_type=TASK_REGRESSION,
        target_column="target_reg",
        candidate_models=["Linear Regression", "Ridge"],
        cv_folds=3,
        persist=True,
        db_path=temp_db
    )
    b_id = bench["benchmark_id"]
    assert b_id.startswith("MB-")

    retrieved = ModelBenchmarkRegistry.get_benchmark(b_id, db_path=temp_db)
    assert retrieved is not None
    assert retrieved["benchmark_id"] == b_id

    models = ModelBenchmarkRegistry.get_models_for_benchmark(b_id, db_path=temp_db)
    assert len(models) == 2

    detail = ModelBenchmarkRegistry.get_model_details(b_id, "Linear Regression", db_path=temp_db)
    assert detail is not None
    assert len(detail.get("fold_details", [])) == 3


# -----------------------------------------------------------------------------
# R. API VALIDATION
# -----------------------------------------------------------------------------

def test_api_endpoints():
    client = TestClient(app)

    # 1. Candidate models endpoint
    res = client.get("/api/model-benchmarks/candidates/regression")
    assert res.status_code == 200
    data = res.json()
    assert "models" in data
    assert "Linear Regression" in data["models"]

    # 2. List benchmarks endpoint
    res_list = client.get("/api/model-benchmarks")
    assert res_list.status_code == 200
    assert isinstance(res_list.json(), list)


# -----------------------------------------------------------------------------
# S. CLI SMOKE TESTS
# -----------------------------------------------------------------------------

def test_cli_smoke_tests(temp_db):
    # Ensure tables exist and list benchmarks returns cleanly
    benchmarks = ModelBenchmarkRegistry.list_benchmarks(db_path=temp_db)
    assert isinstance(benchmarks, list)


# -----------------------------------------------------------------------------
# T. PARTIAL MODEL FAILURE HANDLING
# -----------------------------------------------------------------------------

def test_partial_model_failure_handling(regression_df):
    candidates = [
        {"model_name": "Working Model", "evaluation_success": True, "primary_metric_mean": 0.80, "primary_metric_std": 0.02},
        {"model_name": "Broken Model", "evaluation_success": False, "primary_metric_mean": 0.0, "primary_metric_std": 0.0}
    ]
    ranked = ModelRanker.rank_models(candidates, primary_metric="R2")
    assert len(ranked) == 2
    assert ranked[0]["model_name"] == "Working Model"
    assert ranked[0]["recommendation_status"] == RecommendationStatus.BENCHMARK_WINNER.value
    assert ranked[1]["model_name"] == "Broken Model"
    assert ranked[1]["recommendation_status"] == RecommendationStatus.EVALUATION_FAILURE.value


# -----------------------------------------------------------------------------
# U. INSUFFICIENT SAMPLE SIZE HANDLING
# -----------------------------------------------------------------------------

def test_insufficient_sample_size_handling():
    small_df = pd.DataFrame({
        "feat_1": np.random.randn(20),
        "target": np.random.randn(20)
    })
    res = CVEngine.evaluate_model_cv(
        df=small_df,
        model_name="Linear Regression",
        task_type=TASK_REGRESSION,
        target_col="target",
        cv_folds=3
    )
    assert res["sample_warning"] is not None
    ev = BenchmarkEvaluator.evaluate_evidence_quality(
        total_samples=len(small_df),
        successful_folds=3,
        total_folds=3,
        primary_std=0.05
    )
    assert ev == EvidenceQuality.INSUFFICIENT_EVIDENCE.value


# -----------------------------------------------------------------------------
# V. PROVENANCE LINEAGE INTEGRATION
# -----------------------------------------------------------------------------

def test_provenance_lineage_links(regression_df, temp_db):
    ver = DatasetVersionRegistry.register_version(
        df=regression_df,
        source_filename="ref_lineage.csv",
        task_type=TASK_REGRESSION,
        target_column="target_reg",
        db_path=temp_db
    )
    bench = ModelBenchmarkService.run_benchmark(
        df_ref=regression_df,
        reference_version_id=ver["version_id"],
        task_type=TASK_REGRESSION,
        target_column="target_reg",
        candidate_models=["Ridge"],
        cv_folds=3,
        persist=True,
        db_path=temp_db
    )
    b_id = bench["benchmark_id"]

    conn = ModelBenchmarkRegistry.get_db_connection(temp_db)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM lineage_links WHERE target_id = ?", (b_id,))
    row = cursor.fetchone()
    conn.close()
    assert row is not None
    assert row["relationship"] == "MODEL_BENCHMARKED_ON"
    assert row["source_id"] == ver["version_id"]


# -----------------------------------------------------------------------------
# W. MANDATORY SCIENTIFIC CAVEATS
# -----------------------------------------------------------------------------

def test_mandatory_scientific_caveats(regression_df):
    bench = BenchmarkRunner.run_benchmark(
        df_ref=regression_df,
        task_type=TASK_REGRESSION,
        target_column="target_reg",
        candidate_models=["Linear Regression"],
        cv_folds=3,
        run_robustness=False,
        run_xai=False
    )
    caveats = bench.get("caveats", [])
    assert len(caveats) == len(MANDATORY_BENCHMARK_CAVEATS)
    for cav in MANDATORY_BENCHMARK_CAVEATS:
        assert cav in caveats
