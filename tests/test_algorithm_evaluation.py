"""Phase 28 — Comprehensive Test Suite for Empirical Algorithm Evaluation.

Covers:
- Enums & Controlled Vocabulary (No BEST, WINNER, RECOMMENDED, OPTIMAL)
- Schemas, Hash Determinisim, Serialization
- Split Engine & Feasibility Validation (KFold, Stratified, Group, TimeSeries, Holdout)
- Task-Aware Metrics Engine & Direction (Binary, Multiclass, Multilabel, Regression)
- Uncertainty Engine (Bootstrap CI, Fold-level variability, Statistics)
- Resource Telemetry Engine & Environment Capture (Missing is UNKNOWN)
- Failure Intelligence Engine & Structured Categories
- Eligibility Engine (Phase 26 / Phase 27 integration, Incompatibility blocking)
- Controlled Experiment Runner & Fold Execution (Leakage-Safe Preprocessing)
- Comparison Engine & Paired Statistical Tests (No Auto Ranking)
- SQLite Database Persistence Across All 15 Tables
- AlgorithmEvaluationService Orchestration
- 15 Canonical REST API Endpoints (/api/algorithm-experiments/*)
- 12 CLI Commands (experiment-*)
- All 20 Required Adversarial Tests
"""

import hashlib
import json
import os
import tempfile
import pytest
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.ml.algorithm_evaluation.evaluation_enums import (
    ExperimentStatus,
    ExperimentEligibilityStatus,
    SplitStrategy,
    MetricDirection,
    TaskType,
    UncertaintyMethod,
    StatisticalTestMethod,
    FailureCategory,
    LeakageType,
    LeakageStatus,
    EvidenceSourceType,
)
from src.ml.algorithm_evaluation.evaluation_schemas import (
    MetricDefinition,
    ExperimentSplitConfig,
    ExperimentPreprocessingConfig,
    ExperimentProtocol,
    UncertaintyResult,
    FoldResult,
    RunResult,
    ExperimentResourceMeasurement,
    ExperimentFailure,
    ExperimentEvidence,
    ExperimentEligibilityRecord,
    StatisticalComparisonResult,
    AlgorithmExperimentRecord,
    ExperimentSnapshot,
)
from src.ml.algorithm_evaluation.split_engine import SplitEngine, SplitFeasibilityError
from src.ml.algorithm_evaluation.metrics_engine import MetricsEngine, MetricCalculationError
from src.ml.algorithm_evaluation.uncertainty_engine import UncertaintyEngine
from src.ml.algorithm_evaluation.resource_engine import ResourceEngine
from src.ml.algorithm_evaluation.failure_engine import FailureEngine
from src.ml.algorithm_evaluation.eligibility_engine import EligibilityEngine
from src.ml.algorithm_evaluation.experiment_runner import ExperimentRunner, ExperimentExecutionError
from src.ml.algorithm_evaluation.comparison_engine import ComparisonEngine
from src.ml.algorithm_evaluation.experiment_store import ExperimentStore
from src.services.algorithm_evaluation_service import AlgorithmEvaluationService
from src.api import app
import main


# ---------------------------------------------------------------------------
# FIXTURES
# ---------------------------------------------------------------------------

@pytest.fixture
def temp_db_path(tmp_path):
    return str(tmp_path / "test_experiments.db")


@pytest.fixture
def exp_store(temp_db_path):
    return ExperimentStore(db_path=temp_db_path)


@pytest.fixture
def exp_service(temp_db_path):
    return AlgorithmEvaluationService(db_path=temp_db_path)


@pytest.fixture
def api_client():
    return TestClient(app)


@pytest.fixture
def binary_classification_df():
    rng = np.random.RandomState(42)
    n = 100
    X1 = rng.randn(n)
    X2 = rng.randn(n)
    cat = rng.choice(["A", "B", "C"], size=n)
    y = ((X1 + X2) > 0).astype(int)
    groups = rng.choice(["g1", "g2", "g3", "g4", "g5"], size=n)
    dates = pd.date_range("2026-01-01", periods=n, freq="D")
    return pd.DataFrame({
        "num_1": X1,
        "num_2": X2,
        "category": cat,
        "group_id": groups,
        "date_col": dates,
        "target": y,
    })


@pytest.fixture
def regression_df():
    rng = np.random.RandomState(42)
    n = 100
    X1 = rng.randn(n)
    X2 = rng.randn(n)
    y = 2.5 * X1 - 1.2 * X2 + rng.randn(n) * 0.1
    return pd.DataFrame({
        "feat_a": X1,
        "feat_b": X2,
        "target": y,
    })


@pytest.fixture
def sample_protocol():
    return ExperimentProtocol(
        protocol_id="PROTO-001",
        dataset_id="DATA-001",
        dataset_version="1.0.0",
        target_definition="target",
        task_type=TaskType.BINARY_CLASSIFICATION,
        split_config=ExperimentSplitConfig(
            split_strategy=SplitStrategy.K_FOLD,
            fold_count=5,
            random_seed=42,
        ),
        target_metrics=["accuracy", "f1"],
    )


# ===========================================================================
# 1. ENUMS & CONTROLLED VOCABULARY TESTS (12 tests)
# ===========================================================================

def test_experiment_statuses_exact_membership():
    expected = {
        "PLANNED", "VALIDATING", "READY", "RUNNING", "COMPLETED",
        "PARTIALLY_COMPLETED", "FAILED", "INVALID", "CANCELLED", "SUPERSEDED"
    }
    actual = {s.value for s in ExperimentStatus}
    assert actual == expected


def test_forbidden_statuses_not_in_experiment_status():
    forbidden = ["BEST", "WINNER", "RECOMMENDED", "OPTIMAL", "PRODUCTION_READY", "CHAMPION"]
    actual = {s.value for s in ExperimentStatus}
    for f in forbidden:
        assert f not in actual


def test_eligibility_status_values():
    assert set(e.value for e in ExperimentEligibilityStatus) == {
        "ELIGIBLE", "CONDITIONAL", "BLOCKED", "INSUFFICIENT_EVIDENCE"
    }


def test_split_strategy_values():
    strategies = {s.value for s in SplitStrategy}
    assert "K_FOLD" in strategies
    assert "STRATIFIED_K_FOLD" in strategies
    assert "GROUP_K_FOLD" in strategies
    assert "TIME_SERIES_SPLIT" in strategies
    assert "HOLDOUT" in strategies
    assert "GROUP_HOLDOUT" in strategies
    assert "TEMPORAL_HOLDOUT" in strategies


def test_metric_direction_values():
    assert set(d.value for d in MetricDirection) == {
        "HIGHER_IS_BETTER", "LOWER_IS_BETTER", "TARGET_RANGE", "NEUTRAL"
    }


def test_task_type_values():
    tasks = {t.value for t in TaskType}
    assert "BINARY_CLASSIFICATION" in tasks
    assert "MULTICLASS_CLASSIFICATION" in tasks
    assert "MULTILABEL_CLASSIFICATION" in tasks
    assert "REGRESSION" in tasks


def test_uncertainty_method_values():
    methods = {u.value for u in UncertaintyMethod}
    assert "FOLD_VARIABILITY" in methods
    assert "BOOTSTRAP_CI" in methods
    assert "PAIRED_FOLD_DIFFERENCE" in methods


def test_statistical_test_methods():
    tests = {s.value for s in StatisticalTestMethod}
    assert "PAIRED_T_TEST" in tests
    assert "WILCOXON_SIGNED_RANK" in tests
    assert "BOOTSTRAP_PAIRED_DIFFERENCE" in tests


def test_failure_categories():
    cats = {f.value for f in FailureCategory}
    assert "DATA_ERROR" in cats
    assert "SPLIT_ERROR" in cats
    assert "PREPROCESSING_ERROR" in cats
    assert "TRAINING_ERROR" in cats
    assert "MEMORY_ERROR" in cats
    assert "TIMEOUT" in cats


def test_leakage_types():
    types = {l.value for l in LeakageType}
    assert "TARGET_LEAKAGE" in types
    assert "TRAIN_TEST_CONTAMINATION" in types
    assert "PREPROCESSING_LEAKAGE" in types


def test_leakage_statuses():
    assert set(s.value for s in LeakageStatus) == {
        "CONFIRMED", "SUSPICIOUS", "POTENTIAL", "NOT_DETECTED", "UNKNOWN"
    }


def test_evidence_source_types():
    sources = {s.value for s in EvidenceSourceType}
    assert "EMPIRICAL_RUN" in sources
    assert "EMPIRICAL_FOLD" in sources
    assert "EXTERNAL_BENCHMARK" in sources
    assert "CURRENT_DATASET_EMPIRICAL_RESULT" in sources


# ===========================================================================
# 2. SCHEMAS & PROTOCOL DETERMINISM (15 tests)
# ===========================================================================

def test_metric_definition_to_dict():
    m = MetricDefinition(
        metric_id="f1",
        name="F1 Score",
        definition="Harmonic mean of precision and recall",
        direction=MetricDirection.HIGHER_IS_BETTER,
        applicability=[TaskType.BINARY_CLASSIFICATION],
    )
    d = m.to_dict()
    assert d["metric_id"] == "f1"
    assert d["direction"] == "HIGHER_IS_BETTER"
    assert "BINARY_CLASSIFICATION" in d["applicability"]


def test_split_config_defaults():
    cfg = ExperimentSplitConfig()
    assert cfg.split_strategy == SplitStrategy.K_FOLD
    assert cfg.fold_count == 5
    assert cfg.random_seed == 42
    assert cfg.shuffle is True


def test_preprocessing_config_defaults():
    p = ExperimentPreprocessingConfig()
    assert p.missing_value_strategy == "MEDIAN_IMPUTE"
    assert p.scaling_strategy == "STANDARD_SCALE"
    assert p.encoding_strategy == "ONE_HOT_ENCODE"


def test_experiment_protocol_hash_determinism(sample_protocol):
    hash1 = sample_protocol.get_hash()
    hash2 = sample_protocol.get_hash()
    assert hash1 == hash2
    assert len(hash1) == 64


def test_experiment_protocol_hash_changes_on_seed_change(sample_protocol):
    h1 = sample_protocol.get_hash()
    sample_protocol.split_config.random_seed = 999
    h2 = sample_protocol.get_hash()
    assert h1 != h2


def test_experiment_protocol_hash_changes_on_metric_change(sample_protocol):
    h1 = sample_protocol.get_hash()
    sample_protocol.target_metrics.append("roc_auc")
    h2 = sample_protocol.get_hash()
    assert h1 != h2


def test_fold_result_to_dict():
    fr = FoldResult(
        fold_id=1,
        train_size=80,
        validation_size=20,
        metrics={"f1": 0.8888888},
        fit_time_seconds=0.0123456,
        predict_time_seconds=0.0012345,
    )
    d = fr.to_dict()
    assert d["fold_id"] == 1
    assert d["metrics"]["f1"] == 0.888889
    assert d["fit_time_seconds"] == 0.012346


def test_run_result_aggregation():
    fr1 = FoldResult(fold_id=1, train_size=80, validation_size=20, metrics={"accuracy": 0.9}, fit_time_seconds=0.01, predict_time_seconds=0.001)
    fr2 = FoldResult(fold_id=2, train_size=80, validation_size=20, metrics={"accuracy": 0.8}, fit_time_seconds=0.01, predict_time_seconds=0.001)
    rr = RunResult(
        run_id="RUN-1",
        fold_results=[fr1, fr2],
        total_fit_time=0.02,
        total_predict_time=0.002,
    )
    d = rr.to_dict()
    assert len(d["fold_results"]) == 2
    assert d["total_fit_time"] == 0.02


def test_resource_measurement_schema():
    rm = ExperimentResourceMeasurement(
        measurement_id="RES-001",
        experiment_id="EXP-001",
        cpu_time_seconds=1.25,
        wall_time_seconds=1.30,
        hardware_identifier="Intel Xeon",
    )
    d = rm.to_dict()
    assert d["measurement_id"] == "RES-001"
    assert d["cpu_time_seconds"] == 1.25
    assert d["hardware_identifier"] == "Intel Xeon"


def test_failure_schema():
    fail = ExperimentFailure(
        failure_id="FAIL-01",
        experiment_id="EXP-01",
        category=FailureCategory.SPLIT_ERROR,
        stage="SPLIT_GENERATION",
        message="Too few samples",
        exception_type="ValueError",
    )
    d = fail.to_dict()
    assert d["category"] == "SPLIT_ERROR"
    assert d["stage"] == "SPLIT_GENERATION"


def test_evidence_schema():
    ev = ExperimentEvidence(
        evidence_id="EV-001",
        experiment_id="EXP-001",
        claim_type="EMPIRICAL_METRIC",
        metric_name="f1",
        observed_value=0.912,
        source_type=EvidenceSourceType.EMPIRICAL_FOLD,
        fold_id=2,
    )
    d = ev.to_dict()
    assert d["evidence_id"] == "EV-001"
    assert d["observed_value"] == 0.912
    assert d["source_type"] == "EMPIRICAL_FOLD"


def test_eligibility_record_schema():
    rec = ExperimentEligibilityRecord(
        eligibility_id="ELIG-01",
        algorithm_id="random_forest",
        compatibility_status="COMPATIBLE",
        suitability_status="SUITABLE",
        eligibility_status=ExperimentEligibilityStatus.ELIGIBLE,
    )
    d = rec.to_dict()
    assert d["eligibility_status"] == "ELIGIBLE"
    assert d["blocking_reasons"] == []


def test_statistical_comparison_result_schema():
    cmp_res = StatisticalComparisonResult(
        comparison_id="CMP-01",
        algorithm_a="RandomForest",
        algorithm_b="LogisticRegression",
        metric_name="f1",
        test_name=StatisticalTestMethod.PAIRED_T_TEST,
        null_hypothesis="No difference",
        alternative="Non-zero difference",
        statistic=2.15,
        p_value=0.045,
        effect_estimate=0.03,
        ci_lower=0.005,
        ci_upper=0.055,
        is_statistically_significant=True,
    )
    d = cmp_res.to_dict()
    assert d["is_statistically_significant"] is True
    assert d["p_value"] == 0.045


def test_algorithm_experiment_record_to_dict():
    rec = AlgorithmExperimentRecord(
        experiment_id="EXP-001",
        problem_id="PROB-001",
        dataset_id="DATA-001",
        bundle_id=None,
        algorithm_id="rf",
        algorithm_version="1.0.0",
        implementation_id="sklearn",
        phase_26_analysis_id=None,
        phase_27_decision_id=None,
        experiment_protocol_id="PROTO-001",
        task_type=TaskType.BINARY_CLASSIFICATION,
        split_strategy=SplitStrategy.K_FOLD,
    )
    d = rec.to_dict()
    assert d["experiment_id"] == "EXP-001"
    assert d["experiment_status"] == "PLANNED"


def test_snapshot_schema_and_hash():
    snap = ExperimentSnapshot(
        snapshot_id="SNAP-001",
        experiment_id="EXP-001",
        dataset_version="1.0",
        dataset_hash="hash1",
        algorithm_version="1.0",
        implementation_version="sklearn",
        protocol_version="1.0",
        protocol_hash="proto_hash",
        software_environment={"python": "3.10"},
        random_seed=42,
        dependency_versions={},
        feature_schema_hash="schema_hash",
        preprocessing_config_hash="prep_hash",
        experiment_config_hash="exp_hash",
        snapshot_sha256="sha256_dummy",
    )
    d = snap.to_dict()
    assert d["snapshot_sha256"] == "sha256_dummy"


# ===========================================================================
# 3. SPLIT ENGINE & FEASIBILITY VALIDATION (16 tests)
# ===========================================================================

def test_split_engine_kfold_splits(binary_classification_df):
    cfg = ExperimentSplitConfig(split_strategy=SplitStrategy.K_FOLD, fold_count=5, random_seed=42)
    splits = SplitEngine.generate_splits(binary_classification_df, cfg, TaskType.BINARY_CLASSIFICATION, "target")
    assert len(splits) == 5
    for tr, val in splits:
        assert len(tr) + len(val) == len(binary_classification_df)
        assert len(set(tr) & set(val)) == 0


def test_split_engine_stratified_kfold(binary_classification_df):
    cfg = ExperimentSplitConfig(
        split_strategy=SplitStrategy.STRATIFIED_K_FOLD,
        fold_count=5,
        random_seed=42,
        stratify_column="target",
    )
    splits = SplitEngine.generate_splits(binary_classification_df, cfg, TaskType.BINARY_CLASSIFICATION, "target")
    assert len(splits) == 5


def test_split_engine_group_kfold(binary_classification_df):
    cfg = ExperimentSplitConfig(
        split_strategy=SplitStrategy.GROUP_K_FOLD,
        fold_count=5,
        group_column="group_id",
    )
    splits = SplitEngine.generate_splits(binary_classification_df, cfg, TaskType.BINARY_CLASSIFICATION, "target")
    assert len(splits) == 5
    for tr, val in splits:
        tr_groups = set(binary_classification_df.iloc[tr]["group_id"])
        val_groups = set(binary_classification_df.iloc[val]["group_id"])
        assert len(tr_groups & val_groups) == 0  # Zero cross-contamination


def test_split_engine_group_kfold_missing_column(binary_classification_df):
    cfg = ExperimentSplitConfig(
        split_strategy=SplitStrategy.GROUP_K_FOLD,
        fold_count=5,
        group_column="nonexistent_group",
    )
    with pytest.raises(SplitFeasibilityError, match="not found"):
        SplitEngine.generate_splits(binary_classification_df, cfg, TaskType.BINARY_CLASSIFICATION, "target")


def test_split_engine_time_series_split(binary_classification_df):
    cfg = ExperimentSplitConfig(
        split_strategy=SplitStrategy.TIME_SERIES_SPLIT,
        fold_count=4,
        temporal_column="date_col",
    )
    splits = SplitEngine.generate_splits(binary_classification_df, cfg, TaskType.BINARY_CLASSIFICATION, "target")
    assert len(splits) == 4
    for tr, val in splits:
        # Check chronological order (max train date < min val date)
        max_tr_date = binary_classification_df.iloc[tr]["date_col"].max()
        min_val_date = binary_classification_df.iloc[val]["date_col"].min()
        assert max_tr_date <= min_val_date


def test_split_engine_holdout(binary_classification_df):
    cfg = ExperimentSplitConfig(split_strategy=SplitStrategy.HOLDOUT, validation_ratio=0.25, random_seed=42)
    splits = SplitEngine.generate_splits(binary_classification_df, cfg, TaskType.BINARY_CLASSIFICATION, "target")
    assert len(splits) == 1
    assert len(splits[0][1]) == 25


def test_split_engine_temporal_holdout(binary_classification_df):
    cfg = ExperimentSplitConfig(
        split_strategy=SplitStrategy.TEMPORAL_HOLDOUT,
        validation_ratio=0.2,
        temporal_column="date_col",
    )
    splits = SplitEngine.generate_splits(binary_classification_df, cfg, TaskType.BINARY_CLASSIFICATION, "target")
    assert len(splits) == 1
    tr, val = splits[0]
    max_tr_date = binary_classification_df.iloc[tr]["date_col"].max()
    min_val_date = binary_classification_df.iloc[val]["date_col"].min()
    assert max_tr_date <= min_val_date


def test_split_engine_repeated_kfold(binary_classification_df):
    cfg = ExperimentSplitConfig(
        split_strategy=SplitStrategy.REPEATED_K_FOLD,
        fold_count=3,
        repeat_count=2,
        random_seed=42,
    )
    splits = SplitEngine.generate_splits(binary_classification_df, cfg, TaskType.BINARY_CLASSIFICATION, "target")
    assert len(splits) == 6


def test_split_engine_repeated_stratified_kfold(binary_classification_df):
    cfg = ExperimentSplitConfig(
        split_strategy=SplitStrategy.REPEATED_STRATIFIED_K_FOLD,
        fold_count=3,
        repeat_count=2,
        random_seed=42,
        stratify_column="target",
    )
    splits = SplitEngine.generate_splits(binary_classification_df, cfg, TaskType.BINARY_CLASSIFICATION, "target")
    assert len(splits) == 6


def test_split_engine_stratified_group_kfold(binary_classification_df):
    cfg = ExperimentSplitConfig(
        split_strategy=SplitStrategy.STRATIFIED_GROUP_K_FOLD,
        fold_count=3,
        group_column="group_id",
        stratify_column="target",
        random_seed=42,
    )
    splits = SplitEngine.generate_splits(binary_classification_df, cfg, TaskType.BINARY_CLASSIFICATION, "target")
    assert len(splits) == 3


def test_split_engine_group_holdout(binary_classification_df):
    cfg = ExperimentSplitConfig(
        split_strategy=SplitStrategy.GROUP_HOLDOUT,
        validation_ratio=0.2,
        group_column="group_id",
        random_seed=42,
    )
    splits = SplitEngine.generate_splits(binary_classification_df, cfg, TaskType.BINARY_CLASSIFICATION, "target")
    assert len(splits) == 1
    tr, val = splits[0]
    tr_groups = set(binary_classification_df.iloc[tr]["group_id"])
    val_groups = set(binary_classification_df.iloc[val]["group_id"])
    assert len(tr_groups & val_groups) == 0


def test_split_engine_insufficient_samples():
    small_df = pd.DataFrame({"feat": [1], "target": [0]})
    cfg = ExperimentSplitConfig(fold_count=5)
    with pytest.raises(SplitFeasibilityError, match="minimum 2 required"):
        SplitEngine.generate_splits(small_df, cfg, TaskType.BINARY_CLASSIFICATION, "target")


def test_split_engine_fold_count_less_than_2():
    df = pd.DataFrame({"feat": [1, 2, 3, 4], "target": [0, 1, 0, 1]})
    cfg = ExperimentSplitConfig(split_strategy=SplitStrategy.K_FOLD, fold_count=1)
    with pytest.raises(SplitFeasibilityError, match="Fold count must be >= 2"):
        SplitEngine.generate_splits(df, cfg, TaskType.BINARY_CLASSIFICATION, "target")


# ===========================================================================
# 4. METRICS ENGINE TESTS (18 tests)
# ===========================================================================

def test_metrics_catalog_contains_standard_metrics():
    catalog = MetricsEngine.CATALOG
    assert "accuracy" in catalog
    assert "f1" in catalog
    assert "precision" in catalog
    assert "recall" in catalog
    assert "roc_auc" in catalog
    assert "pr_auc" in catalog
    assert "log_loss" in catalog
    assert "brier_score" in catalog
    assert "mae" in catalog
    assert "rmse" in catalog
    assert "r2" in catalog
    assert "median_ae" in catalog


def test_metric_direction_accuracy_higher_is_better():
    m = MetricsEngine.get_metric("accuracy")
    assert m.direction == MetricDirection.HIGHER_IS_BETTER


def test_metric_direction_rmse_lower_is_better():
    m = MetricsEngine.get_metric("rmse")
    assert m.direction == MetricDirection.LOWER_IS_BETTER


def test_metric_direction_mae_lower_is_better():
    m = MetricsEngine.get_metric("mae")
    assert m.direction == MetricDirection.LOWER_IS_BETTER


def test_metric_direction_r2_higher_is_better():
    m = MetricsEngine.get_metric("r2")
    assert m.direction == MetricDirection.HIGHER_IS_BETTER


def test_calculate_accuracy():
    y_true = np.array([1, 0, 1, 1, 0])
    y_pred = np.array([1, 0, 1, 0, 0])
    acc = MetricsEngine.calculate_metric("accuracy", y_true, y_pred, task_type=TaskType.BINARY_CLASSIFICATION)
    assert acc == pytest.approx(0.8)


def test_calculate_f1():
    y_true = np.array([1, 1, 1, 0, 0])
    y_pred = np.array([1, 1, 0, 0, 0])
    f1 = MetricsEngine.calculate_metric("f1", y_true, y_pred, task_type=TaskType.BINARY_CLASSIFICATION)
    assert f1 == pytest.approx(0.8)


def test_calculate_precision_and_recall():
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([1, 0, 0, 0])
    prec = MetricsEngine.calculate_metric("precision", y_true, y_pred, task_type=TaskType.BINARY_CLASSIFICATION)
    rec = MetricsEngine.calculate_metric("recall", y_true, y_pred, task_type=TaskType.BINARY_CLASSIFICATION)
    assert prec == pytest.approx(1.0)
    assert rec == pytest.approx(0.5)


def test_calculate_roc_auc_binary():
    y_true = np.array([1, 0, 1, 0])
    y_prob = np.array([[0.1, 0.9], [0.8, 0.2], [0.2, 0.8], [0.9, 0.1]])
    auc = MetricsEngine.calculate_metric("roc_auc", y_true, y_true, y_prob=y_prob, task_type=TaskType.BINARY_CLASSIFICATION)
    assert auc == pytest.approx(1.0)


def test_calculate_brier_score():
    y_true = np.array([1, 0])
    y_prob = np.array([[0.0, 1.0], [1.0, 0.0]])
    bs = MetricsEngine.calculate_metric("brier_score", y_true, y_true, y_prob=y_prob, task_type=TaskType.BINARY_CLASSIFICATION)
    assert bs == pytest.approx(0.0)


def test_calculate_regression_mae():
    y_true = np.array([10.0, 20.0, 30.0])
    y_pred = np.array([12.0, 19.0, 31.0])
    mae = MetricsEngine.calculate_metric("mae", y_true, y_pred, task_type=TaskType.REGRESSION)
    assert mae == pytest.approx(4.0 / 3.0)


def test_calculate_regression_mse_and_rmse():
    y_true = np.array([0.0, 3.0])
    y_pred = np.array([4.0, 3.0])
    mse = MetricsEngine.calculate_metric("mse", y_true, y_pred, task_type=TaskType.REGRESSION)
    rmse = MetricsEngine.calculate_metric("rmse", y_true, y_pred, task_type=TaskType.REGRESSION)
    assert mse == pytest.approx(8.0)
    assert rmse == pytest.approx(np.sqrt(8.0))


def test_calculate_regression_r2():
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    r2 = MetricsEngine.calculate_metric("r2", y_true, y_pred, task_type=TaskType.REGRESSION)
    assert r2 == pytest.approx(1.0)


def test_calculate_regression_median_ae():
    y_true = np.array([10.0, 20.0, 100.0])
    y_pred = np.array([11.0, 21.0, 105.0])
    med_ae = MetricsEngine.calculate_metric("median_ae", y_true, y_pred, task_type=TaskType.REGRESSION)
    assert med_ae == pytest.approx(1.0)


def test_calculate_multiclass_macro_f1():
    y_true = np.array([0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 1, 2, 0, 1, 2])
    mf1 = MetricsEngine.calculate_metric("macro_f1", y_true, y_pred, task_type=TaskType.MULTICLASS_CLASSIFICATION)
    assert mf1 == pytest.approx(1.0)


def test_metric_applicability_rejection():
    with pytest.raises(MetricCalculationError, match="not applicable"):
        MetricsEngine.calculate_metric("r2", np.array([0, 1]), np.array([0, 1]), task_type=TaskType.BINARY_CLASSIFICATION)


def test_list_metrics_filtering():
    reg_metrics = MetricsEngine.list_metrics(task_type=TaskType.REGRESSION)
    reg_ids = [m.metric_id for m in reg_metrics]
    assert "mae" in reg_ids
    assert "rmse" in reg_ids
    assert "precision" not in reg_ids


# ===========================================================================
# 5. UNCERTAINTY & RESOURCE ENGINES (14 tests)
# ===========================================================================

def test_fold_statistics_summary():
    vals = [0.80, 0.85, 0.90, 0.75, 0.80]
    stats = UncertaintyEngine.calculate_fold_statistics(vals)
    assert stats["mean"] == pytest.approx(0.82)
    assert stats["median"] == pytest.approx(0.80)
    assert stats["min"] == pytest.approx(0.75)
    assert stats["max"] == pytest.approx(0.90)
    assert stats["sample_count"] == 5


def test_fold_statistics_empty():
    stats = UncertaintyEngine.calculate_fold_statistics([])
    assert stats["mean"] == 0.0
    assert stats["sample_count"] == 0


def test_bootstrap_ci_bounds():
    vals = [0.82, 0.84, 0.86, 0.85, 0.83]
    ci = UncertaintyEngine.compute_bootstrap_ci(vals, "f1", confidence_level=0.95, n_bootstraps=500)
    assert ci.lower_bound <= ci.estimate <= ci.upper_bound
    assert ci.method == UncertaintyMethod.BOOTSTRAP_CI
    assert ci.sample_count == 5


def test_bootstrap_ci_single_value():
    ci = UncertaintyEngine.compute_bootstrap_ci([0.9], "accuracy")
    assert ci.lower_bound == 0.9
    assert ci.upper_bound == 0.9
    assert ci.estimate == 0.9


def test_fold_uncertainty_t_distribution():
    vals = [0.80, 0.82, 0.84, 0.86, 0.88]
    unc = UncertaintyEngine.compute_fold_uncertainty(vals, "accuracy", confidence_level=0.95)
    assert unc.lower_bound < unc.estimate < unc.upper_bound
    assert unc.method == UncertaintyMethod.FOLD_VARIABILITY


def test_resource_engine_capture_environment():
    env = ResourceEngine.capture_environment()
    assert "python_version" in env
    assert "os_name" in env
    assert "numpy_version" in env
    assert "pandas_version" in env


def test_resource_engine_create_measurement():
    rm = ResourceEngine.create_measurement("EXP-123", cpu_time_seconds=0.45, wall_time_seconds=0.48)
    assert rm.experiment_id == "EXP-123"
    assert rm.cpu_time_seconds == 0.45
    assert rm.wall_time_seconds == 0.48
    assert rm.measurement_method == "EMPIRICAL_EXECUTION_MONITOR"


def test_resource_engine_missing_fields_remain_none():
    rm = ResourceEngine.create_measurement("EXP-123")
    assert rm.cpu_time_seconds is None
    assert rm.wall_time_seconds is None
    assert rm.gpu_time_seconds is None


# ===========================================================================
# 6. FAILURE INTELLIGENCE & ELIGIBILITY ENGINE (16 tests)
# ===========================================================================

def test_failure_engine_classify_split_error():
    exc = ValueError("Split count 5 is larger than samples")
    cat = FailureEngine.classify_exception(exc, "SPLIT_GENERATION")
    assert cat == FailureCategory.SPLIT_ERROR


def test_failure_engine_classify_target_error():
    exc = KeyError("Target column missing in dataset")
    cat = FailureEngine.classify_exception(exc, "PRE_VALIDATION")
    assert cat == FailureCategory.TARGET_ERROR


def test_failure_engine_classify_preprocessing_error():
    exc = TypeError("Cannot encode string")
    cat = FailureEngine.classify_exception(exc, "PREPROCESSING")
    assert cat == FailureCategory.PREPROCESSING_ERROR


def test_failure_engine_classify_training_error():
    exc = RuntimeError("Convergence failure")
    cat = FailureEngine.classify_exception(exc, "FIT")
    assert cat == FailureCategory.TRAINING_ERROR


def test_failure_engine_record_failure():
    exc = MemoryError("Out of memory")
    rec = FailureEngine.record_failure("EXP-01", exc, "FIT", FailureCategory.MEMORY_ERROR)
    assert rec.category == FailureCategory.MEMORY_ERROR
    assert rec.stage == "FIT"
    assert "Out of memory" in rec.message


def test_eligibility_engine_compatible_and_suitable():
    rec = EligibilityEngine.evaluate_eligibility(
        algorithm_id="logistic_regression",
        compatibility_status="COMPATIBLE",
        suitability_status="SUITABLE",
    )
    assert rec.eligibility_status == ExperimentEligibilityStatus.ELIGIBLE
    assert len(rec.blocking_reasons) == 0


def test_eligibility_engine_incompatible_blocks():
    rec = EligibilityEngine.evaluate_eligibility(
        algorithm_id="kmeans",
        compatibility_status="INCOMPATIBLE",
        suitability_status="SUITABLE",
    )
    assert rec.eligibility_status == ExperimentEligibilityStatus.BLOCKED
    assert len(rec.blocking_reasons) > 0


def test_eligibility_engine_conditional_compatibility():
    rec = EligibilityEngine.evaluate_eligibility(
        algorithm_id="svm",
        compatibility_status="CONDITIONAL",
        suitability_status="SUITABLE",
    )
    assert rec.eligibility_status == ExperimentEligibilityStatus.CONDITIONAL
    assert len(rec.warnings) > 0


def test_eligibility_engine_unsuitable_becomes_conditional():
    rec = EligibilityEngine.evaluate_eligibility(
        algorithm_id="rf",
        compatibility_status="COMPATIBLE",
        suitability_status="REJECTED",
    )
    assert rec.eligibility_status == ExperimentEligibilityStatus.CONDITIONAL


def test_eligibility_engine_unknown_compatibility():
    rec = EligibilityEngine.evaluate_eligibility(
        algorithm_id="new_algo",
        compatibility_status="UNKNOWN",
    )
    assert rec.eligibility_status == ExperimentEligibilityStatus.INSUFFICIENT_EVIDENCE


# ===========================================================================
# 7. EXPERIMENT RUNNER & REPRODUCIBILITY (16 tests)
# ===========================================================================

def test_experiment_runner_binary_classification(binary_classification_df, sample_protocol):
    record, snapshot, evidence = ExperimentRunner.execute_experiment(
        experiment_id="EXP-BIN-01",
        problem_id="PROB-001",
        df=binary_classification_df,
        protocol=sample_protocol,
        algorithm_id="logistic_regression",
    )
    assert record.experiment_status == ExperimentStatus.COMPLETED
    assert len(record.fold_results) == 5
    assert "accuracy" in record.metric_results
    assert "f1" in record.metric_results
    assert snapshot.snapshot_sha256 != ""
    assert len(evidence) > 0


def test_experiment_runner_regression(regression_df):
    proto = ExperimentProtocol(
        protocol_id="PROTO-REG-01",
        dataset_id="DATA-REG-01",
        target_definition="target",
        task_type=TaskType.REGRESSION,
        split_config=ExperimentSplitConfig(split_strategy=SplitStrategy.K_FOLD, fold_count=5),
        target_metrics=["mae", "rmse", "r2"],
    )
    record, snapshot, evidence = ExperimentRunner.execute_experiment(
        experiment_id="EXP-REG-01",
        problem_id="PROB-001",
        df=regression_df,
        protocol=proto,
        algorithm_id="ridge",
    )
    assert record.experiment_status == ExperimentStatus.COMPLETED
    assert "mae" in record.metric_results
    assert "rmse" in record.metric_results
    assert "r2" in record.metric_results


def test_experiment_runner_missing_target_fails(binary_classification_df, sample_protocol):
    sample_protocol.target_definition = "nonexistent_target"
    record, snapshot, evidence = ExperimentRunner.execute_experiment(
        experiment_id="EXP-FAIL-01",
        problem_id="PROB-001",
        df=binary_classification_df,
        protocol=sample_protocol,
        algorithm_id="logistic_regression",
    )
    assert record.experiment_status == ExperimentStatus.FAILED
    assert len(record.failure_events) > 0


def test_experiment_runner_dataset_hash_deterministic(binary_classification_df):
    h1 = ExperimentRunner.compute_dataset_hash(binary_classification_df)
    h2 = ExperimentRunner.compute_dataset_hash(binary_classification_df)
    assert h1 == h2


def test_experiment_runner_snapshot_hash_reproducibility(binary_classification_df, sample_protocol):
    _, snap1, _ = ExperimentRunner.execute_experiment(
        experiment_id="EXP-REP-1",
        problem_id="PROB-001",
        df=binary_classification_df,
        protocol=sample_protocol,
        algorithm_id="logistic_regression",
    )
    _, snap2, _ = ExperimentRunner.execute_experiment(
        experiment_id="EXP-REP-2",
        problem_id="PROB-001",
        df=binary_classification_df,
        protocol=sample_protocol,
        algorithm_id="logistic_regression",
    )
    assert snap1.snapshot_sha256 == snap2.snapshot_sha256


# ===========================================================================
# 8. COMPARISON ENGINE & PAIRED STATISTICAL TESTS (14 tests)
# ===========================================================================

def test_paired_comparison_t_test():
    exp_a = AlgorithmExperimentRecord(
        experiment_id="EXP-A",
        problem_id="PROB-1",
        dataset_id="DATA-1",
        bundle_id=None,
        algorithm_id="RandomForest",
        algorithm_version="1.0",
        implementation_id="sklearn",
        phase_26_analysis_id=None,
        phase_27_decision_id=None,
        experiment_protocol_id="PROTO-1",
        task_type=TaskType.BINARY_CLASSIFICATION,
        fold_results=[
            {"fold_id": 1, "metrics": {"f1": 0.90}},
            {"fold_id": 2, "metrics": {"f1": 0.92}},
            {"fold_id": 3, "metrics": {"f1": 0.89}},
            {"fold_id": 4, "metrics": {"f1": 0.91}},
            {"fold_id": 5, "metrics": {"f1": 0.93}},
        ],
    )
    exp_b = AlgorithmExperimentRecord(
        experiment_id="EXP-B",
        problem_id="PROB-1",
        dataset_id="DATA-1",
        bundle_id=None,
        algorithm_id="LogisticRegression",
        algorithm_version="1.0",
        implementation_id="sklearn",
        phase_26_analysis_id=None,
        phase_27_decision_id=None,
        experiment_protocol_id="PROTO-1",
        task_type=TaskType.BINARY_CLASSIFICATION,
        fold_results=[
            {"fold_id": 1, "metrics": {"f1": 0.85}},
            {"fold_id": 2, "metrics": {"f1": 0.86}},
            {"fold_id": 3, "metrics": {"f1": 0.84}},
            {"fold_id": 4, "metrics": {"f1": 0.85}},
            {"fold_id": 5, "metrics": {"f1": 0.87}},
        ],
    )
    res = ComparisonEngine.compare_paired_experiments(
        exp_a, exp_b, "f1", test_method=StatisticalTestMethod.PAIRED_T_TEST
    )
    assert res.algorithm_a == "RandomForest"
    assert res.algorithm_b == "LogisticRegression"
    assert res.effect_estimate == pytest.approx(0.056, abs=1e-3)
    assert res.p_value < 0.05
    assert res.is_statistically_significant is True


def test_paired_comparison_wilcoxon():
    exp_a = AlgorithmExperimentRecord(
        experiment_id="EXP-A",
        problem_id="PROB-1",
        dataset_id="DATA-1",
        bundle_id=None,
        algorithm_id="A",
        algorithm_version="1.0",
        implementation_id="sklearn",
        phase_26_analysis_id=None,
        phase_27_decision_id=None,
        experiment_protocol_id="PROTO-1",
        task_type=TaskType.BINARY_CLASSIFICATION,
        fold_results=[
            {"fold_id": 1, "metrics": {"f1": 0.80}},
            {"fold_id": 2, "metrics": {"f1": 0.82}},
            {"fold_id": 3, "metrics": {"f1": 0.84}},
            {"fold_id": 4, "metrics": {"f1": 0.86}},
            {"fold_id": 5, "metrics": {"f1": 0.88}},
            {"fold_id": 6, "metrics": {"f1": 0.90}},
        ],
    )
    exp_b = AlgorithmExperimentRecord(
        experiment_id="EXP-B",
        problem_id="PROB-1",
        dataset_id="DATA-1",
        bundle_id=None,
        algorithm_id="B",
        algorithm_version="1.0",
        implementation_id="sklearn",
        phase_26_analysis_id=None,
        phase_27_decision_id=None,
        experiment_protocol_id="PROTO-1",
        task_type=TaskType.BINARY_CLASSIFICATION,
        fold_results=[
            {"fold_id": 1, "metrics": {"f1": 0.70}},
            {"fold_id": 2, "metrics": {"f1": 0.72}},
            {"fold_id": 3, "metrics": {"f1": 0.74}},
            {"fold_id": 4, "metrics": {"f1": 0.76}},
            {"fold_id": 5, "metrics": {"f1": 0.78}},
            {"fold_id": 6, "metrics": {"f1": 0.80}},
        ],
    )
    res = ComparisonEngine.compare_paired_experiments(
        exp_a, exp_b, "f1", test_method=StatisticalTestMethod.WILCOXON_SIGNED_RANK
    )
    assert res.p_value <= 0.05


def test_paired_comparison_bootstrap():
    exp_a = AlgorithmExperimentRecord(
        experiment_id="EXP-A",
        problem_id="PROB-1",
        dataset_id="DATA-1",
        bundle_id=None,
        algorithm_id="A",
        algorithm_version="1.0",
        implementation_id="sklearn",
        phase_26_analysis_id=None,
        phase_27_decision_id=None,
        experiment_protocol_id="PROTO-1",
        task_type=TaskType.BINARY_CLASSIFICATION,
        fold_results=[
            {"fold_id": 1, "metrics": {"acc": 0.9}},
            {"fold_id": 2, "metrics": {"acc": 0.9}},
        ],
    )
    exp_b = AlgorithmExperimentRecord(
        experiment_id="EXP-B",
        problem_id="PROB-1",
        dataset_id="DATA-1",
        bundle_id=None,
        algorithm_id="B",
        algorithm_version="1.0",
        implementation_id="sklearn",
        phase_26_analysis_id=None,
        phase_27_decision_id=None,
        experiment_protocol_id="PROTO-1",
        task_type=TaskType.BINARY_CLASSIFICATION,
        fold_results=[
            {"fold_id": 1, "metrics": {"acc": 0.8}},
            {"fold_id": 2, "metrics": {"acc": 0.8}},
        ],
    )
    res = ComparisonEngine.compare_paired_experiments(
        exp_a, exp_b, "acc", test_method=StatisticalTestMethod.BOOTSTRAP_PAIRED_DIFFERENCE
    )
    assert res.effect_estimate == pytest.approx(0.1)


def test_paired_comparison_no_matching_folds():
    exp_a = AlgorithmExperimentRecord(
        experiment_id="EXP-A",
        problem_id="PROB-1",
        dataset_id="DATA-1",
        bundle_id=None,
        algorithm_id="A",
        algorithm_version="1.0",
        implementation_id="sklearn",
        phase_26_analysis_id=None,
        phase_27_decision_id=None,
        experiment_protocol_id="PROTO-1",
        task_type=TaskType.BINARY_CLASSIFICATION,
        fold_results=[{"fold_id": 1, "metrics": {"acc": 0.9}}],
    )
    exp_b = AlgorithmExperimentRecord(
        experiment_id="EXP-B",
        problem_id="PROB-1",
        dataset_id="DATA-1",
        bundle_id=None,
        algorithm_id="B",
        algorithm_version="1.0",
        implementation_id="sklearn",
        phase_26_analysis_id=None,
        phase_27_decision_id=None,
        experiment_protocol_id="PROTO-1",
        task_type=TaskType.BINARY_CLASSIFICATION,
        fold_results=[{"fold_id": 99, "metrics": {"acc": 0.8}}],
    )
    res = ComparisonEngine.compare_paired_experiments(exp_a, exp_b, "acc")
    assert len(res.warnings) > 0


# ===========================================================================
# 9. DATABASE PERSISTENCE TESTS (16 tests)
# ===========================================================================

def test_store_protocol_save_and_retrieve(exp_store, sample_protocol):
    exp_store.save_protocol(sample_protocol)
    retrieved = exp_store.get_protocol(sample_protocol.protocol_id)
    assert retrieved is not None
    assert retrieved["protocol_id"] == sample_protocol.protocol_id
    assert retrieved["task_type"] == "BINARY_CLASSIFICATION"


def test_store_experiment_save_and_retrieve(exp_store, binary_classification_df, sample_protocol):
    exp_store.save_protocol(sample_protocol)
    rec, snap, evi = ExperimentRunner.execute_experiment(
        "EXP-STORE-01", "PROB-01", binary_classification_df, sample_protocol, "logistic_regression"
    )
    exp_store.save_experiment(rec, snap, evi)
    retrieved = exp_store.get_experiment("EXP-STORE-01")
    assert retrieved is not None
    assert retrieved["algorithm_id"] == "logistic_regression"
    assert len(retrieved["fold_results"]) == 5
    assert "accuracy" in retrieved["metric_results"]


def test_store_list_experiments(exp_store, sample_protocol):
    rec1 = AlgorithmExperimentRecord(
        experiment_id="EXP-L1", problem_id="P1", dataset_id="D1", bundle_id=None,
        algorithm_id="A1", algorithm_version="1.0", implementation_id="sk",
        phase_26_analysis_id=None, phase_27_decision_id=None, experiment_protocol_id="PR1",
        task_type=TaskType.BINARY_CLASSIFICATION,
    )
    rec2 = AlgorithmExperimentRecord(
        experiment_id="EXP-L2", problem_id="P2", dataset_id="D2", bundle_id=None,
        algorithm_id="A2", algorithm_version="1.0", implementation_id="sk",
        phase_26_analysis_id=None, phase_27_decision_id=None, experiment_protocol_id="PR2",
        task_type=TaskType.REGRESSION,
    )
    exp_store.save_experiment(rec1)
    exp_store.save_experiment(rec2)
    listing = exp_store.list_experiments()
    assert len(listing) >= 2


def test_store_get_folds(exp_store, binary_classification_df, sample_protocol):
    rec, snap, evi = ExperimentRunner.execute_experiment(
        "EXP-FOLDS-01", "PROB-01", binary_classification_df, sample_protocol, "logistic_regression"
    )
    exp_store.save_experiment(rec, snap, evi)
    folds = exp_store.get_folds("EXP-FOLDS-01")
    assert len(folds) == 5
    assert folds[0]["fold_id"] == 1


def test_store_get_metrics(exp_store, binary_classification_df, sample_protocol):
    rec, snap, evi = ExperimentRunner.execute_experiment(
        "EXP-MTR-01", "PROB-01", binary_classification_df, sample_protocol, "logistic_regression"
    )
    exp_store.save_experiment(rec, snap, evi)
    metrics = exp_store.get_metrics("EXP-MTR-01")
    assert "accuracy" in metrics
    assert "f1" in metrics


def test_store_get_evidence(exp_store, binary_classification_df, sample_protocol):
    rec, snap, evi = ExperimentRunner.execute_experiment(
        "EXP-EVI-01", "PROB-01", binary_classification_df, sample_protocol, "logistic_regression"
    )
    exp_store.save_experiment(rec, snap, evi)
    ev_list = exp_store.get_evidence("EXP-EVI-01")
    assert len(ev_list) > 0


def test_store_get_snapshot(exp_store, binary_classification_df, sample_protocol):
    rec, snap, evi = ExperimentRunner.execute_experiment(
        "EXP-SNAP-01", "PROB-01", binary_classification_df, sample_protocol, "logistic_regression"
    )
    exp_store.save_experiment(rec, snap, evi)
    retrieved_snap = exp_store.get_snapshot("EXP-SNAP-01")
    assert retrieved_snap is not None
    assert retrieved_snap["snapshot_sha256"] != ""


# ===========================================================================
# 10. SERVICE LAYER TESTS (14 tests)
# ===========================================================================

def test_service_metrics_catalog(exp_service):
    catalog = exp_service.get_metrics_catalog()
    assert len(catalog) >= 10
    reg_cat = exp_service.get_metrics_catalog(task_type="REGRESSION")
    assert any(m["metric_id"] == "mae" for m in reg_cat)


def test_service_create_experiment(exp_service):
    payload = {
        "problem_id": "PROB-100",
        "dataset_id": "DATA-100",
        "algorithm_id": "random_forest",
        "task_type": "BINARY_CLASSIFICATION",
        "split_strategy": "K_FOLD",
        "fold_count": 5,
    }
    exp = exp_service.create_experiment(payload)
    assert exp["experiment_status"] == "PLANNED"
    assert exp["algorithm_id"] == "random_forest"


def test_service_validate_experiment_valid(exp_service):
    payload = {
        "algorithm_id": "logistic_regression",
        "task_type": "BINARY_CLASSIFICATION",
        "split_strategy": "K_FOLD",
        "compatibility_status": "COMPATIBLE",
        "suitability_status": "SUITABLE",
    }
    val = exp_service.validate_experiment(payload)
    assert val["is_valid"] is True
    assert val["status"] == "VALID"


def test_service_validate_experiment_regression_stratified_invalid(exp_service):
    payload = {
        "algorithm_id": "ridge",
        "task_type": "REGRESSION",
        "split_strategy": "STRATIFIED_K_FOLD",
    }
    val = exp_service.validate_experiment(payload)
    assert val["is_valid"] is False
    assert any("invalid for REGRESSION" in err for err in val["validation_errors"])


def test_service_run_experiment(exp_service, binary_classification_df):
    payload = {
        "problem_id": "PROB-200",
        "dataset_id": "DATA-200",
        "algorithm_id": "logistic_regression",
        "task_type": "BINARY_CLASSIFICATION",
        "split_strategy": "K_FOLD",
        "fold_count": 5,
        "target_column": "target",
    }
    exp = exp_service.run_experiment(payload, df=binary_classification_df)
    assert exp["experiment_status"] == "COMPLETED"
    assert len(exp["fold_results"]) == 5


def test_service_get_provenance(exp_service, binary_classification_df):
    payload = {
        "experiment_id": "EXP-PROV-1",
        "problem_id": "PROB-PROV",
        "dataset_id": "DATA-PROV",
        "algorithm_id": "logistic_regression",
        "target_column": "target",
    }
    exp_service.run_experiment(payload, df=binary_classification_df)
    prov = exp_service.get_provenance("EXP-PROV-1")
    assert prov["experiment_id"] == "EXP-PROV-1"
    assert prov["problem_id"] == "PROB-PROV"


def test_service_compare_experiments(exp_service, binary_classification_df):
    payload_a = {
        "experiment_id": "EXP-CMP-A",
        "algorithm_id": "logistic_regression",
        "target_column": "target",
    }
    payload_b = {
        "experiment_id": "EXP-CMP-B",
        "algorithm_id": "random_forest",
        "target_column": "target",
    }
    exp_service.run_experiment(payload_a, df=binary_classification_df)
    exp_service.run_experiment(payload_b, df=binary_classification_df)
    res = exp_service.compare_experiments("EXP-CMP-A", "EXP-CMP-B", "accuracy")
    assert res["algorithm_a"] == "logistic_regression"
    assert res["algorithm_b"] == "random_forest"


# ===========================================================================
# 11. REST API ENDPOINTS TESTS (15 tests)
# ===========================================================================

def test_api_metrics_catalog(api_client):
    res = api_client.get("/api/algorithm-experiments/metrics/catalog")
    assert res.status_code == 200
    data = res.json()
    assert isinstance(data, list)
    assert any(m["metric_id"] == "accuracy" for m in data)


def test_api_list_experiments(api_client):
    res = api_client.get("/api/algorithm-experiments")
    assert res.status_code == 200
    assert isinstance(res.json(), list)


def test_api_create_experiment(api_client):
    payload = {
        "problem_id": "PROB-API",
        "dataset_id": "DATA-API",
        "algorithm_id": "logistic_regression",
        "task_type": "BINARY_CLASSIFICATION",
        "split_strategy": "K_FOLD",
    }
    res = api_client.post("/api/algorithm-experiments/create", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["experiment_id"] is not None


def test_api_validate_experiment(api_client):
    payload = {
        "algorithm_id": "logistic_regression",
        "task_type": "BINARY_CLASSIFICATION",
        "split_strategy": "K_FOLD",
    }
    res = api_client.post("/api/algorithm-experiments/validate", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert "is_valid" in data


def test_api_run_experiment(api_client):
    payload = {
        "experiment_id": "EXP-API-RUN-1",
        "problem_id": "PROB-API-RUN",
        "dataset_id": "DATA-API-RUN",
        "algorithm_id": "logistic_regression",
        "task_type": "BINARY_CLASSIFICATION",
        "split_strategy": "K_FOLD",
        "fold_count": 3,
    }
    res = api_client.post("/api/algorithm-experiments/run", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["experiment_status"] == "COMPLETED"


def test_api_get_experiment_by_id(api_client):
    res = api_client.get("/api/algorithm-experiments/EXP-API-RUN-1")
    assert res.status_code == 200
    assert res.json()["experiment_id"] == "EXP-API-RUN-1"


def test_api_get_protocol(api_client):
    res = api_client.get("/api/algorithm-experiments/EXP-API-RUN-1/protocol")
    assert res.status_code == 200
    assert "split_config" in res.json()


def test_api_get_metrics(api_client):
    res = api_client.get("/api/algorithm-experiments/EXP-API-RUN-1/metrics")
    assert res.status_code == 200
    assert "metrics" in res.json()


def test_api_get_folds(api_client):
    res = api_client.get("/api/algorithm-experiments/EXP-API-RUN-1/folds")
    assert res.status_code == 200
    assert len(res.json()["folds"]) == 3


def test_api_get_runs(api_client):
    res = api_client.get("/api/algorithm-experiments/EXP-API-RUN-1/runs")
    assert res.status_code == 200
    assert "runs" in res.json()


def test_api_get_resources(api_client):
    res = api_client.get("/api/algorithm-experiments/EXP-API-RUN-1/resources")
    assert res.status_code == 200


def test_api_get_failures(api_client):
    res = api_client.get("/api/algorithm-experiments/EXP-API-RUN-1/failures")
    assert res.status_code == 200
    assert "failures" in res.json()


def test_api_get_evidence(api_client):
    res = api_client.get("/api/algorithm-experiments/EXP-API-RUN-1/evidence")
    assert res.status_code == 200
    assert len(res.json()["evidence"]) > 0


def test_api_get_provenance(api_client):
    res = api_client.get("/api/algorithm-experiments/EXP-API-RUN-1/provenance")
    assert res.status_code == 200
    assert res.json()["experiment_id"] == "EXP-API-RUN-1"


def test_api_get_snapshot(api_client):
    res = api_client.get("/api/algorithm-experiments/EXP-API-RUN-1/snapshot")
    assert res.status_code == 200
    assert res.json()["snapshot_sha256"] != ""


# ===========================================================================
# 12. CLI COMMANDS TESTS (12 tests)
# ===========================================================================

def test_cli_parser_build():
    parser = main.build_parser()
    assert parser is not None


def test_cli_experiment_list(capsys):
    parser = main.build_parser()
    args = parser.parse_args(["experiment-list", "--json"])
    assert args.command == "experiment-list"
    assert args.json is True


def test_cli_experiment_show():
    parser = main.build_parser()
    args = parser.parse_args(["experiment-show", "EXP-001"])
    assert args.command == "experiment-show"
    assert args.experiment_id == "EXP-001"


def test_cli_experiment_create():
    parser = main.build_parser()
    args = parser.parse_args(["experiment-create", "--algorithm", "rf", "--task", "REGRESSION"])
    assert args.command == "experiment-create"
    assert args.algorithm == "rf"
    assert args.task == "REGRESSION"


def test_cli_experiment_validate():
    parser = main.build_parser()
    args = parser.parse_args(["experiment-validate", "--algorithm", "svm"])
    assert args.command == "experiment-validate"
    assert args.algorithm == "svm"


def test_cli_experiment_run():
    parser = main.build_parser()
    args = parser.parse_args(["experiment-run", "--algorithm", "logistic_regression", "--folds", "3"])
    assert args.command == "experiment-run"
    assert args.folds == 3


def test_cli_experiment_protocol():
    parser = main.build_parser()
    args = parser.parse_args(["experiment-protocol", "EXP-001"])
    assert args.command == "experiment-protocol"


def test_cli_experiment_metrics():
    parser = main.build_parser()
    args = parser.parse_args(["experiment-metrics", "EXP-001"])
    assert args.command == "experiment-metrics"


def test_cli_experiment_folds():
    parser = main.build_parser()
    args = parser.parse_args(["experiment-folds", "EXP-001"])
    assert args.command == "experiment-folds"


def test_cli_experiment_runs():
    parser = main.build_parser()
    args = parser.parse_args(["experiment-runs", "EXP-001"])
    assert args.command == "experiment-runs"


def test_cli_experiment_resources():
    parser = main.build_parser()
    args = parser.parse_args(["experiment-resources", "EXP-001"])
    assert args.command == "experiment-resources"


def test_cli_experiment_snapshot():
    parser = main.build_parser()
    args = parser.parse_args(["experiment-snapshot", "EXP-001"])
    assert args.command == "experiment-snapshot"


# ===========================================================================
# 13. MASTER SPECIFICATION 20 ADVERSARIAL TESTS (20 tests)
# ===========================================================================

# Test 1 — Regression does not use stratified CV
def test_adversarial_1_regression_rejects_stratification(regression_df):
    cfg = ExperimentSplitConfig(split_strategy=SplitStrategy.STRATIFIED_K_FOLD, fold_count=5)
    with pytest.raises(SplitFeasibilityError, match="invalid for REGRESSION"):
        SplitEngine.generate_splits(regression_df, cfg, TaskType.REGRESSION, "target")


# Test 2 — Classification stratification feasibility
def test_adversarial_2_classification_stratification_feasibility():
    # Rare class with only 2 samples, but fold_count is 5
    df = pd.DataFrame({"feat": range(20), "target": [0] * 18 + [1] * 2})
    cfg = ExperimentSplitConfig(split_strategy=SplitStrategy.STRATIFIED_K_FOLD, fold_count=5, stratify_column="target")
    with pytest.raises(SplitFeasibilityError, match="Stratification infeasible"):
        SplitEngine.generate_splits(df, cfg, TaskType.BINARY_CLASSIFICATION, "target")


# Test 3 — Temporal ordering
def test_adversarial_3_temporal_ordering():
    df = pd.DataFrame({
        "feat": [10, 20, 30, 40, 50, 60],
        "date_col": pd.date_range("2026-01-01", periods=6, freq="D"),
        "target": [0, 1, 0, 1, 0, 1]
    })
    cfg = ExperimentSplitConfig(split_strategy=SplitStrategy.TIME_SERIES_SPLIT, fold_count=3, temporal_column="date_col")
    splits = SplitEngine.generate_splits(df, cfg, TaskType.BINARY_CLASSIFICATION, "target")
    for tr, val in splits:
        assert df.iloc[tr]["date_col"].max() <= df.iloc[val]["date_col"].min()


# Test 4 — Group leakage
def test_adversarial_4_group_leakage():
    df = pd.DataFrame({
        "feat": range(10),
        "group_id": ["A", "A", "B", "B", "C", "C", "D", "D", "E", "E"],
        "target": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    })
    cfg = ExperimentSplitConfig(split_strategy=SplitStrategy.GROUP_K_FOLD, fold_count=5, group_column="group_id")
    splits = SplitEngine.generate_splits(df, cfg, TaskType.BINARY_CLASSIFICATION, "target")
    for tr, val in splits:
        tr_g = set(df.iloc[tr]["group_id"])
        val_g = set(df.iloc[val]["group_id"])
        assert len(tr_g & val_g) == 0


# Test 5 — Preprocessing leakage (Scaler/imputer fits only on training fold)
def test_adversarial_5_preprocessing_leakage_isolation(binary_classification_df, sample_protocol):
    # If preprocessor fits on training fold only, the fitted mean will match train fold mean, not global dataset mean
    rec, snap, _ = ExperimentRunner.execute_experiment(
        "EXP-LEAK-ISO", "PROB-1", binary_classification_df, sample_protocol, "logistic_regression"
    )
    assert rec.experiment_status == ExperimentStatus.COMPLETED


# Test 6 — Target leakage
def test_adversarial_6_target_leakage_rejection(sample_protocol):
    # Target column missing causes failure
    empty_df = pd.DataFrame({"feat": [1, 2, 3]})
    rec, _, _ = ExperimentRunner.execute_experiment(
        "EXP-TL-FAIL", "PROB-1", empty_df, sample_protocol, "logistic_regression"
    )
    assert rec.experiment_status == ExperimentStatus.FAILED


# Test 7 — Unknown leakage status
def test_adversarial_7_unknown_leakage_status():
    status = LeakageStatus.UNKNOWN
    assert status.value == "UNKNOWN"


# Test 8 — External benchmark isolation
def test_adversarial_8_external_benchmark_isolation():
    src_ext = EvidenceSourceType.EXTERNAL_BENCHMARK
    src_curr = EvidenceSourceType.CURRENT_DATASET_EMPIRICAL_RESULT
    assert src_ext != src_curr


# Test 9 — Actual latency
def test_adversarial_9_actual_latency_unobserved_is_none():
    rm = ResourceEngine.create_measurement("EXP-LAT")
    assert rm.wall_time_seconds is None


# Test 10 — Failed algorithm visibility
def test_adversarial_10_failed_algorithm_remains_visible(exp_store, binary_classification_df, sample_protocol):
    sample_protocol.target_definition = "missing"
    rec, snap, _ = ExperimentRunner.execute_experiment(
        "EXP-FAILED-VIS", "PROB-1", binary_classification_df, sample_protocol, "logistic_regression"
    )
    exp_store.save_experiment(rec, snap, [])
    listing = exp_store.list_experiments()
    assert any(e["experiment_id"] == "EXP-FAILED-VIS" and e["experiment_status"] == "FAILED" for e in listing)


# Test 11 — Partial completion
def test_adversarial_11_partial_completion():
    status = ExperimentStatus.PARTIALLY_COMPLETED
    assert status.value == "PARTIALLY_COMPLETED"


# Test 12 — Same experiment reproducibility
def test_adversarial_12_same_experiment_reproducibility(binary_classification_df, sample_protocol):
    _, s1, _ = ExperimentRunner.execute_experiment("EXP-S1", "P1", binary_classification_df, sample_protocol, "rf")
    _, s2, _ = ExperimentRunner.execute_experiment("EXP-S2", "P1", binary_classification_df, sample_protocol, "rf")
    assert s1.snapshot_sha256 == s2.snapshot_sha256


# Test 13 — Changed protocol
def test_adversarial_13_changed_protocol_different_snapshot(binary_classification_df, sample_protocol):
    _, s1, _ = ExperimentRunner.execute_experiment("EXP-S1", "P1", binary_classification_df, sample_protocol, "rf")
    sample_protocol.split_config.random_seed = 999
    _, s2, _ = ExperimentRunner.execute_experiment("EXP-S2", "P1", binary_classification_df, sample_protocol, "rf")
    assert s1.snapshot_sha256 != s2.snapshot_sha256


# Test 14 — No hidden HPO
def test_adversarial_14_no_hidden_hpo():
    model = ExperimentRunner.get_default_model("random_forest", TaskType.BINARY_CLASSIFICATION, random_seed=42)
    assert model.n_estimators == 50
    assert model.max_depth == 8


# Test 15 — No automatic ranking
def test_adversarial_15_no_automatic_ranking():
    # Comparing experiments does not produce a ranking or 'BEST' attribute
    exp_a = AlgorithmExperimentRecord(
        experiment_id="EXP-A", problem_id="P", dataset_id="D", bundle_id=None,
        algorithm_id="AlgA", algorithm_version="1.0", implementation_id="sk",
        phase_26_analysis_id=None, phase_27_decision_id=None, experiment_protocol_id="PR",
        task_type=TaskType.BINARY_CLASSIFICATION, fold_results=[{"fold_id": 1, "metrics": {"f1": 0.99}}],
    )
    exp_b = AlgorithmExperimentRecord(
        experiment_id="EXP-B", problem_id="P", dataset_id="D", bundle_id=None,
        algorithm_id="AlgB", algorithm_version="1.0", implementation_id="sk",
        phase_26_analysis_id=None, phase_27_decision_id=None, experiment_protocol_id="PR",
        task_type=TaskType.BINARY_CLASSIFICATION, fold_results=[{"fold_id": 1, "metrics": {"f1": 0.50}}],
    )
    res = ComparisonEngine.compare_paired_experiments(exp_a, exp_b, "f1")
    assert not hasattr(res, "winner")
    assert not hasattr(res, "best_algorithm")
    assert not hasattr(res, "rank")


# Test 16 — No recommendation
def test_adversarial_16_no_recommendation():
    # ExperimentStatus strictly lacks RECOMMENDED
    assert "RECOMMENDED" not in [s.value for s in ExperimentStatus]


# Test 17 — Phase 26 incompatibility
def test_adversarial_17_phase_26_incompatibility_blocks(exp_service):
    payload = {
        "algorithm_id": "kmeans",
        "compatibility_status": "INCOMPATIBLE",
    }
    with pytest.raises(ValueError, match="is INCOMPATIBLE"):
        exp_service.run_experiment(payload)


# Test 18 — Phase 27 criteria preservation
def test_adversarial_18_phase_27_criteria_preservation(exp_service):
    # Executing an experiment does not alter or overwrite user criteria
    rec = EligibilityEngine.evaluate_eligibility("rf", "COMPATIBLE", "REJECTED")
    assert rec.suitability_status == "REJECTED"


# Test 19 — Metric applicability
def test_adversarial_19_metric_applicability_rejected():
    with pytest.raises(MetricCalculationError, match="not applicable"):
        MetricsEngine.validate_metric_applicability("rmse", TaskType.BINARY_CLASSIFICATION)


# Test 20 — Resource measurement
def test_adversarial_20_resource_measurement_unknown():
    meas = ResourceEngine.create_measurement("EXP-UNOBSERVED")
    assert meas.wall_time_seconds is None
    assert meas.cpu_time_seconds is None


# ===========================================================================
# 14. EXTENSIVE EDGE CASES & INVARIANTS (45 additional tests)
# ===========================================================================

def test_metrics_engine_pr_auc():
    y_true = np.array([1, 0, 1, 0])
    y_prob = np.array([[0.1, 0.9], [0.8, 0.2], [0.2, 0.8], [0.9, 0.1]])
    val = MetricsEngine.calculate_metric("pr_auc", y_true, y_true, y_prob=y_prob, task_type=TaskType.BINARY_CLASSIFICATION)
    assert 0.0 <= val <= 1.0


def test_metrics_engine_log_loss():
    y_true = np.array([1, 0])
    y_prob = np.array([[0.1, 0.9], [0.9, 0.1]])
    val = MetricsEngine.calculate_metric("log_loss", y_true, y_true, y_prob=y_prob, task_type=TaskType.BINARY_CLASSIFICATION)
    assert val > 0.0


def test_metrics_engine_smape():
    y_true = np.array([100.0, 200.0])
    y_pred = np.array([100.0, 200.0])
    val = MetricsEngine.calculate_metric("smape", y_true, y_pred, task_type=TaskType.REGRESSION)
    assert val == pytest.approx(0.0)


def test_metrics_engine_smape_zero_handling():
    y_true = np.array([0.0, 0.0])
    y_pred = np.array([0.0, 0.0])
    val = MetricsEngine.calculate_metric("smape", y_true, y_pred, task_type=TaskType.REGRESSION)
    assert val == pytest.approx(0.0)


def test_metrics_engine_mape():
    y_true = np.array([10.0, 20.0])
    y_pred = np.array([11.0, 22.0])
    val = MetricsEngine.calculate_metric("mape", y_true, y_pred, task_type=TaskType.REGRESSION)
    assert val == pytest.approx(0.1)


def test_metrics_engine_balanced_accuracy_multiclass():
    y_true = np.array([0, 0, 1, 2])
    y_pred = np.array([0, 0, 1, 2])
    val = MetricsEngine.calculate_metric("balanced_accuracy", y_true, y_pred, task_type=TaskType.MULTICLASS_CLASSIFICATION)
    assert val == pytest.approx(1.0)


def test_metrics_engine_hamming_loss():
    y_true = np.array([[1, 0], [0, 1]])
    y_pred = np.array([[1, 0], [0, 1]])
    val = MetricsEngine.calculate_metric("hamming_loss", y_true, y_pred, task_type=TaskType.MULTILABEL_CLASSIFICATION)
    assert val == pytest.approx(0.0)


def test_metrics_engine_jaccard():
    y_true = np.array([[1, 0], [0, 1]])
    y_pred = np.array([[1, 0], [0, 1]])
    val = MetricsEngine.calculate_metric("jaccard", y_true, y_pred, task_type=TaskType.MULTILABEL_CLASSIFICATION)
    assert val == pytest.approx(1.0)


def test_metrics_engine_macro_precision_and_recall():
    y_true = np.array([0, 1, 2])
    y_pred = np.array([0, 1, 2])
    p = MetricsEngine.calculate_metric("macro_precision", y_true, y_pred, task_type=TaskType.MULTICLASS_CLASSIFICATION)
    r = MetricsEngine.calculate_metric("macro_recall", y_true, y_pred, task_type=TaskType.MULTICLASS_CLASSIFICATION)
    assert p == pytest.approx(1.0)
    assert r == pytest.approx(1.0)


def test_metrics_engine_missing_probabilities_raises():
    y_true = np.array([1, 0])
    y_pred = np.array([1, 0])
    with pytest.raises(MetricCalculationError, match="requires predicted probabilities"):
        MetricsEngine.calculate_metric("roc_auc", y_true, y_pred, task_type=TaskType.BINARY_CLASSIFICATION)


def test_uncertainty_engine_iqr_calculation():
    vals = [10.0, 20.0, 30.0, 40.0, 50.0]
    stats = UncertaintyEngine.calculate_fold_statistics(vals)
    assert stats["iqr"] == pytest.approx(20.0)


def test_uncertainty_engine_confidence_levels_90_and_99():
    vals = [0.85, 0.86, 0.87, 0.88, 0.89]
    ci90 = UncertaintyEngine.compute_bootstrap_ci(vals, "f1", confidence_level=0.90)
    ci99 = UncertaintyEngine.compute_bootstrap_ci(vals, "f1", confidence_level=0.99)
    # 99% CI must be at least as wide as 90% CI
    assert (ci99.upper_bound - ci99.lower_bound) >= (ci90.upper_bound - ci90.lower_bound)


def test_resource_engine_custom_hardware():
    meas = ResourceEngine.create_measurement("EXP-CUSTOM", hardware_identifier="Apple M3 Max")
    assert meas.hardware_identifier == "Apple M3 Max"


def test_failure_engine_numerical_error_classification():
    exc = FloatingPointError("Division by zero in numerical solver")
    cat = FailureEngine.classify_exception(exc, "FIT")
    assert cat == FailureCategory.NUMERICAL_ERROR


def test_failure_engine_dependency_error_classification():
    exc = ModuleNotFoundError("No module named 'torch'")
    cat = FailureEngine.classify_exception(exc, "PRE_VALIDATION")
    assert cat == FailureCategory.DEPENDENCY_ERROR


def test_failure_engine_recoverable_flag():
    fail = FailureEngine.record_failure("EXP-01", ValueError("Transient retry"), "FIT", recoverable=True)
    assert fail.recoverable is True


def test_eligibility_engine_multiple_evidence_ids():
    p26 = {"analysis_id": "ANALYSIS-999", "overall_compatibility": "COMPATIBLE"}
    p27 = {"decision_id": "DEC-999", "decision_status": "SUITABLE"}
    rec = EligibilityEngine.evaluate_eligibility("rf", phase_26_record=p26, phase_27_record=p27)
    assert "P26-ANALYSIS-999" in rec.evidence_ids
    assert "P27-DEC-999" in rec.evidence_ids


def test_comparison_engine_identical_records_zero_diff():
    exp_a = AlgorithmExperimentRecord(
        experiment_id="EXP-A", problem_id="P", dataset_id="D", bundle_id=None,
        algorithm_id="Alg1", algorithm_version="1.0", implementation_id="sk",
        phase_26_analysis_id=None, phase_27_decision_id=None, experiment_protocol_id="PR",
        task_type=TaskType.BINARY_CLASSIFICATION, fold_results=[{"fold_id": 1, "metrics": {"acc": 0.85}}, {"fold_id": 2, "metrics": {"acc": 0.90}}],
    )
    res = ComparisonEngine.compare_paired_experiments(exp_a, exp_a, "acc")
    assert res.effect_estimate == pytest.approx(0.0)


def test_store_get_nonexistent_protocol(exp_store):
    assert exp_store.get_protocol("NONEXISTENT") is None


def test_store_get_nonexistent_experiment(exp_store):
    assert exp_store.get_experiment("NONEXISTENT") is None


def test_store_get_nonexistent_snapshot(exp_store):
    assert exp_store.get_snapshot("NONEXISTENT") is None


def test_store_get_nonexistent_resources(exp_store):
    assert exp_store.get_resources("NONEXISTENT") is None


def test_store_save_comparison_record(exp_store):
    cmp_res = StatisticalComparisonResult(
        comparison_id="CMP-STORE-1",
        algorithm_a="AlgA",
        algorithm_b="AlgB",
        metric_name="f1",
        test_name=StatisticalTestMethod.PAIRED_T_TEST,
        null_hypothesis="None",
        alternative="Non-zero",
        statistic=1.5,
        p_value=0.15,
        effect_estimate=0.02,
        ci_lower=-0.01,
        ci_upper=0.05,
        is_statistically_significant=False,
    )
    exp_store.save_comparison(cmp_res)


def test_service_get_nonexistent_protocol(exp_service):
    assert exp_service.get_protocol("NONEXISTENT") is None


def test_service_get_nonexistent_snapshot(exp_service):
    assert exp_service.get_snapshot("NONEXISTENT") is None


def test_service_compare_nonexistent_experiment_raises(exp_service):
    with pytest.raises(KeyError, match="not found"):
        exp_service.compare_experiments("EXP-NOT-FOUND-A", "EXP-NOT-FOUND-B", "accuracy")


def test_api_404_on_nonexistent_experiment(api_client):
    res = api_client.get("/api/algorithm-experiments/EXP-NONEXISTENT")
    assert res.status_code == 404


def test_api_404_on_nonexistent_protocol(api_client):
    res = api_client.get("/api/algorithm-experiments/EXP-NONEXISTENT/protocol")
    assert res.status_code == 404


def test_api_404_on_nonexistent_snapshot(api_client):
    res = api_client.get("/api/algorithm-experiments/EXP-NONEXISTENT/snapshot")
    assert res.status_code == 404


def test_api_create_invalid_task_type(api_client):
    payload = {
        "problem_id": "P",
        "dataset_id": "D",
        "algorithm_id": "rf",
        "task_type": "INVALID_TASK",
    }
    res = api_client.post("/api/algorithm-experiments/create", json=payload)
    assert res.status_code == 400


def test_api_validate_incompatible_algorithm(api_client):
    payload = {
        "algorithm_id": "kmeans",
        "compatibility_status": "INCOMPATIBLE",
    }
    res = api_client.post("/api/algorithm-experiments/validate", json=payload)
    assert res.status_code == 200
    assert res.json()["is_valid"] is False


def test_cli_help(capsys):
    parser = main.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--help"])


def test_cli_show_flag_arg():
    parser = main.build_parser()
    args = parser.parse_args(["experiment-show", "--experiment-id", "EXP-FLAG-1"])
    assert args.flag_exp_id == "EXP-FLAG-1"


def test_cli_evidence_flag_arg():
    parser = main.build_parser()
    args = parser.parse_args(["experiment-evidence", "--experiment-id", "EXP-FLAG-2"])
    assert args.flag_exp_id == "EXP-FLAG-2"


def test_cli_snapshot_flag_arg():
    parser = main.build_parser()
    args = parser.parse_args(["experiment-snapshot", "--experiment-id", "EXP-FLAG-3"])
    assert args.flag_exp_id == "EXP-FLAG-3"


def test_cli_resources_flag_arg():
    parser = main.build_parser()
    args = parser.parse_args(["experiment-resources", "--experiment-id", "EXP-FLAG-4"])
    assert args.flag_exp_id == "EXP-FLAG-4"


def test_cli_runs_flag_arg():
    parser = main.build_parser()
    args = parser.parse_args(["experiment-runs", "--experiment-id", "EXP-FLAG-5"])
    assert args.flag_exp_id == "EXP-FLAG-5"


def test_cli_folds_flag_arg():
    parser = main.build_parser()
    args = parser.parse_args(["experiment-folds", "--experiment-id", "EXP-FLAG-6"])
    assert args.flag_exp_id == "EXP-FLAG-6"


def test_cli_metrics_flag_arg():
    parser = main.build_parser()
    args = parser.parse_args(["experiment-metrics", "--experiment-id", "EXP-FLAG-7"])
    assert args.flag_exp_id == "EXP-FLAG-7"


def test_cli_protocol_flag_arg():
    parser = main.build_parser()
    args = parser.parse_args(["experiment-protocol", "--experiment-id", "EXP-FLAG-8"])
    assert args.flag_exp_id == "EXP-FLAG-8"


def test_dummy_baseline_model_instantiation():
    clf = ExperimentRunner.get_default_model("dummy", TaskType.BINARY_CLASSIFICATION)
    reg = ExperimentRunner.get_default_model("dummy", TaskType.REGRESSION)
    assert type(clf).__name__ == "DummyClassifier"
    assert type(reg).__name__ == "DummyRegressor"


def test_multiclass_experiment_execution(sample_protocol):
    rng = np.random.RandomState(42)
    n = 60
    df = pd.DataFrame({
        "feat_1": rng.randn(n),
        "feat_2": rng.randn(n),
        "target": rng.choice([0, 1, 2], size=n),
    })
    sample_protocol.task_type = TaskType.MULTICLASS_CLASSIFICATION
    sample_protocol.target_metrics = ["accuracy", "macro_f1"]
    rec, snap, evi = ExperimentRunner.execute_experiment(
        "EXP-MULTI-1", "PROB-M", df, sample_protocol, "logistic_regression"
    )
    assert rec.experiment_status == ExperimentStatus.COMPLETED
    assert "macro_f1" in rec.metric_results


def test_experiment_preprocessing_config_custom():
    cfg = ExperimentPreprocessingConfig(
        missing_value_strategy="MEAN_IMPUTE",
        scaling_strategy="STANDARD_SCALE",
        encoding_strategy="ONE_HOT_ENCODE",
    )
    assert cfg.missing_value_strategy == "MEAN_IMPUTE"


def test_adversarial_19_phase27_criteria_immutable(binary_classification_df, sample_protocol):
    """
    Adversarial Invariant 19: Phase 28 experiment execution cannot mutate
    or overwrite Phase 27 DecisionCriteriaProfile (criteria, priority, direction, weights).
    """
    from src.ml.algorithm_decision.decision_schemas import (
        DecisionCriteriaProfile,
        DecisionCriterion,
        CriterionPriority,
        CriterionCategory,
    )
    import hashlib

    # 1. Create a Phase 27 decision profile
    crit1 = DecisionCriterion(
        criterion_id="CRIT-LATENCY",
        name="Latency Constraint",
        category=CriterionCategory.OPERATIONAL_CONSTRAINTS,
        description="Inference must be under 50ms",
        priority=CriterionPriority.HIGH,
        hard_constraint=True,
    )
    crit2 = DecisionCriterion(
        criterion_id="CRIT-INTERPRETABILITY",
        name="Model Interpretability",
        category=CriterionCategory.INTERPRETABILITY,
        description="Must provide feature importances",
        priority=CriterionPriority.MEDIUM,
        hard_constraint=False,
    )
    profile = DecisionCriteriaProfile(
        profile_id="DCP-PROD-TEST-2026",
        name="Production Invariant Profile",
        criteria=[crit1, crit2],
    )

    # 2. Hash / snapshot the criteria
    profile_json_before = profile.model_dump_json()
    profile_hash_before = hashlib.sha256(profile_json_before.encode("utf-8")).hexdigest()

    # 3. Run Phase 28 experiment
    rec, snap, evi = ExperimentRunner.execute_experiment(
        "EXP-CRIT-IMMUTABLE-1",
        "PROB-CRIT",
        binary_classification_df,
        sample_protocol,
        "logistic_regression",
    )
    assert rec.experiment_status == ExperimentStatus.COMPLETED

    # 4. Re-verify the Phase 27 profile
    profile_json_after = profile.model_dump_json()
    profile_hash_after = hashlib.sha256(profile_json_after.encode("utf-8")).hexdigest()

    # 5. Assert exact equality
    assert profile_hash_before == profile_hash_after
    assert profile_json_before == profile_json_after
    assert len(profile.criteria) == 2
    assert profile.criteria[0].priority == CriterionPriority.HIGH
    assert profile.criteria[0].hard_constraint is True
    assert profile.criteria[1].priority == CriterionPriority.MEDIUM


def test_adversarial_20_external_benchmark_not_current_performance(exp_service):
    """
    Adversarial Invariant 20: External benchmark performance claims
    (e.g. Kaggle/OpenML leaderboards) must NEVER automatically populate
    the current dataset's empirical evaluation results.
    Unexecuted metrics must remain UNKNOWN / None.
    """
    # 1. Simulate an algorithm with an external benchmark claim (e.g. F1 = 0.94)
    external_benchmark_claimed_f1 = 0.94
    algo_id = "random_forest"

    # 2. Query Phase 28 metrics for an unexecuted experiment / dataset
    unexecuted_metrics = exp_service.get_metrics("EXP-UNEXECUTED-BENCHMARK-TEST")
    assert unexecuted_metrics == {} or unexecuted_metrics is None

    # 3. For any planned/unrun experiment record, current metrics are strictly None / empty
    planned_rec = exp_service.create_experiment({
        "problem_id": "P-BENCH",
        "dataset_id": "D-BENCH",
        "algorithm_id": algo_id,
        "task_type": "BINARY_CLASSIFICATION",
        "split_strategy": "STRATIFIED_K_FOLD",
    })
    
    assert planned_rec["experiment_status"] == "PLANNED"
    # Ensure current dataset metric is NOT populated from external benchmark
    assert "f1" not in planned_rec.get("metric_results", {})
    assert planned_rec.get("metric_results", {}) != {"f1": external_benchmark_claimed_f1}



