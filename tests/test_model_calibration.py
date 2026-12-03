"""
Phase 17: Model Calibration & Decision Reliability Test Suite.
Comprehensive verification covering 26 categories (A through Z):
A. Probability support detection
B. Out-of-fold probability generation
C. Strict leakage prevention (fold isolation)
D. Brier score calculation
E. Log Loss calculation
F. Expected Calibration Error (ECE) calculation
G. Maximum Calibration Error (MCE) calculation
H. Binning & empty bin handling
I. Reliability diagram generation
J. Binary threshold sweep
K. Decision threshold recommendation & caveat
L. Confidence vs error analysis (High-confidence error detection)
M. Calibration method comparison (None, Sigmoid, Isotonic)
N. Before vs after calibration trade-offs
O. Multiclass calibration decomposition
P. Multilabel calibration decomposition
Q. Regression NOT_APPLICABLE guard
R. Insufficient sample size handling (N < 30)
S. SQLite persistence & retrieval
T. Sequential ID generation (CR-XXXX)
U. Provenance lineage links
V. Cross-version calibration shift
W. Robustness stress calibration
X. REST API endpoints validation
Y. CLI smoke tests
Z. Determinism & reproducibility
"""

import os
import tempfile
import pytest
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.ml.benchmarking.benchmark_schema import (
    TASK_REGRESSION, TASK_BINARY, TASK_MULTICLASS, TASK_MULTILABEL
)
from src.ml.calibration.calibration_schema import (
    CalibrationStatus, CalibrationMethod, ProbabilityType,
    MINIMUM_CALIBRATION_SAMPLES, DEFAULT_CALIBRATION_BINS,
    MANDATORY_CALIBRATION_CAVEATS
)
from src.ml.calibration.calibration_evaluator import CalibrationEvaluator
from src.ml.calibration.oof_calibration_engine import OOFCalibrationEngine
from src.ml.calibration.calibration_method_comparator import CalibrationMethodComparator
from src.ml.calibration.calibration_runner import CalibrationRunner
from src.services.calibration_service import ModelCalibrationRegistry, ModelCalibrationService
from src.services.dataset_version_service import DatasetVersionRegistry
from src.ml.benchmarking.model_candidate_registry import ModelCandidateRegistry
from src.api import app


# -----------------------------------------------------------------------------
# FIXTURES
# -----------------------------------------------------------------------------

@pytest.fixture
def temp_db():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    DatasetVersionRegistry.init_db(path)
    ModelCalibrationRegistry.init_db(path)
    yield path
    try:
        os.remove(path)
    except Exception:
        pass


@pytest.fixture
def binary_df():
    np.random.seed(42)
    n = 60
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    cat = np.random.choice(["cat_A", "cat_B", "cat_C"], size=n)
    # Generate binary probabilities with sigmoid
    logits = 1.8 * x1 - 1.2 * x2 + 0.3
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (np.random.rand(n) < probs).astype(int)
    return pd.DataFrame({"feat_1": x1, "feat_2": x2, "category": cat, "target_bin": y})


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


@pytest.fixture
def regression_df():
    np.random.seed(42)
    n = 60
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    y = 3.5 * x1 - 2.0 * x2 + 50.0
    return pd.DataFrame({"feat_1": x1, "feat_2": x2, "target_reg": y})


# -----------------------------------------------------------------------------
# A. PROBABILITY SUPPORT DETECTION
# -----------------------------------------------------------------------------

def test_probability_support_detection():
    bin_models = ModelCandidateRegistry.get_supported_models(TASK_BINARY)
    assert len(bin_models) >= 3
    for m in bin_models:
        meta = ModelCandidateRegistry.get_model_metadata(TASK_BINARY, m)
        assert meta["supports_proba"] is True, f"Binary model '{m}' must support predict_proba"

    reg_models = ModelCandidateRegistry.get_supported_models(TASK_REGRESSION)
    for m in reg_models:
        meta = ModelCandidateRegistry.get_model_metadata(TASK_REGRESSION, m)
        assert meta["supports_proba"] is False, f"Regression model '{m}' must not claim probability support"


# -----------------------------------------------------------------------------
# B. OUT-OF-FOLD PROBABILITY GENERATION
# -----------------------------------------------------------------------------

def test_oof_probability_generation(binary_df):
    oof_res = OOFCalibrationEngine.generate_oof_predictions(
        df=binary_df,
        model_name="Random Forest Classifier",
        task_type=TASK_BINARY,
        target_col="target_bin",
        cv_folds=3,
        random_seed=42
    )
    assert oof_res["success"] is True
    assert oof_res["probability_type"] == ProbabilityType.PREDICT_PROBA.value
    assert len(oof_res["y_true_oof"]) == len(binary_df)
    assert len(oof_res["y_prob_oof"]) == len(binary_df)
    assert np.all(oof_res["y_prob_oof"] >= 0.0)
    assert np.all(oof_res["y_prob_oof"] <= 1.0)


# -----------------------------------------------------------------------------
# C. STRICT LEAKAGE PREVENTION (FOLD ISOLATION)
# -----------------------------------------------------------------------------

def test_leakage_prevention_fold_isolation(binary_df):
    # Introduce novel category only in latter half
    binary_df.loc[30:, "category"] = "unseen_cat_Z"
    oof_res = OOFCalibrationEngine.generate_oof_predictions(
        df=binary_df,
        model_name="Logistic Regression",
        task_type=TASK_BINARY,
        target_col="target_bin",
        cv_folds=3,
        random_seed=42
    )
    assert oof_res["success"] is True
    # Validation must succeed without raising UnseenCategoryError
    assert len(oof_res["y_prob_oof"]) == len(binary_df)


def test_version_evaluation_fits_only_reference_rows(binary_df, monkeypatch):
    reference = binary_df.iloc[:40].copy()
    evaluation = binary_df.iloc[40:].copy()
    fit_row_counts = []

    class RecordingModel:
        def fit(self, features, labels):
            fit_row_counts.append(len(labels))
            self.classes_ = np.unique(labels)
            return self

        def predict_proba(self, features):
            return np.tile([0.4, 0.6], (len(features), 1))

    monkeypatch.setattr(
        ModelCandidateRegistry,
        "instantiate_model",
        classmethod(lambda cls, task_type, model_name, random_seed: RecordingModel())
    )

    result = OOFCalibrationEngine.predict_evaluation_set(
        df_train=reference,
        df_eval=evaluation,
        model_name="Recording Model",
        task_type=TASK_BINARY,
        target_col="target_bin"
    )

    assert result["success"] is True
    assert fit_row_counts == [len(reference)]
    assert len(result["y_true"]) == len(evaluation)
    assert len(result["y_prob"]) == len(evaluation)


# -----------------------------------------------------------------------------
# D. BRIER SCORE CALCULATION
# -----------------------------------------------------------------------------

def test_brier_score_calculation():
    y_true = np.array([0, 1, 1, 0])
    y_prob = np.array([0.1, 0.9, 0.8, 0.2])
    # Expected: 1/4 * ((0.1-0)^2 + (0.9-1)^2 + (0.8-1)^2 + (0.2-0)^2)
    # = 1/4 * (0.01 + 0.01 + 0.04 + 0.04) = 0.10 / 4 = 0.025
    metrics = CalibrationEvaluator.compute_binary_metrics(y_true, y_prob)
    assert abs(metrics["brier_score"] - 0.025) < 1e-3


# -----------------------------------------------------------------------------
# E. LOG LOSS CALCULATION
# -----------------------------------------------------------------------------

def test_log_loss_calculation():
    y_true = np.array([0, 1])
    y_prob = np.array([0.1, 0.9])
    metrics = CalibrationEvaluator.compute_binary_metrics(y_true, y_prob)
    # Log loss should be -log(0.9) approx 0.1054
    assert metrics["log_loss"] > 0.0
    assert abs(metrics["log_loss"] - 0.1054) < 0.01


# -----------------------------------------------------------------------------
# F. EXPECTED CALIBRATION ERROR (ECE) CALCULATION
# -----------------------------------------------------------------------------

def test_ece_calculation():
    # Perfectly calibrated test: 10 observations with prob 0.7, exactly 7 are 1
    y_true = np.array([1, 1, 1, 1, 1, 1, 1, 0, 0, 0])
    y_prob = np.array([0.7] * 10)
    bins, ece, mce = CalibrationEvaluator.compute_reliability_bins(y_true, y_prob, n_bins=10)
    assert abs(ece - 0.0) < 1e-4
    assert abs(mce - 0.0) < 1e-4


# -----------------------------------------------------------------------------
# G. MAXIMUM CALIBRATION ERROR (MCE) CALCULATION
# -----------------------------------------------------------------------------

def test_mce_calculation():
    y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    # Severe miscalibration: prob 0.9 for zeroes, prob 0.1 for ones
    y_prob = np.array([0.95] * 5 + [0.05] * 5)
    bins, ece, mce = CalibrationEvaluator.compute_reliability_bins(y_true, y_prob, n_bins=10)
    assert mce > 0.80
    assert ece > 0.80


# -----------------------------------------------------------------------------
# H. BINNING & EMPTY BIN HANDLING
# -----------------------------------------------------------------------------

def test_binning_and_empty_bins():
    y_true = np.array([0, 1, 1, 0])
    y_prob = np.array([0.15, 0.18, 0.85, 0.88])
    bins, ece, mce = CalibrationEvaluator.compute_reliability_bins(y_true, y_prob, n_bins=10)
    assert len(bins) == 10
    empty_bins = [b for b in bins if b["is_empty"]]
    assert len(empty_bins) > 0
    for eb in empty_bins:
        assert eb["sample_count"] == 0
        assert eb["mean_confidence"] is None
        assert eb["calibration_gap"] is None


def test_sparse_occupied_bins_withhold_calibration_status():
    y_true = np.array([0, 1] + [0, 1] * 15)
    y_prob = np.array([0.05, 0.05] + [0.55] * 30)

    metrics = CalibrationEvaluator.compute_binary_metrics(y_true, y_prob)

    assert metrics["calibration_status"] == CalibrationStatus.INSUFFICIENT_EVIDENCE.value
    assert next(b for b in metrics["bins"] if b["sample_count"] == 2)["evidence_status"] == "INSUFFICIENT_BIN_EVIDENCE"


def test_invalid_probability_values_are_rejected():
    with pytest.raises(ValueError, match="probabilities must be finite values"):
        CalibrationEvaluator.compute_binary_metrics(np.array([0, 1]), np.array([0.2, 1.1]))


# -----------------------------------------------------------------------------
# I. RELIABILITY DIAGRAM GENERATION
# -----------------------------------------------------------------------------

def test_reliability_diagram_generation(binary_df):
    y_true = binary_df["target_bin"].values
    y_prob = np.linspace(0.05, 0.95, len(y_true))
    metrics = CalibrationEvaluator.compute_binary_metrics(y_true, y_prob)
    diagram = metrics["reliability_diagram"]
    assert len(diagram) > 0
    for pt in diagram:
        assert "mean_confidence" in pt
        assert "observed_frequency" in pt
        assert "sample_count" in pt
        assert 0.0 <= pt["mean_confidence"] <= 1.0
        assert 0.0 <= pt["observed_frequency"] <= 1.0


# -----------------------------------------------------------------------------
# J. BINARY THRESHOLD SWEEP
# -----------------------------------------------------------------------------

def test_binary_threshold_sweep():
    y_true = np.array([0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.1, 0.3, 0.4, 0.6, 0.8, 0.9])
    curve = CalibrationEvaluator.compute_threshold_curve(y_true, y_prob)
    sweep = curve["threshold_sweep"]
    assert len(sweep) == 9  # 0.10 to 0.90
    for pt in sweep:
        assert "threshold" in pt
        assert "precision" in pt
        assert "recall" in pt
        assert "f1" in pt
        assert "accuracy" in pt
        assert "specificity" in pt


# -----------------------------------------------------------------------------
# K. DECISION THRESHOLD RECOMMENDATION & CAVEAT
# -----------------------------------------------------------------------------

def test_decision_threshold_recommendation():
    y_true = np.array([0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.1, 0.3, 0.4, 0.6, 0.8, 0.9])
    curve = CalibrationEvaluator.compute_threshold_curve(y_true, y_prob)
    assert 0.10 <= curve["best_f1_threshold"] <= 0.90
    assert curve["best_observed_f1"] > 0.0
    assert "caveat" in curve
    assert "production" in curve["caveat"]


# -----------------------------------------------------------------------------
# L. CONFIDENCE VS ERROR ANALYSIS
# -----------------------------------------------------------------------------

def test_confidence_vs_error_analysis():
    # Construct scenario with high confidence but high error:
    # 5 samples with confidence 0.90, but ground truth is 0 (all errors!)
    y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    y_prob = np.array([0.90, 0.90, 0.90, 0.90, 0.90, 0.20, 0.20, 0.20, 0.20, 0.20])
    analysis = CalibrationEvaluator.analyze_confidence_vs_error(y_true, y_prob)
    assert len(analysis["buckets"]) == 5
    assert analysis["has_high_confidence_error"] is True
    assert analysis["high_confidence_error_rate"] == 1.0
    assert "Caution" in analysis["high_confidence_alert"]


def test_confidence_analysis_uses_confidence_for_both_classes():
    y_true = np.array([0, 1, 0, 1])
    y_prob = np.array([0.05, 0.95, 0.90, 0.10])

    analysis = CalibrationEvaluator.analyze_confidence_vs_error(y_true, y_prob)
    high_confidence = next(b for b in analysis["buckets"] if b["bucket"] == "80-100%")

    assert high_confidence["sample_count"] == 4
    assert high_confidence["average_confidence"] == 0.925
    assert high_confidence["error_rate"] == 0.5


# -----------------------------------------------------------------------------
# M. CALIBRATION METHOD COMPARISON (LEAK-FREE)
# -----------------------------------------------------------------------------

def test_calibration_method_comparison(binary_df):
    res = CalibrationMethodComparator.compare_calibration_methods(
        df=binary_df,
        model_name="Random Forest Classifier",
        task_type=TASK_BINARY,
        target_col="target_bin",
        cv_folds=3,
        random_seed=42
    )
    assert res["applicable"] is True
    methods = [m["method"] for m in res["methods_evaluated"]]
    assert CalibrationMethod.NONE.value in methods
    assert CalibrationMethod.SIGMOID.value in methods
    assert CalibrationMethod.ISOTONIC.value in methods
    assert len(res["trade_offs"]) == 2


# -----------------------------------------------------------------------------
# N. BEFORE VS AFTER CALIBRATION TRADE-OFF REPORTING
# -----------------------------------------------------------------------------

def test_before_after_trade_off_reporting(binary_df):
    res = CalibrationMethodComparator.compare_calibration_methods(
        df=binary_df,
        model_name="Logistic Regression",
        task_type=TASK_BINARY,
        target_col="target_bin",
        cv_folds=3,
        random_seed=42
    )
    trade_offs = res["trade_offs"]
    assert len(trade_offs) > 0
    for t in trade_offs:
        assert "delta_ece" in t
        assert "delta_f1" in t
        assert "trade_off_narrative" in t
        assert len(t["trade_off_narrative"]) > 10


# -----------------------------------------------------------------------------
# O. MULTICLASS CALIBRATION DECOMPOSITION
# -----------------------------------------------------------------------------

def test_multiclass_calibration_decomposition(multiclass_df):
    report = CalibrationRunner.run_calibration(
        df_ref=multiclass_df,
        model_name="Random Forest Classifier",
        task_type=TASK_MULTICLASS,
        target_col="target_multi",
        cv_folds=3,
        random_seed=42
    )
    assert report["success"] is True
    assert report["primary_calibration_metric"] == "Macro ECE"
    assert report["ece"] is not None
    assert report["brier_score"] is not None
    assert report["class_metrics"] is not None
    assert len(report["class_metrics"]) >= 3
    for c_name, c_data in report["class_metrics"].items():
        assert "ece" in c_data
        assert "brier_score" in c_data
        assert "bins" in c_data


# -----------------------------------------------------------------------------
# P. MULTILABEL CALIBRATION DECOMPOSITION
# -----------------------------------------------------------------------------

def test_multilabel_calibration_decomposition(multilabel_df):
    report = CalibrationRunner.run_calibration(
        df_ref=multilabel_df,
        model_name="Binary Relevance",
        task_type=TASK_MULTILABEL,
        multilabel_cols=["risk_1", "risk_2", "risk_3"],
        cv_folds=3,
        random_seed=42
    )
    assert report["success"] is True
    assert report["label_metrics"] is not None
    assert "risk_1" in report["label_metrics"]
    assert report["label_metrics"]["risk_1"]["ece"] is not None


# -----------------------------------------------------------------------------
# Q. REGRESSION NOT_APPLICABLE GUARD
# -----------------------------------------------------------------------------

def test_regression_not_applicable(regression_df):
    report = CalibrationRunner.run_calibration(
        df_ref=regression_df,
        model_name="Linear Regression",
        task_type=TASK_REGRESSION,
        target_col="target_reg"
    )
    assert report["success"] is True
    assert report["calibration_status"] == CalibrationStatus.NOT_APPLICABLE.value
    assert report["ece"] is None
    assert report["brier_score"] is None
    assert "NOT_APPLICABLE" in report["explanation"]


# -----------------------------------------------------------------------------
# R. INSUFFICIENT SAMPLE SIZE HANDLING (N < 30)
# -----------------------------------------------------------------------------

def test_insufficient_samples_handling(binary_df):
    small_df = binary_df.iloc[:20].copy()
    report = CalibrationRunner.run_calibration(
        df_ref=small_df,
        model_name="Random Forest Classifier",
        task_type=TASK_BINARY,
        target_col="target_bin",
        cv_folds=3
    )
    assert report["success"] is True
    assert report["calibration_status"] == CalibrationStatus.INSUFFICIENT_EVIDENCE.value


# -----------------------------------------------------------------------------
# S. SQLITE PERSISTENCE & RETRIEVAL
# -----------------------------------------------------------------------------

def test_sqlite_persistence_and_retrieval(temp_db, binary_df):
    ver_meta = DatasetVersionRegistry.register_version(
        df=binary_df,
        source_filename="test_cal_dataset.csv",
        db_path=temp_db
    )
    v_id = ver_meta["version_id"]

    report = ModelCalibrationService.run_and_save_calibration(
        reference_version_id=v_id,
        model_name="Random Forest Classifier",
        task_type=TASK_BINARY,
        target_col="target_bin",
        df_ref=binary_df,
        cv_folds=3,
        db_path=temp_db
    )
    rep_id = report["calibration_report_id"]
    assert rep_id.startswith("CR-")

    # Retrieve full report
    retrieved = ModelCalibrationRegistry.get_report(rep_id, db_path=temp_db)
    assert retrieved is not None
    assert retrieved["calibration_report_id"] == rep_id
    assert retrieved["model_name"] == "Random Forest Classifier"

    # Retrieve bins
    bins = ModelCalibrationRegistry.get_bins(rep_id, db_path=temp_db)
    assert len(bins) == 10

    # Retrieve thresholds
    thresholds = ModelCalibrationRegistry.get_thresholds(rep_id, db_path=temp_db)
    assert len(thresholds) == 9


# -----------------------------------------------------------------------------
# T. SEQUENTIAL ID GENERATION (CR-XXXX)
# -----------------------------------------------------------------------------

def test_sequential_report_id_generation(temp_db, binary_df):
    ver_meta = DatasetVersionRegistry.register_version(
        df=binary_df,
        source_filename="test_seq.csv",
        db_path=temp_db
    )
    v_id = ver_meta["version_id"]

    r1 = ModelCalibrationService.run_and_save_calibration(
        reference_version_id=v_id,
        model_name="Logistic Regression",
        task_type=TASK_BINARY,
        target_col="target_bin",
        df_ref=binary_df,
        cv_folds=3,
        db_path=temp_db
    )
    r2 = ModelCalibrationService.run_and_save_calibration(
        reference_version_id=v_id,
        model_name="Random Forest Classifier",
        task_type=TASK_BINARY,
        target_col="target_bin",
        df_ref=binary_df,
        cv_folds=3,
        db_path=temp_db
    )
    assert r1["calibration_report_id"] == "CR-0001"
    assert r2["calibration_report_id"] == "CR-0002"


# -----------------------------------------------------------------------------
# U. PROVENANCE LINEAGE LINKS
# -----------------------------------------------------------------------------

def test_provenance_lineage_links(temp_db, binary_df):
    ver_meta = DatasetVersionRegistry.register_version(
        df=binary_df,
        source_filename="test_lineage.csv",
        db_path=temp_db
    )
    v_id = ver_meta["version_id"]

    rep = ModelCalibrationService.run_and_save_calibration(
        reference_version_id=v_id,
        model_name="Logistic Regression",
        task_type=TASK_BINARY,
        target_col="target_bin",
        df_ref=binary_df,
        cv_folds=3,
        db_path=temp_db
    )
    lineage = DatasetVersionRegistry.get_lineage(v_id, db_path=temp_db)
    all_targets = [l["target_id"] for l in lineage.get("all_links", [])]
    assert rep["calibration_report_id"] in lineage.get("calibration_reports", []) or rep["calibration_report_id"] in all_targets


# -----------------------------------------------------------------------------
# V. CROSS-VERSION CALIBRATION SHIFT
# -----------------------------------------------------------------------------

def test_cross_version_calibration_shift(binary_df):
    df_eval = binary_df.copy()
    # Apply synthetic shift to evaluation set
    df_eval["feat_1"] = df_eval["feat_1"] + 2.0
    report = CalibrationRunner.run_calibration(
        df_ref=binary_df,
        model_name="Logistic Regression",
        task_type=TASK_BINARY,
        target_col="target_bin",
        df_eval=df_eval,
        cv_folds=3,
        random_seed=42
    )
    assert report["version_comparison"] is not None
    assert "delta_ece" in report["version_comparison"]
    assert "version_shift_narrative" in report["version_comparison"]


# -----------------------------------------------------------------------------
# W. ROBUSTNESS STRESS CALIBRATION
# -----------------------------------------------------------------------------

def test_robustness_stress_calibration(binary_df):
    report = CalibrationRunner.run_calibration(
        df_ref=binary_df,
        model_name="Random Forest Classifier",
        task_type=TASK_BINARY,
        target_col="target_bin",
        run_robustness_calibration=True,
        robustness_scenario="gaussian_noise",
        robustness_intensity=0.25,
        cv_folds=3,
        random_seed=42
    )
    assert report["robustness_calibration"] is not None
    assert report["robustness_calibration"]["scenario"] == "gaussian_noise"
    assert "perturbed_ece" in report["robustness_calibration"]
    assert "delta_ece" in report["robustness_calibration"]


# -----------------------------------------------------------------------------
# X. REST API ENDPOINTS VALIDATION
# -----------------------------------------------------------------------------

def test_api_endpoints(binary_df):
    client = TestClient(app)

    invalid_bins = client.post(
        "/api/model-calibration",
        data={"model_name": "Random Forest Classifier", "task_type": "binary", "n_bins": "0"}
    )
    assert invalid_bins.status_code == 422

    invalid_task = client.post(
        "/api/model-calibration",
        data={"model_name": "Random Forest Classifier", "task_type": "unknown"}
    )
    assert invalid_task.status_code == 400

    # 1. Run calibration endpoint with file upload
    csv_bytes = binary_df.to_csv(index=False).encode("utf-8")
    res = client.post(
        "/api/model-calibration",
        data={
            "model_name": "Random Forest Classifier",
            "task_type": "binary",
            "target": "target_bin",
            "cv_folds": "3"
        },
        files={"file": ("upload.csv", csv_bytes, "text/csv")}
    )
    assert res.status_code == 200, f"Response: {res.text}"
    report_data = res.json()
    rep_id = report_data["calibration_report_id"]
    assert rep_id.startswith("CR-")

    # 2. Get report endpoint
    res_get = client.get(f"/api/model-calibration/{rep_id}")
    assert res_get.status_code == 200
    assert res_get.json()["calibration_report_id"] == rep_id

    # 3. List reports endpoint
    res_list = client.get("/api/model-calibration")
    assert res_list.status_code == 200
    assert len(res_list.json()) > 0

    # 4. Get bins endpoint
    res_bins = client.get(f"/api/model-calibration/{rep_id}/bins")
    assert res_bins.status_code == 200
    assert len(res_bins.json()) == 10

    # 5. Get thresholds endpoint
    res_thresh = client.get(f"/api/model-calibration/{rep_id}/thresholds")
    assert res_thresh.status_code == 200
    assert len(res_thresh.json()) == 9

    # 6. Get comparison endpoint
    res_comp = client.get(f"/api/model-calibration/{rep_id}/comparison")
    assert res_comp.status_code == 200
    assert "method_comparison" in res_comp.json()


# -----------------------------------------------------------------------------
# Y. CLI SMOKE TESTS
# -----------------------------------------------------------------------------

def test_cli_smoke_tests(temp_db, binary_df):
    import subprocess
    import sys

    # Register version for CLI test
    ver_meta = DatasetVersionRegistry.register_version(
        df=binary_df,
        source_filename="cli_test.csv"
    )
    v_id = ver_meta["version_id"]
    os.makedirs("data", exist_ok=True)
    csv_file = os.path.join("data", f"{v_id}.csv")
    binary_df.to_csv(csv_file, index=False)

    try:
        # 1. Run calibrate-model
        cmd_cal = [
            sys.executable, "main.py", "calibrate-model",
            "--reference", v_id,
            "--model", "Logistic Regression",
            "--task", "binary",
            "--target", "target_bin",
            "--folds", "3"
        ]
        proc = subprocess.run(cmd_cal, capture_output=True, text=True)
        assert proc.returncode == 0, f"Stderr: {proc.stderr}"
        assert "MODEL CALIBRATION REPORT" in proc.stdout

        # 2. Run list-calibration
        cmd_list = [sys.executable, "main.py", "list-calibration"]
        proc_list = subprocess.run(cmd_list, capture_output=True, text=True)
        assert proc_list.returncode == 0
        assert "HISTORICAL MODEL CALIBRATION" in proc_list.stdout
    finally:
        if os.path.exists(csv_file):
            try:
                os.remove(csv_file)
            except Exception:
                pass


# -----------------------------------------------------------------------------
# Z. DETERMINISM & REPRODUCIBILITY
# -----------------------------------------------------------------------------

def test_determinism_and_reproducibility(binary_df):
    run_1 = CalibrationRunner.run_calibration(
        df_ref=binary_df,
        model_name="Random Forest Classifier",
        task_type=TASK_BINARY,
        target_col="target_bin",
        cv_folds=3,
        random_seed=42
    )
    run_2 = CalibrationRunner.run_calibration(
        df_ref=binary_df,
        model_name="Random Forest Classifier",
        task_type=TASK_BINARY,
        target_col="target_bin",
        cv_folds=3,
        random_seed=42
    )
    assert run_1["ece"] == run_2["ece"]
    assert run_1["brier_score"] == run_2["brier_score"]
    assert run_1["mce"] == run_2["mce"]
    assert run_1["threshold_curve"]["best_f1_threshold"] == run_2["threshold_curve"]["best_f1_threshold"]
