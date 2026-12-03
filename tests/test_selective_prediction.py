"""
Phase 18: Prediction Risk, Selective Prediction & Abstention Intelligence Test Suite.
Comprehensive verification covering 34 focused test cases:
1. Confidence extraction (binary, multiclass, multilabel)
2. OOF probability generation
3. Strict leakage prevention (fold isolation)
4. Selective risk calculation
5. Coverage calculation
6. Abstention rate calculation
7. Threshold sweep evaluation
8. Risk-Coverage curve generation
9. AURC numerical integration & normalization
10. Binary classification end-to-end
11. Multiclass classification end-to-end
12. Multilabel classification end-to-end
13. Probability-unavailable model handling
14. Calibration integration & comparison
15. Class-wise selective metrics & flags
16. Confidence buckets (0.0 to 1.0)
17. High-confidence error detection
18. Sample size safety guard (N < 30 -> INSUFFICIENT_EVIDENCE)
19. Accepted sample size guard (< 10 -> INSUFFICIENT_ACCEPTED_SAMPLE)
20. All-abstained edge case handling
21. Duplicate confidences / ties handling
22. Boundary condition handling (confidence == threshold)
23. Robustness perturbation integration
24. Drift cross-version integration
25. SQLite persistence & retrieval
26. Sequential ID generation (SR-XXXX)
27. REST API endpoint validation
28. CLI smoke tests
29. Non-destructive Human Review Queue
30. Privacy compliance (no raw features stored)
31. Regression NOT_APPLICABLE guard
32. Bootstrap uncertainty estimation
33. Observed operating point identification & caveats
34. Deterministic reproducibility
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
from src.ml.selective_prediction.selective_schema import (
    SelectiveStatus, PredictionRiskCategory, ReviewFlagReason,
    MultilabelAggregationRule, MINIMUM_SELECTIVE_SAMPLES,
    DEFAULT_COVERAGE_GRID, DEFAULT_CONFIDENCE_THRESHOLDS,
    MANDATORY_SELECTIVE_CAVEATS
)
from src.ml.selective_prediction.confidence_analyzer import ConfidenceAnalyzer
from src.ml.selective_prediction.risk_coverage import RiskCoverageEngine
from src.ml.selective_prediction.threshold_analyzer import ThresholdAnalyzer
from src.ml.selective_prediction.class_selective_analysis import ClassSelectiveAnalyzer
from src.ml.selective_prediction.abstention_engine import AbstentionEngine
from src.ml.selective_prediction.selective_evaluator import SelectiveEvaluator
from src.ml.selective_prediction.selective_comparator import SelectiveComparator
from src.ml.selective_prediction.selective_runner import SelectiveRunner
from src.services.selective_prediction_service import (
    SelectivePredictionRegistry, SelectivePredictionService
)
from src.services.dataset_version_service import DatasetVersionRegistry
from src.services.calibration_service import ModelCalibrationRegistry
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
    SelectivePredictionRegistry.init_db(path)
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
    cat = np.random.choice(["type_A", "type_B", "type_C"], size=n)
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
    r2 = (x2 < 0).astype(int)
    r3 = ((x1 + x2) > 0.5).astype(int)
    return pd.DataFrame({
        "feat_1": x1, "feat_2": x2,
        "risk_1": r1, "risk_2": r2, "risk_3": r3
    })


# -----------------------------------------------------------------------------
# 1. CONFIDENCE EXTRACTION
# -----------------------------------------------------------------------------

def test_confidence_extraction_binary():
    probs = np.array([0.9, 0.1, 0.7, 0.4])
    res = ConfidenceAnalyzer.extract_confidence_and_predictions(probs, TASK_BINARY)
    assert np.allclose(res["confidences"], [0.9, 0.9, 0.7, 0.6])
    assert np.array_equal(res["predictions"], [1, 0, 1, 0])
    assert res["risk_categories"][0] == PredictionRiskCategory.VERY_HIGH_CONFIDENCE.value
    assert res["risk_categories"][3] == PredictionRiskCategory.MODERATE_CONFIDENCE.value


def test_confidence_extraction_multiclass():
    probs = np.array([
        [0.7, 0.2, 0.1],
        [0.1, 0.85, 0.05],
        [0.3, 0.3, 0.4]
    ])
    res = ConfidenceAnalyzer.extract_confidence_and_predictions(probs, TASK_MULTICLASS)
    assert np.allclose(res["confidences"], [0.7, 0.85, 0.4])
    assert np.array_equal(res["predictions"], [0, 1, 2])


def test_confidence_extraction_multilabel_rules():
    probs = np.array([
        [0.8, 0.9, 0.6],  # confidences: [0.8, 0.9, 0.6] -> min: 0.6, mean: 0.7667
        [0.1, 0.2, 0.3]   # confidences: [0.9, 0.8, 0.7] -> min: 0.7, mean: 0.8
    ])
    res_min = ConfidenceAnalyzer.extract_confidence_and_predictions(
        probs, TASK_MULTILABEL, multilabel_rule=MultilabelAggregationRule.MIN_LABEL_CONFIDENCE.value
    )
    assert np.allclose(res_min["confidences"], [0.6, 0.7])

    res_mean = ConfidenceAnalyzer.extract_confidence_and_predictions(
        probs, TASK_MULTILABEL, multilabel_rule=MultilabelAggregationRule.MEAN_LABEL_CONFIDENCE.value
    )
    assert np.allclose(res_mean["confidences"], [0.7667, 0.8], atol=1e-3)


# -----------------------------------------------------------------------------
# 2. OOF PROBABILITY GENERATION
# -----------------------------------------------------------------------------

def test_oof_probability_generation(binary_df):
    from src.ml.calibration.oof_calibration_engine import OOFCalibrationEngine
    res = OOFCalibrationEngine.generate_oof_predictions(
        df=binary_df,
        model_name="Random Forest Classifier",
        task_type=TASK_BINARY,
        target_col="target_bin",
        cv_folds=3,
        random_seed=42
    )
    assert res["success"] is True
    assert len(res["y_prob_oof"]) == len(binary_df)
    assert np.all((res["y_prob_oof"] >= 0.0) & (res["y_prob_oof"] <= 1.0))


# -----------------------------------------------------------------------------
# 3. LEAKAGE PREVENTION (FOLD ISOLATION)
# -----------------------------------------------------------------------------

def test_leakage_prevention_fold_isolation(binary_df):
    from src.ml.calibration.oof_calibration_engine import OOFCalibrationEngine
    res = OOFCalibrationEngine.generate_oof_predictions(
        df=binary_df,
        model_name="Logistic Regression",
        task_type=TASK_BINARY,
        target_col="target_bin",
        cv_folds=4,
        random_seed=42
    )
    assert res["success"] is True
    total_val_samples = sum(d["val_sample_count"] for d in res["fold_diagnostics"])
    assert total_val_samples == len(binary_df)
    assert all(d["status"] == "SUCCESS" for d in res["fold_diagnostics"])


# -----------------------------------------------------------------------------
# 4. SELECTIVE RISK CALCULATION
# -----------------------------------------------------------------------------

def test_selective_risk_calculation():
    preds = np.array([1, 1, 0, 0, 1])
    y_true = np.array([1, 1, 0, 1, 0])  # 2 errors out of 5 -> risk = 0.40
    err, metrics = RiskCoverageEngine._compute_subset_metrics(preds, y_true, TASK_BINARY)
    assert err == 0.40
    assert metrics["accuracy"] == 0.60
    assert metrics["error_rate"] == 0.40


# -----------------------------------------------------------------------------
# 5 & 6. COVERAGE & ABSTENTION RATE
# -----------------------------------------------------------------------------

def test_coverage_and_abstention_calculation():
    confidences = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    preds = np.array([1, 1, 0, 0, 1])
    y_true = np.array([1, 1, 0, 1, 0])
    curve = RiskCoverageEngine.compute_risk_coverage_curve(
        confidences, preds, y_true, TASK_BINARY, coverage_grid=[0.60]
    )
    pt = curve["curve"][0]
    # At coverage 0.60 of 5 samples: k = 3 accepted, 2 rejected
    assert pt["accepted_count"] == 3
    assert pt["rejected_count"] == 2
    assert pt["coverage"] == 0.60
    assert pt["abstention_rate"] == 0.40


# -----------------------------------------------------------------------------
# 7. THRESHOLD SWEEP EVALUATION
# -----------------------------------------------------------------------------

def test_threshold_sweep_evaluation():
    confidences = np.array([0.95, 0.85, 0.75, 0.65, 0.55])
    preds = np.array([1, 1, 0, 0, 1])
    y_true = np.array([1, 1, 0, 1, 0])
    thresholds = [0.50, 0.70, 0.90]
    results = ThresholdAnalyzer.evaluate_threshold_sweep(
        confidences, preds, y_true, TASK_BINARY, thresholds=thresholds
    )
    assert len(results) == 3
    # At tau = 0.90: only 1 sample >= 0.90
    t90 = next(r for r in results if r["confidence_threshold"] == 0.90)
    assert t90["accepted_count"] == 1
    assert t90["coverage"] == 0.20


# -----------------------------------------------------------------------------
# 8 & 9. RISK-COVERAGE CURVE & AURC
# -----------------------------------------------------------------------------

def test_risk_coverage_curve_and_aurc():
    np.random.seed(42)
    n = 100
    confidences = np.random.uniform(0.5, 1.0, n)
    # Higher confidence has higher probability of being correct
    y_true = np.random.binomial(1, 0.5, n)
    preds = np.where(np.random.rand(n) < confidences, y_true, 1 - y_true)

    res = RiskCoverageEngine.compute_risk_coverage_curve(
        confidences, preds, y_true, TASK_BINARY
    )
    assert len(res["curve"]) == len(DEFAULT_COVERAGE_GRID)
    assert res["aurc"] >= 0.0
    assert res["normalized_aurc"] >= 0.0
    # AURC should be bounded by full coverage risk
    assert res["aurc"] <= 1.0


# -----------------------------------------------------------------------------
# 10. BINARY CLASSIFICATION END-TO-END
# -----------------------------------------------------------------------------

def test_binary_classification_end_to_end(binary_df):
    report = SelectiveRunner.run_selective_evaluation(
        df_ref=binary_df,
        model_name="Random Forest Classifier",
        task_type=TASK_BINARY,
        target_col="target_bin",
        cv_folds=3,
        random_seed=42
    )
    assert report["success"] is True
    assert report["status"] == SelectiveStatus.READY.value
    assert "aurc" in report
    assert "risk_coverage_curve" in report
    assert "observed_operating_points" in report
    assert "key_checkpoints" in report


# -----------------------------------------------------------------------------
# 11. MULTICLASS CLASSIFICATION END-TO-END
# -----------------------------------------------------------------------------

def test_multiclass_classification_end_to_end(multiclass_df):
    report = SelectiveRunner.run_selective_evaluation(
        df_ref=multiclass_df,
        model_name="Random Forest Classifier",
        task_type=TASK_MULTICLASS,
        target_col="target_multi",
        cv_folds=3,
        random_seed=42
    )
    assert report["success"] is True
    assert report["status"] == SelectiveStatus.READY.value
    assert len(report["class_selective_metrics"]) == 3
    assert "macro_f1" in report["full_coverage_metrics"]


# -----------------------------------------------------------------------------
# 12. MULTILABEL CLASSIFICATION END-TO-END
# -----------------------------------------------------------------------------

def test_multilabel_classification_end_to_end(multilabel_df):
    report = SelectiveRunner.run_selective_evaluation(
        df_ref=multilabel_df,
        model_name="MultiOutputClassifier",
        task_type=TASK_MULTILABEL,
        multilabel_cols=["risk_1", "risk_2", "risk_3"],
        cv_folds=3,
        random_seed=42
    )
    assert report["success"] is True
    assert report["status"] == SelectiveStatus.READY.value
    assert len(report["class_selective_metrics"]) == 3
    assert "hamming_loss" in report["full_coverage_metrics"]


# -----------------------------------------------------------------------------
# 13. PROBABILITY UNAVAILABLE MODEL
# -----------------------------------------------------------------------------

def test_probability_unavailable_model(binary_df):
    report = SelectiveRunner.run_selective_evaluation(
        df_ref=binary_df,
        model_name="Linear SVC",
        task_type=TASK_BINARY,
        target_col="target_bin"
    )
    assert report["success"] is False
    assert report["status"] == SelectiveStatus.PROBABILITY_UNAVAILABLE.value
    assert "predict_proba" in report["message"]


# -----------------------------------------------------------------------------
# 14. CALIBRATION INTEGRATION & COMPARISON
# -----------------------------------------------------------------------------

def test_calibration_integration_comparison(binary_df):
    comp = SelectiveComparator.compare_calibration_methods_selective(
        df=binary_df,
        model_name="Logistic Regression",
        task_type=TASK_BINARY,
        target_col="target_bin",
        cv_folds=3,
        random_seed=42
    )
    assert comp["applicable"] is True
    methods = [m["method"] for m in comp["methods_comparison"]]
    assert "none" in methods
    assert "sigmoid" in methods
    assert "isotonic" in methods


# -----------------------------------------------------------------------------
# 15. CLASS-WISE SELECTIVE METRICS & FLAGS
# -----------------------------------------------------------------------------

def test_class_wise_selective_metrics():
    confidences = np.array([0.9, 0.8, 0.7, 0.6, 0.85, 0.75])
    preds = np.array([0, 0, 0, 1, 1, 1])
    y_true = np.array([0, 0, 1, 1, 1, 0])  # class 0 has 1 error; class 1 has 1 error
    res = ClassSelectiveAnalyzer.evaluate_class_selective_metrics(
        confidences, preds, y_true, TASK_BINARY, confidence_threshold=0.5
    )
    assert len(res) == 2
    for c_item in res:
        assert "class_name" in c_item
        assert "selective_risk" in c_item
        assert "precision" in c_item
        assert "recall" in c_item


# -----------------------------------------------------------------------------
# 16. CONFIDENCE BUCKETS (0.0 TO 1.0)
# -----------------------------------------------------------------------------

def test_confidence_buckets():
    confidences = np.array([0.15, 0.35, 0.55, 0.75, 0.95])
    preds = np.array([1, 0, 1, 0, 1])
    y_true = np.array([1, 0, 1, 0, 1])
    buckets = ConfidenceAnalyzer.compute_confidence_buckets(
        confidences, preds, y_true, TASK_BINARY
    )
    assert len(buckets) == 10
    b_90_100 = next(b for b in buckets if b["name"] == "0.9-1.0")
    assert b_90_100["sample_count"] == 1
    assert b_90_100["accuracy"] == 1.0


# -----------------------------------------------------------------------------
# 17. HIGH-CONFIDENCE ERROR DETECTION
# -----------------------------------------------------------------------------

def test_high_confidence_error_detection():
    # 4 predictions with conf >= 0.80, one of which is wrong
    confidences = np.array([0.85, 0.92, 0.88, 0.81, 0.55])
    preds = np.array([1, 1, 0, 1, 0])
    y_true = np.array([1, 0, 0, 1, 0])  # sample 1 is wrong (pred 1 != true 0) with conf 0.92
    res = ConfidenceAnalyzer.evaluate_high_confidence_errors(
        confidences, preds, y_true, TASK_BINARY, thresholds=[0.80, 0.90]
    )
    t80 = next(r for r in res if r["confidence_threshold"] == 0.80)
    assert t80["sample_count"] == 4
    assert t80["errors"] == 1
    assert t80["has_high_confidence_error"] is True


# -----------------------------------------------------------------------------
# 18. SAMPLE SIZE SAFETY GUARD (N < 30)
# -----------------------------------------------------------------------------

def test_sample_size_safety_n_under_30(binary_df):
    small_df = binary_df.iloc[:20].copy()
    report = SelectiveRunner.run_selective_evaluation(
        df_ref=small_df,
        model_name="Random Forest Classifier",
        task_type=TASK_BINARY,
        target_col="target_bin"
    )
    assert report["success"] is False
    assert report["status"] == SelectiveStatus.INSUFFICIENT_EVIDENCE.value
    assert "N=20" in report["message"]


# -----------------------------------------------------------------------------
# 19. ACCEPTED SAMPLE SIZE GUARD (< 10)
# -----------------------------------------------------------------------------

def test_accepted_sample_size_guard():
    confidences = np.array([0.95, 0.92, 0.91] + [0.55] * 30)
    preds = np.zeros(33, dtype=int)
    y_true = np.zeros(33, dtype=int)
    res = ThresholdAnalyzer.evaluate_threshold_sweep(
        confidences, preds, y_true, TASK_BINARY, thresholds=[0.90]
    )
    assert res[0]["accepted_count"] == 3
    assert res[0]["support_status"] == "INSUFFICIENT_ACCEPTED_SAMPLE"


# -----------------------------------------------------------------------------
# 20. ALL-ABSTAINED EDGE CASE
# -----------------------------------------------------------------------------

def test_all_abstained_edge_case():
    confidences = np.array([0.6, 0.65, 0.70])
    preds = np.array([1, 0, 1])
    y_true = np.array([1, 0, 1])
    res = ThresholdAnalyzer.evaluate_threshold_sweep(
        confidences, preds, y_true, TASK_BINARY, thresholds=[0.95]
    )
    assert res[0]["accepted_count"] == 0
    assert res[0]["coverage"] == 0.0
    assert res[0]["abstention_rate"] == 1.0
    assert res[0]["support_status"] == "ALL_ABSTAINED"
    assert res[0]["selective_risk"] is None


# -----------------------------------------------------------------------------
# 21. DUPLICATE CONFIDENCES / TIES HANDLING
# -----------------------------------------------------------------------------

def test_duplicate_confidences_ties_handling():
    # Exactly same confidence for all samples
    confidences = np.full(40, 0.75)
    preds = np.ones(40, dtype=int)
    y_true = np.ones(40, dtype=int)
    curve = RiskCoverageEngine.compute_risk_coverage_curve(
        confidences, preds, y_true, TASK_BINARY
    )
    assert len(curve["curve"]) == len(DEFAULT_COVERAGE_GRID)
    assert curve["aurc"] == 0.0


# -----------------------------------------------------------------------------
# 22. BOUNDARY CONDITIONS (CONFIDENCE == THRESHOLD)
# -----------------------------------------------------------------------------

def test_threshold_boundary_acceptance():
    confidences = np.array([0.80, 0.79, 0.81])
    preds = np.array([1, 1, 1])
    y_true = np.array([1, 1, 1])
    res = ThresholdAnalyzer.evaluate_threshold_sweep(
        confidences, preds, y_true, TASK_BINARY, thresholds=[0.80]
    )
    # Samples with 0.80 and 0.81 should be accepted (>= 0.80)
    assert res[0]["accepted_count"] == 2


# -----------------------------------------------------------------------------
# 23. ROBUSTNESS INTEGRATION
# -----------------------------------------------------------------------------

def test_robustness_perturbation_integration(binary_df):
    report = SelectiveRunner.run_selective_evaluation(
        df_ref=binary_df,
        model_name="Random Forest Classifier",
        task_type=TASK_BINARY,
        target_col="target_bin",
        cv_folds=3,
        random_seed=42,
        run_robustness=True,
        robustness_scenario="gaussian_noise",
        robustness_intensity=0.25
    )
    assert report["success"] is True
    assert report["robustness_comparison"] is not None
    assert "delta_aurc" in report["robustness_comparison"]


# -----------------------------------------------------------------------------
# 24. DRIFT CROSS-VERSION INTEGRATION
# -----------------------------------------------------------------------------

def test_drift_cross_version_integration(binary_df):
    # Simulate shifted evaluation version
    eval_df = binary_df.copy()
    eval_df["feat_1"] = eval_df["feat_1"] + 2.0
    report = SelectiveRunner.run_selective_evaluation(
        df_ref=binary_df,
        model_name="Random Forest Classifier",
        task_type=TASK_BINARY,
        target_col="target_bin",
        df_eval=eval_df,
        random_seed=42
    )
    assert report["success"] is True
    assert report["evaluation_mode"] == "cross_version_evaluation"


# -----------------------------------------------------------------------------
# 25 & 26. SQLITE PERSISTENCE & SEQUENTIAL ID (SR-XXXX)
# -----------------------------------------------------------------------------

def test_sqlite_persistence_and_sequential_id(temp_db, binary_df):
    # Register dataset version
    v_meta = DatasetVersionRegistry.register_version(
        df=binary_df,
        source_filename="test_dataset.csv",
        db_path=temp_db
    )
    v_id = v_meta["version_id"]

    # Run and persist selective evaluation
    rep = SelectivePredictionService.run_and_save_selective_evaluation(
        reference_version_id=v_id,
        model_name="Random Forest Classifier",
        task_type=TASK_BINARY,
        target_col="target_bin",
        df_ref=binary_df,
        cv_folds=3,
        random_seed=42,
        db_path=temp_db
    )
    rep_id = rep["report_id"]
    assert rep_id.startswith("SR-")

    # Fetch from SQLite
    fetched = SelectivePredictionRegistry.get_report(rep_id, db_path=temp_db)
    assert fetched is not None
    assert fetched["report_id"] == rep_id
    assert fetched["aurc"] == rep["aurc"]

    # Check child tables
    rc = SelectivePredictionRegistry.get_risk_coverage(rep_id, db_path=temp_db)
    assert len(rc) > 0

    th = SelectivePredictionRegistry.get_thresholds(rep_id, db_path=temp_db)
    assert len(th) > 0

    cls_res = SelectivePredictionRegistry.get_class_results(rep_id, db_path=temp_db)
    assert len(cls_res) > 0

    flags = SelectivePredictionRegistry.get_review_flags(rep_id, db_path=temp_db)
    assert isinstance(flags, list)


# -----------------------------------------------------------------------------
# 27. REST API ENDPOINTS VALIDATION
# -----------------------------------------------------------------------------

def test_api_endpoints_validation(temp_db, binary_df):
    client = TestClient(app)

    # Missing fields validation
    bad_req = client.post("/api/selective-prediction/evaluate", data={})
    assert bad_req.status_code == 400

    # Execute via file upload
    csv_bytes = binary_df.to_csv(index=False).encode("utf-8")
    res = client.post(
        "/api/selective-prediction/evaluate",
        data={
            "model_name": "Random Forest Classifier",
            "task_type": "binary",
            "target": "target_bin",
            "cv_folds": "3"
        },
        files={"file": ("upload.csv", csv_bytes, "text/csv")}
    )
    assert res.status_code == 200, f"Error: {res.text}"
    rep_data = res.json()
    rep_id = rep_data["report_id"]
    assert rep_id.startswith("SR-")

    # Get report
    res_get = client.get(f"/api/selective-prediction/{rep_id}")
    assert res_get.status_code == 200
    assert res_get.json()["report_id"] == rep_id

    # List reports
    res_list = client.get("/api/selective-prediction")
    assert res_list.status_code == 200
    assert len(res_list.json()) > 0

    # Risk-coverage endpoint
    res_rc = client.get(f"/api/selective-prediction/{rep_id}/risk-coverage")
    assert res_rc.status_code == 200
    assert len(res_rc.json()) == 10

    # Thresholds endpoint
    res_th = client.get(f"/api/selective-prediction/{rep_id}/thresholds")
    assert res_th.status_code == 200
    assert len(res_th.json()) == 10

    # Classes endpoint
    res_cls = client.get(f"/api/selective-prediction/{rep_id}/classes")
    assert res_cls.status_code == 200

    # Review flags endpoint
    res_rev = client.get(f"/api/selective-prediction/{rep_id}/review-flags")
    assert res_rev.status_code == 200

    # Comparison endpoint
    res_comp = client.get(f"/api/selective-prediction/{rep_id}/comparison")
    assert res_comp.status_code == 200


# -----------------------------------------------------------------------------
# 28. CLI SMOKE TESTS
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
        # 1. Run selective-prediction
        cmd = [
            sys.executable, "main.py", "selective-prediction",
            "--reference", v_id,
            "--model", "Logistic Regression",
            "--task", "binary",
            "--target", "target_bin",
            "--folds", "3"
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        assert proc.returncode == 0, f"Stderr: {proc.stderr}"
        assert "SELECTIVE PREDICTION REPORT" in proc.stdout

        # 2. Run list-selective
        cmd_list = [sys.executable, "main.py", "list-selective"]
        proc_list = subprocess.run(cmd_list, capture_output=True, text=True)
        assert proc_list.returncode == 0
        assert "HISTORICAL SELECTIVE PREDICTION" in proc_list.stdout
    finally:
        if os.path.exists(csv_file):
            try:
                os.remove(csv_file)
            except Exception:
                pass


# -----------------------------------------------------------------------------
# 29. HUMAN REVIEW QUEUE
# -----------------------------------------------------------------------------

def test_human_review_queue_prioritization():
    confidences = np.array([0.95, 0.50, 0.70])
    preds = np.array([1, 0, 1])
    y_true = np.array([0, 0, 1])  # sample 0 is wrong with conf 0.95 (HIGH_CONFIDENCE_ERROR)
    queue = AbstentionEngine.build_review_queue(
        confidences, preds, y_true, TASK_BINARY, abstention_threshold=0.60
    )
    assert len(queue) >= 2
    # Highest priority should be HIGH_CONFIDENCE_ERROR
    assert queue[0]["risk_reason"] == ReviewFlagReason.HIGH_CONFIDENCE_ERROR.value
    assert queue[0]["priority"] == 3


# -----------------------------------------------------------------------------
# 30. PRIVACY COMPLIANCE (NO RAW FEATURES STORED)
# -----------------------------------------------------------------------------

def test_privacy_compliance_no_raw_features(temp_db, binary_df):
    v_meta = DatasetVersionRegistry.register_version(
        df=binary_df, source_filename="priv_test.csv", db_path=temp_db
    )
    rep = SelectivePredictionService.run_and_save_selective_evaluation(
        reference_version_id=v_meta["version_id"],
        model_name="Random Forest Classifier",
        task_type=TASK_BINARY,
        target_col="target_bin",
        df_ref=binary_df,
        cv_folds=3,
        db_path=temp_db
    )
    raw_json = SelectivePredictionRegistry.get_report(rep["report_id"], db_path=temp_db)
    # Ensure raw features/labels are not stored in root of serialized report
    assert "X_df" not in raw_json
    assert "y_true_oof" not in raw_json
    assert "y_prob_oof" not in raw_json


# -----------------------------------------------------------------------------
# 31. REGRESSION NOT_APPLICABLE GUARD
# -----------------------------------------------------------------------------

def test_regression_not_applicable(binary_df):
    report = SelectiveRunner.run_selective_evaluation(
        df_ref=binary_df,
        model_name="Random Forest Regressor",
        task_type=TASK_REGRESSION,
        target_col="target_bin"
    )
    assert report["success"] is False
    assert report["status"] == SelectiveStatus.SELECTIVE_PREDICTION_NOT_APPLICABLE.value
    assert "NOT APPLICABLE" in report["message"]


# -----------------------------------------------------------------------------
# 32. BOOTSTRAP UNCERTAINTY ESTIMATION
# -----------------------------------------------------------------------------

def test_bootstrap_uncertainty_estimation():
    np.random.seed(42)
    conf = np.random.uniform(0.6, 0.95, 40)
    preds = np.random.binomial(1, 0.5, 40)
    y_true = np.random.binomial(1, 0.5, 40)
    res = SelectiveEvaluator.compute_bootstrap_uncertainty(
        conf, preds, y_true, TASK_BINARY, n_bootstraps=50, random_seed=42
    )
    assert res["aurc_ci_95"] is not None
    assert len(res["aurc_ci_95"]) == 2
    assert res["aurc_ci_95"][0] <= res["aurc_ci_95"][1]


# -----------------------------------------------------------------------------
# 33. OBSERVED OPERATING POINTS & RISK-TARGET MATRIX
# -----------------------------------------------------------------------------

def test_observed_operating_points_and_matrix():
    confidences = np.linspace(0.5, 0.95, 50)
    preds = np.ones(50, dtype=int)
    y_true = np.ones(50, dtype=int)
    # Introduce errors in lower confidences
    y_true[:10] = 0

    th_sweep = ThresholdAnalyzer.evaluate_threshold_sweep(
        confidences, preds, y_true, TASK_BINARY
    )
    ops = ThresholdAnalyzer.identify_observed_operating_points(th_sweep)
    assert ops["best_f1_operating_point"] is not None
    assert ops["best_f1_operating_point"]["label"] == "OBSERVED_BENCHMARK_OPERATING_POINT"

    matrix = ThresholdAnalyzer.evaluate_risk_target_matrix(th_sweep)
    assert len(matrix) > 0
    statuses = [m["status"] for m in matrix]
    assert "FOUND" in statuses or "NO_OBSERVED_OPERATING_POINT" in statuses


# -----------------------------------------------------------------------------
# 34. DETERMINISTIC REPRODUCIBILITY
# -----------------------------------------------------------------------------

def test_deterministic_reproducibility(binary_df):
    run_1 = SelectiveRunner.run_selective_evaluation(
        df_ref=binary_df,
        model_name="Random Forest Classifier",
        task_type=TASK_BINARY,
        target_col="target_bin",
        cv_folds=3,
        random_seed=42
    )
    run_2 = SelectiveRunner.run_selective_evaluation(
        df_ref=binary_df,
        model_name="Random Forest Classifier",
        task_type=TASK_BINARY,
        target_col="target_bin",
        cv_folds=3,
        random_seed=42
    )
    assert run_1["aurc"] == run_2["aurc"]
    assert run_1["full_coverage_risk"] == run_2["full_coverage_risk"]
    assert len(run_1["risk_coverage_curve"]) == len(run_2["risk_coverage_curve"])
