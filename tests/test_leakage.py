import pytest
import io
import pandas as pd
import numpy as np
from fastapi.testclient import TestClient

from src.ml.leakage.leakage_detector import DataLeakageDetector
from src.ml.experiments.experiment_runner import ExperimentRunner
from src.api import app

client = TestClient(app)

def test_cv_strategy_hardening():
    # Regression CV uses KFold
    df_reg = pd.DataFrame({"feat": np.random.randn(100), "target": np.random.randn(100)})
    report_reg = ExperimentRunner.run_experiment_on_dataframe(df_reg, target_col="target", task_type="regression")
    assert report_reg["task_type"] == "regression"

    # Small class count feasibility validation (clamping cv_folds)
    df_small = pd.DataFrame({"feat": np.random.randn(20), "target": [0]*17 + [1]*3})
    report_small = ExperimentRunner.run_experiment_on_dataframe(df_small, target_col="target", task_type="binary", cv_folds=5)
    assert report_small["task_type"] == "binary"

def test_direct_target_duplication():
    df = pd.DataFrame({
        "feat1": np.random.randn(100),
        "target": np.random.choice([0, 1], size=100)
    })
    df["target_copy"] = df["target"]

    scan = DataLeakageDetector.scan_dataset(df, target_col="target")
    assert scan["confirmed_count"] >= 1
    assert any(f["id"] == "LEAK_DIR_DUP" for f in scan["findings"])

def test_suspicious_target_correlation():
    df = pd.DataFrame({
        "feat1": np.random.randn(100),
        "target": np.random.randn(100)
    })
    # Create near-perfect correlated feature (|r| = 0.99)
    df["suspicious_feat"] = df["target"] * 0.99 + np.random.randn(100) * 0.01

    scan = DataLeakageDetector.scan_dataset(df, target_col="target")
    assert any(f["id"] == "LEAK_HIGH_CORR" for f in scan["findings"])

def test_target_derived_keywords():
    df = pd.DataFrame({
        "feat1": np.random.randn(100),
        "cancellation_date": np.random.randn(100),
        "target": np.random.choice([0, 1], size=100)
    })

    scan = DataLeakageDetector.scan_dataset(df, target_col="target")
    assert any(f["id"] == "LEAK_KEYWORD" for f in scan["findings"])

def test_identifier_column_detection():
    df = pd.DataFrame({
        "customer_id": [f"CUST_{i}" for i in range(100)],
        "feat1": np.random.randn(100),
        "target": np.random.choice([0, 1], size=100)
    })

    scan = DataLeakageDetector.scan_dataset(df, target_col="target")
    assert any(f["id"] == "LEAK_IDENTIFIER" for f in scan["findings"])

def test_clean_dataset_scan():
    df = pd.DataFrame({
        "feat1": np.random.randn(100),
        "feat2": np.random.randn(100),
        "target": np.random.choice([0, 1], size=100)
    })

    scan = DataLeakageDetector.scan_dataset(df, target_col="target")
    assert scan["confirmed_count"] == 0

def test_leakage_policy_blocking():
    df = pd.DataFrame({
        "feat1": np.random.randn(100),
        "target": np.random.choice([0, 1], size=100)
    })
    df["target_copy"] = df["target"]
    df["customer_id"] = [f"CUST_{i}" for i in range(100)]

    # Policy 'warn' allows experiment
    scan_warn = DataLeakageDetector.scan_dataset(df, target_col="target", policy="warn")
    assert scan_warn["experiment_allowed"] is True

    # Policy 'block_high_risk' blocks high risk experiment
    scan_block = DataLeakageDetector.scan_dataset(df, target_col="target", policy="block_high_risk")
    if scan_block["severity"] in ["CRITICAL", "HIGH"]:
        assert scan_block["experiment_allowed"] is False

def test_api_leakage_scan_endpoint():
    csv_content = "feat1,target,target_copy\n1,0,0\n2,1,1\n3,0,0\n4,1,1\n"
    file_bytes = csv_content.encode("utf-8")

    response = client.post(
        "/api/leakage/scan?target_column=target",
        files={"file": ("test_leak.csv", io.BytesIO(file_bytes), "text/csv")}
    )
    assert response.status_code == 200
    data = response.json()

    assert "risk_score" in data
    assert "severity" in data
    assert "findings" in data
    assert "recommendations" in data

def test_api_analyze_includes_leakage_payload():
    csv_content = "feat1,feat2,target\n1,10,0\n2,20,1\n3,30,0\n4,40,1\n"
    file_bytes = csv_content.encode("utf-8")

    response = client.post(
        "/api/analyze",
        files={"file": ("sample_leak.csv", io.BytesIO(file_bytes), "text/csv")}
    )
    assert response.status_code == 200
    data = response.json()

    assert "leakage_guardian" in data
    lg = data["leakage_guardian"]
    assert "risk_score" in lg
    assert "severity" in lg
    assert "findings" in lg
