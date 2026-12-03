import pytest
import io
import pandas as pd
import numpy as np
from fastapi.testclient import TestClient

from src.ml.experiments.task_detector import TaskDetector
from src.ml.experiments.experiment_runner import ExperimentRunner
from src.ml.experiments.experiment_registry import ExperimentRegistry
from src.api import app

client = TestClient(app)

def test_task_detector_binary():
    df = pd.DataFrame({"feat": [1, 2, 3, 4], "label": ["yes", "no", "yes", "no"]})
    detected = TaskDetector.detect_task(df, target_col="label")
    assert detected["task_type"] == "binary"
    assert detected["n_classes"] == 2

def test_task_detector_multiclass():
    df = pd.DataFrame({"feat": [1, 2, 3, 4, 5], "label": ["cat", "dog", "bird", "cat", "dog"]})
    detected = TaskDetector.detect_task(df, target_col="label")
    assert detected["task_type"] == "multiclass"
    assert detected["n_classes"] == 3

def test_task_detector_regression():
    df = pd.DataFrame({"feat": [1, 2, 3, 4], "target_val": [10.5, 20.3, 30.1, 40.8]})
    detected = TaskDetector.detect_task(df, target_col="target_val")
    assert detected["task_type"] == "regression"

def test_task_detector_multilabel():
    df = pd.DataFrame({"feat": [1, 2], "r1": [0, 1], "r2": [1, 0]})
    detected = TaskDetector.detect_task(df, multilabel_cols=["r1", "r2"])
    assert detected["task_type"] == "multilabel"
    assert detected["num_targets"] == 2

def test_experiment_runner_binary_execution():
    df = pd.DataFrame({
        "num1": np.random.randn(100),
        "num2": np.random.randn(100),
        "target": np.random.choice(["A", "B"], size=100)
    })
    report = ExperimentRunner.run_experiment_on_dataframe(df, target_col="target", task_type="binary")
    assert report["task_type"] == "binary"
    assert "experiment_id" in report
    assert report["experiment_id"].startswith("EXP-")
    assert len(report["model_results"]) >= 3
    assert report["champion_model"] is not None

def test_experiment_registry_persistence():
    report_dummy = {
        "experiment_id": "EXP-9999",
        "title": "Test Dummy Experiment",
        "timestamp": "2026-08-26T12:00:00",
        "dataset_hash": "abc123hash",
        "sample_count": 100,
        "feature_count": 5,
        "target_column": "target",
        "task_type": "binary",
        "cv_folds": 5,
        "test_size": 0.2,
        "random_seed": 42,
        "scenario_label": "Test Scenario",
        "champion_model": "Random Forest",
        "primary_metric": "F1",
        "champion_score": 0.89,
        "model_results": []
    }
    exp_id = ExperimentRegistry.save_experiment(report_dummy)
    assert exp_id == "EXP-9999"

    retrieved = ExperimentRegistry.get_experiment("EXP-9999")
    assert retrieved is not None
    assert retrieved["title"] == "Test Dummy Experiment"
    assert retrieved["champion_score"] == 0.89

def test_api_experiments_endpoints():
    csv_content = "feat1,feat2,target\n1,10,0\n2,20,1\n3,30,0\n4,40,1\n5,50,0\n6,60,1\n"
    file_bytes = csv_content.encode("utf-8")

    # Run Experiment API
    res_run = client.post(
        "/api/experiments/run?target_column=target&scenario_label=API%20Test",
        files={"file": ("test_exp.csv", io.BytesIO(file_bytes), "text/csv")}
    )
    assert res_run.status_code == 200
    report = res_run.json()
    assert "experiment_id" in report
    exp_id = report["experiment_id"]

    # Get Single Experiment API
    res_get = client.get(f"/api/experiments/{exp_id}")
    assert res_get.status_code == 200
    assert res_get.json()["experiment_id"] == exp_id

    # List Experiments API
    res_list = client.get("/api/experiments")
    assert res_list.status_code == 200
    exps = res_list.json()
    assert isinstance(exps, list)
    assert any(e["experiment_id"] == exp_id for e in exps)
