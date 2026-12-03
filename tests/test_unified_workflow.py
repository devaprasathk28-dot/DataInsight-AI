"""
Tests for Unified Dataset-to-Model Workflow (Priority P0).
Validates end-to-end dataset intake, profiling, explicit target resolution,
cleaning simulation, candidate algorithms, empirical benchmarks, and lineage commitment.
Ensures zero mutation to production registry by strictly using disposable SQLite test databases.
"""

import os
import pytest
import pandas as pd
import numpy as np
from fastapi.testclient import TestClient

from src.api import app
from src.services.workflow_orchestrator_service import WorkflowOrchestratorService
from src.services.dataset_version_service import DatasetVersionRegistry


@pytest.fixture
def disposable_db(tmp_path):
    """Provides a pristine, isolated SQLite database path for testing."""
    db_file = tmp_path / "test_workflow_registry.db"
    DatasetVersionRegistry.init_db(db_file)
    return str(db_file)


@pytest.fixture
def sample_csv_data():
    """Generates a reproducible synthetic dataset for workflow testing."""
    np.random.seed(42)
    n = 60
    return pd.DataFrame({
        "num_feature_1": np.random.randn(n),
        "num_feature_2": np.random.uniform(10, 100, size=n),
        "cat_feature": np.random.choice(["A", "B", "C"], size=n),
        "target_class": np.random.choice([0, 1], size=n),
        "target_cont": np.random.randn(n) * 10 + 50
    })


def test_workflow_intake(sample_csv_data):
    """Stage 1: Validates intake, bounded 50-row preview, schema inspection, and fingerprinting."""
    csv_bytes = sample_csv_data.to_csv(index=False).encode("utf-8")
    intake = WorkflowOrchestratorService.load_dataset(file_bytes=csv_bytes, filename="test_intake.csv")

    assert intake["row_count"] == 60
    assert intake["column_count"] == 5
    assert len(intake["preview_rows"]) == 50  # Bounded at 50 rows
    assert intake["preview_bounded_at"] == 50
    assert len(intake["content_hash"]) == 64
    assert len(intake["schema_hash"]) == 64
    assert len(intake["columns"]) == 5
    col_names = [c["column_name"] for c in intake["columns"]]
    assert "num_feature_1" in col_names
    assert "target_class" in col_names


def test_workflow_quality_assessment(sample_csv_data):
    """Stage 2: Validates 8 quality dimensions, leakage check, and data doctor recommendations."""
    assessment = WorkflowOrchestratorService.assess_quality(sample_csv_data, target_column="target_class")

    assert "quality_score" in assessment
    assert 0.0 <= assessment["quality_score"] <= 100.0
    assert "dimension_scores" in assessment
    assert "completeness" in assessment["dimension_scores"]
    assert "tier" in assessment
    assert "leakage_summary" in assessment
    assert "prioritized_actions" in assessment


def test_workflow_target_resolution_explicit(sample_csv_data):
    """Stage 3: Validates explicit target selection and task type derivation."""
    # Binary classification target
    res_bin = WorkflowOrchestratorService.resolve_target_and_task(
        sample_csv_data, target_column="target_class"
    )
    assert res_bin["target_column"] == "target_class"
    assert res_bin["task_type"] == "classification"
    assert res_bin["task_subtype"] == "binary"
    assert res_bin["target_stats"]["unique_count"] == 2

    # Continuous regression target
    res_reg = WorkflowOrchestratorService.resolve_target_and_task(
        sample_csv_data, target_column="target_cont"
    )
    assert res_reg["target_column"] == "target_cont"
    assert res_reg["task_type"] == "regression"
    assert res_reg["target_stats"]["is_numeric"] is True


def test_workflow_target_resolution_prohibits_empty(sample_csv_data):
    """Non-negotiable safeguard: Target column must never be silently selected."""
    with pytest.raises(ValueError, match="Target column must be explicitly specified"):
        WorkflowOrchestratorService.resolve_target_and_task(sample_csv_data, target_column="")

    with pytest.raises(ValueError, match="does not exist in dataset"):
        WorkflowOrchestratorService.resolve_target_and_task(sample_csv_data, target_column="non_existent_col")


def test_workflow_what_if_simulation(sample_csv_data):
    """Stage 4: Validates counterfactual data cleaning simulation."""
    sim = WorkflowOrchestratorService.simulate_what_if(
        sample_csv_data,
        missing_strategy="median",
        outlier_strategy="cap",
        duplicate_strategy="drop"
    )
    assert "after_state" in sim
    assert "before_state" in sim
    assert "deltas" in sim
    assert "ranked_interventions" in sim
    assert "scenarios_comparison" in sim


def test_workflow_candidate_algorithms():
    """Stage 5: Validates candidate algorithm retrieval and theoretical suitability disclaimer."""
    cands_reg = WorkflowOrchestratorService.get_candidate_algorithms("regression")
    assert len(cands_reg) > 0
    for cand in cands_reg:
        assert cand["suitability_category"] == "Theoretical Estimate"
        assert "empirical" in cand["suitability_note"].lower()
        assert "model_name" in cand

    cands_clf = WorkflowOrchestratorService.get_candidate_algorithms("classification", task_subtype="binary")
    assert len(cands_clf) > 0
    clf_names = [c["model_name"] for c in cands_clf]
    assert any("Logistic" in name or "Random Forest" in name for name in clf_names)


def test_workflow_experiment_and_lineage(sample_csv_data, disposable_db):
    """Stages 6, 7 & 9: Empirical multi-model benchmark, uncertainty reporting, and lineage commitment."""
    # Pre-register version in disposable DB
    reg = DatasetVersionRegistry.register_version(
        df=sample_csv_data,
        source_filename="test_exp.csv",
        task_type="regression",
        target_column="target_cont",
        db_path=disposable_db
    )
    v_id = reg["version_id"]

    # Run benchmark with 3 folds and 2 fast models
    benchmark = WorkflowOrchestratorService.execute_experiment(
        df=sample_csv_data,
        reference_version_id=v_id,
        target_column="target_cont",
        task_type="regression",
        candidate_models=["Linear Regression", "Ridge"],
        cv_folds=3,
        random_seed=42,
        run_robustness=False,
        run_xai=False,
        db_path=disposable_db
    )

    assert "benchmark_id" in benchmark
    assert benchmark["candidate_count"] == 2
    assert "candidate_models" in benchmark
    assert len(benchmark["candidate_models"]) == 2

    # Check uncertainty reporting (mean and std metric present)
    for model_res in benchmark["candidate_models"]:
        assert "primary_metric_mean" in model_res
        assert "primary_metric_std" in model_res
        assert "fold_results" in model_res
        assert "model_name" in model_res

    # Stage 9: Commit lineage
    b_id = benchmark["benchmark_id"]
    committed = WorkflowOrchestratorService.commit_workflow_lineage(
        benchmark_id=b_id,
        version_id=v_id,
        selected_model="Ridge",
        db_path=disposable_db
    )
    assert committed["status"] == "COMMITTED"
    assert committed["link_id"] > 0
    assert committed["benchmark_id"] == b_id


def test_workflow_api_endpoints(sample_csv_data):
    """Validates FastAPI workflow endpoints via TestClient."""
    client = TestClient(app)
    csv_str = sample_csv_data.to_csv(index=False)

    # 1. POST /api/workflow/intake
    resp = client.post(
        "/api/workflow/intake",
        files={"file": ("test_api.csv", csv_str.encode("utf-8"), "text/csv")}
    )
    assert resp.status_code == 200
    intake = resp.json()
    assert intake["row_count"] == 60
    assert len(intake["columns"]) == 5

    # 2. POST /api/workflow/target-resolution
    resp = client.post(
        "/api/workflow/target-resolution",
        data={"target_column": "target_class"},
        files={"file": ("test_api.csv", csv_str.encode("utf-8"), "text/csv")}
    )
    assert resp.status_code == 200
    t_res = resp.json()
    assert t_res["task_type"] == "classification"
    assert t_res["task_subtype"] == "binary"

    # 3. GET /api/workflow/candidate-algorithms
    resp = client.get("/api/workflow/candidate-algorithms?task_type=classification&task_subtype=binary")
    assert resp.status_code == 200
    cands = resp.json()
    assert len(cands["candidates"]) > 0
