import os
import io
import subprocess
import pytest
import pandas as pd
import numpy as np
from fastapi.testclient import TestClient

from src.services.dataset_version_service import (
    DatasetFingerprint,
    DatasetVersionRegistry
)
from src.ml.experiments.experiment_runner import ExperimentRunner
from src.ml.experiments.experiment_registry import ExperimentRegistry
from src.services.what_if_service import WhatIfSimulationService
from src.core.schema import FEATURE_COLS_V1, FEATURE_COLS_V2
from src.api import app

client = TestClient(app)

# ---------------------------------------------------------------------------
# 1. Fingerprinting & Hash Determinism Tests
# ---------------------------------------------------------------------------

def test_hash_format_and_length():
    df = pd.DataFrame({"col_a": [1, 2, 3], "col_b": ["x", "y", "z"]})
    c_hash = DatasetFingerprint.compute_content_hash(df)
    s_hash = DatasetFingerprint.compute_schema_hash(df)

    assert isinstance(c_hash, str)
    assert len(c_hash) == 64
    assert c_hash == c_hash.lower()
    assert all(c in "0123456789abcdef" for c in c_hash)

    assert isinstance(s_hash, str)
    assert len(s_hash) == 64
    assert s_hash == s_hash.lower()
    assert all(c in "0123456789abcdef" for c in s_hash)


def test_hash_determinism_under_column_reordering():
    df1 = pd.DataFrame({
        "alpha": [1, 2, 3],
        "beta": [10.5, 20.5, 30.5],
        "gamma": ["cat", "dog", "fox"]
    })
    # Reordered columns
    df2 = df1[["gamma", "alpha", "beta"]].copy()

    hash1 = DatasetFingerprint.compute_content_hash(df1)
    hash2 = DatasetFingerprint.compute_content_hash(df2)

    assert hash1 == hash2, "Content hash must be identical regardless of column ordering"


def test_hash_sensitivity_cell_change():
    df1 = pd.DataFrame({"col1": [1, 2, 3], "col2": [10, 20, 30]})
    df2 = pd.DataFrame({"col1": [1, 999, 3], "col2": [10, 20, 30]})

    hash1 = DatasetFingerprint.compute_content_hash(df1)
    hash2 = DatasetFingerprint.compute_content_hash(df2)

    assert hash1 != hash2, "Changing a single cell value must alter content hash"


def test_hash_sensitivity_row_added():
    df1 = pd.DataFrame({"col1": [1, 2, 3]})
    df2 = pd.DataFrame({"col1": [1, 2, 3, 4]})

    hash1 = DatasetFingerprint.compute_content_hash(df1)
    hash2 = DatasetFingerprint.compute_content_hash(df2)

    assert hash1 != hash2, "Adding a row must alter content hash"


def test_hash_sensitivity_column_added():
    df1 = pd.DataFrame({"col1": [1, 2, 3]})
    df2 = pd.DataFrame({"col1": [1, 2, 3], "col2": [4, 5, 6]})

    hash1 = DatasetFingerprint.compute_content_hash(df1)
    hash2 = DatasetFingerprint.compute_content_hash(df2)

    assert hash1 != hash2, "Adding a column must alter content hash"


def test_hash_sensitivity_string_case():
    df1 = pd.DataFrame({"text": ["Hello", "World"]})
    df2 = pd.DataFrame({"text": ["hello", "World"]})

    hash1 = DatasetFingerprint.compute_content_hash(df1)
    hash2 = DatasetFingerprint.compute_content_hash(df2)

    assert hash1 != hash2, "String case difference must alter content hash"


def test_schema_hash_invariant_to_data_change():
    df1 = pd.DataFrame({"num": [1.0, 2.0], "cat": ["a", "b"]})
    df2 = pd.DataFrame({"num": [999.0, 888.0], "cat": ["x", "y"]})

    # Content hashes differ
    assert DatasetFingerprint.compute_content_hash(df1) != DatasetFingerprint.compute_content_hash(df2)
    # Schema hashes match
    assert DatasetFingerprint.compute_schema_hash(df1) == DatasetFingerprint.compute_schema_hash(df2)


def test_schema_hash_sensitive_to_structure():
    df1 = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    df2 = pd.DataFrame({"a": [1, 2], "b": [3, 4], "c": [5, 6]})
    df3 = pd.DataFrame({"a": [1, 2], "renamed_b": [3, 4]})

    s1 = DatasetFingerprint.compute_schema_hash(df1)
    s2 = DatasetFingerprint.compute_schema_hash(df2)
    s3 = DatasetFingerprint.compute_schema_hash(df3)

    assert s1 != s2, "Adding column must alter schema hash"
    assert s1 != s3, "Renaming column must alter schema hash"


# ---------------------------------------------------------------------------
# 2. Registry Immutability, Idempotency & Metadata Tests
# ---------------------------------------------------------------------------

def test_registry_registration_and_id_format(tmp_path):
    db_path = tmp_path / "test_reg.db"

    df = pd.DataFrame({"feat1": [10, 20, 30], "feat2": [0.1, 0.2, 0.3]})
    record = DatasetVersionRegistry.register_dataset(
        df,
        source_filename="custom_test.csv",
        tags=["test", "v1"],
        db_path=db_path
    )

    assert record["version_id"].startswith("DS-")
    assert record["source_filename"] == "custom_test.csv"
    assert "test" in record["tags"]
    assert record["row_count"] == 3
    assert record["column_count"] == 2
    assert len(record["dataset_hash"]) == 64


def test_registry_idempotency_duplicate_dataset(tmp_path):
    db_path = tmp_path / "test_reg.db"

    df = pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})

    # First registration
    rec1 = DatasetVersionRegistry.register_dataset(
        df,
        source_filename="file1.csv",
        tags=["initial"],
        db_path=db_path
    )
    assert rec1["version_id"] == "DS-0001"

    # Second registration with SAME data, different filename and tag
    rec2 = DatasetVersionRegistry.register_dataset(
        df,
        source_filename="file2_renamed.csv",
        tags=["duplicate"],
        db_path=db_path
    )
    assert rec2["version_id"] == "DS-0001"
    assert rec2["dataset_hash"] == rec1["dataset_hash"]

    # Verify versions table still only has 1 record
    all_versions = DatasetVersionRegistry.list_versions(db_path=db_path)
    assert len(all_versions) == 1


def test_registry_sequential_version_ids(tmp_path):
    db_path = tmp_path / "test_reg.db"

    df1 = pd.DataFrame({"v": [1, 2]})
    df2 = pd.DataFrame({"v": [3, 4]})
    df3 = pd.DataFrame({"v": [5, 6]})

    rec1 = DatasetVersionRegistry.register_dataset(df1, db_path=db_path)
    rec2 = DatasetVersionRegistry.register_dataset(df2, db_path=db_path)
    rec3 = DatasetVersionRegistry.register_dataset(df3, db_path=db_path)

    assert rec1["version_id"] == "DS-0001"
    assert rec2["version_id"] == "DS-0002"
    assert rec3["version_id"] == "DS-0003"


def test_registry_metadata_update(tmp_path):
    db_path = tmp_path / "test_reg.db"

    df = pd.DataFrame({"val": [10, 20]})
    rec = DatasetVersionRegistry.register_dataset(
        df,
        tags=["dev"],
        notes="Initial description",
        db_path=db_path
    )

    updated = DatasetVersionRegistry.update_mutable_metadata(
        rec["version_id"],
        tags=["production"],
        notes="Audited clean version",
        db_path=db_path
    )
    assert "production" in updated["tags"]
    assert updated["notes"] == "Audited clean version"
    assert updated["dataset_hash"] == rec["dataset_hash"]
    assert updated["schema_hash"] == rec["schema_hash"]


# ---------------------------------------------------------------------------
# 3. Dataset Comparison / Diff Tests
# ---------------------------------------------------------------------------

def test_registry_comparison_identical(tmp_path):
    db_path = tmp_path / "test_reg.db"

    df = pd.DataFrame({"colA": [1, 2, 3], "colB": [4.0, 5.0, 6.0]})
    rec = DatasetVersionRegistry.register_dataset(df, db_path=db_path)

    diff = DatasetVersionRegistry.compare_versions(rec["version_id"], rec["version_id"], db_path=db_path)
    assert diff["content_changed"] is False
    assert diff["schema_changed"] is False
    assert diff["row_count_delta"] == 0
    assert len(diff["added_columns"]) == 0
    assert len(diff["removed_columns"]) == 0


def test_registry_comparison_deltas(tmp_path):
    db_path = tmp_path / "test_reg.db"

    df_a = pd.DataFrame({
        "common": [1, 2, 3, 4],
        "dropped_col": ["a", "b", "c", "d"]
    })
    df_b = pd.DataFrame({
        "common": [1, 2, 3, 4, 5, 6],
        "added_col": [10, 20, 30, 40, None, 60]
    })

    rec_a = DatasetVersionRegistry.register_dataset(df_a, db_path=db_path)
    rec_b = DatasetVersionRegistry.register_dataset(df_b, db_path=db_path)

    diff = DatasetVersionRegistry.compare_versions(rec_a["version_id"], rec_b["version_id"], db_path=db_path)
    assert diff["content_changed"] is True
    assert diff["schema_changed"] is True
    assert diff["row_count_delta"] == 2  # 6 - 4
    assert "added_col" in diff["added_columns"]
    assert "dropped_col" in diff["removed_columns"]


# ---------------------------------------------------------------------------
# 4. Lineage Tracking Tests
# ---------------------------------------------------------------------------

def test_registry_lineage_tracking(tmp_path):
    db_path = tmp_path / "test_reg.db"

    df = pd.DataFrame({"a": [1, 2]})
    rec = DatasetVersionRegistry.register_dataset(df, db_path=db_path)

    DatasetVersionRegistry.add_lineage_link(
        "dataset_version", rec["version_id"], "TRAINED_EXPERIMENT", "experiment", "EXP-0001", db_path=db_path
    )
    DatasetVersionRegistry.add_lineage_link(
        "dataset_version", rec["version_id"], "DERIVED_WHAT_IF", "what_if_scenario", "SCENARIO-99", db_path=db_path
    )

    lineage = DatasetVersionRegistry.get_lineage(rec["version_id"], db_path=db_path)
    assert lineage["version_id"] == rec["version_id"]
    assert "EXP-0001" in lineage["experiments"]
    assert "SCENARIO-99" in lineage["what_if_scenarios"]
    assert len(lineage["all_links"]) == 2


# ---------------------------------------------------------------------------
# 5. ML Experiment & What-If Integration Tests
# ---------------------------------------------------------------------------

def test_experiment_runner_traceability():
    df = pd.DataFrame({
        "feat_x": np.random.randn(50),
        "feat_y": np.random.randn(50),
        "target": np.random.choice([0, 1], size=50)
    })

    report = ExperimentRunner.run_experiment_on_dataframe(df, target_col="target", task_type="binary")

    assert "dataset_version_id" in report
    assert report["dataset_version_id"].startswith("DS-")
    assert "dataset_hash" in report
    assert len(report["dataset_hash"]) == 64

    # Verify experiment registry summary includes dataset_version_id
    index = ExperimentRegistry.list_experiments()
    matching = [exp for exp in index if exp["experiment_id"] == report["experiment_id"]]
    assert len(matching) == 1
    assert matching[0].get("dataset_version_id") == report["dataset_version_id"]

    # Verify downstream lineage was recorded
    lineage = DatasetVersionRegistry.get_lineage(report["dataset_version_id"])
    assert report["experiment_id"] in lineage["experiments"]


def test_what_if_traceability():
    df = pd.DataFrame({
        "num": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        "cat": ["a", "b", "a", "b", "a", "b", "a", "b"]
    })
    # Register dataset first
    ver_record = DatasetVersionRegistry.register_dataset(df, source_filename="whatif_test.csv")

    v1 = {col: 0.1 for col in FEATURE_COLS_V1}
    v2 = {col: 0.1 for col in FEATURE_COLS_V2}

    res = WhatIfSimulationService.run_simulation(
        v1,
        v2,
        interventions={"missing_values": "median_imputation"},
        base_dataset_version_id=ver_record["version_id"],
        base_dataset_hash=ver_record["dataset_hash"]
    )

    assert res["base_dataset_version_id"] == ver_record["version_id"]
    assert len(res["base_dataset_hash"]) == 64
    assert res["base_dataset_hash"] == ver_record["dataset_hash"]

    # Verify lineage was recorded
    lineage = DatasetVersionRegistry.get_lineage(ver_record["version_id"])
    assert len(lineage["what_if_scenarios"]) >= 1


# ---------------------------------------------------------------------------
# 6. API Endpoints Tests
# ---------------------------------------------------------------------------

def test_api_version_endpoints():
    csv_content = "feature_a,feature_b,target\n1,10,0\n2,20,1\n3,30,0\n4,40,1\n"
    file_bytes = csv_content.encode("utf-8")

    # POST /api/datasets/versions
    response = client.post(
        "/api/datasets/versions",
        files={"file": ("api_test.csv", io.BytesIO(file_bytes), "text/csv")},
        data={"tags": "api-test,unit-test", "notes": "Test dataset via API"}
    )
    assert response.status_code == 200
    data = response.json()
    assert "version_id" in data
    assert data["version_id"].startswith("DS-")
    version_id = data["version_id"]

    # GET /api/datasets/versions
    response_list = client.get("/api/datasets/versions")
    assert response_list.status_code == 200
    versions = response_list.json()
    assert any(v["version_id"] == version_id for v in versions)

    # GET /api/datasets/versions/{version_id}
    response_detail = client.get(f"/api/datasets/versions/{version_id}")
    assert response_detail.status_code == 200
    detail = response_detail.json()
    assert detail["version_id"] == version_id
    assert "schema_summary" in detail
    assert "lineage" in detail

    # GET /api/datasets/versions/{version_id}/lineage
    response_lineage = client.get(f"/api/datasets/versions/{version_id}/lineage")
    assert response_lineage.status_code == 200
    assert "version_id" in response_lineage.json()

    # GET /api/datasets/compare
    response_diff = client.get(f"/api/datasets/compare?version_a={version_id}&version_b={version_id}")
    assert response_diff.status_code == 200
    diff = response_diff.json()
    assert diff["content_changed"] is False
    assert diff["row_count_delta"] == 0

    # 404 on nonexistent version
    resp_404 = client.get("/api/datasets/versions/DS-999999")
    assert resp_404.status_code == 404


def test_api_analyze_attaches_version():
    csv_content = "feat1,feat2,label\n10,0.1,yes\n20,0.2,no\n30,0.3,yes\n40,0.4,no\n"
    file_bytes = csv_content.encode("utf-8")

    response = client.post(
        "/api/analyze",
        files={"file": ("test_analyze_version.csv", io.BytesIO(file_bytes), "text/csv")}
    )
    assert response.status_code == 200
    data = response.json()
    assert "dataset_version" in data
    assert data["dataset_version"]["version_id"].startswith("DS-")
    assert len(data["dataset_version"]["dataset_hash"]) == 64


def test_api_leakage_attaches_version():
    csv_content = "id,f1,f2,target\n1,10,0.1,0\n2,20,0.2,1\n3,30,0.3,0\n4,40,0.4,1\n"
    file_bytes = csv_content.encode("utf-8")

    response = client.post(
        "/api/leakage/scan",
        files={"file": ("test_leakage_version.csv", io.BytesIO(file_bytes), "text/csv")},
        data={"target_column": "target"}
    )
    assert response.status_code == 200
    data = response.json()
    assert "dataset_version_id" in data
    assert data["dataset_version_id"].startswith("DS-")


# ---------------------------------------------------------------------------
# 7. Backward Compatibility Tests (Pre-Phase-12)
# ---------------------------------------------------------------------------

def test_legacy_experiment_compatibility():
    legacy_exp = {
        "experiment_id": "EXP-LEGACY-01",
        "title": "Legacy Experiment Without Version",
        "timestamp": "2026-08-01T00:00:00",
        "dataset_hash": "legacyhash00000000000000000000000000000000000000000000000000000000",
        "sample_count": 50,
        "feature_count": 4,
        "target_column": "target",
        "task_type": "binary",
        "cv_folds": 5,
        "cv_strategy": "StratifiedKFold",
        "champion_model": "RandomForest",
        "champion_metric": "roc_auc",
        "champion_score": 0.88,
        "model_results": []
        # Notice: dataset_version_id omitted, as in Phase 11.5
    }

    ExperimentRegistry.save_experiment(legacy_exp)
    loaded = ExperimentRegistry.get_experiment("EXP-LEGACY-01")

    assert loaded is not None
    assert loaded["experiment_id"] == "EXP-LEGACY-01"
    # Should safely return None or default, without crashing
    assert loaded.get("dataset_version_id") is None


# ---------------------------------------------------------------------------
# 8. CLI Smoke Tests
# ---------------------------------------------------------------------------

import os
import re
import sys

def test_cli_version_commands(tmp_path):
    # Create test csv
    csv_file = tmp_path / "cli_test.csv"
    csv_file.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")

    env = os.environ.copy()
    env["DATASET_REGISTRY_DB_PATH"] = str(tmp_path / "cli_version_registry.db")

    # Run `python main.py version --file <file>`
    res_version = subprocess.run(
        [sys.executable, "main.py", "version", "--file", str(csv_file)],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res_version.returncode == 0
    assert "DS-" in res_version.stdout
    match = re.search(r"Version ID\s*:\s*(DS-\d+)", res_version.stdout)
    assert match, f"Expected Version ID in stdout, got: {res_version.stdout}"
    version_id = match.group(1)

    # Run `python main.py list-versions`
    res_list = subprocess.run(
        [sys.executable, "main.py", "list-versions"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res_list.returncode == 0
    assert "DATASET VERSION REGISTRY" in res_list.stdout

    # Run `python main.py compare-versions <vid> <vid>`
    res_compare = subprocess.run(
        [sys.executable, "main.py", "compare-versions", version_id, version_id],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res_compare.returncode == 0
    assert "COMPARISON" in res_compare.stdout
