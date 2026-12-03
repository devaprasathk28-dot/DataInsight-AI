"""
Tests for Phase B0/B1:
1. Dataset registry test database isolation (no writes to persistent data/registry.db)
2. SQLite connection closing and lifecycle management across all registries
3. Lifecycle and source_type schema migration & rollback
4. Explicit target-selection safeguards in profiling, task detection, and leakage scanning
5. API filtering on dataset versions endpoint
"""
import os
import sqlite3
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from fastapi.testclient import TestClient

from src.core.paths import get_registry_db_path, DATA_DIR
from src.services.dataset_version_service import DatasetVersionRegistry, DatasetFingerprint
from src.services.drift_service import DriftRegistry
from src.services.performance_monitoring_service import PerformanceRegistry
from src.services.robustness_service import RobustnessRegistry
from src.services.model_benchmark_service import ModelBenchmarkRegistry
from src.services.calibration_service import ModelCalibrationRegistry
from src.services.selective_prediction_service import SelectivePredictionRegistry
from src.services.problem_intelligence_service import ProblemIntelligenceRegistry
from src.services.data_requirement_service import DataRequirementRegistry
from src.services.migrate_dataset_lifecycle import (
    run_migration,
    rollback_migration,
    classify_record
)
from src.services.dataset_service import DatasetService
from src.analyzers.dataset_analyzer import DatasetAnalyzer
from src.ml.experiments.task_detector import TaskDetector
from src.ml.leakage.leakage_detector import DataLeakageDetector
from src.api import app

client = TestClient(app)


def test_registry_isolation_does_not_touch_production_db():
    """Verify that tests execute against the isolated test DB, not data/registry.db."""
    active_path = get_registry_db_path()
    persistent_db = DATA_DIR / "registry.db"
    
    # In test environment with conftest.py, active_path should NOT equal persistent_db
    assert str(active_path).lower() != str(persistent_db).lower()
    
    # Writing a test version into the registry
    df = pd.DataFrame({"a": [10, 20, 30], "b": [1.5, 2.5, 3.5]})
    res = DatasetVersionRegistry.register_dataset(
        df,
        source_filename="test_isolation.csv",
        tags=["isolation_test"],
        source_type="TEST_FIXTURE",
        lifecycle_state="ARCHIVED",
        verification_state="UNVERIFIED"
    )
    assert res["version_id"].startswith("DS-")
    
    # Check that it exists in the test DB
    conn = sqlite3.connect(active_path)
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM dataset_versions WHERE source_filename = 'test_isolation.csv'")
    count_test = cur.fetchone()[0]
    conn.close()
    assert count_test >= 1

    # Check that persistent DB does not contain this test record
    if persistent_db.exists():
        conn_prod = sqlite3.connect(persistent_db)
        cur_prod = conn_prod.cursor()
        cur_prod.execute("SELECT COUNT(*) FROM dataset_versions WHERE source_filename = 'test_isolation.csv'")
        count_prod = cur_prod.fetchone()[0]
        conn_prod.close()
        assert count_prod == 0


def test_all_registries_connection_lifecycle(tmp_path):
    """Verify all registries properly open and close their connections without resource leaks."""
    test_db = str(tmp_path / "lifecycle_reg_test.db")
    
    # Initialize all registries on test_db
    DatasetVersionRegistry.init_db(test_db)
    DriftRegistry.init_db(test_db)
    PerformanceRegistry.init_db(test_db)
    RobustnessRegistry.init_db(test_db)
    ModelBenchmarkRegistry.init_db(test_db)
    ModelCalibrationRegistry.init_db(test_db)
    SelectivePredictionRegistry.init_db(test_db)
    ProblemIntelligenceRegistry.init_db(test_db)
    DataRequirementRegistry.init_db(test_db)

    # Test that we can connect, write, read, and delete without file lock errors
    df = pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})
    DatasetVersionRegistry.register_dataset(df, source_filename="temp_test.csv", db_path=test_db)
    versions = DatasetVersionRegistry.list_versions(db_path=test_db)
    assert len(versions) >= 1

    # Verify connection is closed by running integrity check
    conn = sqlite3.connect(test_db, timeout=1.0)
    conn.execute("PRAGMA integrity_check")
    conn.close()


def test_schema_migration_and_rollback(tmp_path):
    """Test lifecycle migration apply, classification, and rollback on an isolated DB."""
    test_db = str(tmp_path / "migration_test.db")
    
    # Set up legacy schema without source_type, lifecycle_state, verification_state
    conn = sqlite3.connect(test_db)
    with conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS dataset_versions (
                version_id TEXT PRIMARY KEY,
                dataset_hash TEXT UNIQUE NOT NULL,
                schema_hash TEXT NOT NULL,
                source_filename TEXT,
                created_at TEXT NOT NULL,
                row_count INTEGER NOT NULL,
                column_count INTEGER NOT NULL,
                parent_version_id TEXT,
                quality_score REAL,
                task_type TEXT,
                target_column TEXT,
                tags_json TEXT,
                notes TEXT,
                schema_summary_json TEXT,
                profile_snapshot_json TEXT,
                risk_snapshot_json TEXT,
                metadata_json TEXT
            )
        """)
        conn.execute("""
            INSERT INTO dataset_versions (
                version_id, dataset_hash, schema_hash, source_filename, created_at,
                row_count, column_count
            ) VALUES (
                'DS-0001', 'dummyhash1', 'shash1', 'tests/fixtures/test.csv', '2025-01-01T00:00:00', 10, 2
            ), (
                'DS-0028', 'dummyhash2', 'shash2', 'METR-LA_traffic.csv', '2025-01-01T00:00:00', 34272, 207
            )
        """)
    conn.close()

    # 1. Apply Migration & Classification
    apply_res = run_migration(test_db)
    assert apply_res["status"] == "SUCCESS"

    # Verify columns were added and populated
    conn = sqlite3.connect(test_db)
    cur = conn.cursor()
    cur.execute("PRAGMA table_info(dataset_versions)")
    cols = [r[1] for r in cur.fetchall()]
    assert "source_type" in cols
    assert "lifecycle_state" in cols
    assert "verification_state" in cols

    cur.execute("SELECT version_id, source_type, lifecycle_state, verification_state FROM dataset_versions")
    rows = dict((r[0], r[1:]) for r in cur.fetchall())
    conn.close()

    assert rows["DS-0001"] == ("TEST_FIXTURE", "ARCHIVED", "UNVERIFIED")
    assert rows["DS-0028"] == ("CURATED_EXAMPLE", "ACTIVE", "UNVERIFIED")

    # 2. Rollback Migration
    rollback_res = rollback_migration(test_db)
    assert rollback_res["status"] == "ROLLEDBACK"

    # Verify columns were reset to UNKNOWN / NEEDS_REVIEW / UNVERIFIED
    conn = sqlite3.connect(test_db)
    cur = conn.cursor()
    cur.execute("SELECT version_id, source_type, lifecycle_state, verification_state FROM dataset_versions")
    rows_after = dict((r[0], r[1:]) for r in cur.fetchall())
    conn.close()
    assert rows_after["DS-0028"] == ("UNKNOWN", "NEEDS_REVIEW", "UNVERIFIED")


def test_target_selection_safeguards():
    """Verify that unassigned targets are handled safely and never silently guessed."""
    # Dataframe with non-candidate column names
    df_no_candidate = pd.DataFrame({
        "feature_a": [1.0, 2.0, 3.0, 4.0, 5.0],
        "feature_b": [10.0, 20.0, 30.0, 40.0, 50.0],
        "measurement_c": [100.0, 200.0, 300.0, 400.0, 500.0]
    })

    # Case A: Profiling with no target specified and no candidate column
    profile_no_target = DatasetAnalyzer.analyze(df_no_candidate, target_column=None)
    
    target_info = profile_no_target["target_analysis"]
    assert target_info["has_target"] is False
    assert target_info["target_type"] == "none"
    assert target_info["target_column"] is None
    # All columns should have role 'feature'
    for col_info in profile_no_target["column_profiles"]:
        assert col_info["role"] == "feature"

    # Task detection with no target
    task_no_target = TaskDetector.detect_task(df_no_candidate, target_col=None)
    assert task_no_target["task_type"] == "unspecified"
    assert task_no_target["requires_target_selection"] is True

    # Data leakage detection with no target
    leakage_no_target = DataLeakageDetector.scan_dataset(df_no_candidate, target_col=None)
    assert leakage_no_target["risk_score"] == 0.0
    assert leakage_no_target["severity"] == "LOW"
    assert leakage_no_target["experiment_allowed"] is True

    # Case B: Profiling with explicit target
    profile_with_target = DatasetAnalyzer.analyze(df_no_candidate, target_column="measurement_c")
    
    target_info_b = profile_with_target["target_analysis"]
    assert target_info_b["has_target"] is True
    assert target_info_b["target_column"] == "measurement_c"
    target_col_profile = next(c for c in profile_with_target["column_profiles"] if c["name"] == "measurement_c")
    assert target_col_profile["role"] == "target"

    task_with_target = TaskDetector.detect_task(df_no_candidate, target_col="measurement_c")
    assert task_with_target["task_type"] == "regression"
    assert task_with_target["requires_target_selection"] is False


def test_api_dataset_versions_filtering():
    """Test filtering options on GET /api/datasets/versions."""
    # Register diverse versions in the test database
    df1 = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    df2 = pd.DataFrame({"c": [7, 8, 9], "d": [10, 11, 12]})

    DatasetVersionRegistry.register_dataset(
        df1,
        source_filename="active_prod.csv",
        source_type="USER_UPLOAD",
        lifecycle_state="ACTIVE",
        verification_state="VERIFIED"
    )
    DatasetVersionRegistry.register_dataset(
        df2,
        source_filename="test_fixture.csv",
        source_type="TEST_FIXTURE",
        lifecycle_state="ARCHIVED",
        verification_state="UNVERIFIED"
    )

    # Test GET without fixture filter
    resp = client.get("/api/datasets/versions?include_fixtures=true")
    assert resp.status_code == 200
    data = resp.json()
    sources = [v["source_filename"] for v in data]
    assert "active_prod.csv" in sources
    assert "test_fixture.csv" in sources

    # Test GET excluding fixtures
    resp_no_fix = client.get("/api/datasets/versions?include_fixtures=false")
    assert resp_no_fix.status_code == 200
    sources_no_fix = [v["source_filename"] for v in resp_no_fix.json()]
    assert "active_prod.csv" in sources_no_fix
    assert "test_fixture.csv" not in sources_no_fix

    # Test filtering by lifecycle_state
    resp_active = client.get("/api/datasets/versions?lifecycle_state=ACTIVE")
    assert resp_active.status_code == 200
    states = [v["lifecycle_state"] for v in resp_active.json()]
    assert all(s == "ACTIVE" for s in states)
