import os
import sys
import sqlite3
import hashlib
import json
import pandas as pd
import numpy as np
from pathlib import Path

# Add workspace to sys.path
sys.path.insert(0, os.path.abspath("."))

from src.core.paths import get_registry_db_path, DATA_DIR
from src.services.dataset_version_service import DatasetVersionRegistry, DatasetSourceType, DatasetLifecycleState, DatasetVerificationState
from src.analyzers.dataset_analyzer import DatasetAnalyzer
from src.ml.experiments.task_detector import TaskDetector
from src.ml.leakage.leakage_detector import DataLeakageDetector
from src.services.migrate_dataset_lifecycle import run_migration, rollback_migration, classify_record

def run_audit():
    print("==================================================")
    print("PHASE B0/B1 FINAL ACCEPTANCE AUDIT VERIFICATION")
    print("==================================================")

    # 1. Backup verification
    backup_path = os.path.join(DATA_DIR, "registry.db.pre_phase_b_backup.db")
    manifest_path = os.path.join(DATA_DIR, "registry_pre_phase_b_manifest.json")
    
    backup_exists = os.path.exists(backup_path)
    manifest_exists = os.path.exists(manifest_path)
    print(f"\n[CHECK 1] Backup & Manifest Existence: backup={backup_exists}, manifest={manifest_exists}")
    
    conn_bk = sqlite3.connect(backup_path)
    cur_bk = conn_bk.cursor()
    cur_bk.execute("PRAGMA integrity_check")
    bk_integrity = cur_bk.fetchall()[0][0]
    cur_bk.execute("SELECT COUNT(*) FROM dataset_versions")
    bk_rows = cur_bk.fetchone()[0]
    conn_bk.close()
    print(f"Backup Integrity Check: {bk_integrity}, Row Count: {bk_rows}")
    assert bk_integrity == "ok" and bk_rows == 30, "Backup integrity or row count mismatch!"

    # 2. Live Database Verification
    live_db_path = os.path.join(DATA_DIR, "registry.db")
    conn_live = sqlite3.connect(live_db_path)
    cur_live = conn_live.cursor()
    cur_live.execute("PRAGMA integrity_check")
    live_integrity = cur_live.fetchall()[0][0]
    cur_live.execute("SELECT COUNT(*) FROM dataset_versions")
    live_rows = cur_live.fetchone()[0]
    cur_live.execute("SELECT source_type, lifecycle_state, verification_state, COUNT(*) FROM dataset_versions GROUP BY source_type, lifecycle_state, verification_state")
    breakdown = cur_live.fetchall()
    conn_live.close()
    print(f"\n[CHECK 2] Live Database: Integrity={live_integrity}, Total Rows={live_rows}")
    print(f"Breakdown by lifecycle: {breakdown}")
    assert live_integrity == "ok" and live_rows == 30

    # 3. Explicit Target Selection Safeguards
    print("\n[CHECK 3] Target Selection Safeguards:")
    df_test = pd.DataFrame({
        "feat_1": [1.0, 2.0, 3.0, 4.0],
        "feat_2": [10.0, 20.0, 30.0, 40.0],
        "metric_val": [100.0, 200.0, 300.0, 400.0]
    })

    # No target
    prof_none = DatasetAnalyzer.analyze(df_test, target_column=None)
    assert prof_none["target_analysis"]["has_target"] is False
    assert prof_none["target_analysis"]["target_column"] is None
    assert all(c["role"] == "feature" for c in prof_none["column_profiles"])
    task_none = TaskDetector.detect_task(df_test, target_col=None)
    assert task_none["task_type"] == "unspecified"
    assert task_none["requires_target_selection"] is True
    leak_none = DataLeakageDetector.scan_dataset(df_test, target_col=None)
    assert leak_none["risk_score"] == 0.0
    assert leak_none["experiment_allowed"] is True
    print("  -> Unspecified target: Verified (remains unset, requires_target_selection=True, leak_score=0.0)")

    # Explicit target
    prof_exp = DatasetAnalyzer.analyze(df_test, target_column="metric_val")
    assert prof_exp["target_analysis"]["has_target"] is True
    assert prof_exp["target_analysis"]["target_column"] == "metric_val"
    task_exp = TaskDetector.detect_task(df_test, target_col="metric_val")
    assert task_exp["task_type"] == "regression"
    assert task_exp["requires_target_selection"] is False
    print("  -> Explicit target 'metric_val': Verified (has_target=True, task=regression)")

    # Invalid target
    prof_inv = DatasetAnalyzer.analyze(df_test, target_column="non_existent_column")
    assert prof_inv["target_analysis"]["has_target"] is False
    assert prof_inv["target_analysis"]["target_column"] is None
    print("  -> Invalid target: Verified (gracefully handled as unset)")

    # 4. Connection Lifecycle & Transaction Rollback Test
    print("\n[CHECK 4] Connection Lifecycle & Rollback:")
    temp_test_db = "temp_conn_audit.db"
    if os.path.exists(temp_test_db):
        os.remove(temp_test_db)
    
    DatasetVersionRegistry.init_db(temp_test_db)
    df_sample = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    v_rec = DatasetVersionRegistry.register_dataset(df_sample, source_filename="sample.csv", db_path=temp_test_db)
    assert v_rec["version_id"].startswith("DS-")

    # Verify exception inside transaction rolls back and connection closes
    conn_t = sqlite3.connect(temp_test_db)
    try:
        with conn_t:
            conn_t.execute("INSERT INTO dataset_versions (version_id, dataset_hash, schema_hash, created_at, row_count, column_count) VALUES ('FAIL-1', 'h1', 's1', 'now', 1, 1)")
            # Intentional failure to trigger rollback
            conn_t.execute("INSERT INTO dataset_versions (version_id, dataset_hash, schema_hash, created_at, row_count, column_count) VALUES ('FAIL-1', 'h2', 's2', 'now', 1, 1)")
    except sqlite3.IntegrityError:
        pass
    finally:
        conn_t.close()

    conn_check = sqlite3.connect(temp_test_db)
    cur_check = conn_check.cursor()
    cur_check.execute("SELECT COUNT(*) FROM dataset_versions WHERE version_id = 'FAIL-1'")
    assert cur_check.fetchone()[0] == 0, "Transaction rollback failed!"
    conn_check.close()
    if os.path.exists(temp_test_db):
        os.remove(temp_test_db)
    print("  -> Transaction rollback & connection closing: Verified")

    # 5. Lifecycle Filtering
    print("\n[CHECK 5] Lifecycle & Provenance Filtering:")
    temp_filter_db = "temp_filter_audit.db"
    if os.path.exists(temp_filter_db):
        os.remove(temp_filter_db)
    DatasetVersionRegistry.init_db(temp_filter_db)
    
    df_curated = pd.DataFrame({"curated_a": [1, 2, 3], "curated_b": [4, 5, 6]})
    df_fixture = pd.DataFrame({"fixture_x": [7, 8, 9], "fixture_y": [10, 11, 12]})

    DatasetVersionRegistry.register_dataset(
        df_curated, source_filename="curated.csv",
        source_type="CURATED_EXAMPLE", lifecycle_state="ACTIVE", verification_state="UNVERIFIED",
        db_path=temp_filter_db
    )
    DatasetVersionRegistry.register_dataset(
        df_fixture, source_filename="fixture.csv",
        source_type="TEST_FIXTURE", lifecycle_state="ARCHIVED", verification_state="UNVERIFIED",
        db_path=temp_filter_db
    )

    all_vers = DatasetVersionRegistry.list_versions(include_fixtures=True, db_path=temp_filter_db)
    no_fix_vers = DatasetVersionRegistry.list_versions(include_fixtures=False, db_path=temp_filter_db)
    assert len(all_vers) == 2
    assert len(no_fix_vers) == 1
    assert no_fix_vers[0]["source_filename"] == "curated.csv"
    if os.path.exists(temp_filter_db):
        os.remove(temp_filter_db)
    print("  -> Fixture filtering (include_fixtures=False/True): Verified")

    print("\nALL AUDIT PROGRAMMATIC CHECKS PASSED.")

if __name__ == "__main__":
    run_audit()
