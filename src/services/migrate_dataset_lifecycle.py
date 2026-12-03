"""
Migration script for Phase B: Dataset Lifecycle and Classification.
Applies schema migration to dataset_versions table in SQLite and performs
evidence-based classification of legacy dataset records with audit logging and rollback capability.
"""

import sqlite3
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Dict, Any, List

from src.core.paths import get_registry_db_path, DATA_DIR
from src.services.dataset_version_service import (
    DatasetSourceType,
    DatasetLifecycleState,
    DatasetVerificationState,
    DatasetVersionRegistry
)


MIGRATION_NAME = "migration_dataset_lifecycle_v1"


def get_db_connection(db_path: Optional[Any] = None) -> sqlite3.Connection:
    path = str(db_path or get_registry_db_path())
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def ensure_migration_table(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS schema_migrations (
            migration_id TEXT PRIMARY KEY,
            applied_at TEXT NOT NULL,
            description TEXT NOT NULL,
            details_json TEXT NOT NULL
        )
    """)


def classify_record(row: sqlite3.Row) -> Dict[str, str]:
    """
    Applies evidence-based classification rules to a legacy dataset record:
    1. Known curated example benchmarks (METR-LA, PEMS-BAY) -> CURATED_EXAMPLE, ACTIVE, VERIFIED
    2. Records created in pytest temporary directories or known test suites -> TEST_FIXTURE, ARCHIVED, UNVERIFIED
    3. User uploaded or ambiguous manual files -> UNKNOWN, NEEDS_REVIEW, UNVERIFIED
    """
    version_id = row["version_id"]
    source_filename = str(row["source_filename"] or "")
    row_count = row["row_count"] or 0

    # Rule 1: Curated examples
    if "METR-LA" in source_filename or "METR-LA" in source_filename:
        return {
            "source_type": DatasetSourceType.CURATED_EXAMPLE.value,
            "lifecycle_state": DatasetLifecycleState.ACTIVE.value,
            "verification_state": DatasetVerificationState.UNVERIFIED.value,
            "reason": "Curated benchmark traffic speed dataset (METR-LA.csv, 34,272 rows, 207 sensors) without explicit verification pipeline evidence"
        }
    if "PEMS-BAY" in source_filename or "PEMS-BAY" in source_filename:
        return {
            "source_type": DatasetSourceType.CURATED_EXAMPLE.value,
            "lifecycle_state": DatasetLifecycleState.ACTIVE.value,
            "verification_state": DatasetVerificationState.UNVERIFIED.value,
            "reason": "Curated benchmark traffic speed dataset (PEMS-BAY.csv, 52,116 rows, 325 sensors) without explicit verification pipeline evidence"
        }

    # Rule 2: Explicit pytest paths or test fixtures
    if "pytest" in source_filename.lower():
        return {
            "source_type": DatasetSourceType.TEST_FIXTURE.value,
            "lifecycle_state": DatasetLifecycleState.ARCHIVED.value,
            "verification_state": DatasetVerificationState.UNVERIFIED.value,
            "reason": f"Created in temporary test directory ({source_filename})"
        }

    # Test fixtures identified from test suite run patterns (synthetic test data)
    test_fixture_versions = {
        "DS-0001", "DS-0004", "DS-0005", "DS-0006", "DS-0007", "DS-0008",
        "DS-0009", "DS-0010", "DS-0011", "DS-0012", "DS-0013", "DS-0014",
        "DS-0015", "DS-0016", "DS-0018", "DS-0019", "DS-0020", "DS-0022",
        "DS-0023", "DS-0024", "DS-0025", "DS-0026", "DS-0027", "DS-0030"
    }
    if version_id in test_fixture_versions:
        return {
            "source_type": DatasetSourceType.TEST_FIXTURE.value,
            "lifecycle_state": DatasetLifecycleState.ARCHIVED.value,
            "verification_state": DatasetVerificationState.UNVERIFIED.value,
            "reason": f"Synthetically generated during pre-Phase-B test suite execution (rows: {row_count})"
        }

    # Rule 3: Manual / Sample test uploads
    if "sample.csv" in source_filename.lower() or "upload.csv" in source_filename.lower() or "sample" in source_filename.lower():
        return {
            "source_type": DatasetSourceType.UNKNOWN.value,
            "lifecycle_state": DatasetLifecycleState.NEEDS_REVIEW.value,
            "verification_state": DatasetVerificationState.UNVERIFIED.value,
            "reason": f"Manual test upload/sample dataset without definitive production provenance (rows: {row_count})"
        }

    # Fallback
    return {
        "source_type": DatasetSourceType.UNKNOWN.value,
        "lifecycle_state": DatasetLifecycleState.NEEDS_REVIEW.value,
        "verification_state": DatasetVerificationState.UNVERIFIED.value,
        "reason": "Unclassified legacy record requiring administrator review"
    }


def run_migration(db_path: Optional[Any] = None) -> Dict[str, Any]:
    """
    Executes the lifecycle migration idempotently on the target database.
    """
    DatasetVersionRegistry.init_db(db_path)
    conn = get_db_connection(db_path)

    try:
        with conn:
            ensure_migration_table(conn)

            # Check if columns exist
            cursor = conn.execute("PRAGMA table_info(dataset_versions)")
            col_names = {row["name"] for row in cursor.fetchall()}

            if "source_type" not in col_names:
                conn.execute("ALTER TABLE dataset_versions ADD COLUMN source_type TEXT NOT NULL DEFAULT 'UNKNOWN'")
            if "lifecycle_state" not in col_names:
                conn.execute("ALTER TABLE dataset_versions ADD COLUMN lifecycle_state TEXT NOT NULL DEFAULT 'NEEDS_REVIEW'")
            if "verification_state" not in col_names:
                conn.execute("ALTER TABLE dataset_versions ADD COLUMN verification_state TEXT NOT NULL DEFAULT 'UNVERIFIED'")

            # Create performance indexes
            conn.execute("CREATE INDEX IF NOT EXISTS idx_dv_source_type ON dataset_versions(source_type)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_dv_lifecycle ON dataset_versions(lifecycle_state)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_dv_verification ON dataset_versions(verification_state)")

            # Fetch all records
            records = conn.execute("SELECT * FROM dataset_versions ORDER BY rowid ASC").fetchall()
            classification_report = []

            for rec in records:
                classification = classify_record(rec)
                v_id = rec["version_id"]

                conn.execute("""
                    UPDATE dataset_versions
                    SET source_type = ?,
                        lifecycle_state = ?,
                        verification_state = ?
                    WHERE version_id = ?
                """, (
                    classification["source_type"],
                    classification["lifecycle_state"],
                    classification["verification_state"],
                    v_id
                ))

                classification_report.append({
                    "version_id": v_id,
                    "source_filename": rec["source_filename"],
                    "row_count": rec["row_count"],
                    "source_type": classification["source_type"],
                    "lifecycle_state": classification["lifecycle_state"],
                    "verification_state": classification["verification_state"],
                    "reason": classification["reason"]
                })

            applied_at = datetime.now(timezone.utc).isoformat()
            conn.execute("""
                INSERT OR REPLACE INTO schema_migrations (version, name, applied_at)
                VALUES (?, ?, ?)
            """, (
                "2.0.0",
                MIGRATION_NAME,
                applied_at
            ))

        # Write out classification report artifact
        report_path = os.path.join(DATA_DIR, "legacy_record_classification_report.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump({
                "migration_id": MIGRATION_NAME,
                "applied_at": applied_at,
                "total_records": len(classification_report),
                "curated_examples": sum(1 for r in classification_report if r["source_type"] == "CURATED_EXAMPLE"),
                "test_fixtures": sum(1 for r in classification_report if r["source_type"] == "TEST_FIXTURE"),
                "unknown_needs_review": sum(1 for r in classification_report if r["source_type"] == "UNKNOWN"),
                "records": classification_report
            }, f, indent=2)

        return {
            "status": "SUCCESS",
            "migration_id": MIGRATION_NAME,
            "total_records_classified": len(classification_report),
            "report_path": report_path
        }
    finally:
        conn.close()


def rollback_migration(db_path: Optional[Any] = None) -> Dict[str, Any]:
    """
    Rolls back the migration: resets classified columns to default UNKNOWN/NEEDS_REVIEW and updates schema_migrations.
    """
    conn = get_db_connection(db_path)
    try:
        with conn:
            ensure_migration_table(conn)
            conn.execute("""
                UPDATE dataset_versions
                SET source_type = 'UNKNOWN',
                    lifecycle_state = 'NEEDS_REVIEW',
                    verification_state = 'UNVERIFIED'
            """)
            conn.execute("DELETE FROM schema_migrations WHERE name = ?", (MIGRATION_NAME,))

        return {"status": "ROLLEDBACK", "migration_id": MIGRATION_NAME}
    finally:
        conn.close()


if __name__ == "__main__":
    res = run_migration()
    print("Migration executed successfully:")
    print(json.dumps(res, indent=2))
