import io
import json
import pytest
import sqlite3
import pandas as pd
import numpy as np
from fastapi.testclient import TestClient

from src.api import app
from src.services.dataset_version_service import (
    DatasetVersionRegistry,
    DatasetFingerprint,
    DatasetSourceType,
    DatasetLifecycleState,
    DatasetVerificationState
)
from src.services.dataset_workspace_service import DatasetWorkspaceService
from src.services.ingestion.schemas import (
    IngestionFormat,
    IngestionStatus,
    IngestionConfig,
    IngestionLimits
)
from src.services.ingestion.parsers.base import BaseFormatParser

client = TestClient(app)


# ---------------------------------------------------------------------------
# 1. Assessment & Preview Boundary Tests (No Side Effects)
# ---------------------------------------------------------------------------

def test_assessment_creates_zero_registry_records(fresh_test_db):
    """Verifies that assessing a dataset creates NO dataset_versions records."""
    conn = sqlite3.connect(str(fresh_test_db))
    initial_count = conn.execute("SELECT COUNT(*) FROM dataset_versions").fetchone()[0]
    conn.close()

    csv_data = b"col1,col2,col3\n1,2,3\n4,5,6\n7,8,9\n"
    response = client.post(
        "/api/ingest/assess",
        files={"file": ("unregistered.csv", io.BytesIO(csv_data), "text/csv")},
        data={"max_preview_rows": 5}
    )
    assert response.status_code == 200
    res = response.json()
    assert res["status"] in ("COMPLETED", "COMPLETED_WITH_WARNINGS")
    assert res["row_count"] == 3
    assert res["column_count"] == 3
    assert len(res["preview"]) == 3

    # Verify database was NOT touched
    conn = sqlite3.connect(str(fresh_test_db))
    after_count = conn.execute("SELECT COUNT(*) FROM dataset_versions").fetchone()[0]
    conn.close()
    assert initial_count == after_count == 0


def test_assessment_never_assigns_target_column(fresh_test_db):
    """Verifies that ingestion assessment result does not contain or fabricate a target column."""
    csv_data = b"feature_a,feature_b,label\n1,10.5,0\n2,20.5,1\n3,30.5,0\n"
    response = client.post(
        "/api/ingest/assess",
        files={"file": ("data_with_label.csv", io.BytesIO(csv_data), "text/csv")}
    )
    assert response.status_code == 200
    res = response.json()
    # Ingestion result schema has no target_column field
    assert "target_column" not in res
    assert res["status"] in ("COMPLETED", "COMPLETED_WITH_WARNINGS")


def test_assessment_previews_all_six_formats():
    """Verifies preview and schema inspection for all 6 supported formats."""
    # 1. CSV
    csv_bytes = b"a,b,c\n1,2,3\n4,5,6\n"
    res_csv = client.post("/api/ingest/assess", files={"file": ("test.csv", io.BytesIO(csv_bytes), "text/csv")}).json()
    assert res_csv["detected_format"] == "CSV"
    assert res_csv["row_count"] == 2

    # 2. TSV
    tsv_bytes = b"a\tb\tc\n10\t20\t30\n"
    res_tsv = client.post("/api/ingest/assess", files={"file": ("test.tsv", io.BytesIO(tsv_bytes), "text/tab-separated-values")}).json()
    assert res_tsv["detected_format"] == "TSV"
    assert res_tsv["row_count"] == 1

    # 3. XLSX
    xlsx_bio = io.BytesIO()
    pd.DataFrame({"x": [100, 200], "y": [300, 400]}).to_excel(xlsx_bio, index=False)
    xlsx_bytes = xlsx_bio.getvalue()
    res_xlsx = client.post("/api/ingest/assess", files={"file": ("test.xlsx", io.BytesIO(xlsx_bytes), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")}).json()
    assert res_xlsx["detected_format"] == "XLSX"
    assert res_xlsx["row_count"] == 2

    # 4. Parquet
    parquet_bio = io.BytesIO()
    pd.DataFrame({"p1": [1.1, 2.2], "p2": ["cat", "dog"]}).to_parquet(parquet_bio)
    parquet_bytes = parquet_bio.getvalue()
    res_parquet = client.post("/api/ingest/assess", files={"file": ("test.parquet", io.BytesIO(parquet_bytes), "application/octet-stream")}).json()
    assert res_parquet["detected_format"] == "PARQUET"
    assert res_parquet["row_count"] == 2

    # 5. JSON
    json_bytes = json.dumps([{"id": 1, "val": "A"}, {"id": 2, "val": "B"}]).encode("utf-8")
    res_json = client.post("/api/ingest/assess", files={"file": ("test.json", io.BytesIO(json_bytes), "application/json")}).json()
    assert res_json["detected_format"] == "JSON"
    assert res_json["row_count"] == 2

    # 6. JSONL
    jsonl_bytes = b'{"name": "Alice", "age": 30}\n{"name": "Bob", "age": 25}\n'
    res_jsonl = client.post("/api/ingest/assess", files={"file": ("test.jsonl", io.BytesIO(jsonl_bytes), "application/x-ndjson")}).json()
    assert res_jsonl["detected_format"] == "JSONL"
    assert res_jsonl["row_count"] == 2


# ---------------------------------------------------------------------------
# 2. Explicit Registration & Target Validation Tests
# ---------------------------------------------------------------------------

def test_explicit_registration_success(fresh_test_db):
    """Verifies complete explicit registration workflow with hash validation."""
    csv_data = b"col_a,col_b,col_c\n10,20,30\n40,50,60\n70,80,90\n"
    computed_sha256 = BaseFormatParser.compute_sha256(csv_data)

    response = client.post(
        "/api/datasets/register",
        files={"file": ("experiment_raw.csv", io.BytesIO(csv_data), "text/csv")},
        data={
            "expected_sha256": computed_sha256,
            "dataset_name": "Telemetry Alpha",
            "description": "Baseline telemetry telemetry capture",
            "tags": "telemetry, alpha, v1",
            "target_column": "col_c"
        }
    )
    assert response.status_code == 200
    res = response.json()
    assert res["status"] == "success"
    assert res["is_duplicate"] is False
    assert res["version"]["version_id"].startswith("DS-")
    assert res["version"]["source_filename"] == "Telemetry Alpha"
    assert res["version"]["target_column"] == "col_c"
    assert res["version"]["row_count"] == 3
    assert res["version"]["column_count"] == 3


def test_explicit_registration_without_target_column(fresh_test_db):
    """Verifies dataset registration succeeds cleanly when target_column is not provided."""
    csv_data = b"feature1,feature2\n1.0,2.0\n3.0,4.0\n"
    computed_sha256 = BaseFormatParser.compute_sha256(csv_data)

    response = client.post(
        "/api/datasets/register",
        files={"file": ("unsupervised.csv", io.BytesIO(csv_data), "text/csv")},
        data={
            "expected_sha256": computed_sha256,
            "dataset_name": "Unsupervised Cluster Data"
        }
    )
    assert response.status_code == 200
    res = response.json()
    assert res["version"]["target_column"] is None


def test_registration_rejects_hash_mismatch(fresh_test_db):
    """Verifies that an altered or stale assessment hash is rejected with 400 Bad Request."""
    csv_data = b"col1,col2\n1,2\n3,4\n"
    wrong_sha256 = "0000000000000000000000000000000000000000000000000000000000000000"

    response = client.post(
        "/api/datasets/register",
        files={"file": ("tampered.csv", io.BytesIO(csv_data), "text/csv")},
        data={
            "expected_sha256": wrong_sha256,
            "dataset_name": "Tampered Dataset"
        }
    )
    assert response.status_code == 400
    assert "Content SHA-256 fingerprint mismatch" in response.json()["detail"]


def test_registration_rejects_invalid_target_column(fresh_test_db):
    """Verifies that an invalid target column choice is rejected without silent fallback."""
    csv_data = b"feat_a,feat_b\n10,20\n30,40\n"
    computed_sha256 = BaseFormatParser.compute_sha256(csv_data)

    response = client.post(
        "/api/datasets/register",
        files={"file": ("data.csv", io.BytesIO(csv_data), "text/csv")},
        data={
            "expected_sha256": computed_sha256,
            "dataset_name": "Invalid Target Test",
            "target_column": "non_existent_column_xyz"
        }
    )
    assert response.status_code == 400
    assert "Selected target column 'non_existent_column_xyz' does not exist" in response.json()["detail"]


# ---------------------------------------------------------------------------
# 3. Duplicate Content vs Dataset Identity Semantics (Audit Item 2)
# ---------------------------------------------------------------------------

def test_idempotent_retry_same_dataset_and_content(fresh_test_db):
    """Verifies that retrying the same registration request for the same dataset identity is idempotent."""
    csv_data = b"val1,val2\n100,200\n300,400\n"
    computed_sha256 = BaseFormatParser.compute_sha256(csv_data)

    # First registration
    res1 = client.post(
        "/api/datasets/register",
        files={"file": ("telemetry.csv", io.BytesIO(csv_data), "text/csv")},
        data={"expected_sha256": computed_sha256, "dataset_name": "Telemetry Dataset"}
    ).json()
    assert res1["status"] == "success"
    assert res1["is_duplicate"] is False
    v1_id = res1["version"]["version_id"]

    # Second registration with SAME dataset name and SAME content (idempotent retry)
    res2 = client.post(
        "/api/datasets/register",
        files={"file": ("telemetry.csv", io.BytesIO(csv_data), "text/csv")},
        data={"expected_sha256": computed_sha256, "dataset_name": "Telemetry Dataset"}
    ).json()
    assert res2["status"] == "success"
    assert res2["is_duplicate"] is True
    assert res2["version"]["version_id"] == v1_id

    # Verify only 1 version exists in DB for this dataset
    list_res = client.get("/api/datasets/versions").json()
    matching = [v for v in list_res if v["source_filename"] == "Telemetry Dataset"]
    assert len(matching) == 1


def test_identical_bytes_different_dataset_identities_not_merged(fresh_test_db):
    """
    CRITICAL AUDIT: Verifies that registering identical bytes as two independently named datasets
    (e.g., Dataset_Alpha and Dataset_Beta) creates two distinct dataset version records with independent identities,
    and does NOT silently merge them into one dataset.
    """
    csv_data = b"reading1,reading2\n10,20\n30,40\n"
    computed_sha256 = BaseFormatParser.compute_sha256(csv_data)

    # Register Dataset Alpha
    res_alpha = client.post(
        "/api/datasets/register",
        files={"file": ("raw_alpha.csv", io.BytesIO(csv_data), "text/csv")},
        data={
            "expected_sha256": computed_sha256,
            "dataset_name": "Dataset_Alpha",
            "description": "Alpha production environment readings"
        }
    ).json()
    assert res_alpha["status"] == "success"
    assert res_alpha["is_duplicate"] is False
    alpha_id = res_alpha["version"]["version_id"]
    assert res_alpha["version"]["source_filename"] == "Dataset_Alpha"

    # Register Dataset Beta (Identical bytes, but independently named dataset)
    res_beta = client.post(
        "/api/datasets/register",
        files={"file": ("raw_beta.csv", io.BytesIO(csv_data), "text/csv")},
        data={
            "expected_sha256": computed_sha256,
            "dataset_name": "Dataset_Beta",
            "description": "Beta testing sandbox readings"
        }
    ).json()
    assert res_beta["status"] == "success"
    assert res_beta["is_duplicate"] is False
    beta_id = res_beta["version"]["version_id"]
    assert res_beta["version"]["source_filename"] == "Dataset_Beta"

    # Must have distinct version IDs
    assert alpha_id != beta_id

    # Both must exist independently in registry with their respective notes
    ver_alpha = client.get(f"/api/datasets/versions/{alpha_id}").json()
    ver_beta = client.get(f"/api/datasets/versions/{beta_id}").json()
    assert ver_alpha["source_filename"] == "Dataset_Alpha"
    assert ver_alpha["notes"] == "Alpha production environment readings"
    assert ver_beta["source_filename"] == "Dataset_Beta"
    assert ver_beta["notes"] == "Beta testing sandbox readings"


def test_identical_bytes_unrelated_parent_preserves_lineage(fresh_test_db):
    """
    Verifies that registering identical bytes with a specific parent_version_id
    attaches explicit lineage to that parent and does NOT steal/merge an unrelated root version.
    """
    csv_base = b"col1\n100\n"
    sha_base = BaseFormatParser.compute_sha256(csv_base)
    res_base = client.post(
        "/api/datasets/register",
        files={"file": ("base.csv", io.BytesIO(csv_base), "text/csv")},
        data={"expected_sha256": sha_base, "dataset_name": "Root Pipeline"}
    ).json()
    root_id = res_base["version"]["version_id"]

    # Child dataset with same bytes as another file, but explicitly parented by Root Pipeline
    csv_child = b"col1\n100\n"
    sha_child = BaseFormatParser.compute_sha256(csv_child)
    res_child = client.post(
        "/api/datasets/register",
        files={"file": ("child.csv", io.BytesIO(csv_child), "text/csv")},
        data={
            "expected_sha256": sha_child,
            "dataset_name": "Root Pipeline (Step 2)",
            "parent_version_id": root_id
        }
    ).json()
    child_id = res_child["version"]["version_id"]

    assert child_id != root_id
    lineage = client.get(f"/api/datasets/versions/{child_id}/lineage").json()
    assert root_id in lineage["parent_versions"]


def test_invalid_nonexistent_parent_rejected(fresh_test_db):
    """Verifies that attempting to register with a nonexistent parent_version_id is rejected."""
    csv_data = b"a,b\n1,2\n"
    sha = BaseFormatParser.compute_sha256(csv_data)
    response = client.post(
        "/api/datasets/register",
        files={"file": ("orphan.csv", io.BytesIO(csv_data), "text/csv")},
        data={
            "expected_sha256": sha,
            "dataset_name": "Orphan Dataset",
            "parent_version_id": "DS-NONEXISTENT-9999"
        }
    )
    assert response.status_code == 400
    assert "Parent dataset version 'DS-NONEXISTENT-9999' does not exist" in response.json()["detail"]


# ---------------------------------------------------------------------------
# 4. Multi-Format Explicit Registration Tests
# ---------------------------------------------------------------------------

def test_explicit_registration_parquet(fresh_test_db):
    """Verifies explicit registration of a Parquet dataset."""
    df = pd.DataFrame({"metric": [10.5, 20.8, 30.2], "status": ["OK", "WARN", "OK"]})
    bio = io.BytesIO()
    df.to_parquet(bio)
    parquet_bytes = bio.getvalue()
    computed_sha256 = BaseFormatParser.compute_sha256(parquet_bytes)

    response = client.post(
        "/api/datasets/register",
        files={"file": ("metrics.parquet", io.BytesIO(parquet_bytes), "application/octet-stream")},
        data={
            "expected_sha256": computed_sha256,
            "dataset_name": "Parquet Metrics",
            "format": "PARQUET"
        }
    )
    assert response.status_code == 200
    res = response.json()
    assert res["status"] == "success"
    assert res["version"]["column_count"] == 2
    assert res["version"]["row_count"] == 3


def test_explicit_registration_xlsx(fresh_test_db):
    """Verifies explicit registration of an XLSX dataset."""
    df = pd.DataFrame({"cost": [100, 200], "item": ["A", "B"]})
    bio = io.BytesIO()
    df.to_excel(bio, index=False)
    xlsx_bytes = bio.getvalue()
    computed_sha256 = BaseFormatParser.compute_sha256(xlsx_bytes)

    response = client.post(
        "/api/datasets/register",
        files={"file": ("costs.xlsx", io.BytesIO(xlsx_bytes), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
        data={
            "expected_sha256": computed_sha256,
            "dataset_name": "Financial Costs",
            "format": "XLSX"
        }
    )
    assert response.status_code == 200
    res = response.json()
    assert res["status"] == "success"
    assert res["version"]["row_count"] == 2


def test_explicit_registration_json(fresh_test_db):
    """Verifies explicit registration of a JSON dataset."""
    payload = [{"sensor": "temp", "val": 22.5}, {"sensor": "pressure", "val": 101.3}]
    json_bytes = json.dumps(payload).encode("utf-8")
    computed_sha256 = BaseFormatParser.compute_sha256(json_bytes)

    response = client.post(
        "/api/datasets/register",
        files={"file": ("sensors.json", io.BytesIO(json_bytes), "application/json")},
        data={
            "expected_sha256": computed_sha256,
            "dataset_name": "Sensor Stream",
            "format": "JSON"
        }
    )
    assert response.status_code == 200
    res = response.json()
    assert res["status"] == "success"
    assert res["version"]["row_count"] == 2


# ---------------------------------------------------------------------------
# 5. Version Immutability & Schema Evolution Tests
# ---------------------------------------------------------------------------

def test_version_lineage_and_immutability(fresh_test_db):
    """Verifies version lineage linking, parent record immutability, schema diff, and rename analysis."""
    # Version 1 (Base)
    csv_v1 = b"id,customer_name,score\n1,Alice,85\n2,Bob,90\n"
    sha1 = BaseFormatParser.compute_sha256(csv_v1)
    res_v1 = client.post(
        "/api/datasets/register",
        files={"file": ("customers_v1.csv", io.BytesIO(csv_v1), "text/csv")},
        data={"expected_sha256": sha1, "dataset_name": "Customers Base"}
    ).json()
    v1_id = res_v1["version"]["version_id"]
    v1_hash = res_v1["version"]["dataset_hash"]
    v1_schema_hash = res_v1["version"]["schema_hash"]

    # Version 2 (Child with dropped score, added rating, added email, changed row count)
    csv_v2 = b"id,customer_name,rating,email\n1,Alice,85,alice@example.com\n2,Bob,90,bob@example.com\n3,Charlie,95,charlie@example.com\n"
    sha2 = BaseFormatParser.compute_sha256(csv_v2)
    res_v2 = client.post(
        "/api/datasets/register",
        files={"file": ("customers_v2.csv", io.BytesIO(csv_v2), "text/csv")},
        data={
            "expected_sha256": sha2,
            "dataset_name": "Customers V2",
            "parent_version_id": v1_id
        }
    ).json()
    v2_id = res_v2["version"]["version_id"]

    # IMMUTABILITY CHECK: Parent record v1 must remain byte-for-byte unchanged
    v1_after = client.get(f"/api/datasets/versions/{v1_id}").json()
    assert v1_after["dataset_hash"] == v1_hash
    assert v1_after["schema_hash"] == v1_schema_hash
    assert v1_after["row_count"] == 2
    assert v1_after["column_count"] == 3

    # Verify lineage link
    lineage = client.get(f"/api/datasets/versions/{v2_id}/lineage").json()
    assert v1_id in lineage["parent_versions"]

    # Compare versions
    diff = client.get(f"/api/datasets/compare?version_a={v1_id}&version_b={v2_id}").json()
    assert diff["content_changed"] is True
    assert diff["schema_changed"] is True
    assert diff["row_count_delta"] == 1  # 3 - 2
    assert diff["column_count_delta"] == 1  # 4 - 3
    assert "email" in diff["added_columns"]
    assert "rating" in diff["added_columns"]
    assert "score" in diff["removed_columns"]
    assert diff["is_same_lineage"] is True

    # Check ambiguous rename detection
    assert diff["has_ambiguous_renames"] is True
    assert any(r["candidate_from"] == "score" and r["candidate_to"] == "rating" for r in diff["possible_renames"])


def test_schema_snapshot_endpoint(fresh_test_db):
    """Verifies GET /api/datasets/versions/{version_id}/schema returns accurate snapshot."""
    csv_data = b"colA,colB,colC\n1,foo,1.5\n2,bar,2.5\n"
    sha = BaseFormatParser.compute_sha256(csv_data)
    res = client.post(
        "/api/datasets/register",
        files={"file": ("schema_test.csv", io.BytesIO(csv_data), "text/csv")},
        data={"expected_sha256": sha, "dataset_name": "Schema Snapshot Test"}
    ).json()
    v_id = res["version"]["version_id"]

    schema_res = client.get(f"/api/datasets/versions/{v_id}/schema")
    assert schema_res.status_code == 200
    s_data = schema_res.json()
    assert s_data["version_id"] == v_id
    assert s_data["column_count"] == 3
    assert s_data["row_count"] == 2
    assert "colA" in s_data["schema_summary"]["column_names"]
    assert "colB" in s_data["schema_summary"]["column_names"]
    assert "colC" in s_data["schema_summary"]["column_names"]


def test_compare_nonexistent_version_returns_404():
    """Verifies comparing nonexistent version returns 404."""
    resp = client.get("/api/datasets/compare?version_a=DS-NONEXISTENT&version_b=DS-NONEXISTENT")
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# 6. Strict Lineage, Idempotency, Transaction Rollback & Migration Safety Tests
# ---------------------------------------------------------------------------

def test_unrelated_parent_dataset_identity_rejected(fresh_test_db):
    """
    CRITICAL LINEAGE AUDIT: Verifies that attempting to attach an unrelated parent version
    from a different dataset identity is strictly rejected with 400 Bad Request.
    """
    # 1. Register base dataset "Customer Churn"
    csv1 = b"cust_id,churn\n1,0\n2,1\n"
    sha1 = BaseFormatParser.compute_sha256(csv1)
    res1 = client.post(
        "/api/datasets/register",
        files={"file": ("churn.csv", io.BytesIO(csv1), "text/csv")},
        data={"expected_sha256": sha1, "dataset_name": "Customer Churn"}
    ).json()
    churn_id = res1["version"]["version_id"]

    # 2. Attempt to register an unrelated dataset "Employee Payroll" with parent_version_id = churn_id
    csv2 = b"emp_id,salary\n101,50000\n102,60000\n"
    sha2 = BaseFormatParser.compute_sha256(csv2)
    response = client.post(
        "/api/datasets/register",
        files={"file": ("payroll.csv", io.BytesIO(csv2), "text/csv")},
        data={
            "expected_sha256": sha2,
            "dataset_name": "Employee Payroll",
            "parent_version_id": churn_id
        }
    )
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "Cross-dataset parent lineage is not permitted" in detail

    # Verify no version or lineage link was created for Employee Payroll
    conn = sqlite3.connect(str(fresh_test_db))
    rows = conn.execute("SELECT * FROM dataset_versions WHERE source_filename = 'Employee Payroll'").fetchall()
    links = conn.execute("SELECT * FROM lineage_links WHERE source_id = ? AND target_type = 'dataset_version'", (churn_id,)).fetchall()
    conn.close()
    assert len(rows) == 0
    assert len(links) == 0


def test_parent_identity_inherited_when_omitted(fresh_test_db):
    """Verifies that child version inherits parent dataset identity when dataset_name is omitted."""
    csv1 = b"x,y\n1,2\n"
    sha1 = BaseFormatParser.compute_sha256(csv1)
    res1 = client.post(
        "/api/datasets/register",
        files={"file": ("v1.csv", io.BytesIO(csv1), "text/csv")},
        data={"expected_sha256": sha1, "dataset_name": "Sensor Stream Alpha"}
    ).json()
    v1_id = res1["version"]["version_id"]

    csv2 = b"x,y\n1,2\n3,4\n"
    sha2 = BaseFormatParser.compute_sha256(csv2)
    res2 = client.post(
        "/api/datasets/register",
        files={"file": ("v2_unnamed.csv", io.BytesIO(csv2), "text/csv")},
        data={"expected_sha256": sha2, "parent_version_id": v1_id}
    ).json()
    assert res2["status"] == "success"
    assert res2["version"]["source_filename"] == "Sensor Stream Alpha"


def test_same_filename_and_bytes_distinct_dataset_names_not_merged(fresh_test_db):
    """
    Verifies that two registrations using the EXACT same upload filename ('data.csv') and identical bytes,
    but with distinct explicit dataset_names ('Project Alpha Data' vs 'Project Beta Data'),
    are NOT accidentally merged and receive separate version IDs.
    """
    csv_bytes = b"col1,col2\n10,20\n30,40\n"
    sha = BaseFormatParser.compute_sha256(csv_bytes)

    res_alpha = client.post(
        "/api/datasets/register",
        files={"file": ("data.csv", io.BytesIO(csv_bytes), "text/csv")},
        data={"expected_sha256": sha, "dataset_name": "Project Alpha Data", "description": "Alpha notes"}
    ).json()

    res_beta = client.post(
        "/api/datasets/register",
        files={"file": ("data.csv", io.BytesIO(csv_bytes), "text/csv")},
        data={"expected_sha256": sha, "dataset_name": "Project Beta Data", "description": "Beta notes"}
    ).json()

    assert res_alpha["version"]["version_id"] != res_beta["version"]["version_id"]
    assert res_alpha["version"]["source_filename"] == "Project Alpha Data"
    assert res_beta["version"]["source_filename"] == "Project Beta Data"
    assert res_alpha["version"]["notes"] == "Alpha notes"
    assert res_beta["version"]["notes"] == "Beta notes"


def test_idempotency_does_not_leak_unrelated_dataset_metadata(fresh_test_db):
    """Verifies that an idempotent retry returns only the matching dataset's metadata."""
    csv_a = b"val\n1\n"
    sha_a = BaseFormatParser.compute_sha256(csv_a)
    client.post(
        "/api/datasets/register",
        files={"file": ("a.csv", io.BytesIO(csv_a), "text/csv")},
        data={"expected_sha256": sha_a, "dataset_name": "Private Dataset A", "description": "Confidential A"}
    )

    csv_b = b"val\n2\n"
    sha_b = BaseFormatParser.compute_sha256(csv_b)
    client.post(
        "/api/datasets/register",
        files={"file": ("b.csv", io.BytesIO(csv_b), "text/csv")},
        data={"expected_sha256": sha_b, "dataset_name": "Public Dataset B", "description": "Public B"}
    )

    # Retry registration of Dataset B
    retry_b = client.post(
        "/api/datasets/register",
        files={"file": ("b.csv", io.BytesIO(csv_b), "text/csv")},
        data={"expected_sha256": sha_b, "dataset_name": "Public Dataset B", "description": "Public B"}
    ).json()

    assert retry_b["is_duplicate"] is True
    assert retry_b["version"]["source_filename"] == "Public Dataset B"
    assert retry_b["version"]["notes"] == "Public B"
    assert "Private Dataset A" not in json.dumps(retry_b)


def test_invalid_parent_creates_zero_versions_or_lineage(fresh_test_db):
    """Verifies that an invalid parent ID causes zero records or lineage to be inserted."""
    conn = sqlite3.connect(str(fresh_test_db))
    initial_ver_count = conn.execute("SELECT COUNT(*) FROM dataset_versions").fetchone()[0]
    initial_lin_count = conn.execute("SELECT COUNT(*) FROM lineage_links").fetchone()[0]
    conn.close()

    csv_data = b"colA\n1\n"
    sha = BaseFormatParser.compute_sha256(csv_data)
    res = client.post(
        "/api/datasets/register",
        files={"file": ("fail.csv", io.BytesIO(csv_data), "text/csv")},
        data={"expected_sha256": sha, "dataset_name": "Fail Dataset", "parent_version_id": "DS-INVALID"}
    )
    assert res.status_code == 400

    conn = sqlite3.connect(str(fresh_test_db))
    after_ver_count = conn.execute("SELECT COUNT(*) FROM dataset_versions").fetchone()[0]
    after_lin_count = conn.execute("SELECT COUNT(*) FROM lineage_links").fetchone()[0]
    conn.close()

    assert initial_ver_count == after_ver_count
    assert initial_lin_count == after_lin_count


def test_database_migration_uniqueness_constraint_safety(tmp_path):
    """
    CRITICAL DATABASE AUDIT: Verifies that a legacy database with strict UNIQUE(dataset_hash)
    migrates safely via DatasetVersionRegistry.init_db, preserving all rows, columns, and indexes,
    and allows coexisting identical hashes for distinct datasets while passing PRAGMA integrity_check.
    """
    legacy_db_path = tmp_path / "legacy_test.db"
    conn = sqlite3.connect(str(legacy_db_path))
    
    # Create legacy table with UNIQUE(dataset_hash) constraint
    conn.execute("""
        CREATE TABLE dataset_versions (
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
            metadata_json TEXT,
            source_type TEXT NOT NULL DEFAULT 'UNKNOWN',
            lifecycle_state TEXT NOT NULL DEFAULT 'NEEDS_REVIEW',
            verification_state TEXT NOT NULL DEFAULT 'UNVERIFIED',
            schema_version TEXT NOT NULL DEFAULT '2.0.0'
        )
    """)
    # Insert 3 sample rows
    for i in range(1, 4):
        conn.execute(
            "INSERT INTO dataset_versions (version_id, dataset_hash, schema_hash, source_filename, created_at, row_count, column_count) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (f"DS-{i:04d}", f"hash_{i}", f"schema_{i}", f"file_{i}.csv", "2026-01-01T00:00:00", 10, 2)
        )
    conn.commit()
    conn.close()

    # Run init_db migration
    DatasetVersionRegistry.init_db(legacy_db_path)

    # Verify migration results
    conn = sqlite3.connect(str(legacy_db_path))
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM dataset_versions ORDER BY version_id").fetchall()
    assert len(rows) == 3
    assert rows[0]["version_id"] == "DS-0001"
    assert rows[1]["version_id"] == "DS-0002"
    assert rows[2]["version_id"] == "DS-0003"

    # Verify integrity check passes
    integrity = conn.execute("PRAGMA integrity_check").fetchall()
    assert integrity[0][0] == "ok"

    # Verify identical hashes can now coexist for distinct datasets
    df1 = pd.DataFrame({"a": [1, 2]})
    v4 = DatasetVersionRegistry.register_version(df1, source_filename="Dataset 4", allow_duplicate_content=True, db_path=legacy_db_path)
    v5 = DatasetVersionRegistry.register_version(df1, source_filename="Dataset 5", allow_duplicate_content=True, db_path=legacy_db_path)
    assert v4["version_id"] != v5["version_id"]
    assert v4["dataset_hash"] == v5["dataset_hash"]

    # Total rows should now be 5
    total_count = conn.execute("SELECT COUNT(*) FROM dataset_versions").fetchone()[0]
    conn.close()
    assert total_count == 5

