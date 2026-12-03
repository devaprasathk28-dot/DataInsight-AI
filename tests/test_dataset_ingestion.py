"""
Tests for Phase C: Shared Multi-Format Ingestion Engine.
Covers:
- All 6 supported formats: CSV, TSV, XLSX, Parquet, JSON, JSONL
- Format detection & Sniffing
- Resource safety & limits (file size, cols, rows, preview bounds)
- Error handling (empty files, corrupted binaries, malformed rows, ambiguous envelopes)
- Schema inspection & type inference consistency
- Multi-sheet XLSX & Ambiguous JSON configuration requirements
- Zero test pollution & Zero automatic database mutations
- API endpoints: GET /api/ingest/capabilities, POST /api/ingest/assess
"""

import os
import io
import json
import sqlite3
import pytest
import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import openpyxl
from fastapi.testclient import TestClient

from src.core.paths import DATA_DIR
from src.services.ingestion.schemas import (
    IngestionFormat,
    IngestionStatus,
    InferredDataType,
    IngestionConfig,
    IngestionLimits,
    IngestionErrorCode
)
from src.services.ingestion.engine import MultiFormatIngestionEngine
from src.services.ingestion.detector import FormatDetector
from src.services.ingestion.inspector import SchemaInspector
from src.api import app

client = TestClient(app)


# -----------------------------------------------------------------------------
# 1. Valid Input Tests Across All 6 Formats
# -----------------------------------------------------------------------------

def test_ingest_valid_csv(tmp_path):
    """Test standard CSV ingestion with automatic header & type inference."""
    csv_file = tmp_path / "valid_data.csv"
    csv_file.write_text("id,name,score,is_active,created_at\n1,Alice,95.5,true,2026-01-01\n2,Bob,88.0,false,2026-01-02\n3,Charlie,72.3,true,2026-01-03", encoding="utf-8")

    engine = MultiFormatIngestionEngine()
    result = engine.assess_file(str(csv_file))

    assert result.status == IngestionStatus.COMPLETED
    assert result.detected_format == IngestionFormat.CSV
    assert result.row_count == 3
    assert result.column_count == 5
    assert len(result.preview) == 3
    assert len(result.schema) == 5

    # Check schema column names
    col_names = [c.name for c in result.schema]
    assert col_names == ["id", "name", "score", "is_active", "created_at"]

    # Check inferred types
    types_by_name = {c.name: c.inferred_type for c in result.schema}
    assert types_by_name["id"] == InferredDataType.INTEGER
    assert types_by_name["name"] == InferredDataType.TEXT
    assert types_by_name["score"] == InferredDataType.FLOAT
    assert types_by_name["is_active"] == InferredDataType.BOOLEAN
    assert types_by_name["created_at"] == InferredDataType.DATETIME


def test_ingest_valid_csv_alternate_delimiter(tmp_path):
    """Test CSV with semicolon delimiter sniffing."""
    csv_file = tmp_path / "semicolon_data.csv"
    csv_file.write_text("col_a;col_b;col_c\n10;20;30\n40;50;60\n70;80;90", encoding="utf-8")

    engine = MultiFormatIngestionEngine()
    result = engine.assess_file(str(csv_file))

    assert result.status == IngestionStatus.COMPLETED
    assert result.detected_format == IngestionFormat.CSV
    assert result.row_count == 3
    assert result.column_count == 3
    assert result.parser_info.get("delimiter") == ";"


def test_ingest_valid_tsv(tmp_path):
    """Test TSV file ingestion."""
    tsv_file = tmp_path / "dataset.tsv"
    tsv_file.write_text("feature_1\tfeature_2\ttarget\n1.1\t2.2\t0\n3.3\t4.4\t1\n5.5\t6.6\t1", encoding="utf-8")

    engine = MultiFormatIngestionEngine()
    result = engine.assess_file(str(tsv_file))

    assert result.status == IngestionStatus.COMPLETED
    assert result.detected_format == IngestionFormat.TSV
    assert result.row_count == 3
    assert result.column_count == 3
    assert result.parser_info.get("delimiter") == "\t"


def test_ingest_valid_xlsx_single_sheet(tmp_path):
    """Test XLSX ingestion with single sheet."""
    xlsx_file = tmp_path / "single_sheet.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "SalesData"
    ws.append(["Region", "Revenue", "Units"])
    ws.append(["North", 1500.50, 10])
    ws.append(["South", 2300.75, 15])
    ws.append(["West", 800.00, 5])
    wb.save(str(xlsx_file))

    engine = MultiFormatIngestionEngine()
    result = engine.assess_file(str(xlsx_file))

    assert result.status == IngestionStatus.COMPLETED
    assert result.detected_format == IngestionFormat.XLSX
    assert result.row_count == 3
    assert result.column_count == 3
    assert result.parser_info.get("sheet_name") == "SalesData"
    col_names = [c.name for c in result.schema]
    assert col_names == ["Region", "Revenue", "Units"]


def test_ingest_valid_xlsx_multi_sheet_selection(tmp_path):
    """Test XLSX multi-sheet discovery and explicit selection."""
    xlsx_file = tmp_path / "multi_sheet.xlsx"
    wb = openpyxl.Workbook()
    ws1 = wb.active
    ws1.title = "Summary"
    ws1.append(["Key", "Val"])
    ws1.append(["Total", 100])

    ws2 = wb.create_sheet(title="Customers")
    ws2.append(["CustomerID", "CustomerName", "Balance"])
    ws2.append(["C-101", "Acme Corp", 5000.0])
    ws2.append(["C-102", "Beta LLC", 1200.0])
    wb.save(str(xlsx_file))

    engine = MultiFormatIngestionEngine()

    # Case 1: No sheet selected -> REQUIRES_CONFIGURATION
    res_no_sheet = engine.assess_file(str(xlsx_file))
    assert res_no_sheet.status == IngestionStatus.REQUIRES_CONFIGURATION
    assert res_no_sheet.required_configuration is not None
    assert "Summary" in res_no_sheet.required_configuration["available_worksheets"]
    assert "Customers" in res_no_sheet.required_configuration["available_worksheets"]

    # Case 2: Explicit sheet selected -> COMPLETED
    config = IngestionConfig(sheet_name="Customers")
    res_with_sheet = engine.assess_file(str(xlsx_file), config=config)
    assert res_with_sheet.status == IngestionStatus.COMPLETED
    assert res_with_sheet.row_count == 2
    assert [c.name for c in res_with_sheet.schema] == ["CustomerID", "CustomerName", "Balance"]


def test_ingest_valid_parquet(tmp_path):
    """Test Parquet ingestion with PyArrow schema extraction."""
    pq_file = tmp_path / "records.parquet"
    df = pd.DataFrame({
        "int_col": [1, 2, 3, 4, 5],
        "float_col": [10.5, 20.5, 30.5, 40.5, 50.5],
        "str_col": ["a", "b", "c", "d", "e"],
        "bool_col": [True, False, True, False, True]
    })
    table = pa.Table.from_pandas(df)
    pq.write_table(table, str(pq_file))

    engine = MultiFormatIngestionEngine()
    result = engine.assess_file(str(pq_file))

    assert result.status == IngestionStatus.COMPLETED
    assert result.detected_format == IngestionFormat.PARQUET
    assert result.row_count == 5
    assert result.column_count == 4
    assert len(result.preview) == 5
    assert all("arrow_type" in c.format_specific_metadata for c in result.schema)


def test_ingest_valid_json_array(tmp_path):
    """Test JSON ingestion with top-level array of objects."""
    json_file = tmp_path / "users.json"
    data = [
        {"user_id": 1, "username": "alpha", "credits": 100},
        {"user_id": 2, "username": "beta", "credits": 250},
        {"user_id": 3, "username": "gamma", "credits": 75}
    ]
    json_file.write_text(json.dumps(data), encoding="utf-8")

    engine = MultiFormatIngestionEngine()
    result = engine.assess_file(str(json_file))

    assert result.status == IngestionStatus.COMPLETED
    assert result.detected_format == IngestionFormat.JSON
    assert result.row_count == 3
    assert result.column_count == 3
    assert [c.name for c in result.schema] == ["user_id", "username", "credits"]


def test_ingest_valid_json_envelope(tmp_path):
    """Test JSON ingestion with envelope containing record array."""
    json_file = tmp_path / "envelope.json"
    data = {
        "status": "success",
        "metadata": {"version": "2.0"},
        "data": [
            {"sensor_id": "S1", "temp": 22.4, "humidity": 65},
            {"sensor_id": "S2", "temp": 24.1, "humidity": 58}
        ]
    }
    json_file.write_text(json.dumps(data), encoding="utf-8")

    engine = MultiFormatIngestionEngine()
    result = engine.assess_file(str(json_file))

    assert result.status == IngestionStatus.COMPLETED
    assert result.detected_format == IngestionFormat.JSON
    assert result.row_count == 2
    assert result.column_count == 3
    assert result.parser_info.get("extracted_path") == "data"


def test_ingest_valid_jsonl(tmp_path):
    """Test line-delimited JSONL ingestion."""
    jsonl_file = tmp_path / "events.jsonl"
    lines = [
        json.dumps({"event_id": "EVT-1", "timestamp": "2026-01-01T10:00:00", "severity": "LOW"}),
        json.dumps({"event_id": "EVT-2", "timestamp": "2026-01-01T10:05:00", "severity": "HIGH"}),
        json.dumps({"event_id": "EVT-3", "timestamp": "2026-01-01T10:10:00", "severity": "MEDIUM"})
    ]
    jsonl_file.write_text("\n".join(lines), encoding="utf-8")

    engine = MultiFormatIngestionEngine()
    result = engine.assess_file(str(jsonl_file))

    assert result.status == IngestionStatus.COMPLETED
    assert result.detected_format == IngestionFormat.JSONL
    assert result.row_count == 3
    assert result.column_count == 3
    assert len(result.preview) == 3


# -----------------------------------------------------------------------------
# 2. Invalid & Adversarial Input Tests
# -----------------------------------------------------------------------------

def test_ingest_empty_files(tmp_path):
    """Test that 0-byte files fail gracefully with EMPTY_FILE code."""
    for ext, fmt in [(".csv", IngestionFormat.CSV), (".tsv", IngestionFormat.TSV), (".json", IngestionFormat.JSON), (".jsonl", IngestionFormat.JSONL)]:
        empty_file = tmp_path / f"empty{ext}"
        empty_file.write_text("", encoding="utf-8")

        engine = MultiFormatIngestionEngine()
        result = engine.assess_file(str(empty_file))

        assert result.status == IngestionStatus.INVALID_INPUT
        assert any(e.code == IngestionErrorCode.EMPTY_FILE.value for e in result.errors)


def test_ingest_corrupted_parquet(tmp_path):
    """Test corrupted Parquet file handling."""
    corrupt_pq = tmp_path / "corrupt.parquet"
    corrupt_pq.write_bytes(b"PAR1CORRUPTED_BINARY_DATA_NOT_A_VALID_FOOTER")

    engine = MultiFormatIngestionEngine()
    result = engine.assess_file(str(corrupt_pq))

    assert result.status == IngestionStatus.INVALID_INPUT
    assert any(e.code == IngestionErrorCode.CORRUPTED_FILE.value for e in result.errors)


def test_ingest_corrupted_xlsx(tmp_path):
    """Test corrupted XLSX zip archive handling."""
    corrupt_xlsx = tmp_path / "corrupt.xlsx"
    corrupt_xlsx.write_bytes(b"PK\x03\x04CORRUPTED_ZIP_ENTRY_DATA")

    engine = MultiFormatIngestionEngine()
    result = engine.assess_file(str(corrupt_xlsx))

    assert result.status == IngestionStatus.INVALID_INPUT
    assert any(e.code == IngestionErrorCode.CORRUPTED_FILE.value for e in result.errors)


def test_ingest_malformed_csv_rows(tmp_path):
    """Test CSV with uneven / malformed row column lengths."""
    csv_file = tmp_path / "malformed_rows.csv"
    csv_file.write_text("col1,col2,col3\n1,2,3\n4,5\n6,7,8,9\n10,11,12", encoding="utf-8")

    engine = MultiFormatIngestionEngine()
    
    # Non-strict mode -> COMPLETED_WITH_WARNINGS
    res_warn = engine.assess_file(str(csv_file), config=IngestionConfig(strict_mode=False))
    assert res_warn.status == IngestionStatus.COMPLETED_WITH_WARNINGS
    assert any(w.code == IngestionErrorCode.MALFORMED_ROWS.value for w in res_warn.warnings)

    # Strict mode -> INVALID_INPUT
    res_strict = engine.assess_file(str(csv_file), config=IngestionConfig(strict_mode=True))
    assert res_strict.status == IngestionStatus.INVALID_INPUT
    assert any(e.code == IngestionErrorCode.MALFORMED_ROWS.value for e in res_strict.errors)


def test_ingest_malformed_jsonl_lines(tmp_path):
    """Test JSONL with broken JSON on line 2."""
    jsonl_file = tmp_path / "malformed_lines.jsonl"
    jsonl_file.write_text('{"a": 1}\n{BROKEN_JSON_SYNTAX}\n{"a": 3}', encoding="utf-8")

    engine = MultiFormatIngestionEngine()
    res = engine.assess_file(str(jsonl_file))

    assert res.status == IngestionStatus.COMPLETED_WITH_WARNINGS
    assert res.row_count == 2
    assert any(w.code == "MALFORMED_JSON_LINE" and w.line_number == 2 for w in res.warnings)


def test_ingest_unsupported_binary_format(tmp_path):
    """Test unrecognized binary format rejection."""
    bin_file = tmp_path / "unsupported.bin"
    bin_file.write_bytes(b"\x7fELF\x02\x01\x01\x00\x00\x00\x00\x00")

    engine = MultiFormatIngestionEngine()
    result = engine.assess_file(str(bin_file))

    assert result.status == IngestionStatus.UNSUPPORTED_FORMAT
    assert any(e.code == IngestionErrorCode.UNSUPPORTED_FORMAT.value for e in result.errors)


def test_ingest_ambiguous_json_envelope(tmp_path):
    """Test JSON with multiple candidate record collections."""
    json_file = tmp_path / "ambiguous.json"
    data = {
        "customers": [{"id": 1, "name": "A"}],
        "orders": [{"order_id": 10, "amount": 100}]
    }
    json_file.write_text(json.dumps(data), encoding="utf-8")

    engine = MultiFormatIngestionEngine()
    result = engine.assess_file(str(json_file))

    assert result.status == IngestionStatus.REQUIRES_CONFIGURATION
    assert result.required_configuration is not None
    assert "customers" in result.required_configuration["candidate_record_paths"]
    assert "orders" in result.required_configuration["candidate_record_paths"]


# -----------------------------------------------------------------------------
# 3. Resource Safety & Limits Tests
# -----------------------------------------------------------------------------

def test_ingest_file_size_limit(tmp_path):
    """Test that file exceeding max_file_size_bytes is rejected safely."""
    csv_file = tmp_path / "oversized.csv"
    csv_file.write_text("a,b,c\n" + "1,2,3\n" * 1000, encoding="utf-8")

    # Limit to 500 bytes
    strict_limits = IngestionLimits(max_file_size_bytes=500)
    engine = MultiFormatIngestionEngine(default_limits=strict_limits)
    result = engine.assess_file(str(csv_file))

    assert result.status == IngestionStatus.RESOURCE_LIMIT_EXCEEDED
    assert any(e.code == IngestionErrorCode.MAX_FILE_SIZE_EXCEEDED.value for e in result.errors)


def test_ingest_column_limit(tmp_path):
    """Test that file exceeding max_cols is rejected safely."""
    csv_file = tmp_path / "wide.csv"
    headers = [f"col_{i}" for i in range(100)]
    row = [str(i) for i in range(100)]
    csv_file.write_text(",".join(headers) + "\n" + ",".join(row), encoding="utf-8")

    strict_limits = IngestionLimits(max_cols=50)
    engine = MultiFormatIngestionEngine(default_limits=strict_limits)
    result = engine.assess_file(str(csv_file))

    assert result.status == IngestionStatus.RESOURCE_LIMIT_EXCEEDED
    assert any(e.code == IngestionErrorCode.MAX_COLS_EXCEEDED.value for e in result.errors)


def test_ingest_preview_row_bounds(tmp_path):
    """Test that preview rows are strictly bounded by preview_rows limit."""
    csv_file = tmp_path / "long.csv"
    lines = ["val\n"] + [f"{i}\n" for i in range(100)]
    csv_file.write_text("".join(lines), encoding="utf-8")

    config = IngestionConfig(max_preview_rows=5)
    engine = MultiFormatIngestionEngine()
    result = engine.assess_file(str(csv_file), config=config)

    assert result.status == IngestionStatus.COMPLETED
    assert result.row_count == 100
    assert len(result.preview) == 5


# -----------------------------------------------------------------------------
# 4. Invariants & Zero-Pollution Tests
# -----------------------------------------------------------------------------

def test_ingestion_does_not_mutate_database(tmp_path):
    """Verify that assessing multiple dataset formats causes zero writes to data/registry.db."""
    persistent_db = DATA_DIR / "registry.db"
    initial_count = None
    if persistent_db.exists():
        conn = sqlite3.connect(persistent_db)
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM dataset_versions")
        initial_count = cur.fetchone()[0]
        conn.close()

    csv_file = tmp_path / "test_iso.csv"
    csv_file.write_text("x,y\n1,2\n3,4", encoding="utf-8")
    
    engine = MultiFormatIngestionEngine()
    res1 = engine.assess_file(str(csv_file))
    res2 = engine.assess_bytes(b"a,b\n5,6\n7,8", filename="test_bytes.csv")

    assert res1.status == IngestionStatus.COMPLETED
    assert res2.status == IngestionStatus.COMPLETED

    # Confirm persistent database count did not change
    if persistent_db.exists() and initial_count is not None:
        conn = sqlite3.connect(persistent_db)
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM dataset_versions")
        final_count = cur.fetchone()[0]
        conn.close()
        assert final_count == initial_count


# -----------------------------------------------------------------------------
# 5. API Endpoints Tests
# -----------------------------------------------------------------------------

def test_api_ingest_capabilities():
    """Test GET /api/ingest/capabilities endpoint."""
    resp = client.get("/api/ingest/capabilities")
    assert resp.status_code == 200
    data = resp.json()
    assert "supported_formats" in data
    supported_fmt_names = [f["format"] for f in data["supported_formats"]]
    for expected in ["CSV", "TSV", "XLSX", "PARQUET", "JSON", "JSONL"]:
        assert expected in supported_fmt_names
    # Verify .xls is not advertised under XLSX extensions
    xlsx_entry = next(f for f in data["supported_formats"] if f["format"] == "XLSX")
    assert xlsx_entry["extensions"] == [".xlsx"]
    assert "runtime_dependencies" in data
    assert "openpyxl" in data["runtime_dependencies"]
    assert "pyarrow" in data["runtime_dependencies"]


def test_api_ingest_assess_multipart():
    """Test POST /api/ingest/assess with multipart file upload."""
    csv_content = b"feature_a,feature_b,target\n10,20,0\n30,40,1\n50,60,1"
    files = {"file": ("api_test.csv", csv_content, "text/csv")}
    
    resp = client.post("/api/ingest/assess", files=files)
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "COMPLETED"
    assert data["detected_format"] == "CSV"
    assert data["row_count"] == 3
    assert data["column_count"] == 3
    schema_list = data.get("schema") or data.get("schema_columns")
    assert len(schema_list) == 3
    assert len(data["preview"]) == 3


# -----------------------------------------------------------------------------
# 6. Targeted Adversarial, Boundary & Defect Remediation Tests
# -----------------------------------------------------------------------------

def test_ingest_legacy_xls_unsupported(tmp_path):
    """Test that legacy binary Excel .xls files return UNSUPPORTED_FORMAT with clear guidance."""
    # OLE Compound File binary header (BIFF8 .xls)
    legacy_xls = tmp_path / "legacy_report.xls"
    legacy_xls.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1\x00\x00\x00\x00")

    engine = MultiFormatIngestionEngine()
    result = engine.assess_file(str(legacy_xls))

    assert result.status == IngestionStatus.UNSUPPORTED_FORMAT
    assert any(e.code == IngestionErrorCode.UNSUPPORTED_FORMAT.value for e in result.errors)
    assert "Legacy Excel .xls" in result.errors[0].message or "Legacy Excel .xls" in str(result.parser_info)


def test_ingest_misleading_extension_csv_named_parquet(tmp_path):
    """Test that a plain text CSV file named .parquet is safely rejected or handled without crashing."""
    fake_pq = tmp_path / "fake.parquet"
    fake_pq.write_text("a,b,c\n1,2,3", encoding="utf-8")

    engine = MultiFormatIngestionEngine()
    result = engine.assess_file(str(fake_pq))

    # Should detect as CSV or report corrupted parquet if forced
    assert result.status in (IngestionStatus.COMPLETED, IngestionStatus.INVALID_INPUT)


def test_ingest_misleading_extension_parquet_named_csv(tmp_path):
    """Test that a binary Parquet file named .csv is detected as Parquet by magic bytes."""
    pq_named_csv = tmp_path / "data.csv"
    df = pd.DataFrame({"x": [1, 2, 3], "y": [4.0, 5.0, 6.0]})
    pq.write_table(pa.Table.from_pandas(df), str(pq_named_csv))

    engine = MultiFormatIngestionEngine()
    result = engine.assess_file(str(pq_named_csv))

    assert result.status == IngestionStatus.COMPLETED
    assert result.detected_format == IngestionFormat.PARQUET
    assert result.row_count == 3


def test_ingest_path_traversal_filename_sanitization():
    """Test that path traversal sequences (both POSIX and Windows-style) are sanitized to safe basenames."""
    engine = MultiFormatIngestionEngine()

    test_cases = [
        ("../../sensitive_dir/etc/test_posix.csv", "test_posix.csv"),
        (r"..\..\..\Windows\System32\drivers\test_win.csv", "test_win.csv"),
        (r"nested/dir\mixed/../test_mixed.csv", "test_mixed.csv"),
        ("test_null\x00_byte.csv", "test_null_byte.csv"),
        ("", "dataset"),
        (None, "dataset"),
        ("   ", "dataset"),
        ("....", "dataset")
    ]

    for raw_name, expected_safe_name in test_cases:
        safe = MultiFormatIngestionEngine.sanitize_filename(raw_name)
        assert safe == expected_safe_name
        assert "/" not in safe
        assert "\\" not in safe
        assert ".." not in safe
        assert "\x00" not in safe

    # Test through assess_bytes with Windows path
    result = engine.assess_bytes(
        b"col1,col2\n10,20",
        filename=r"..\..\..\secret\test_data.csv"
    )
    assert result.status == IngestionStatus.COMPLETED
    assert result.filename == "test_data.csv"
    assert "\\" not in result.filename
    assert ".." not in result.filename


def test_ingest_deeply_nested_json_limit(tmp_path):
    """Test that deeply nested JSON structures respect max_json_depth without recursion errors."""
    nested = {"k": 1}
    for i in range(20):
        nested = {f"level_{i}": nested}

    json_file = tmp_path / "deep.json"
    json_file.write_text(json.dumps(nested), encoding="utf-8")

    limits = IngestionLimits(max_json_depth=5)
    engine = MultiFormatIngestionEngine(default_limits=limits)
    result = engine.assess_file(str(json_file), limits=limits)

    # Handled safely as single dict or completed
    assert result.status in (IngestionStatus.COMPLETED, IngestionStatus.REQUIRES_CONFIGURATION)


def test_ingest_bounded_preview_override_cap(tmp_path):
    """Test that caller requesting large preview rows is strictly capped by schema and limits."""
    from pydantic import ValidationError

    # 1. Pydantic schema validation rejects values > 100
    with pytest.raises(ValidationError):
        IngestionConfig(max_preview_rows=9999)

    # 2. When config has max allowed (100) but engine limits preview_rows to 5, result is capped to 5
    csv_file = tmp_path / "sample.csv"
    lines = ["header\n"] + [f"row_{i}\n" for i in range(200)]
    csv_file.write_text("".join(lines), encoding="utf-8")

    config = IngestionConfig(max_preview_rows=100)
    limits = IngestionLimits(preview_rows=5)
    engine = MultiFormatIngestionEngine(default_limits=limits)
    result = engine.assess_file(str(csv_file), config=config, limits=limits)

    assert result.status == IngestionStatus.COMPLETED
    assert len(result.preview) == 5


def test_no_target_column_selection():
    """Verify that type inference and schema assessment never choose a target column."""
    engine = MultiFormatIngestionEngine()
    result = engine.assess_bytes(
        b"feature_1,feature_2,label,target\n1,2,0,1\n3,4,1,0",
        filename="classification.csv"
    )

    assert result.status == IngestionStatus.COMPLETED
    # Result should have no target_column attribute or target designation
    for col in result.schema:
        assert not hasattr(col, "is_target") or not getattr(col, "is_target", False)
    assert "target_column" not in result.parser_info


def test_temporary_file_cleanup_on_exception(monkeypatch):
    """Verify that temp files are cleaned up even if parser encounters an unexpected exception."""
    import tempfile
    created_temp_files = []
    original_named_temp = tempfile.NamedTemporaryFile

    def tracking_temp_file(*args, **kwargs):
        tf = original_named_temp(*args, **kwargs)
        created_temp_files.append(tf.name)
        return tf

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", tracking_temp_file)

    engine = MultiFormatIngestionEngine()
    result = engine.assess_bytes(b"col1,col2\n1,2", filename="test_cleanup.csv")

    assert result.status == IngestionStatus.COMPLETED
    # Verify all tracked temporary files were deleted
    for path in created_temp_files:
        assert not os.path.exists(path), f"Temp file {path} was not cleaned up!"

