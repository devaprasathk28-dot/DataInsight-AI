"""
Ingestion Engine Schemas and Types for DataInsight AI (Phase C).
Defines standard canonical models for multi-format dataset ingestion,
schema inspection, validation findings, and resource limit controls.
"""

import enum
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from datetime import datetime, timezone


class IngestionFormat(str, enum.Enum):
    CSV = "CSV"
    TSV = "TSV"
    XLSX = "XLSX"
    PARQUET = "PARQUET"
    JSON = "JSON"
    JSONL = "JSONL"
    UNKNOWN = "UNKNOWN"


class IngestionStatus(str, enum.Enum):
    COMPLETED = "COMPLETED"
    COMPLETED_WITH_WARNINGS = "COMPLETED_WITH_WARNINGS"
    REQUIRES_CONFIGURATION = "REQUIRES_CONFIGURATION"
    INVALID_INPUT = "INVALID_INPUT"
    UNSUPPORTED_FORMAT = "UNSUPPORTED_FORMAT"
    RESOURCE_LIMIT_EXCEEDED = "RESOURCE_LIMIT_EXCEEDED"
    FAILED = "FAILED"


class InferredDataType(str, enum.Enum):
    INTEGER = "INTEGER"
    FLOAT = "FLOAT"
    BOOLEAN = "BOOLEAN"
    DATETIME = "DATETIME"
    CATEGORICAL = "CATEGORICAL"
    TEXT = "TEXT"
    ARRAY = "ARRAY"
    OBJECT = "OBJECT"
    NULL = "NULL"
    UNKNOWN = "UNKNOWN"


class IngestionErrorCode(str, enum.Enum):
    EMPTY_FILE = "EMPTY_FILE"
    UNSUPPORTED_FORMAT = "UNSUPPORTED_FORMAT"
    CORRUPTED_FILE = "CORRUPTED_FILE"
    PARSER_ERROR = "PARSER_ERROR"
    MALFORMED_DELIMITER = "MALFORMED_DELIMITER"
    MALFORMED_ROWS = "MALFORMED_ROWS"
    MISSING_WORKSHEET_SELECTION = "MISSING_WORKSHEET_SELECTION"
    EMPTY_WORKSHEET = "EMPTY_WORKSHEET"
    AMBIGUOUS_JSON_STRUCTURE = "AMBIGUOUS_JSON_STRUCTURE"
    MAX_FILE_SIZE_EXCEEDED = "MAX_FILE_SIZE_EXCEEDED"
    MAX_ROWS_EXCEEDED = "MAX_ROWS_EXCEEDED"
    MAX_COLS_EXCEEDED = "MAX_COLS_EXCEEDED"
    TIMEOUT_EXCEEDED = "TIMEOUT_EXCEEDED"
    SECURITY_VIOLATION = "SECURITY_VIOLATION"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class IngestionFinding(BaseModel):
    severity: str = Field(..., description="Finding severity: INFO, WARNING, or ERROR")
    code: str = Field(..., description="Stable error or warning code")
    message: str = Field(..., description="Safe human-readable explanation")
    line_number: Optional[int] = Field(None, description="1-indexed line number where finding was observed")
    column_name: Optional[str] = Field(None, description="Column name associated with the finding")
    remediation: Optional[str] = Field(None, description="Actionable remediation advice for the user")


class ColumnSchemaAssessment(BaseModel):
    name: str = Field(..., description="Normalized column header name")
    inferred_type: InferredDataType = Field(..., description="Inferred unified semantic data type")
    python_type: str = Field(..., description="Concrete Python / Pandas / PyArrow type")
    null_count: int = Field(0, description="Count of observed missing / null values in sampled rows")
    null_percentage: float = Field(0.0, description="Percentage of sampled rows that are null")
    sample_values: List[Any] = Field(default_factory=list, description="Sanitized sample values for preview")
    distinct_count_estimate: Optional[int] = Field(None, description="Estimated cardinality on sample")
    confidence: float = Field(1.0, ge=0.0, le=1.0, description="Confidence in type inference hypothesis")
    is_ambiguous: bool = Field(False, description="True if column exhibited multiple conflicting types")
    format_specific_metadata: Dict[str, Any] = Field(default_factory=dict, description="Format-specific attributes")


class IngestionLimits(BaseModel):
    max_file_size_bytes: int = Field(50 * 1024 * 1024, description="Maximum permitted file size in bytes (50MB default)")
    max_rows: int = Field(500_000, description="Maximum rows parsed during assessment")
    max_cols: int = Field(2_000, description="Maximum columns allowed")
    preview_rows: int = Field(10, ge=1, le=100, description="Maximum rows included in preview payload")
    max_json_depth: int = Field(10, description="Maximum allowed recursion depth for JSON parsing")


class IngestionConfig(BaseModel):
    format: Optional[IngestionFormat] = Field(None, description="Explicit format override if known")
    delimiter: Optional[str] = Field(None, description="Explicit delimiter override for CSV/TSV")
    encoding: Optional[str] = Field(None, description="Explicit encoding override (e.g. utf-8, latin1)")
    has_header: Optional[bool] = Field(None, description="Whether the file has a header row")
    sheet_name: Optional[str] = Field(None, description="Worksheet name for multi-sheet XLSX workbooks")
    json_records_path: Optional[str] = Field(None, description="JSON key path leading to record array")
    max_preview_rows: int = Field(10, ge=1, le=100, description="Max rows to return in preview")
    strict_mode: bool = Field(False, description="If True, treat parse warnings as fatal errors")


class IngestionResult(BaseModel):
    model_config = {"populate_by_name": True}

    ingestion_id: str = Field(..., description="Unique UUID for this ingestion assessment")
    filename: str = Field(..., description="Original filename uploaded")
    detected_format: IngestionFormat = Field(..., description="Format detected or overridden")
    content_sha256: str = Field(..., description="SHA-256 hash of the exact ingested file content")
    file_size_bytes: int = Field(..., description="Size of file in bytes")
    status: IngestionStatus = Field(..., description="Overall ingestion outcome status")
    row_count: Optional[int] = Field(None, description="Total detected row count (or sampled count)")
    column_count: Optional[int] = Field(None, description="Total detected column count")
    schema_columns: List[ColumnSchemaAssessment] = Field(default_factory=list, alias="schema", description="Inspected schema columns")
    preview: List[Dict[str, Any]] = Field(default_factory=list, description="Bounded data preview rows")
    warnings: List[IngestionFinding] = Field(default_factory=list, description="Non-fatal warnings encountered")
    errors: List[IngestionFinding] = Field(default_factory=list, description="Fatal errors encountered")
    required_configuration: Optional[Dict[str, Any]] = Field(
        None, description="Structured choices required from user when status is REQUIRES_CONFIGURATION"
    )
    parser_info: Dict[str, Any] = Field(default_factory=dict, description="Parser runtime engine metadata")
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="UTC timestamp of ingestion assessment"
    )

    @property
    def schema(self) -> List[ColumnSchemaAssessment]:
        return self.schema_columns
