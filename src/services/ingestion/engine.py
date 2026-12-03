"""
Multi-Format Ingestion Engine for DataInsight AI (Phase C).
Coordinates format detection, parser dispatch, resource limits enforcement,
and standardized assessment result generation across CSV, TSV, XLSX, Parquet, JSON, and JSONL.
"""

import os
import tempfile
import posixpath
import re
from typing import Dict, Any, Optional, Union
from pathlib import Path

from src.services.ingestion.schemas import (
    IngestionFormat,
    IngestionStatus,
    IngestionConfig,
    IngestionLimits,
    IngestionResult,
    IngestionFinding,
    IngestionErrorCode
)
from src.services.ingestion.detector import FormatDetector
from src.services.ingestion.parsers.base import BaseFormatParser
from src.services.ingestion.parsers.csv_tsv_parser import CsvTsvParser
from src.services.ingestion.parsers.xlsx_parser import XlsxParser
from src.services.ingestion.parsers.parquet_parser import ParquetParser
from src.services.ingestion.parsers.json_parser import JsonParser
from src.services.ingestion.parsers.jsonl_parser import JsonlParser


class MultiFormatIngestionEngine:
    """Master ingestion orchestrator routing datasets to format-specific parsers safely."""

    @staticmethod
    def sanitize_filename(filename: Optional[str], default_name: str = "dataset") -> str:
        """
        Safely sanitizes untrusted filenames across operating systems (Linux, Windows, macOS).
        Normalizes Windows and POSIX separators, strips path traversal components (.. and .),
        removes null bytes and control characters, and returns a safe basename.
        """
        if not filename:
            return default_name
        # 1. Normalize Windows backslashes to forward slashes
        clean = filename.replace("\\", "/").strip()
        # 2. Extract basename using posixpath to strip all path components
        base = posixpath.basename(clean)
        # 3. Strip null bytes and control characters
        base = re.sub(r"[\x00-\x1f\x7f]", "", base)
        # 4. Strip leading/trailing dots, spaces, slashes
        base = base.strip(". /\\")
        return base or default_name

    def __init__(self, default_limits: Optional[IngestionLimits] = None):
        self.limits = default_limits or IngestionLimits()
        self._parsers: Dict[IngestionFormat, BaseFormatParser] = {
            IngestionFormat.CSV: CsvTsvParser(IngestionFormat.CSV),
            IngestionFormat.TSV: CsvTsvParser(IngestionFormat.TSV),
            IngestionFormat.XLSX: XlsxParser(),
            IngestionFormat.PARQUET: ParquetParser(),
            IngestionFormat.JSON: JsonParser(),
            IngestionFormat.JSONL: JsonlParser()
        }

    def assess_file(
        self,
        file_path: str,
        filename: Optional[str] = None,
        config: Optional[IngestionConfig] = None,
        limits: Optional[IngestionLimits] = None
    ) -> IngestionResult:
        """
        Assesses a dataset file on disk and returns a standardized IngestionResult.
        Guarantees NO mutation to persistent database.
        """
        active_limits = limits or self.limits
        active_config = config or IngestionConfig()
        effective_filename = self.sanitize_filename(filename or file_path)

        if not os.path.exists(file_path):
            return IngestionResult(
                ingestion_id=BaseFormatParser.generate_ingestion_id(),
                filename=effective_filename,
                detected_format=IngestionFormat.UNKNOWN,
                content_sha256="",
                file_size_bytes=0,
                status=IngestionStatus.FAILED,
                errors=[IngestionFinding(
                    severity="ERROR",
                    code="FILE_NOT_FOUND",
                    message=f"File '{effective_filename}' does not exist.",
                    remediation="Check the file path provided."
                )]
            )

        file_size = os.path.getsize(file_path)
        content_sha256 = BaseFormatParser.compute_sha256(file_path)

        # 1. Size limit pre-check
        if file_size > active_limits.max_file_size_bytes:
            return IngestionResult(
                ingestion_id=BaseFormatParser.generate_ingestion_id(),
                filename=effective_filename,
                detected_format=IngestionFormat.UNKNOWN,
                content_sha256=content_sha256,
                file_size_bytes=file_size,
                status=IngestionStatus.RESOURCE_LIMIT_EXCEEDED,
                errors=[IngestionFinding(
                    severity="ERROR",
                    code=IngestionErrorCode.MAX_FILE_SIZE_EXCEEDED.value,
                    message=f"File size ({file_size} bytes) exceeds limit ({active_limits.max_file_size_bytes} bytes).",
                    remediation=f"File must be under {active_limits.max_file_size_bytes // (1024*1024)}MB."
                )]
            )

        # 2. Format detection / override
        target_format = active_config.format
        detection_confidence = 1.0
        detection_metadata: Dict[str, Any] = {}

        if not target_format or target_format == IngestionFormat.UNKNOWN:
            detected, conf, _, det_meta = FormatDetector.detect_format(
                file_path=file_path,
                filename_hint=effective_filename
            )
            target_format = detected
            detection_confidence = conf
            detection_metadata = det_meta

        # 3. Handle unsupported format
        if target_format == IngestionFormat.UNKNOWN or target_format not in self._parsers:
            is_legacy_xls = detection_metadata.get("unsupported_format") == "XLS_LEGACY" or effective_filename.lower().endswith(".xls")
            err_msg = (
                f"Legacy Excel .xls binary format is not supported for '{effective_filename}'."
                if is_legacy_xls
                else f"Unsupported format or could not reliably detect format for '{effective_filename}'."
            )
            err_remediation = (
                "Convert the legacy .xls file to .xlsx (OpenXML format) or CSV before uploading."
                if is_legacy_xls
                else "Supported formats: CSV, TSV, XLSX, Parquet, JSON, JSONL."
            )
            return IngestionResult(
                ingestion_id=BaseFormatParser.generate_ingestion_id(),
                filename=effective_filename,
                detected_format=IngestionFormat.UNKNOWN,
                content_sha256=content_sha256,
                file_size_bytes=file_size,
                status=IngestionStatus.UNSUPPORTED_FORMAT,
                errors=[IngestionFinding(
                    severity="ERROR",
                    code=IngestionErrorCode.UNSUPPORTED_FORMAT.value,
                    message=err_msg,
                    remediation=err_remediation
                )],
                parser_info={"detection_metadata": detection_metadata}
            )

        # 4. Dispatch to format parser
        parser = self._parsers[target_format]
        res = parser.parse(
            file_path=file_path,
            filename=effective_filename,
            config=active_config,
            limits=active_limits
        )

        # Add format detection telemetry to parser_info
        res.parser_info["detection_confidence"] = detection_confidence
        if detection_metadata:
            res.parser_info["detection_metadata"] = detection_metadata

        return res

    def assess_bytes(
        self,
        file_bytes: bytes,
        filename: str,
        config: Optional[IngestionConfig] = None,
        limits: Optional[IngestionLimits] = None
    ) -> IngestionResult:
        """
        Safely saves bytes to a temporary file, executes assessment, and guarantees temp file deletion.
        """
        safe_filename = self.sanitize_filename(filename, default_name="dataset.tmp")
        suffix = Path(safe_filename).suffix or ".tmp"
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        temp_path = temp_file.name

        try:
            temp_file.write(file_bytes)
            temp_file.close()

            return self.assess_file(
                file_path=temp_path,
                filename=safe_filename,
                config=config,
                limits=limits
            )
        finally:
            if os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except Exception:
                    pass

    @classmethod
    def get_capabilities(cls) -> Dict[str, Any]:
        """Returns metadata about supported formats, parser versions, and system limits."""
        import openpyxl
        import pyarrow
        import pandas
        import numpy

        limits = IngestionLimits()
        return {
            "engine_version": "1.0.0",
            "phase": "Phase C: Shared Multi-Format Ingestion Engine",
            "supported_formats": [
                {
                    "format": IngestionFormat.CSV.value,
                    "extensions": [".csv"],
                    "capabilities": ["delimiter_sniffing", "encoding_detection", "malformed_row_detection"]
                },
                {
                    "format": IngestionFormat.TSV.value,
                    "extensions": [".tsv"],
                    "capabilities": ["tab_delimited_parsing", "encoding_detection"]
                },
                {
                    "format": IngestionFormat.XLSX.value,
                    "extensions": [".xlsx"],
                    "capabilities": ["worksheet_discovery", "multi_sheet_selection", "formula_value_safety"]
                },
                {
                    "format": IngestionFormat.PARQUET.value,
                    "extensions": [".parquet"],
                    "capabilities": ["arrow_metadata_inspection", "zero_copy_inspection", "row_group_bounds"]
                },
                {
                    "format": IngestionFormat.JSON.value,
                    "extensions": [".json"],
                    "capabilities": ["array_of_objects", "envelope_discovery", "ambiguity_reporting"]
                },
                {
                    "format": IngestionFormat.JSONL.value,
                    "extensions": [".jsonl", ".ndjson"],
                    "capabilities": ["streaming_lines", "line_error_tracking", "payload_privacy"]
                }
            ],
            "deferred_formats": [
                {
                    "format": "ZIP",
                    "reason": "Explicitly deferred to Phase D/E after multi-format ingestion is locked."
                }
            ],
            "default_limits": {
                "max_file_size_bytes": limits.max_file_size_bytes,
                "max_file_size_mb": limits.max_file_size_bytes // (1024 * 1024),
                "max_rows": limits.max_rows,
                "max_cols": limits.max_cols,
                "preview_rows": limits.preview_rows
            },
            "runtime_dependencies": {
                "pandas": pandas.__version__,
                "numpy": numpy.__version__,
                "openpyxl": openpyxl.__version__,
                "pyarrow": pyarrow.__version__
            }
        }
