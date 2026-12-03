"""
JSONL (Line-Delimited JSON) Parser for DataInsight AI Ingestion Engine (Phase C).
Streams line-by-line JSON documents with bounded memory usage, line-level error tracking,
and strict privacy safeguards against logging raw payload content.
"""

import os
import json
import time
from typing import List, Dict, Any, Optional
import pandas as pd

from src.services.ingestion.schemas import (
    IngestionFormat,
    IngestionStatus,
    IngestionConfig,
    IngestionLimits,
    IngestionResult,
    IngestionFinding,
    IngestionErrorCode
)
from src.services.ingestion.parsers.base import BaseFormatParser
from src.services.ingestion.detector import FormatDetector
from src.services.ingestion.inspector import SchemaInspector


class JsonlParser(BaseFormatParser):
    """Parses line-delimited JSON safely with streaming error tracking."""

    @property
    def supported_format(self) -> IngestionFormat:
        return IngestionFormat.JSONL

    def parse(
        self,
        file_path: str,
        filename: str,
        config: IngestionConfig,
        limits: IngestionLimits
    ) -> IngestionResult:
        start_time = time.perf_counter()
        ingestion_id = self.generate_ingestion_id()
        content_sha256 = self.compute_sha256(file_path)
        file_size = os.path.getsize(file_path)

        warnings: List[IngestionFinding] = []
        errors: List[IngestionFinding] = []

        # 1. Empty file check
        if file_size == 0:
            errors.append(IngestionFinding(
                severity="ERROR",
                code=IngestionErrorCode.EMPTY_FILE.value,
                message="Uploaded JSONL file is empty (0 bytes).",
                remediation="Ensure the file contains valid line-delimited JSON records."
            ))
            return IngestionResult(
                ingestion_id=ingestion_id,
                filename=filename,
                detected_format=self.supported_format,
                content_sha256=content_sha256,
                file_size_bytes=file_size,
                status=IngestionStatus.INVALID_INPUT,
                errors=errors,
                parser_info={"parser": "JsonlParser", "duration_ms": round((time.perf_counter() - start_time) * 1000, 2)}
            )

        # 2. File size limit check
        if file_size > limits.max_file_size_bytes:
            errors.append(IngestionFinding(
                severity="ERROR",
                code=IngestionErrorCode.MAX_FILE_SIZE_EXCEEDED.value,
                message=f"File size ({file_size} bytes) exceeds maximum limit ({limits.max_file_size_bytes} bytes).",
                remediation=f"Stay within {limits.max_file_size_bytes // (1024*1024)}MB."
            ))
            return IngestionResult(
                ingestion_id=ingestion_id,
                filename=filename,
                detected_format=self.supported_format,
                content_sha256=content_sha256,
                file_size_bytes=file_size,
                status=IngestionStatus.RESOURCE_LIMIT_EXCEEDED,
                errors=errors,
                parser_info={"parser": "JsonlParser", "duration_ms": round((time.perf_counter() - start_time) * 1000, 2)}
            )

        # 3. Determine encoding
        encoding = config.encoding
        if not encoding:
            with open(file_path, "rb") as f:
                sample_bytes = f.read(65536)
            encoding, _ = FormatDetector.detect_encoding(sample_bytes)

        # 4. Stream line-by-line reading
        parsed_records: List[Dict[str, Any]] = []
        malformed_lines: List[int] = []
        total_valid_rows = 0

        try:
            with open(file_path, "r", encoding=encoding, errors="replace") as f:
                for line_no, line in enumerate(f, start=1):
                    line_str = line.strip()
                    if not line_str:
                        continue
                    try:
                        obj = json.loads(line_str)
                        if isinstance(obj, dict):
                            total_valid_rows += 1
                            if len(parsed_records) < min(limits.max_rows, 1000):
                                parsed_records.append(obj)
                        else:
                            malformed_lines.append(line_no)
                    except Exception:
                        malformed_lines.append(line_no)
        except Exception as e:
            errors.append(IngestionFinding(
                severity="ERROR",
                code=IngestionErrorCode.PARSER_ERROR.value,
                message=f"Failed to read JSONL file stream: {str(e)}",
                remediation="Ensure file has valid text encoding."
            ))
            return IngestionResult(
                ingestion_id=ingestion_id,
                filename=filename,
                detected_format=self.supported_format,
                content_sha256=content_sha256,
                file_size_bytes=file_size,
                status=IngestionStatus.INVALID_INPUT,
                errors=errors,
                parser_info={"parser": "JsonlParser", "duration_ms": round((time.perf_counter() - start_time) * 1000, 2)}
            )

        if malformed_lines:
            for line_no in malformed_lines[:10]:
                msg = f"Line {line_no} contains invalid JSON syntax."
                if config.strict_mode:
                    errors.append(IngestionFinding(
                        severity="ERROR",
                        code="MALFORMED_JSON_LINE",
                        line_number=line_no,
                        message=msg,
                        remediation="Ensure every line is an independent, valid JSON object."
                    ))
                else:
                    warnings.append(IngestionFinding(
                        severity="WARNING",
                        code="MALFORMED_JSON_LINE",
                        line_number=line_no,
                        message=msg,
                        remediation="Ensure every line is an independent, valid JSON object."
                    ))

        if config.strict_mode and errors:
            return IngestionResult(
                ingestion_id=ingestion_id,
                filename=filename,
                detected_format=self.supported_format,
                content_sha256=content_sha256,
                file_size_bytes=file_size,
                status=IngestionStatus.INVALID_INPUT,
                errors=errors,
                warnings=warnings,
                parser_info={"parser": "JsonlParser", "duration_ms": round((time.perf_counter() - start_time) * 1000, 2)}
            )

        if not parsed_records:
            errors.append(IngestionFinding(
                severity="ERROR",
                code=IngestionErrorCode.EMPTY_FILE.value,
                message="No valid JSON objects found in JSONL document.",
                remediation="Ensure file contains line-separated JSON objects."
            ))
            return IngestionResult(
                ingestion_id=ingestion_id,
                filename=filename,
                detected_format=self.supported_format,
                content_sha256=content_sha256,
                file_size_bytes=file_size,
                status=IngestionStatus.INVALID_INPUT,
                errors=errors,
                warnings=warnings,
                parser_info={"parser": "JsonlParser", "duration_ms": round((time.perf_counter() - start_time) * 1000, 2)}
            )

        # 5. Build DataFrame and inspect schema
        df_sample = pd.DataFrame(parsed_records)
        col_count = df_sample.shape[1]

        if col_count > limits.max_cols:
            errors.append(IngestionFinding(
                severity="ERROR",
                code=IngestionErrorCode.MAX_COLS_EXCEEDED.value,
                message=f"Column count ({col_count}) exceeds maximum allowed ({limits.max_cols}).",
                remediation="Reduce fields in JSONL records."
            ))
            return IngestionResult(
                ingestion_id=ingestion_id,
                filename=filename,
                detected_format=self.supported_format,
                content_sha256=content_sha256,
                file_size_bytes=file_size,
                status=IngestionStatus.RESOURCE_LIMIT_EXCEEDED,
                column_count=col_count,
                errors=errors,
                parser_info={"parser": "JsonlParser", "duration_ms": round((time.perf_counter() - start_time) * 1000, 2)}
            )

        # Schema inspection
        schema_assessments = SchemaInspector.inspect_dataframe(df_sample, sample_limit=1000)

        # Bounded preview rows
        preview_limit = min(limits.preview_rows, config.max_preview_rows)
        preview_rows = []
        for row in parsed_records[:preview_limit]:
            preview_rows.append({str(k): SchemaInspector._sanitize_value(v) for k, v in row.items()})

        duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
        status = IngestionStatus.COMPLETED_WITH_WARNINGS if warnings else IngestionStatus.COMPLETED

        return IngestionResult(
            ingestion_id=ingestion_id,
            filename=filename,
            detected_format=self.supported_format,
            content_sha256=content_sha256,
            file_size_bytes=file_size,
            status=status,
            row_count=total_valid_rows,
            column_count=col_count,
            schema=schema_assessments,
            preview=preview_rows,
            warnings=warnings,
            errors=errors,
            parser_info={
                "parser": "JsonlParser",
                "malformed_lines_count": len(malformed_lines),
                "duration_ms": duration_ms
            }
        )
