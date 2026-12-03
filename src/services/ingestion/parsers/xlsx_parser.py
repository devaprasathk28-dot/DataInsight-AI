"""
Excel XLSX Parser for DataInsight AI Ingestion Engine (Phase C).
Parses Excel workbooks with worksheet discovery, multi-sheet selection requirements,
macro-safe formula evaluation, empty-sheet detection, and bounded memory consumption.
"""

import os
import time
from typing import List, Dict, Any, Optional
import openpyxl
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
from src.services.ingestion.inspector import SchemaInspector


class XlsxParser(BaseFormatParser):
    """Parses Excel XLSX files safely with openpyxl in read-only data-only mode."""

    @property
    def supported_format(self) -> IngestionFormat:
        return IngestionFormat.XLSX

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
                message="Uploaded XLSX file is empty (0 bytes).",
                remediation="Ensure the file is a valid Excel workbook."
            ))
            return IngestionResult(
                ingestion_id=ingestion_id,
                filename=filename,
                detected_format=self.supported_format,
                content_sha256=content_sha256,
                file_size_bytes=file_size,
                status=IngestionStatus.INVALID_INPUT,
                errors=errors,
                parser_info={"parser": "XlsxParser", "duration_ms": round((time.perf_counter() - start_time) * 1000, 2)}
            )

        # 2. File size limit check
        if file_size > limits.max_file_size_bytes:
            errors.append(IngestionFinding(
                severity="ERROR",
                code=IngestionErrorCode.MAX_FILE_SIZE_EXCEEDED.value,
                message=f"File size ({file_size} bytes) exceeds maximum limit ({limits.max_file_size_bytes} bytes).",
                remediation=f"Compress or downsample the workbook to stay within {limits.max_file_size_bytes // (1024*1024)}MB."
            ))
            return IngestionResult(
                ingestion_id=ingestion_id,
                filename=filename,
                detected_format=self.supported_format,
                content_sha256=content_sha256,
                file_size_bytes=file_size,
                status=IngestionStatus.RESOURCE_LIMIT_EXCEEDED,
                errors=errors,
                parser_info={"parser": "XlsxParser", "duration_ms": round((time.perf_counter() - start_time) * 1000, 2)}
            )

        # 3. Open workbook in read_only and data_only mode (no macro/formula execution)
        try:
            wb = openpyxl.load_workbook(file_path, read_only=True, data_only=True)
            sheet_names = wb.sheetnames
        except Exception as e:
            errors.append(IngestionFinding(
                severity="ERROR",
                code=IngestionErrorCode.CORRUPTED_FILE.value,
                message=f"Corrupted or invalid XLSX workbook: {str(e)}",
                remediation="Ensure file is an uncorrupted Excel .xlsx document."
            ))
            return IngestionResult(
                ingestion_id=ingestion_id,
                filename=filename,
                detected_format=self.supported_format,
                content_sha256=content_sha256,
                file_size_bytes=file_size,
                status=IngestionStatus.INVALID_INPUT,
                errors=errors,
                parser_info={"parser": "XlsxParser", "duration_ms": round((time.perf_counter() - start_time) * 1000, 2)}
            )

        # 4. Multi-sheet check: require sheet selection if >1 sheet and not specified
        target_sheet_name = config.sheet_name
        if not target_sheet_name:
            if len(sheet_names) > 1:
                return IngestionResult(
                    ingestion_id=ingestion_id,
                    filename=filename,
                    detected_format=self.supported_format,
                    content_sha256=content_sha256,
                    file_size_bytes=file_size,
                    status=IngestionStatus.REQUIRES_CONFIGURATION,
                    warnings=[IngestionFinding(
                        severity="INFO",
                        code=IngestionErrorCode.MISSING_WORKSHEET_SELECTION.value,
                        message=f"Workbook contains {len(sheet_names)} worksheets. Explicit selection required.",
                        remediation="Select a worksheet from available_worksheets in request config."
                    )],
                    required_configuration={
                        "available_worksheets": sheet_names,
                        "default_worksheet": sheet_names[0]
                    },
                    parser_info={"parser": "XlsxParser", "available_worksheets": sheet_names, "duration_ms": round((time.perf_counter() - start_time) * 1000, 2)}
                )
            elif len(sheet_names) == 1:
                target_sheet_name = sheet_names[0]
            else:
                errors.append(IngestionFinding(
                    severity="ERROR",
                    code=IngestionErrorCode.EMPTY_WORKSHEET.value,
                    message="Workbook contains no worksheets.",
                    remediation="Add at least one worksheet with data."
                ))
                return IngestionResult(
                    ingestion_id=ingestion_id,
                    filename=filename,
                    detected_format=self.supported_format,
                    content_sha256=content_sha256,
                    file_size_bytes=file_size,
                    status=IngestionStatus.INVALID_INPUT,
                    errors=errors,
                    parser_info={"parser": "XlsxParser", "duration_ms": round((time.perf_counter() - start_time) * 1000, 2)}
                )

        if target_sheet_name not in sheet_names:
            errors.append(IngestionFinding(
                severity="ERROR",
                code="WORKSHEET_NOT_FOUND",
                message=f"Specified worksheet '{target_sheet_name}' not found in workbook. Available: {sheet_names}",
                remediation="Provide one of the valid worksheet names."
            ))
            return IngestionResult(
                ingestion_id=ingestion_id,
                filename=filename,
                detected_format=self.supported_format,
                content_sha256=content_sha256,
                file_size_bytes=file_size,
                status=IngestionStatus.INVALID_INPUT,
                errors=errors,
                required_configuration={"available_worksheets": sheet_names},
                parser_info={"parser": "XlsxParser", "duration_ms": round((time.perf_counter() - start_time) * 1000, 2)}
            )

        # 5. Read selected worksheet
        ws = wb[target_sheet_name]
        raw_rows = []
        try:
            for row_idx, row in enumerate(ws.iter_rows(values_only=True)):
                if row_idx > limits.max_rows + 10:
                    break
                # Only include rows that have at least one non-empty cell
                if any(cell is not None and str(cell).strip() != "" for cell in row):
                    raw_rows.append(list(row))
        finally:
            wb.close()

        if not raw_rows:
            errors.append(IngestionFinding(
                severity="ERROR",
                code=IngestionErrorCode.EMPTY_WORKSHEET.value,
                message=f"Worksheet '{target_sheet_name}' is empty.",
                remediation="Ensure the selected worksheet contains rows of data."
            ))
            return IngestionResult(
                ingestion_id=ingestion_id,
                filename=filename,
                detected_format=self.supported_format,
                content_sha256=content_sha256,
                file_size_bytes=file_size,
                status=IngestionStatus.INVALID_INPUT,
                errors=errors,
                parser_info={"parser": "XlsxParser", "sheet_name": target_sheet_name, "duration_ms": round((time.perf_counter() - start_time) * 1000, 2)}
            )

        # 6. Extract header and data rows
        header_row = raw_rows[0]
        data_rows = raw_rows[1:] if len(raw_rows) > 1 else []

        # Sanitize column headers
        col_names = []
        for idx, col in enumerate(header_row):
            col_str = str(col).strip() if col is not None else f"Column_{idx + 1}"
            if not col_str:
                col_str = f"Column_{idx + 1}"
            col_names.append(col_str)

        col_count = len(col_names)
        if col_count > limits.max_cols:
            errors.append(IngestionFinding(
                severity="ERROR",
                code=IngestionErrorCode.MAX_COLS_EXCEEDED.value,
                message=f"Column count ({col_count}) exceeds maximum allowed ({limits.max_cols}).",
                remediation="Reduce worksheet column count."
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
                parser_info={"parser": "XlsxParser", "sheet_name": target_sheet_name, "duration_ms": round((time.perf_counter() - start_time) * 1000, 2)}
            )

        # Build preview DataFrame
        padded_rows = []
        for r in data_rows[:1000]:
            if len(r) < col_count:
                padded = r + [None] * (col_count - len(r))
            else:
                padded = r[:col_count]
            padded_rows.append(padded)

        df_preview = pd.DataFrame(padded_rows, columns=col_names)

        # Inspect schema
        schema_assessments = SchemaInspector.inspect_dataframe(df_preview, sample_limit=1000)

        # Bounded preview rows
        preview_limit = min(limits.preview_rows, config.max_preview_rows)
        preview_rows = []
        for _, row in df_preview.head(preview_limit).iterrows():
            preview_rows.append({str(k): SchemaInspector._sanitize_value(v) for k, v in row.to_dict().items()})

        duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
        status = IngestionStatus.COMPLETED_WITH_WARNINGS if warnings else IngestionStatus.COMPLETED

        return IngestionResult(
            ingestion_id=ingestion_id,
            filename=filename,
            detected_format=self.supported_format,
            content_sha256=content_sha256,
            file_size_bytes=file_size,
            status=status,
            row_count=len(data_rows),
            column_count=col_count,
            schema=schema_assessments,
            preview=preview_rows,
            warnings=warnings,
            errors=errors,
            parser_info={
                "parser": "XlsxParser",
                "sheet_name": target_sheet_name,
                "all_worksheets": sheet_names,
                "duration_ms": duration_ms
            }
        )
