"""
CSV and TSV Parser for DataInsight AI Ingestion Engine (Phase C).
Handles delimited text with encoding normalization, delimiter detection,
malformed row inspection, bounded reading, and resource limit enforcement.
"""

import os
import csv
import io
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


class CsvTsvParser(BaseFormatParser):
    """Parses CSV and TSV files safely with streaming inspection and delimiter sniffing."""

    def __init__(self, default_format: IngestionFormat = IngestionFormat.CSV):
        self._default_format = default_format

    @property
    def supported_format(self) -> IngestionFormat:
        return self._default_format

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
                message="Uploaded file is empty (0 bytes).",
                remediation="Ensure the file contains valid tabular data with column headers."
            ))
            return IngestionResult(
                ingestion_id=ingestion_id,
                filename=filename,
                detected_format=self.supported_format,
                content_sha256=content_sha256,
                file_size_bytes=file_size,
                status=IngestionStatus.INVALID_INPUT,
                errors=errors,
                parser_info={"parser": "CsvTsvParser", "duration_ms": round((time.perf_counter() - start_time) * 1000, 2)}
            )

        # 2. File size limit check
        if file_size > limits.max_file_size_bytes:
            errors.append(IngestionFinding(
                severity="ERROR",
                code=IngestionErrorCode.MAX_FILE_SIZE_EXCEEDED.value,
                message=f"File size ({file_size} bytes) exceeds maximum limit ({limits.max_file_size_bytes} bytes).",
                remediation=f"Compress or downsample the dataset to stay within {limits.max_file_size_bytes // (1024*1024)}MB."
            ))
            return IngestionResult(
                ingestion_id=ingestion_id,
                filename=filename,
                detected_format=self.supported_format,
                content_sha256=content_sha256,
                file_size_bytes=file_size,
                status=IngestionStatus.RESOURCE_LIMIT_EXCEEDED,
                errors=errors,
                parser_info={"parser": "CsvTsvParser", "duration_ms": round((time.perf_counter() - start_time) * 1000, 2)}
            )

        # 3. Determine encoding
        encoding = config.encoding
        if not encoding:
            with open(file_path, "rb") as f:
                sample_bytes = f.read(65536)
            encoding, enc_conf = FormatDetector.detect_encoding(sample_bytes)
            if enc_conf < 0.50:
                warnings.append(IngestionFinding(
                    severity="WARNING",
                    code="LOW_ENCODING_CONFIDENCE",
                    message=f"Encoding detected as '{encoding}' with {int(enc_conf*100)}% confidence.",
                    remediation="Specify explicit encoding parameter if characters render incorrectly."
                ))

        # 4. Determine delimiter
        delimiter = config.delimiter
        if not delimiter:
            if self.supported_format == IngestionFormat.TSV:
                delimiter = "\t"
            else:
                with open(file_path, "rb") as f:
                    sample_bytes = f.read(65536)
                _, _, _, det_meta = FormatDetector.detect_format(file_path, sample_size=65536, filename_hint=filename)
                delimiter = det_meta.get("sniffed_delimiter", ",")

        # 5. Malformed row pre-scan and total line counting
        total_rows_approx = 0
        expected_cols = None
        malformed_line_numbers = []

        try:
            with open(file_path, "r", encoding=encoding, errors="replace") as f:
                reader = csv.reader(f, delimiter=delimiter)
                for line_idx, row in enumerate(reader, start=1):
                    if not row:
                        continue
                    if expected_cols is None:
                        expected_cols = len(row)
                    elif len(row) != expected_cols and len(malformed_line_numbers) < 10:
                        malformed_line_numbers.append((line_idx, len(row), expected_cols))
                    total_rows_approx += 1
        except Exception as e:
            errors.append(IngestionFinding(
                severity="ERROR",
                code=IngestionErrorCode.PARSER_ERROR.value,
                message=f"Failed to read delimited text stream: {str(e)}",
                remediation="Check file encoding and delimiter consistency."
            ))
            return IngestionResult(
                ingestion_id=ingestion_id,
                filename=filename,
                detected_format=self.supported_format,
                content_sha256=content_sha256,
                file_size_bytes=file_size,
                status=IngestionStatus.INVALID_INPUT,
                errors=errors,
                parser_info={"parser": "CsvTsvParser", "duration_ms": round((time.perf_counter() - start_time) * 1000, 2)}
            )

        if malformed_line_numbers:
            for line_no, observed_cols, exp_cols in malformed_line_numbers:
                msg = f"Line {line_no} has {observed_cols} columns; expected {exp_cols}."
                if config.strict_mode:
                    errors.append(IngestionFinding(
                        severity="ERROR",
                        code=IngestionErrorCode.MALFORMED_ROWS.value,
                        line_number=line_no,
                        message=msg,
                        remediation="Ensure all rows have consistent column counts or escape unescaped delimiters."
                    ))
                else:
                    warnings.append(IngestionFinding(
                        severity="WARNING",
                        code=IngestionErrorCode.MALFORMED_ROWS.value,
                        line_number=line_no,
                        message=msg,
                        remediation="Ensure all rows have consistent column counts or escape unescaped delimiters."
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
                parser_info={"parser": "CsvTsvParser", "duration_ms": round((time.perf_counter() - start_time) * 1000, 2)}
            )

        # 6. Read bounded preview with pandas
        try:
            # Read header and bounded sample
            header_setting = 0 if config.has_header is not False else None
            df_preview = pd.read_csv(
                file_path,
                delimiter=delimiter,
                encoding=encoding,
                nrows=min(limits.max_rows, 1000),
                header=header_setting,
                on_bad_lines="skip"
            )
        except Exception as e:
            errors.append(IngestionFinding(
                severity="ERROR",
                code=IngestionErrorCode.PARSER_ERROR.value,
                message=f"Pandas parse failure: {str(e)}",
                remediation="Verify delimiter and header row formatting."
            ))
            return IngestionResult(
                ingestion_id=ingestion_id,
                filename=filename,
                detected_format=self.supported_format,
                content_sha256=content_sha256,
                file_size_bytes=file_size,
                status=IngestionStatus.FAILED,
                errors=errors,
                warnings=warnings,
                parser_info={"parser": "CsvTsvParser", "duration_ms": round((time.perf_counter() - start_time) * 1000, 2)}
            )

        col_count = df_preview.shape[1]
        if col_count > limits.max_cols:
            errors.append(IngestionFinding(
                severity="ERROR",
                code=IngestionErrorCode.MAX_COLS_EXCEEDED.value,
                message=f"Column count ({col_count}) exceeds maximum allowed ({limits.max_cols}).",
                remediation="Reduce column count before ingestion."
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
                parser_info={"parser": "CsvTsvParser", "duration_ms": round((time.perf_counter() - start_time) * 1000, 2)}
            )

        # Actual data row count (excluding header)
        data_rows = max(0, total_rows_approx - (1 if config.has_header is not False else 0))

        if data_rows > limits.max_rows:
            warnings.append(IngestionFinding(
                severity="WARNING",
                code="ROW_LIMIT_TRUNCATED",
                message=f"Dataset has {data_rows} rows; assessment was performed on bounded sample ({limits.max_rows}).",
                remediation="Dataset assessment preview is bounded to configured limit."
            ))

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
            row_count=data_rows,
            column_count=col_count,
            schema=schema_assessments,
            preview=preview_rows,
            warnings=warnings,
            errors=errors,
            parser_info={
                "parser": "CsvTsvParser",
                "delimiter": delimiter,
                "encoding": encoding,
                "duration_ms": duration_ms
            }
        )
