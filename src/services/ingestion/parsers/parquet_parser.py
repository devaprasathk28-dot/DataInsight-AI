"""
Parquet Parser for DataInsight AI Ingestion Engine (Phase C).
Inspects Parquet metadata, schema types, row groups, and row counts
without materializing the entire dataset into memory.
"""

import os
import time
from typing import List, Dict, Any, Optional
import pyarrow.parquet as pq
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


class ParquetParser(BaseFormatParser):
    """Parses Parquet files using PyArrow with zero unnecessary memory allocations."""

    @property
    def supported_format(self) -> IngestionFormat:
        return IngestionFormat.PARQUET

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
                message="Uploaded Parquet file is empty (0 bytes).",
                remediation="Ensure the file is a valid Parquet dataset."
            ))
            return IngestionResult(
                ingestion_id=ingestion_id,
                filename=filename,
                detected_format=self.supported_format,
                content_sha256=content_sha256,
                file_size_bytes=file_size,
                status=IngestionStatus.INVALID_INPUT,
                errors=errors,
                parser_info={"parser": "ParquetParser", "duration_ms": round((time.perf_counter() - start_time) * 1000, 2)}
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
                parser_info={"parser": "ParquetParser", "duration_ms": round((time.perf_counter() - start_time) * 1000, 2)}
            )

        # 3. Read Parquet File Metadata safely
        try:
            parquet_file = pq.ParquetFile(file_path)
            meta = parquet_file.metadata
            total_rows = meta.num_rows
            col_count = meta.num_columns
            row_groups = meta.num_row_groups
            schema_arrow = parquet_file.schema_arrow
        except Exception as e:
            errors.append(IngestionFinding(
                severity="ERROR",
                code=IngestionErrorCode.CORRUPTED_FILE.value,
                message=f"Invalid or corrupted Parquet file: {str(e)}",
                remediation="Ensure file is valid binary Parquet format with valid footer."
            ))
            return IngestionResult(
                ingestion_id=ingestion_id,
                filename=filename,
                detected_format=self.supported_format,
                content_sha256=content_sha256,
                file_size_bytes=file_size,
                status=IngestionStatus.INVALID_INPUT,
                errors=errors,
                parser_info={"parser": "ParquetParser", "duration_ms": round((time.perf_counter() - start_time) * 1000, 2)}
            )

        if col_count > limits.max_cols:
            errors.append(IngestionFinding(
                severity="ERROR",
                code=IngestionErrorCode.MAX_COLS_EXCEEDED.value,
                message=f"Column count ({col_count}) exceeds maximum limit ({limits.max_cols}).",
                remediation="Reduce Parquet column count."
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
                parser_info={"parser": "ParquetParser", "duration_ms": round((time.perf_counter() - start_time) * 1000, 2)}
            )

        # 4. Read bounded batch preview without loading entire table
        try:
            # Read first batch up to 1000 rows
            sample_batch = parquet_file.read_row_group(0) if row_groups > 0 else parquet_file.read()
            df_sample = sample_batch.slice(0, min(1000, total_rows)).to_pandas()
        except Exception as e:
            errors.append(IngestionFinding(
                severity="ERROR",
                code=IngestionErrorCode.PARSER_ERROR.value,
                message=f"Failed to read Parquet sample batch: {str(e)}",
                remediation="Verify row group compression format and codecs."
            ))
            return IngestionResult(
                ingestion_id=ingestion_id,
                filename=filename,
                detected_format=self.supported_format,
                content_sha256=content_sha256,
                file_size_bytes=file_size,
                status=IngestionStatus.FAILED,
                errors=errors,
                parser_info={"parser": "ParquetParser", "duration_ms": round((time.perf_counter() - start_time) * 1000, 2)}
            )

        # 5. Schema Inspection
        schema_assessments = SchemaInspector.inspect_dataframe(df_sample, sample_limit=1000)

        # Enrich schema with Arrow physical types
        for idx, col_meta in enumerate(schema_assessments):
            if idx < len(schema_arrow):
                col_meta.format_specific_metadata["arrow_type"] = str(schema_arrow.field(idx).type)

        # Bounded preview rows
        preview_limit = min(limits.preview_rows, config.max_preview_rows)
        preview_rows = []
        for _, row in df_sample.head(preview_limit).iterrows():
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
            row_count=total_rows,
            column_count=col_count,
            schema=schema_assessments,
            preview=preview_rows,
            warnings=warnings,
            errors=errors,
            parser_info={
                "parser": "ParquetParser",
                "row_groups": row_groups,
                "created_by": meta.created_by,
                "duration_ms": duration_ms
            }
        )
