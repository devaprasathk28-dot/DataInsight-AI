"""
JSON Parser for DataInsight AI Ingestion Engine (Phase C).
Supports structured JSON datasets (arrays of objects, envelope dictionaries)
with ambiguous structure reporting, safe recursion bounds, and no silent data flattening.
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


class JsonParser(BaseFormatParser):
    """Parses JSON documents safely with envelope discovery and nested structure reporting."""

    @property
    def supported_format(self) -> IngestionFormat:
        return IngestionFormat.JSON

    @staticmethod
    def _find_candidate_record_arrays(data: Dict[str, Any], prefix: str = "", depth: int = 1, max_depth: int = 5) -> List[str]:
        """Discovers list-of-dict keys within JSON envelope."""
        if depth > max_depth or not isinstance(data, dict):
            return []
        
        candidates = []
        for k, v in data.items():
            curr_path = f"{prefix}.{k}" if prefix else k
            if isinstance(v, list) and len(v) > 0 and all(isinstance(item, dict) for item in v[:5]):
                candidates.append(curr_path)
            elif isinstance(v, dict):
                candidates.extend(JsonParser._find_candidate_record_arrays(v, prefix=curr_path, depth=depth+1, max_depth=max_depth))
        return candidates

    @staticmethod
    def _extract_by_path(data: Dict[str, Any], path: str) -> Optional[List[Dict[str, Any]]]:
        """Resolves dot-separated JSON key path."""
        parts = path.split(".")
        curr: Any = data
        for p in parts:
            if isinstance(curr, dict) and p in curr:
                curr = curr[p]
            else:
                return None
        return curr if isinstance(curr, list) else None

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
                message="Uploaded JSON file is empty (0 bytes).",
                remediation="Ensure the file contains valid JSON data."
            ))
            return IngestionResult(
                ingestion_id=ingestion_id,
                filename=filename,
                detected_format=self.supported_format,
                content_sha256=content_sha256,
                file_size_bytes=file_size,
                status=IngestionStatus.INVALID_INPUT,
                errors=errors,
                parser_info={"parser": "JsonParser", "duration_ms": round((time.perf_counter() - start_time) * 1000, 2)}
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
                parser_info={"parser": "JsonParser", "duration_ms": round((time.perf_counter() - start_time) * 1000, 2)}
            )

        # 3. Read and decode JSON content
        encoding = config.encoding
        if not encoding:
            with open(file_path, "rb") as f:
                sample_bytes = f.read(65536)
            encoding, _ = FormatDetector.detect_encoding(sample_bytes)

        try:
            with open(file_path, "r", encoding=encoding, errors="replace") as f:
                raw_json = json.load(f)
        except Exception as e:
            errors.append(IngestionFinding(
                severity="ERROR",
                code=IngestionErrorCode.PARSER_ERROR.value,
                message=f"Malformed JSON syntax: {str(e)}",
                remediation="Validate JSON syntax with a standard JSON linter."
            ))
            return IngestionResult(
                ingestion_id=ingestion_id,
                filename=filename,
                detected_format=self.supported_format,
                content_sha256=content_sha256,
                file_size_bytes=file_size,
                status=IngestionStatus.INVALID_INPUT,
                errors=errors,
                parser_info={"parser": "JsonParser", "duration_ms": round((time.perf_counter() - start_time) * 1000, 2)}
            )

        # 4. Resolve Records Array
        records: List[Dict[str, Any]] = []
        extracted_path = None

        if isinstance(raw_json, list):
            if all(isinstance(item, dict) for item in raw_json[:20]):
                records = raw_json
            else:
                # Array of primitives (e.g. [1, 2, 3])
                records = [{"value": item} for item in raw_json]
        elif isinstance(raw_json, dict):
            # Check if user specified records path
            if config.json_records_path:
                candidate = self._extract_by_path(raw_json, config.json_records_path)
                if candidate is not None and isinstance(candidate, list):
                    records = candidate
                    extracted_path = config.json_records_path
                else:
                    errors.append(IngestionFinding(
                        severity="ERROR",
                        code="JSON_PATH_NOT_FOUND",
                        message=f"Record path '{config.json_records_path}' not found or is not a list in JSON document.",
                        remediation="Check JSON structure and specify valid list key path."
                    ))
                    return IngestionResult(
                        ingestion_id=ingestion_id,
                        filename=filename,
                        detected_format=self.supported_format,
                        content_sha256=content_sha256,
                        file_size_bytes=file_size,
                        status=IngestionStatus.INVALID_INPUT,
                        errors=errors,
                        parser_info={"parser": "JsonParser", "duration_ms": round((time.perf_counter() - start_time) * 1000, 2)}
                    )
            else:
                # Search for candidate record keys
                candidates = self._find_candidate_record_arrays(raw_json, max_depth=limits.max_json_depth)
                
                # Check for standard top-level keys: "data", "records", "items", "results", "rows"
                standard_keys = ["data", "records", "items", "results", "rows"]
                matched_standard = [k for k in standard_keys if k in raw_json and isinstance(raw_json[k], list)]

                if len(matched_standard) == 1:
                    records = raw_json[matched_standard[0]]
                    extracted_path = matched_standard[0]
                elif len(candidates) == 1:
                    records = self._extract_by_path(raw_json, candidates[0]) or []
                    extracted_path = candidates[0]
                elif len(candidates) > 1:
                    return IngestionResult(
                        ingestion_id=ingestion_id,
                        filename=filename,
                        detected_format=self.supported_format,
                        content_sha256=content_sha256,
                        file_size_bytes=file_size,
                        status=IngestionStatus.REQUIRES_CONFIGURATION,
                        warnings=[IngestionFinding(
                            severity="INFO",
                            code=IngestionErrorCode.AMBIGUOUS_JSON_STRUCTURE.value,
                            message=f"Multiple potential record collections found in JSON ({candidates}). Selection required.",
                            remediation="Specify json_records_path parameter in configuration."
                        )],
                        required_configuration={
                            "candidate_record_paths": candidates,
                            "default_path": candidates[0]
                        },
                        parser_info={"parser": "JsonParser", "candidate_paths": candidates, "duration_ms": round((time.perf_counter() - start_time) * 1000, 2)}
                    )
                else:
                    # Single object dictionary without nested arrays -> 1 row record
                    records = [raw_json]
        else:
            errors.append(IngestionFinding(
                severity="ERROR",
                code="UNSUPPORTED_JSON_PRIMITIVE",
                message="Top-level JSON must be an array of objects or an object envelope.",
                remediation="Ensure the JSON file contains structured tabular data."
            ))
            return IngestionResult(
                ingestion_id=ingestion_id,
                filename=filename,
                detected_format=self.supported_format,
                content_sha256=content_sha256,
                file_size_bytes=file_size,
                status=IngestionStatus.INVALID_INPUT,
                errors=errors,
                parser_info={"parser": "JsonParser", "duration_ms": round((time.perf_counter() - start_time) * 1000, 2)}
            )

        if not records:
            errors.append(IngestionFinding(
                severity="ERROR",
                code=IngestionErrorCode.EMPTY_FILE.value,
                message="JSON record collection is empty (0 records).",
                remediation="Provide a JSON document with non-empty record collections."
            ))
            return IngestionResult(
                ingestion_id=ingestion_id,
                filename=filename,
                detected_format=self.supported_format,
                content_sha256=content_sha256,
                file_size_bytes=file_size,
                status=IngestionStatus.INVALID_INPUT,
                errors=errors,
                parser_info={"parser": "JsonParser", "duration_ms": round((time.perf_counter() - start_time) * 1000, 2)}
            )

        total_rows = len(records)

        # 5. Build DataFrame safely from bounded sample
        sample_records = records[:min(limits.max_rows, 1000)]
        df_sample = pd.DataFrame(sample_records)
        col_count = df_sample.shape[1]

        if col_count > limits.max_cols:
            errors.append(IngestionFinding(
                severity="ERROR",
                code=IngestionErrorCode.MAX_COLS_EXCEEDED.value,
                message=f"Column count ({col_count}) exceeds maximum allowed ({limits.max_cols}).",
                remediation="Reduce JSON record fields."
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
                parser_info={"parser": "JsonParser", "duration_ms": round((time.perf_counter() - start_time) * 1000, 2)}
            )

        # Schema inspection
        schema_assessments = SchemaInspector.inspect_dataframe(df_sample, sample_limit=1000)

        # Bounded preview rows
        preview_limit = min(limits.preview_rows, config.max_preview_rows)
        preview_rows = []
        for row in records[:preview_limit]:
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
            row_count=total_rows,
            column_count=col_count,
            schema=schema_assessments,
            preview=preview_rows,
            warnings=warnings,
            errors=errors,
            parser_info={
                "parser": "JsonParser",
                "extracted_path": extracted_path,
                "duration_ms": duration_ms
            }
        )
