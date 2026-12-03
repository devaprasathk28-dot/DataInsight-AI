import json
import sqlite3
from typing import Optional, Dict, List, Any, Union
import pandas as pd
import io

from src.core.paths import get_registry_db_path
from src.services.dataset_version_service import (
    DatasetVersionRegistry,
    DatasetFingerprint,
    DatasetSourceType,
    DatasetLifecycleState,
    DatasetVerificationState
)
from src.services.ingestion.schemas import (
    IngestionConfig,
    IngestionFormat,
    IngestionLimits,
    IngestionResult,
    IngestionStatus
)
from src.services.ingestion.engine import MultiFormatIngestionEngine
from src.services.ingestion.parsers.base import BaseFormatParser


class DatasetWorkspaceService:
    """
    Production-grade Dataset Workspace service for DataInsight AI.
    Handles explicit multi-format dataset registration, authoritative server validation,
    immutable version lineage, and honest schema evolution comparisons.
    """

    @classmethod
    def register_dataset_explicitly(
        cls,
        file_bytes: bytes,
        filename: str,
        expected_sha256: str,
        assessment_id: Optional[str] = None,
        dataset_name: Optional[str] = None,
        description: Optional[str] = None,
        tags: Optional[List[str]] = None,
        target_column: Optional[str] = None,
        format_hint: Optional[str] = None,
        sheet_name: Optional[str] = None,
        delimiter: Optional[str] = None,
        json_records_path: Optional[str] = None,
        parent_version_id: Optional[str] = None,
        source_type: Optional[str] = None,
        db_path: Optional[Any] = None
    ) -> Dict[str, Any]:
        """
        Explicitly registers an assessed dataset into the immutable version registry.
        
        Guarantees:
        1. Authoritative server-side revalidation of content SHA-256 fingerprint.
        2. Strict validation of optional target_column against parsed schema columns.
        3. Transactional SQLite insertion (no partial records).
        4. Idempotent duplicate content handling (no duplicate records for matching SHA-256).
        5. Preserves immutable history and lineage links.
        """
        if not file_bytes:
            raise ValueError("Cannot register an empty dataset payload.")

        limits = IngestionLimits()
        if len(file_bytes) > limits.max_file_size_bytes:
            raise ValueError(f"File size ({len(file_bytes)} bytes) exceeds maximum limit of {limits.max_file_size_bytes} bytes.")

        safe_filename = MultiFormatIngestionEngine.sanitize_filename(filename, default_name="dataset")

        # 1. Authoritative Content SHA-256 Validation
        computed_sha256 = BaseFormatParser.compute_sha256(file_bytes)
        if expected_sha256 and expected_sha256.lower().strip() != computed_sha256.lower().strip():
            raise ValueError(
                f"Content SHA-256 fingerprint mismatch. Expected '{expected_sha256}' but computed '{computed_sha256}'. "
                "The uploaded file content does not match the assessed file."
            )

        # 2. Parse file into tabular DataFrame using MultiFormatIngestionEngine
        fmt_enum = None
        if format_hint:
            try:
                fmt_enum = IngestionFormat(format_hint.upper())
            except ValueError:
                pass

        config = IngestionConfig(
            format=fmt_enum,
            sheet_name=sheet_name,
            delimiter=delimiter,
            json_records_path=json_records_path,
            max_preview_rows=100
        )

        engine = MultiFormatIngestionEngine(default_limits=limits)
        ingest_result = engine.assess_bytes(file_bytes, filename=safe_filename, config=config, limits=limits)

        if ingest_result.status in (IngestionStatus.FAILED, IngestionStatus.INVALID_INPUT, IngestionStatus.UNSUPPORTED_FORMAT, IngestionStatus.RESOURCE_LIMIT_EXCEEDED):
            error_msgs = "; ".join([e.message for e in ingest_result.errors]) if ingest_result.errors else "Ingestion assessment failed."
            raise ValueError(f"Dataset parsing failed: {error_msgs}")

        if ingest_result.status == IngestionStatus.REQUIRES_CONFIGURATION:
            error_msgs = "; ".join([w.message for w in ingest_result.warnings]) if ingest_result.warnings else "Parser requires configuration."
            raise ValueError(f"Configuration required before registration: {error_msgs}")

        # Materialize DataFrame from bytes according to detected format
        df = cls._materialize_dataframe(file_bytes, ingest_result.detected_format, config)
        if df is None or df.empty:
            raise ValueError("Parsed dataset contains zero rows or could not be materialized into tabular structure.")

        # 3. Target column validation
        resolved_target: Optional[str] = None
        if target_column is not None and str(target_column).strip():
            clean_target = str(target_column).strip()
            df_cols = [str(c).strip() for c in df.columns]
            if clean_target not in df_cols:
                raise ValueError(
                    f"Selected target column '{clean_target}' does not exist in dataset schema. "
                    f"Available columns: {df_cols}"
                )
            resolved_target = clean_target

        # 4. Validate parent version if provided
        if parent_version_id:
            parent_ver = DatasetVersionRegistry.get_version(parent_version_id, db_path=db_path)
            if not parent_ver:
                raise ValueError(f"Parent dataset version '{parent_version_id}' does not exist in registry.")
            
            parent_identity = parent_ver.get("source_filename") or ""
            if dataset_name and dataset_name.strip():
                if not cls._is_compatible_dataset_identity(parent_identity, dataset_name.strip()):
                    raise ValueError(
                        f"Parent version '{parent_version_id}' belongs to dataset '{parent_identity}', "
                        f"which conflicts with requested dataset name '{dataset_name.strip()}'. "
                        "Cross-dataset parent lineage is not permitted."
                    )
            else:
                # Inherit the parent's dataset identity when omitted
                dataset_name = parent_identity

        # 5. Build rich metadata snapshot
        display_name = dataset_name.strip() if dataset_name and dataset_name.strip() else safe_filename
        metadata = {
            "display_name": display_name,
            "detected_format": ingest_result.detected_format.value,
            "assessment_id": assessment_id or ingest_result.ingestion_id,
            "raw_file_sha256": computed_sha256,
            "encoding": ingest_result.parser_info.get("encoding"),
            "delimiter": ingest_result.parser_info.get("delimiter"),
            "sheet_name": ingest_result.parser_info.get("sheet_name"),
            "json_records_path": ingest_result.parser_info.get("json_records_path"),
            "warnings_count": len(ingest_result.warnings),
            "registered_via": "Explicit Dataset Registration Flow",
            "registered_at": ingest_result.created_at
        }

        # 6. Database Transactional Registration with Dataset-Identity-Aware Idempotency
        src_type = source_type or DatasetSourceType.USER_UPLOADED.value
        content_hash = DatasetFingerprint.compute_content_hash(df)

        conn = DatasetVersionRegistry.get_db_connection(db_path)
        existing_record = None
        try:
            cursor = conn.cursor()
            if parent_version_id:
                cursor.execute(
                    "SELECT * FROM dataset_versions WHERE source_filename = ? AND dataset_hash = ? AND parent_version_id = ?",
                    (display_name, content_hash, parent_version_id)
                )
            else:
                cursor.execute(
                    "SELECT * FROM dataset_versions WHERE source_filename = ? AND dataset_hash = ? AND parent_version_id IS NULL",
                    (display_name, content_hash)
                )
            existing_row = cursor.fetchone()
            if existing_row:
                existing_record = DatasetVersionRegistry._row_to_dict(existing_row)
        finally:
            conn.close()

        is_duplicate = existing_record is not None

        if is_duplicate:
            reg_record = existing_record
        else:
            reg_record = DatasetVersionRegistry.register_version(
                df=df,
                source_filename=display_name,
                parent_version_id=parent_version_id,
                tags=tags or [],
                notes=description or "",
                target_column=resolved_target,
                source_type=src_type,
                lifecycle_state=DatasetLifecycleState.ACTIVE.value,
                verification_state=DatasetVerificationState.UNVERIFIED.value,
                allow_duplicate_content=True,
                db_path=db_path
            )

            # Merge metadata into the newly created record
            if reg_record:
                cls._update_version_extra_metadata(reg_record["version_id"], metadata, db_path=db_path)
                reg_record = DatasetVersionRegistry.get_version(reg_record["version_id"], db_path=db_path)

        return {
            "status": "success",
            "is_duplicate": is_duplicate,
            "message": f"Dataset '{display_name}' already registered with matching content hash (idempotent retry)." if is_duplicate else "Dataset version registered successfully.",
            "version": reg_record,
            "assessment_id": assessment_id or ingest_result.ingestion_id,
            "content_sha256": computed_sha256
        }

    @classmethod
    def _update_version_extra_metadata(cls, version_id: str, extra_meta: Dict[str, Any], db_path: Optional[Any] = None) -> None:
        """Stores extra format & provenance metadata in metadata_json without altering core hashes."""
        conn = DatasetVersionRegistry.get_db_connection(db_path)
        try:
            with conn:
                cursor = conn.cursor()
                cursor.execute("SELECT metadata_json FROM dataset_versions WHERE version_id = ?", (version_id,))
                row = cursor.fetchone()
                if row:
                    current_meta = json.loads(row[0] or "{}")
                    current_meta.update(extra_meta)
                    cursor.execute("UPDATE dataset_versions SET metadata_json = ? WHERE version_id = ?", (json.dumps(current_meta), version_id))
        finally:
            conn.close()

    @classmethod
    def _is_compatible_dataset_identity(cls, parent_name: str, child_name: str) -> bool:
        """
        Validates that a child dataset name is compatible with the parent dataset identity.
        Permits exact match, case-insensitive match, and standardized version suffixes (e.g. ' v2', ' (v2)', ' Base', ' V2').
        Rejects distinct/conflicting dataset names.
        """
        p = parent_name.strip().lower()
        c = child_name.strip().lower()
        if not p or not c:
            return True
        if p == c:
            return True

        # Strip standard versioning tokens to compare base identity
        def _extract_base_identity(name: str) -> str:
            cleaned = name.split(" v")[0].split(" (")[0].split(" -")[0].split(" _")[0]
            for token in ["base", "clean", "raw", "transformed", "engineered", "processed"]:
                cleaned = cleaned.replace(f" {token}", "").replace(f"_{token}", "")
            return cleaned.strip()

        p_base = _extract_base_identity(p)
        c_base = _extract_base_identity(c)
        if p_base and c_base and p_base == c_base:
            return True

        return False

    @classmethod
    def _materialize_dataframe(
        cls,
        file_bytes: bytes,
        format_type: IngestionFormat,
        config: IngestionConfig
    ) -> Optional[pd.DataFrame]:
        """Materializes the full DataFrame from file bytes according to format."""
        bio = io.BytesIO(file_bytes)

        if format_type in (IngestionFormat.CSV, IngestionFormat.TSV):
            delim = config.delimiter or ("\t" if format_type == IngestionFormat.TSV else ",")
            try:
                return pd.read_csv(bio, sep=delim)
            except Exception:
                bio.seek(0)
                return pd.read_csv(bio, sep=None, engine="python")

        elif format_type == IngestionFormat.XLSX:
            sheet = config.sheet_name or 0
            return pd.read_excel(bio, sheet_name=sheet)

        elif format_type == IngestionFormat.PARQUET:
            return pd.read_parquet(bio)

        elif format_type == IngestionFormat.JSON:
            data = json.loads(file_bytes.decode("utf-8", errors="replace"))
            if config.json_records_path:
                for key in config.json_records_path.split("."):
                    if isinstance(data, dict) and key in data:
                        data = data[key]
                    else:
                        break
            elif isinstance(data, dict):
                for candidate in ["data", "records", "items", "results", "rows"]:
                    if candidate in data and isinstance(data[candidate], list):
                        data = data[candidate]
                        break
            if isinstance(data, list):
                return pd.json_normalize(data)
            elif isinstance(data, dict):
                return pd.json_normalize([data])
            return None

        elif format_type == IngestionFormat.JSONL:
            lines = [json.loads(line) for line in file_bytes.decode("utf-8", errors="replace").splitlines() if line.strip()]
            return pd.json_normalize(lines)

        return None

    @classmethod
    def compare_versions_advanced(
        cls,
        version_a_id: str,
        version_b_id: str,
        db_path: Optional[Any] = None
    ) -> Dict[str, Any]:
        """
        Advanced version comparison analyzing structural, schema, quality, and potential rename deltas.
        Preserves scientific honesty: rename hypotheses are clearly labeled as ambiguous.
        """
        base_diff = DatasetVersionRegistry.compare_versions(version_a_id, version_b_id, db_path=db_path)

        ver_a = DatasetVersionRegistry.get_version(version_a_id, db_path=db_path)
        ver_b = DatasetVersionRegistry.get_version(version_b_id, db_path=db_path)

        # Lineage / Origin Relationship check
        is_same_lineage = False
        if ver_a and ver_b:
            if ver_a.get("parent_version_id") == version_b_id or ver_b.get("parent_version_id") == version_a_id:
                is_same_lineage = True
            elif ver_a.get("source_filename") == ver_b.get("source_filename"):
                is_same_lineage = True

        # Rename heuristic analysis
        added_cols = base_diff.get("added_columns", [])
        removed_cols = base_diff.get("removed_columns", [])
        
        possible_renames = []
        if len(added_cols) > 0 and len(removed_cols) > 0:
            dtypes_a = ver_a.get("schema_summary", {}).get("dtypes", {})
            dtypes_b = ver_b.get("schema_summary", {}).get("dtypes", {})
            
            for rem in removed_cols:
                rem_type = dtypes_a.get(rem)
                for add in added_cols:
                    add_type = dtypes_b.get(add)
                    if rem_type == add_type:
                        possible_renames.append({
                            "candidate_from": rem,
                            "candidate_to": add,
                            "matching_dtype": rem_type,
                            "is_ambiguous": True,
                            "honesty_note": "Schema match indicates a possible column rename, but cannot be proven without row-level cell lineage."
                        })

        base_diff["is_same_lineage"] = is_same_lineage
        base_diff["possible_renames"] = possible_renames
        base_diff["has_ambiguous_renames"] = len(possible_renames) > 0

        return base_diff
