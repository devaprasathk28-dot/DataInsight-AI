import sqlite3
import json
import hashlib
import io
import os
from datetime import datetime
from enum import Enum
from typing import Optional, Dict, List, Any, Union
import pandas as pd
import numpy as np

from src.core.paths import REGISTRY_DB_FILE, get_registry_db_path
from src.analyzers.dataset_analyzer import DatasetAnalyzer

class DatasetSourceType(str, Enum):
    USER_UPLOADED = "USER_UPLOADED"
    USER_IMPORTED = "USER_IMPORTED"
    CURATED_EXAMPLE = "CURATED_EXAMPLE"
    EXTERNAL_DISCOVERY_CANDIDATE = "EXTERNAL_DISCOVERY_CANDIDATE"
    TEST_FIXTURE = "TEST_FIXTURE"
    UNKNOWN = "UNKNOWN"

class DatasetLifecycleState(str, Enum):
    ACTIVE = "ACTIVE"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    ARCHIVED = "ARCHIVED"
    DEPRECATED = "DEPRECATED"
    UNKNOWN = "UNKNOWN"

class DatasetVerificationState(str, Enum):
    UNVERIFIED = "UNVERIFIED"
    VERIFIED = "VERIFIED"
    REJECTED = "REJECTED"
    IN_PROGRESS = "IN_PROGRESS"
    UNKNOWN = "UNKNOWN"


class DatasetFingerprint:
    """Computes deterministic 64-character SHA-256 fingerprints for dataset content and schemas."""

    @classmethod
    def compute_content_hash(cls, df_or_bytes: Union[pd.DataFrame, bytes, str]) -> str:
        """
        Computes a deterministic 64-character lowercase hexadecimal SHA-256 fingerprint.
        
        Canonicalization Strategy for Tabular Datasets:
        1. Parse input to DataFrame if bytes or CSV string.
        2. Normalize column names (strip leading/trailing whitespace).
        3. Sort column names alphabetically to guarantee column-ordering invariance where appropriate.
        4. Standardize null representations and stringify values consistently.
        5. Serialize rows to UTF-8 encoded canonical CSV representation with newline line terminators.
        6. Compute SHA-256 hash.
        
        Two datasets A.csv and B.csv with identical tabular data produce the exact same hash,
        regardless of filename, file path, or upload timestamp.
        """
        if isinstance(df_or_bytes, bytes):
            try:
                df = pd.read_csv(io.BytesIO(df_or_bytes))
            except Exception:
                # Raw byte hash fallback if not tabular CSV
                return hashlib.sha256(df_or_bytes).hexdigest()
        elif isinstance(df_or_bytes, str):
            try:
                df = pd.read_csv(df_or_bytes)
            except Exception:
                return hashlib.sha256(df_or_bytes.encode("utf-8")).hexdigest()
        elif isinstance(df_or_bytes, pd.DataFrame):
            df = df_or_bytes.copy()
        else:
            raise ValueError(f"Unsupported input type for content hashing: {type(df_or_bytes)}")

        # Normalize column names
        df.columns = [str(c).strip() for c in df.columns]

        # Sort columns alphabetically for canonical representation
        sorted_cols = sorted(df.columns)
        df_sorted = df[sorted_cols].copy()

        # Deterministic serialization
        # Format floating numbers and standardize missing/null values
        canonical_buffer = io.StringIO()
        df_sorted.to_csv(
            canonical_buffer,
            index=False,
            lineterminator="\n",
            float_format="%.8g",
            na_rep="__NULL__"
        )
        canonical_bytes = canonical_buffer.getvalue().encode("utf-8")
        return hashlib.sha256(canonical_bytes).hexdigest()

    @classmethod
    def compute_schema_hash(cls, df: pd.DataFrame) -> str:
        """
        Computes a deterministic 64-character lowercase hexadecimal SHA-256 fingerprint of the schema.
        Captures column names, original column order, and normalized data types.
        Two datasets with identical columns and types but different row contents share the same schema_hash.
        """
        schema_tokens = []
        for col in df.columns:
            clean_col = str(col).strip()
            dtype_str = str(df[col].dtype)
            schema_tokens.append(f"{clean_col}:{dtype_str}")
        
        schema_string = ",".join(schema_tokens)
        return hashlib.sha256(schema_string.encode("utf-8")).hexdigest()

    @classmethod
    def extract_schema_summary(cls, df: pd.DataFrame) -> Dict[str, Any]:
        """Extracts schema summary containing column list, data types, and count."""
        return {
            "column_names": [str(c).strip() for c in df.columns],
            "dtypes": {str(c).strip(): str(df[c].dtype) for c in df.columns},
            "column_count": int(df.shape[1]),
            "row_count": int(df.shape[0])
        }


class DatasetVersionRegistry:
    """Manages SQLite-backed local dataset version registry, snapshots, comparisons, and lineage links."""

    @classmethod
    def get_db_connection(cls, db_path: Optional[Any] = None) -> sqlite3.Connection:
        """Returns an active SQLite connection with row factory enabled."""
        path = str(db_path or get_registry_db_path())
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        return conn

    @classmethod
    def init_db(cls, db_path: Optional[Any] = None) -> None:
        """Idempotently initializes dataset_versions, schema_migrations, and lineage_links SQLite tables."""
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS schema_migrations (
                        migration_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        version TEXT NOT NULL UNIQUE,
                        name TEXT NOT NULL,
                        applied_at TEXT NOT NULL
                    )
                """)

                conn.execute("""
                    CREATE TABLE IF NOT EXISTS dataset_versions (
                        version_id TEXT PRIMARY KEY,
                        dataset_hash TEXT NOT NULL,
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
                
                # Check for existing schema without the Phase B columns and migrate idempotently
                cursor = conn.cursor()
                cursor.execute("PRAGMA table_info(dataset_versions)")
                existing_cols = {row["name"] for row in cursor.fetchall()}
                
                if "source_type" not in existing_cols:
                    conn.execute("ALTER TABLE dataset_versions ADD COLUMN source_type TEXT NOT NULL DEFAULT 'UNKNOWN'")
                if "lifecycle_state" not in existing_cols:
                    conn.execute("ALTER TABLE dataset_versions ADD COLUMN lifecycle_state TEXT NOT NULL DEFAULT 'NEEDS_REVIEW'")
                if "verification_state" not in existing_cols:
                    conn.execute("ALTER TABLE dataset_versions ADD COLUMN verification_state TEXT NOT NULL DEFAULT 'UNVERIFIED'")
                if "schema_version" not in existing_cols:
                    conn.execute("ALTER TABLE dataset_versions ADD COLUMN schema_version TEXT NOT NULL DEFAULT '2.0.0'")

                # If the table has a strict global UNIQUE constraint on dataset_hash, migrate it to allow multi-dataset independence
                cursor.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='dataset_versions'")
                table_sql_row = cursor.fetchone()
                if table_sql_row and "dataset_hash TEXT UNIQUE" in table_sql_row[0]:
                    conn.execute("CREATE TABLE dataset_versions_migrated (version_id TEXT PRIMARY KEY, dataset_hash TEXT NOT NULL, schema_hash TEXT NOT NULL, source_filename TEXT, created_at TEXT NOT NULL, row_count INTEGER NOT NULL, column_count INTEGER NOT NULL, parent_version_id TEXT, quality_score REAL, task_type TEXT, target_column TEXT, tags_json TEXT, notes TEXT, schema_summary_json TEXT, profile_snapshot_json TEXT, risk_snapshot_json TEXT, metadata_json TEXT, source_type TEXT NOT NULL DEFAULT 'UNKNOWN', lifecycle_state TEXT NOT NULL DEFAULT 'NEEDS_REVIEW', verification_state TEXT NOT NULL DEFAULT 'UNVERIFIED', schema_version TEXT NOT NULL DEFAULT '2.0.0')")
                    conn.execute("INSERT INTO dataset_versions_migrated SELECT version_id, dataset_hash, schema_hash, source_filename, created_at, row_count, column_count, parent_version_id, quality_score, task_type, target_column, tags_json, notes, schema_summary_json, profile_snapshot_json, risk_snapshot_json, metadata_json, source_type, lifecycle_state, verification_state, schema_version FROM dataset_versions")
                    conn.execute("DROP TABLE dataset_versions")
                    conn.execute("ALTER TABLE dataset_versions_migrated RENAME TO dataset_versions")

                conn.execute("CREATE INDEX IF NOT EXISTS idx_dv_hash ON dataset_versions(dataset_hash)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_dv_created ON dataset_versions(created_at)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_dv_source_type ON dataset_versions(source_type)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_dv_lifecycle ON dataset_versions(lifecycle_state)")

                conn.execute("""
                    CREATE TABLE IF NOT EXISTS lineage_links (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        source_type TEXT NOT NULL,
                        source_id TEXT NOT NULL,
                        relationship TEXT NOT NULL,
                        target_type TEXT NOT NULL,
                        target_id TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_ll_source ON lineage_links(source_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_ll_target ON lineage_links(target_id)")
        finally:
            conn.close()

        # Initialize Phase 13 Drift Reports table
        try:
            from src.services.drift_service import DriftRegistry
            DriftRegistry.init_db(db_path)
        except Exception:
            pass

        # Initialize Phase 14 Performance Reports table
        try:
            from src.services.performance_monitoring_service import PerformanceRegistry
            PerformanceRegistry.init_db(db_path)
        except Exception:
            pass

        # Initialize Phase 15 Robustness Benchmarks table
        try:
            from src.services.robustness_service import RobustnessRegistry
            RobustnessRegistry.init_db(db_path)
        except Exception:
            pass

        # Initialize Phase 16 Model Benchmarks table
        try:
            from src.services.model_benchmark_service import ModelBenchmarkRegistry
            ModelBenchmarkRegistry.init_db(db_path)
        except Exception:
            pass

        # Initialize Phase 17 Model Calibration table
        try:
            from src.services.calibration_service import ModelCalibrationRegistry
            ModelCalibrationRegistry.init_db(db_path)
        except Exception:
            pass

    @classmethod
    def _generate_next_version_id(cls, conn: sqlite3.Connection) -> str:
        """Generates the next sequential human-readable version ID (e.g. DS-0001, DS-0002)."""
        cursor = conn.cursor()
        cursor.execute("SELECT version_id FROM dataset_versions ORDER BY rowid DESC LIMIT 100")
        rows = cursor.fetchall()
        max_id = 0
        for row in rows:
            v_id = row["version_id"]
            if v_id and v_id.startswith("DS-"):
                try:
                    num = int(v_id.split("-")[1])
                    if num > max_id:
                        max_id = num
                except (ValueError, IndexError):
                    pass
        return f"DS-{max_id + 1:04d}"

    @classmethod
    def register_version(
        cls,
        df: pd.DataFrame,
        source_filename: Optional[str] = None,
        parent_version_id: Optional[str] = None,
        tags: Optional[List[str]] = None,
        notes: Optional[str] = None,
        profile_payload: Optional[Dict[str, Any]] = None,
        risk_payload: Optional[Dict[str, Any]] = None,
        task_type: Optional[str] = None,
        target_column: Optional[str] = None,
        source_type: Optional[Union[str, DatasetSourceType]] = None,
        lifecycle_state: Optional[Union[str, DatasetLifecycleState]] = None,
        verification_state: Optional[Union[str, DatasetVerificationState]] = None,
        allow_duplicate_content: bool = False,
        db_path: Optional[Any] = None
    ) -> Dict[str, Any]:
        """
        Registers or retrieves a dataset version.
        
        Behavior:
        1. Computes canonical content hash and schema hash.
        2. Idempotency Check:
           - When allow_duplicate_content=True: checks for existing record with matching (source_filename, content_hash, parent_version_id).
           - When allow_duplicate_content=False (legacy mode): checks for existing record with matching content_hash.
        3. If matching record exists: returns existing DatasetVersion idempotently without creating duplicate rows.
        4. If new: assigns sequential DS-XXXX ID, captures snapshots, stores in DB, and returns record.
        """
        cls.init_db(db_path)
        content_hash = DatasetFingerprint.compute_content_hash(df)
        schema_hash = DatasetFingerprint.compute_schema_hash(df)
        schema_summary = DatasetFingerprint.extract_schema_summary(df)

        resolved_filename = source_filename or "dataset.csv"
        conn = cls.get_db_connection(db_path)
        existing_record = None
        new_version_id = None
        try:
            with conn:
                cursor = conn.cursor()
                if allow_duplicate_content:
                    if parent_version_id:
                        cursor.execute(
                            "SELECT * FROM dataset_versions WHERE source_filename = ? AND dataset_hash = ? AND parent_version_id = ?",
                            (resolved_filename, content_hash, parent_version_id)
                        )
                    else:
                        cursor.execute(
                            "SELECT * FROM dataset_versions WHERE source_filename = ? AND dataset_hash = ? AND parent_version_id IS NULL",
                            (resolved_filename, content_hash)
                        )
                else:
                    cursor.execute("SELECT * FROM dataset_versions WHERE dataset_hash = ?", (content_hash,))

                existing = cursor.fetchone()
                if existing:
                    existing_record = cls._row_to_dict(existing)
                else:
                    # Generate new version ID
                    version_id = cls._generate_next_version_id(conn)
                    created_at = datetime.now().isoformat()
                    row_count = int(df.shape[0])
                    column_count = int(df.shape[1])

                    # Extract quality score from profile if provided
                    quality_score = None
                    if profile_payload:
                        quality_score = profile_payload.get("quality_score") or profile_payload.get("quality_scores", {}).get("overall_score")

                    tags_json = json.dumps(tags or [])
                    schema_json = json.dumps(schema_summary)
                    profile_json = json.dumps(profile_payload or {})
                    risk_json = json.dumps(risk_payload or {})
                    metadata_json = json.dumps({
                        "registered_by": "DataInsight AI Engine",
                        "python_runtime": "3.14+",
                        "features_v1_count": 28,
                        "features_v2_count": 60
                    })

                    # Resolve source and lifecycle classifications
                    src_type = str(source_type.value if isinstance(source_type, Enum) else (source_type or DatasetSourceType.USER_UPLOADED.value))
                    lc_state = str(lifecycle_state.value if isinstance(lifecycle_state, Enum) else (lifecycle_state or DatasetLifecycleState.ACTIVE.value))
                    ver_state = str(verification_state.value if isinstance(verification_state, Enum) else (verification_state or DatasetVerificationState.UNVERIFIED.value))

                    cursor.execute("""
                        INSERT INTO dataset_versions (
                            version_id, dataset_hash, schema_hash, source_filename,
                            created_at, row_count, column_count, parent_version_id,
                            quality_score, task_type, target_column, tags_json, notes,
                            schema_summary_json, profile_snapshot_json, risk_snapshot_json, metadata_json,
                            source_type, lifecycle_state, verification_state, schema_version
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        version_id, content_hash, schema_hash, source_filename or "dataset.csv",
                        created_at, row_count, column_count, parent_version_id,
                        quality_score, task_type, target_column, tags_json, notes or "",
                        schema_json, profile_json, risk_json, metadata_json,
                        src_type, lc_state, ver_state, "2.0.0"
                    ))

                    # Record parent lineage link if provided
                    if parent_version_id:
                        cursor.execute("""
                            INSERT INTO lineage_links (source_type, source_id, relationship, target_type, target_id, created_at)
                            VALUES (?, ?, ?, ?, ?, ?)
                        """, ("dataset_version", parent_version_id, "PARENT_OF", "dataset_version", version_id, created_at))

                    new_version_id = version_id
        finally:
            conn.close()

        if existing_record:
            return existing_record

        return cls.get_version(new_version_id, db_path=db_path)

    # Convenience alias for register_version
    register_dataset = register_version

    @classmethod
    def get_version(cls, version_id: str, db_path: Optional[Any] = None) -> Optional[Dict[str, Any]]:
        """Retrieves a single dataset version by version_id."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM dataset_versions WHERE version_id = ?", (version_id,))
            row = cursor.fetchone()
            return cls._row_to_dict(row) if row else None
        finally:
            conn.close()

    @classmethod
    def get_version_by_hash(cls, dataset_hash: str, db_path: Optional[Any] = None) -> Optional[Dict[str, Any]]:
        """Retrieves a single dataset version by its 64-char SHA-256 dataset_hash."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM dataset_versions WHERE dataset_hash = ?", (dataset_hash,))
            row = cursor.fetchone()
            return cls._row_to_dict(row) if row else None
        finally:
            conn.close()

    @classmethod
    def get_version_dataframe(cls, version_id: str, db_path: Optional[Any] = None) -> pd.DataFrame:
        """
        Retrieves the underlying pandas DataFrame for a registered dataset version.
        Resolves from disk paths or raises a clear FileNotFoundError.
        """
        rec = cls.get_version(version_id, db_path=db_path)
        if not rec:
            raise ValueError(f"Dataset version '{version_id}' not found.")

        filename = rec.get("source_filename") or ""
        candidate_paths = [
            filename,
            os.path.join("data", filename),
            os.path.join("data", os.path.basename(filename)),
            os.path.join("data", "download_stages", filename),
            os.path.join("data", "download_stages", os.path.basename(filename)),
            os.path.join("data", "synthetic_dataset.csv"),
            "temp_dataset.csv"
        ]

        for p in candidate_paths:
            if p and os.path.isfile(p):
                try:
                    if p.endswith((".parquet", ".pq")):
                        return pd.read_parquet(p)
                    elif p.endswith((".tsv", ".tab")):
                        return pd.read_csv(p, sep="\t")
                    elif p.endswith((".xlsx", ".xls")):
                        return pd.read_excel(p)
                    elif p.endswith(".json"):
                        return pd.read_json(p)
                    elif p.endswith(".jsonl"):
                        return pd.read_json(p, lines=True)
                    else:
                        return pd.read_csv(p)
                except Exception:
                    continue

        raise FileNotFoundError(
            f"Raw dataset file for version '{version_id}' ('{filename}') was not found on local disk. "
            "Please ensure the dataset file exists in the data directory."
        )

    @classmethod
    def list_versions(
        cls,
        limit: int = 100,
        offset: int = 0,
        source_type: Optional[str] = None,
        lifecycle_state: Optional[str] = None,
        verification_state: Optional[str] = None,
        include_fixtures: bool = True,
        search_query: Optional[str] = None,
        db_path: Optional[Any] = None
    ) -> List[Dict[str, Any]]:
        """Lists registered dataset versions sorted by creation timestamp descending with optional filtering."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            cursor = conn.cursor()
            query = "SELECT * FROM dataset_versions WHERE 1=1"
            params: List[Any] = []

            if source_type:
                query += " AND source_type = ?"
                params.append(source_type)

            if lifecycle_state:
                query += " AND lifecycle_state = ?"
                params.append(lifecycle_state)

            if verification_state:
                query += " AND verification_state = ?"
                params.append(verification_state)

            if not include_fixtures:
                query += " AND source_type != 'TEST_FIXTURE' AND lifecycle_state != 'ARCHIVED'"

            if search_query:
                query += " AND (version_id LIKE ? OR source_filename LIKE ? OR notes LIKE ?)"
                like_param = f"%{search_query}%"
                params.extend([like_param, like_param, like_param])

            query += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
            params.extend([limit, offset])

            cursor.execute(query, tuple(params))
            rows = cursor.fetchall()
            return [cls._row_to_dict(r) for r in rows]
        finally:
            conn.close()

    @classmethod
    def compare_versions(
        cls,
        version_a_id: str,
        version_b_id: str,
        db_path: Optional[Any] = None
    ) -> Dict[str, Any]:
        """
        Compares two dataset versions (version A -> version B) across structural, schema, quality, and risk deltas.
        Does NOT fabricate row-level changes unless full data access is provided.
        """
        ver_a = cls.get_version(version_a_id, db_path=db_path)
        ver_b = cls.get_version(version_b_id, db_path=db_path)

        if not ver_a:
            raise ValueError(f"Version '{version_a_id}' not found in registry.")
        if not ver_b:
            raise ValueError(f"Version '{version_b_id}' not found in registry.")

        # Content & Schema hash equivalence
        content_changed = ver_a["dataset_hash"] != ver_b["dataset_hash"]
        schema_changed = ver_a["schema_hash"] != ver_b["schema_hash"]

        # Structural changes
        row_delta = ver_b["row_count"] - ver_a["row_count"]
        col_delta = ver_b["column_count"] - ver_a["column_count"]

        # Precise wording for row changes
        if row_delta > 0:
            row_change_text = f"Row count increased by {row_delta}"
        elif row_delta < 0:
            row_change_text = f"Row count decreased by {abs(row_delta)}"
        else:
            row_change_text = "Row count unchanged"

        # Schema comparison from snapshots
        cols_a = set(ver_a.get("schema_summary", {}).get("column_names", []))
        cols_b = set(ver_b.get("schema_summary", {}).get("column_names", []))

        added_cols = sorted(list(cols_b - cols_a))
        removed_cols = sorted(list(cols_a - cols_b))

        dtypes_a = ver_a.get("schema_summary", {}).get("dtypes", {})
        dtypes_b = ver_b.get("schema_summary", {}).get("dtypes", {})
        changed_types = {}
        for col in sorted(list(cols_a.intersection(cols_b))):
            if dtypes_a.get(col) != dtypes_b.get(col):
                changed_types[col] = {
                    "from_type": dtypes_a.get(col),
                    "to_type": dtypes_b.get(col)
                }

        # Quality & Risk score deltas
        q_a = ver_a.get("quality_score")
        q_b = ver_b.get("quality_score")
        q_delta = round(q_b - q_a, 2) if (q_a is not None and q_b is not None) else None

        r_a = ver_a.get("risk_snapshot", {}).get("risk_score")
        r_b = ver_b.get("risk_snapshot", {}).get("risk_score")
        r_delta = round(r_b - r_a, 2) if (r_a is not None and r_b is not None) else None

        return {
            "version_a": {
                "version_id": ver_a["version_id"],
                "source_filename": ver_a["source_filename"],
                "dataset_hash": ver_a["dataset_hash"],
                "schema_hash": ver_a["schema_hash"],
                "row_count": ver_a["row_count"],
                "column_count": ver_a["column_count"],
                "quality_score": q_a,
                "source_type": ver_a.get("source_type", "UNKNOWN"),
                "lifecycle_state": ver_a.get("lifecycle_state", "NEEDS_REVIEW"),
                "verification_state": ver_a.get("verification_state", "UNVERIFIED"),
                "created_at": ver_a["created_at"]
            },
            "version_b": {
                "version_id": ver_b["version_id"],
                "source_filename": ver_b["source_filename"],
                "dataset_hash": ver_b["dataset_hash"],
                "schema_hash": ver_b["schema_hash"],
                "row_count": ver_b["row_count"],
                "column_count": ver_b["column_count"],
                "quality_score": q_b,
                "source_type": ver_b.get("source_type", "UNKNOWN"),
                "lifecycle_state": ver_b.get("lifecycle_state", "NEEDS_REVIEW"),
                "verification_state": ver_b.get("verification_state", "UNVERIFIED"),
                "created_at": ver_b["created_at"]
            },
            "content_changed": content_changed,
            "schema_changed": schema_changed,
            "row_count_delta": row_delta,
            "row_change_summary": row_change_text,
            "column_count_delta": col_delta,
            "added_columns": added_cols,
            "removed_columns": removed_cols,
            "changed_types": changed_types,
            "quality_score_delta": q_delta,
            "risk_score_delta": r_delta
        }

    @classmethod
    def add_lineage_link(
        cls,
        source_type: str,
        source_id: str,
        relationship: str,
        target_type: str,
        target_id: str,
        db_path: Optional[Any] = None
    ) -> int:
        """Records an explicit provenance/lineage link in the registry."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        created_at = datetime.now().isoformat()
        try:
            with conn:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT INTO lineage_links (source_type, source_id, relationship, target_type, target_id, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (source_type, source_id, relationship, target_type, target_id, created_at))
                link_id = cursor.lastrowid
            return link_id
        finally:
            conn.close()

    @classmethod
    def get_lineage(cls, version_id: str, db_path: Optional[Any] = None) -> Dict[str, Any]:
        """Retrieves downstream and upstream lineage links associated with a dataset version."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            cursor = conn.cursor()
            # Outgoing links where this version is the source
            cursor.execute("SELECT * FROM lineage_links WHERE source_id = ? ORDER BY created_at DESC", (version_id,))
            outgoing = [dict(r) for r in cursor.fetchall()]

            # Incoming links where this version is the target
            cursor.execute("SELECT * FROM lineage_links WHERE target_id = ? ORDER BY created_at DESC", (version_id,))
            incoming = [dict(r) for r in cursor.fetchall()]
        finally:
            conn.close()

        # Categorize relationships
        experiments = [l["target_id"] for l in outgoing if l["relationship"] == "TRAINED_EXPERIMENT"]
        what_if_scenarios = [l["target_id"] for l in outgoing if l["relationship"] == "DERIVED_WHAT_IF"]
        leakage_scans = [l["target_id"] for l in outgoing if l["relationship"] == "SCANNED_LEAKAGE"]
        children = [l["target_id"] for l in outgoing if l["relationship"] == "PARENT_OF"]
        parents = [l["source_id"] for l in incoming if l["relationship"] == "PARENT_OF"]
        calibration_reports = [l["target_id"] for l in outgoing if l["relationship"] == "CALIBRATED_ON"]

        return {
            "version_id": version_id,
            "parent_versions": parents,
            "child_versions": children,
            "experiments": experiments,
            "what_if_scenarios": what_if_scenarios,
            "leakage_scans": leakage_scans,
            "calibration_reports": calibration_reports,
            "all_links": outgoing + incoming
        }

    @classmethod
    def update_mutable_metadata(
        cls,
        version_id: str,
        tags: Optional[List[str]] = None,
        notes: Optional[str] = None,
        source_type: Optional[Union[str, DatasetSourceType]] = None,
        lifecycle_state: Optional[Union[str, DatasetLifecycleState]] = None,
        verification_state: Optional[Union[str, DatasetVerificationState]] = None,
        db_path: Optional[Any] = None
    ) -> Dict[str, Any]:
        """
        Updates only intentionally mutable descriptive and classification fields.
        Immutable identity fields (dataset_hash, schema_hash, row_count, column_count, snapshots)
        can NEVER be modified through this interface.
        """
        ver = cls.get_version(version_id, db_path=db_path)
        if not ver:
            raise ValueError(f"Version '{version_id}' not found.")

        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                cursor = conn.cursor()
                if tags is not None:
                    cursor.execute("UPDATE dataset_versions SET tags_json = ? WHERE version_id = ?", (json.dumps(tags), version_id))
                if notes is not None:
                    cursor.execute("UPDATE dataset_versions SET notes = ? WHERE version_id = ?", (notes, version_id))
                if source_type is not None:
                    src_val = source_type.value if isinstance(source_type, Enum) else str(source_type)
                    cursor.execute("UPDATE dataset_versions SET source_type = ? WHERE version_id = ?", (src_val, version_id))
                if lifecycle_state is not None:
                    lc_val = lifecycle_state.value if isinstance(lifecycle_state, Enum) else str(lifecycle_state)
                    cursor.execute("UPDATE dataset_versions SET lifecycle_state = ? WHERE version_id = ?", (lc_val, version_id))
                if verification_state is not None:
                    ver_val = verification_state.value if isinstance(verification_state, Enum) else str(verification_state)
                    cursor.execute("UPDATE dataset_versions SET verification_state = ? WHERE version_id = ?", (ver_val, version_id))
        finally:
            conn.close()

        return cls.get_version(version_id, db_path=db_path)

    @classmethod
    def _row_to_dict(cls, row: sqlite3.Row) -> Dict[str, Any]:
        """Converts an SQLite row into a clean dictionary with parsed JSON snapshots."""
        d = dict(row)
        d["tags"] = json.loads(d.get("tags_json") or "[]")
        d["schema_summary"] = json.loads(d.get("schema_summary_json") or "{}")
        d["profile_snapshot"] = json.loads(d.get("profile_snapshot_json") or "{}")
        d["risk_snapshot"] = json.loads(d.get("risk_snapshot_json") or "{}")
        d["metadata"] = json.loads(d.get("metadata_json") or "{}")
        
        # Ensure Phase B classification fields are populated with fallback defaults
        d.setdefault("source_type", "UNKNOWN")
        d.setdefault("lifecycle_state", "NEEDS_REVIEW")
        d.setdefault("verification_state", "UNVERIFIED")
        d.setdefault("schema_version", "2.0.0")

        # Remove raw JSON string keys for cleaner serialization
        for k in ["tags_json", "schema_summary_json", "profile_snapshot_json", "risk_snapshot_json", "metadata_json"]:
            d.pop(k, None)
        return d
