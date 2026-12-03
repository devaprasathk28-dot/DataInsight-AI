"""
Phase 16: Model Benchmark Service & Registry.
Manages Model Benchmarking & Selection Intelligence, SQLite persistence in data/registry.db,
provenance lineage tracking, and retrieval APIs.
"""

import sqlite3
import json
import os
from datetime import datetime
from typing import Optional, Dict, List, Any
import pandas as pd

from src.core.paths import REGISTRY_DB_FILE, get_registry_db_path
from src.services.dataset_version_service import DatasetVersionRegistry
from src.ml.benchmarking.benchmark_runner import BenchmarkRunner
from src.ml.benchmarking.benchmark_schema import BenchmarkStatus


class ModelBenchmarkRegistry:
    """Manages persistence and retrieval of Model Benchmarks in SQLite data/registry.db."""

    @classmethod
    def get_db_connection(cls, db_path: Optional[Any] = None) -> sqlite3.Connection:
        path = str(db_path or get_registry_db_path())
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        return conn

    @classmethod
    def init_db(cls, db_path: Optional[Any] = None) -> None:
        """Idempotently initializes model_benchmarks, model_benchmark_results, and model_benchmark_folds."""
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS model_benchmarks (
                        benchmark_id TEXT PRIMARY KEY,
                        reference_version_id TEXT NOT NULL,
                        evaluation_version_id TEXT,
                        task_type TEXT NOT NULL,
                        target TEXT,
                        primary_metric TEXT NOT NULL,
                        candidate_count INTEGER NOT NULL,
                        successful_candidates INTEGER NOT NULL,
                        recommended_model TEXT,
                        benchmark_status TEXT NOT NULL,
                        cv_folds INTEGER NOT NULL,
                        seed INTEGER NOT NULL,
                        created_at TEXT NOT NULL,
                        benchmark_data TEXT NOT NULL
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_mb_bench ON model_benchmarks(benchmark_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_mb_ref ON model_benchmarks(reference_version_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_mb_created ON model_benchmarks(created_at)")

                conn.execute("""
                    CREATE TABLE IF NOT EXISTS model_benchmark_results (
                        result_id TEXT PRIMARY KEY,
                        benchmark_id TEXT NOT NULL,
                        model_name TEXT NOT NULL,
                        model_family TEXT NOT NULL,
                        primary_metric TEXT NOT NULL,
                        mean_metric REAL NOT NULL,
                        std_metric REAL NOT NULL,
                        rank INTEGER NOT NULL,
                        recommendation_status TEXT NOT NULL,
                        evidence_quality TEXT NOT NULL,
                        robustness_score REAL,
                        worst_case_degradation REAL,
                        fit_duration_sec REAL,
                        infer_duration_sec REAL,
                        result_data TEXT NOT NULL,
                        FOREIGN KEY (benchmark_id) REFERENCES model_benchmarks(benchmark_id)
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_mbr_bench ON model_benchmark_results(benchmark_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_mbr_model ON model_benchmark_results(model_name)")

                conn.execute("""
                    CREATE TABLE IF NOT EXISTS model_benchmark_folds (
                        fold_id TEXT PRIMARY KEY,
                        benchmark_id TEXT NOT NULL,
                        model_name TEXT NOT NULL,
                        fold_number INTEGER NOT NULL,
                        train_sample_count INTEGER,
                        val_sample_count INTEGER,
                        metric_values TEXT,
                        status TEXT NOT NULL,
                        fold_data TEXT,
                        FOREIGN KEY (benchmark_id) REFERENCES model_benchmarks(benchmark_id)
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_mbf_bench ON model_benchmark_folds(benchmark_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_mbf_model ON model_benchmark_folds(model_name)")
        finally:
            conn.close()

    @classmethod
    def _generate_next_benchmark_id(cls, conn: sqlite3.Connection) -> str:
        """Generates sequential benchmark ID (e.g. MB-0001)."""
        cursor = conn.cursor()
        cursor.execute("SELECT benchmark_id FROM model_benchmarks ORDER BY rowid DESC LIMIT 100")
        rows = cursor.fetchall()
        max_id = 0
        for row in rows:
            b_id = row["benchmark_id"]
            if b_id and b_id.startswith("MB-"):
                try:
                    num = int(b_id.split("-")[1])
                    if num > max_id:
                        max_id = num
                except (ValueError, IndexError):
                    pass
        return f"MB-{max_id + 1:04d}"

    @staticmethod
    def _safe_json_dumps(obj: Any) -> str:
        """Serializes data with numpy type awareness."""
        def default_handler(o):
            if isinstance(o, (np.bool_, bool)):
                return bool(o)
            if isinstance(o, (np.integer, int)):
                return int(o)
            if isinstance(o, (np.floating, float)):
                return float(o)
            if isinstance(o, np.ndarray):
                return o.tolist()
            return str(o)
        return json.dumps(obj, default=default_handler)

    @classmethod
    def save_benchmark(cls, benchmark_data: Dict[str, Any], db_path: Optional[Any] = None) -> Dict[str, Any]:
        """Persists a complete Model Benchmark into SQLite and records provenance lineage."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                benchmark_id = cls._generate_next_benchmark_id(conn)
                created_at = datetime.now().isoformat()
                benchmark_data["benchmark_id"] = benchmark_id
                benchmark_data["created_at"] = created_at

                # 1. Insert master benchmark record
                conn.execute("""
                    INSERT INTO model_benchmarks (
                        benchmark_id, reference_version_id, evaluation_version_id,
                        task_type, target, primary_metric, candidate_count,
                        successful_candidates, recommended_model, benchmark_status,
                        cv_folds, seed, created_at, benchmark_data
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    benchmark_id,
                    benchmark_data.get("reference_version_id", "UNKNOWN"),
                    benchmark_data.get("evaluation_version_id"),
                    benchmark_data.get("task_type", "regression"),
                    benchmark_data.get("target_column"),
                    benchmark_data.get("primary_metric", "R2"),
                    benchmark_data.get("candidate_count", 0),
                    benchmark_data.get("successful_candidates", 0),
                    benchmark_data.get("recommended_model"),
                    benchmark_data.get("benchmark_status", "COMPLETED"),
                    benchmark_data.get("cv_folds", 5),
                    benchmark_data.get("seed", 42),
                    created_at,
                    cls._safe_json_dumps(benchmark_data)
                ))

                # 2. Insert candidate model results
                for cand in benchmark_data.get("candidate_models", []):
                    res_id = f"{benchmark_id}_{cand['model_name'].replace(' ', '_')}"
                    conn.execute("""
                        INSERT INTO model_benchmark_results (
                            result_id, benchmark_id, model_name, model_family,
                            primary_metric, mean_metric, std_metric, rank,
                            recommendation_status, evidence_quality, robustness_score,
                            worst_case_degradation, fit_duration_sec, infer_duration_sec,
                            result_data
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        res_id,
                        benchmark_id,
                        cand["model_name"],
                        cand.get("model_family", "Unknown"),
                        cand.get("primary_metric", "R2"),
                        cand.get("primary_metric_mean", 0.0),
                        cand.get("primary_metric_std", 0.0),
                        cand.get("rank", 999),
                        cand.get("recommendation_status", "EVALUATED"),
                        cand.get("evidence_quality", "MODERATE_EVIDENCE"),
                        cand.get("robustness_score"),
                        cand.get("worst_case_degradation"),
                        cand.get("fit_duration_sec", 0.0),
                        cand.get("infer_duration_sec", 0.0),
                        cls._safe_json_dumps(cand)
                    ))

                # 3. Insert fold records
                for fold_rec in benchmark_data.get("all_fold_records", []):
                    m_name = fold_rec.get("model_name", "model")
                    f_num = fold_rec.get("fold_number", 1)
                    fold_id = f"{benchmark_id}_{m_name.replace(' ', '_')}_f{f_num}"
                    conn.execute("""
                        INSERT INTO model_benchmark_folds (
                            fold_id, benchmark_id, model_name, fold_number,
                            train_sample_count, val_sample_count, metric_values,
                            status, fold_data
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        fold_id,
                        benchmark_id,
                        m_name,
                        f_num,
                        fold_rec.get("train_sample_count"),
                        fold_rec.get("val_sample_count"),
                        cls._safe_json_dumps(fold_rec.get("metrics", {})),
                        fold_rec.get("status", "SUCCESS"),
                        cls._safe_json_dumps(fold_rec)
                    ))

                # 4. Record Provenance Lineage Links
                ref_id = benchmark_data.get("reference_version_id")
                if ref_id and ref_id.startswith("DS-"):
                    conn.execute("""
                        INSERT INTO lineage_links (source_type, source_id, relationship, target_type, target_id, created_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                    """, ("dataset_version", ref_id, "MODEL_BENCHMARKED_ON", "model_benchmark", benchmark_id, created_at))

                rec_model = benchmark_data.get("recommended_model")
                if rec_model:
                    conn.execute("""
                        INSERT INTO lineage_links (source_type, source_id, relationship, target_type, target_id, created_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                    """, ("model_benchmark", benchmark_id, "MODEL_SELECTED_FROM", "model", rec_model, created_at))

        finally:
            conn.close()

        return benchmark_data

    @classmethod
    def list_benchmarks(
        cls,
        reference_version_id: Optional[str] = None,
        task_type: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
        db_path: Optional[Any] = None
    ) -> List[Dict[str, Any]]:
        """Lists historical model benchmarks with optional filters."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            query = "SELECT * FROM model_benchmarks WHERE 1=1"
            params: List[Any] = []
            if reference_version_id:
                query += " AND reference_version_id = ?"
                params.append(reference_version_id)
            if task_type:
                query += " AND task_type = ?"
                params.append(task_type)
            if status:
                query += " AND benchmark_status = ?"
                params.append(status)

            query += " ORDER BY rowid DESC LIMIT ? OFFSET ?"
            params.extend([limit, offset])

            cursor = conn.cursor()
            cursor.execute(query, params)
            rows = cursor.fetchall()
            results = []
            for r in rows:
                results.append({
                    "benchmark_id": r["benchmark_id"],
                    "reference_version_id": r["reference_version_id"],
                    "evaluation_version_id": r["evaluation_version_id"],
                    "task_type": r["task_type"],
                    "target": r["target"],
                    "primary_metric": r["primary_metric"],
                    "candidate_count": r["candidate_count"],
                    "successful_candidates": r["successful_candidates"],
                    "recommended_model": r["recommended_model"],
                    "benchmark_status": r["benchmark_status"],
                    "created_at": r["created_at"]
                })
            return results
        finally:
            conn.close()

    @classmethod
    def get_benchmark(cls, benchmark_id: str, db_path: Optional[Any] = None) -> Optional[Dict[str, Any]]:
        """Retrieves full serialized Model Benchmark by ID."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT benchmark_data FROM model_benchmarks WHERE benchmark_id = ?", (benchmark_id,))
            row = cursor.fetchone()
            if row:
                return json.loads(row["benchmark_data"])
            return None
        finally:
            conn.close()

    @classmethod
    def get_models_for_benchmark(cls, benchmark_id: str, db_path: Optional[Any] = None) -> List[Dict[str, Any]]:
        """Retrieves ranked candidate models for a specific benchmark."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT result_data FROM model_benchmark_results WHERE benchmark_id = ? ORDER BY rank ASC", (benchmark_id,))
            rows = cursor.fetchall()
            return [json.loads(r["result_data"]) for r in rows]
        finally:
            conn.close()

    @classmethod
    def get_model_details(cls, benchmark_id: str, model_name: str, db_path: Optional[Any] = None) -> Optional[Dict[str, Any]]:
        """Retrieves model result data and fold details for a specific model."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT result_data FROM model_benchmark_results WHERE benchmark_id = ? AND model_name = ?", (benchmark_id, model_name))
            row = cursor.fetchone()
            if not row:
                return None
            data = json.loads(row["result_data"])

            # Fetch fold details
            cursor.execute("SELECT fold_data FROM model_benchmark_folds WHERE benchmark_id = ? AND model_name = ? ORDER BY fold_number ASC", (benchmark_id, model_name))
            fold_rows = cursor.fetchall()
            data["fold_details"] = [json.loads(fr["fold_data"]) for fr in fold_rows]
            return data
        finally:
            conn.close()


class ModelBenchmarkService:
    """Service facade coordinating Model Benchmarking & Selection Intelligence."""

    @classmethod
    def load_version_dataframe(cls, version_id: str, db_path: Optional[Any] = None) -> Optional[pd.DataFrame]:
        """Resolves and loads the DataFrame for a registered dataset version ID."""
        rec = DatasetVersionRegistry.get_version(version_id, db_path=db_path)
        if not rec:
            return None
        source_fn = rec.get("source_filename")
        candidates = [
            source_fn,
            os.path.join("data", os.path.basename(source_fn or "")),
            os.path.join("data", f"{version_id}.csv"),
            os.path.join("data", "synthetic_dataset.csv") if version_id == "DS-0001" else None
        ]
        for c in candidates:
            if c and os.path.exists(c):
                try:
                    return pd.read_csv(c)
                except Exception:
                    pass
        return None

    @classmethod
    def run_benchmark(
        cls,
        df_ref: Optional[pd.DataFrame] = None,
        df_eval: Optional[pd.DataFrame] = None,
        reference_version_id: Optional[str] = None,
        evaluation_version_id: Optional[str] = None,
        task_type: Optional[str] = None,
        target_column: Optional[str] = None,
        multilabel_cols: Optional[List[str]] = None,
        candidate_models: Optional[List[str]] = None,
        cv_folds: int = 5,
        random_seed: int = 42,
        run_robustness: bool = False,
        run_xai: bool = True,
        persist: bool = True,
        db_path: Optional[Any] = None
    ) -> Dict[str, Any]:
        """
        Executes a multi-model benchmark, resolves dataset versions, persists in SQLite,
        and returns the complete benchmark report.
        """
        # Resolve reference dataframe
        if df_ref is None or df_ref.empty:
            if reference_version_id:
                df_ref = cls.load_version_dataframe(reference_version_id, db_path=db_path)
                if df_ref is None:
                    raise ValueError(f"Could not locate CSV data for reference version '{reference_version_id}'.")
            else:
                raise ValueError("Must provide either 'df_ref' or a valid 'reference_version_id'.")

        # Resolve evaluation dataframe if ID given
        if (df_eval is None or df_eval.empty) and evaluation_version_id:
            df_eval = cls.load_version_dataframe(evaluation_version_id, db_path=db_path)

        # Register reference version if not registered
        ref_id = reference_version_id
        if not ref_id:
            try:
                registered = DatasetVersionRegistry.register_version(
                    df=df_ref,
                    source_filename="benchmark_ref.csv",
                    task_type=task_type,
                    target_column=target_column,
                    db_path=db_path
                )
                ref_id = registered["version_id"]
            except Exception:
                ref_id = "REF_UNREGISTERED"

        # Execute Benchmark
        benchmark = BenchmarkRunner.run_benchmark(
            df_ref=df_ref,
            df_eval=df_eval,
            reference_version_id=ref_id,
            evaluation_version_id=evaluation_version_id,
            task_type=task_type,
            target_column=target_column,
            multilabel_cols=multilabel_cols,
            candidate_models=candidate_models,
            cv_folds=cv_folds,
            random_seed=random_seed,
            run_robustness=run_robustness,
            run_xai=run_xai
        )

        benchmark["cv_folds"] = cv_folds
        benchmark["seed"] = random_seed

        if persist:
            ModelBenchmarkRegistry.save_benchmark(benchmark, db_path=db_path)

        return benchmark
