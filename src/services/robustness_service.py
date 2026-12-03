"""
Phase 15: Robustness Service & Registry.
Manages Model Robustness & Resilience Benchmarks, SQLite persistence in data/registry.db,
and provenance lineage tracking.
"""

import sqlite3
import json
import os
from datetime import datetime
from typing import Optional, Dict, List, Any
import pandas as pd

from src.core.paths import REGISTRY_DB_FILE, get_registry_db_path
from src.services.dataset_version_service import DatasetVersionRegistry
from src.ml.robustness.robustness_runner import RobustnessRunner
from src.ml.robustness.robustness_schema import (
    RobustnessStatus, PerturbationCategory, PRIMARY_METRICS_BY_TASK
)


class RobustnessRegistry:
    """Manages persistence and retrieval of Robustness Benchmarks in SQLite data/registry.db."""

    @classmethod
    def get_db_connection(cls, db_path: Optional[Any] = None) -> sqlite3.Connection:
        path = str(db_path or get_registry_db_path())
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        return conn

    @classmethod
    def init_db(cls, db_path: Optional[Any] = None) -> None:
        """Idempotently initializes the robustness_benchmarks and robustness_results tables."""
        conn = cls.get_db_connection(db_path)
        try:
            with conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS robustness_benchmarks (
                        benchmark_id TEXT PRIMARY KEY,
                        reference_version_id TEXT NOT NULL,
                        evaluation_version_id TEXT,
                        experiment_id TEXT,
                        model_name TEXT NOT NULL,
                        task_type TEXT NOT NULL,
                        target TEXT,
                        primary_metric TEXT NOT NULL,
                        baseline_metric REAL NOT NULL,
                        robustness_score REAL NOT NULL,
                        worst_case_degradation REAL NOT NULL,
                        worst_case_scenario TEXT NOT NULL,
                        worst_case_intensity TEXT NOT NULL,
                        overall_status TEXT NOT NULL,
                        scenario_count INTEGER NOT NULL,
                        applicable_scenario_count INTEGER NOT NULL,
                        failed_scenario_count INTEGER NOT NULL,
                        insufficient_evidence_count INTEGER NOT NULL,
                        seed INTEGER NOT NULL,
                        created_at TEXT NOT NULL,
                        benchmark_data TEXT NOT NULL
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_rb_bench ON robustness_benchmarks(benchmark_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_rb_ref ON robustness_benchmarks(reference_version_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_rb_created ON robustness_benchmarks(created_at)")

                conn.execute("""
                    CREATE TABLE IF NOT EXISTS robustness_results (
                        result_id TEXT PRIMARY KEY,
                        benchmark_id TEXT NOT NULL,
                        scenario_id TEXT NOT NULL,
                        scenario_category TEXT NOT NULL,
                        intensity TEXT NOT NULL,
                        metric_baseline REAL NOT NULL,
                        metric_stressed REAL NOT NULL,
                        absolute_delta REAL NOT NULL,
                        relative_degradation REAL NOT NULL,
                        normalized_degradation REAL NOT NULL,
                        status TEXT NOT NULL,
                        sample_size INTEGER NOT NULL,
                        affected_features TEXT,
                        confidence_interval TEXT,
                        result_data TEXT,
                        FOREIGN KEY (benchmark_id) REFERENCES robustness_benchmarks(benchmark_id)
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_rr_bench ON robustness_results(benchmark_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_rr_cat ON robustness_results(scenario_category)")
        finally:
            conn.close()

    @classmethod
    def _generate_next_benchmark_id(cls, conn: sqlite3.Connection) -> str:
        """Generates sequential benchmark ID (e.g. RB-0001)."""
        cursor = conn.cursor()
        cursor.execute("SELECT benchmark_id FROM robustness_benchmarks ORDER BY rowid DESC LIMIT 100")
        rows = cursor.fetchall()
        max_id = 0
        for row in rows:
            b_id = row["benchmark_id"]
            if b_id and b_id.startswith("RB-"):
                try:
                    num = int(b_id.split("-")[1])
                    if num > max_id:
                        max_id = num
                except (ValueError, IndexError):
                    pass
        return f"RB-{max_id + 1:04d}"

    @classmethod
    def save_benchmark(cls, benchmark_data: Dict[str, Any], db_path: Optional[Any] = None) -> Dict[str, Any]:
        """Persists a complete Robustness Benchmark into SQLite and records provenance lineage."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)

        with conn:
            benchmark_id = benchmark_data.get("benchmark_id")
            if not benchmark_id or benchmark_id == "RB-0000":
                benchmark_id = cls._generate_next_benchmark_id(conn)
            created_at = benchmark_data.get("created_at") or datetime.now().isoformat()
            benchmark_data["benchmark_id"] = benchmark_id
            benchmark_data["created_at"] = created_at

            worst_case = benchmark_data.get("worst_case", {})
            summary_counts = benchmark_data.get("summary_counts", {})

            conn.execute("""
                INSERT INTO robustness_benchmarks (
                    benchmark_id, reference_version_id, evaluation_version_id, experiment_id,
                    model_name, task_type, target, primary_metric,
                    baseline_metric, robustness_score, worst_case_degradation,
                    worst_case_scenario, worst_case_intensity, overall_status,
                    scenario_count, applicable_scenario_count, failed_scenario_count,
                    insufficient_evidence_count, seed, created_at, benchmark_data
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                benchmark_id,
                benchmark_data.get("reference_version_id", "REF"),
                benchmark_data.get("evaluation_version_id"),
                benchmark_data.get("experiment_id"),
                str(benchmark_data.get("model_name", "Random Forest")),
                str(benchmark_data.get("task_type", "multiclass")),
                str(benchmark_data.get("target_column") or ""),
                str(benchmark_data.get("primary_metric", "F1")),
                float(benchmark_data.get("baseline_metric", 0.0)),
                float(benchmark_data.get("robustness_score", 0.0)),
                float(worst_case.get("max_degradation_pct", 0.0)),
                str(worst_case.get("scenario", "None")),
                str(worst_case.get("intensity", "0")),
                str(benchmark_data.get("overall_status", "ROBUST")),
                int(summary_counts.get("total_scenarios", 0)),
                int(summary_counts.get("applicable_scenarios", 0)),
                int(summary_counts.get("failed_scenarios", 0)),
                int(summary_counts.get("insufficient_evidence_scenarios", 0)),
                int(benchmark_data.get("seed", 42)),
                created_at,
                json.dumps(benchmark_data)
            ))

            # Insert scenario results
            for idx, res in enumerate(benchmark_data.get("scenario_results", [])):
                res_id = f"{benchmark_id}-R{idx+1:03d}"
                conn.execute("""
                    INSERT INTO robustness_results (
                        result_id, benchmark_id, scenario_id, scenario_category,
                        intensity, metric_baseline, metric_stressed, absolute_delta,
                        relative_degradation, normalized_degradation, status,
                        sample_size, affected_features, confidence_interval, result_data
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    res_id,
                    benchmark_id,
                    res.get("scenario_id", f"SC_{idx}"),
                    res.get("scenario_category", "unknown"),
                    str(res.get("intensity", "0")),
                    float(res.get("metric_baseline", 0.0)),
                    float(res.get("metric_stressed", 0.0)),
                    float(res.get("absolute_delta", 0.0)),
                    float(res.get("relative_degradation", 0.0)),
                    float(res.get("normalized_degradation", 0.0)),
                    str(res.get("status", "ROBUST")),
                    int(res.get("sample_size", 0)),
                    json.dumps(res.get("affected_features", [])),
                    json.dumps(res.get("confidence_interval")),
                    json.dumps(res)
                ))

            # Record provenance lineage links
            ref_id = benchmark_data.get("reference_version_id")
            eval_id = benchmark_data.get("evaluation_version_id")
            exp_id = benchmark_data.get("experiment_id")

            if ref_id and ref_id.startswith("DS-"):
                conn.execute("""
                    INSERT INTO lineage_links (source_type, source_id, relationship, target_type, target_id, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, ("dataset_version", ref_id, "ROBUSTNESS_BENCHMARKED", "robustness_benchmark", benchmark_id, created_at))

            if eval_id and eval_id.startswith("DS-") and eval_id != ref_id:
                conn.execute("""
                    INSERT INTO lineage_links (source_type, source_id, relationship, target_type, target_id, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, ("dataset_version", eval_id, "ROBUSTNESS_BENCHMARKED", "robustness_benchmark", benchmark_id, created_at))

            if exp_id and exp_id.startswith("EXP-"):
                conn.execute("""
                    INSERT INTO lineage_links (source_type, source_id, relationship, target_type, target_id, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, ("experiment", exp_id, "ROBUSTNESS_STRESS_TESTED", "robustness_benchmark", benchmark_id, created_at))

        conn.close()
        return benchmark_data

    @classmethod
    def get_benchmark(cls, benchmark_id: str, db_path: Optional[Any] = None) -> Optional[Dict[str, Any]]:
        """Retrieves complete serialized Robustness Benchmark by benchmark_id."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT benchmark_data FROM robustness_benchmarks WHERE benchmark_id = ?", (benchmark_id,))
            row = cursor.fetchone()
            if row:
                return json.loads(row["benchmark_data"])
            return None
        finally:
            conn.close()

    @classmethod
    def list_benchmarks(
        cls,
        reference_version_id: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
        db_path: Optional[Any] = None
    ) -> List[Dict[str, Any]]:
        """Lists historical robustness benchmarks ordered by creation timestamp descending."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            cursor = conn.cursor()

            query = """
                SELECT benchmark_id, reference_version_id, evaluation_version_id, experiment_id,
                       model_name, task_type, primary_metric, baseline_metric, robustness_score,
                       worst_case_degradation, worst_case_scenario, worst_case_intensity,
                       overall_status, created_at
                FROM robustness_benchmarks
                WHERE 1=1
            """
            params = []
            if reference_version_id:
                query += " AND reference_version_id = ?"
                params.append(reference_version_id)
            if status:
                query += " AND overall_status = ?"
                params.append(status)

            query += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
            params.extend([limit, offset])

            cursor.execute(query, params)
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()

    @classmethod
    def get_scenarios_for_benchmark(cls, benchmark_id: str, db_path: Optional[Any] = None) -> List[Dict[str, Any]]:
        """Retrieves individual scenario results for a specific benchmark."""
        cls.init_db(db_path)
        conn = cls.get_db_connection(db_path)
        try:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT result_id, scenario_id, scenario_category, intensity,
                       metric_baseline, metric_stressed, absolute_delta, relative_degradation,
                       normalized_degradation, status, sample_size, affected_features, confidence_interval
                FROM robustness_results
                WHERE benchmark_id = ?
                ORDER BY rowid ASC
            """, (benchmark_id,))
            rows = cursor.fetchall()

            results = []
            for r in rows:
                d = dict(r)
                if d.get("affected_features"):
                    try:
                        d["affected_features"] = json.loads(d["affected_features"])
                    except Exception:
                        pass
                if d.get("confidence_interval"):
                    try:
                        d["confidence_interval"] = json.loads(d["confidence_interval"])
                    except Exception:
                        pass
                results.append(d)
            return results
        finally:
            conn.close()


class RobustnessService:
    """Orchestration service for Model Robustness & Resilience Benchmarking."""

    @classmethod
    def run_benchmark(
        cls,
        df_ref: pd.DataFrame,
        df_eval: Optional[pd.DataFrame] = None,
        reference_version_id: str = "REF",
        evaluation_version_id: Optional[str] = None,
        experiment_id: Optional[str] = None,
        model_name: str = "Random Forest",
        target_column: Optional[str] = None,
        task_type: Optional[str] = None,
        scenarios: Optional[List[str]] = None,
        n_bootstrap: int = 1000,
        random_seed: int = 42,
        persist: bool = True,
        db_path: Optional[Any] = None
    ) -> Dict[str, Any]:
        """
        Executes complete robustness benchmark workflow and optionally persists results.
        """
        # Resolve task type if unspecified
        if not task_type:
            if target_column and target_column in df_ref.columns:
                n_unique = df_ref[target_column].nunique()
                if np.issubdtype(df_ref[target_column].dtype, np.number) and n_unique > 20:
                    task_type = "regression"
                elif n_unique == 2:
                    task_type = "binary"
                else:
                    task_type = "multiclass"
            else:
                task_type = "multiclass"

        benchmark_result = RobustnessRunner.run_benchmark(
            df_ref=df_ref,
            df_eval=df_eval,
            task_type=task_type,
            target_column=target_column,
            model_name=model_name,
            scenarios=scenarios,
            n_bootstrap=n_bootstrap,
            random_seed=random_seed
        )

        benchmark_result["reference_version_id"] = reference_version_id
        benchmark_result["evaluation_version_id"] = evaluation_version_id or reference_version_id
        benchmark_result["experiment_id"] = experiment_id

        if persist:
            benchmark_result = RobustnessRegistry.save_benchmark(benchmark_result, db_path=db_path)

        return benchmark_result
