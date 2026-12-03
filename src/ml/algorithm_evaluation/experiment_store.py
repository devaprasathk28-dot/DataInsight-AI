"""Phase 28 — SQLite Database Persistence for Algorithm Experiments.

Manages relational tables:
- experiments
- experiment_protocols
- experiment_algorithms
- experiment_runs
- experiment_folds
- experiment_metrics
- experiment_metric_results
- experiment_resources
- experiment_failures
- experiment_evidence
- experiment_provenance
- experiment_snapshots
- experiment_comparisons
- experiment_environment
- experiment_baselines
"""

import json
import sqlite3
from typing import Any, Dict, List, Optional

from src.ml.algorithm_evaluation.evaluation_enums import (
    ExperimentStatus,
    TaskType,
    SplitStrategy,
    MetricDirection,
)
from src.ml.algorithm_evaluation.evaluation_schemas import (
    AlgorithmExperimentRecord,
    ExperimentProtocol,
    ExperimentSnapshot,
    ExperimentEvidence,
    ExperimentResourceMeasurement,
    ExperimentFailure,
    StatisticalComparisonResult,
)


class ExperimentStore:
    """Manages SQLite storage and retrieval for Phase 28 experiments and artifacts."""

    def __init__(self, db_path: str = "data/algorithm_experiments.db"):
        self.db_path = db_path
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        """Initializes all 15 dedicated tables."""
        with self._get_connection() as conn:
            cur = conn.cursor()

            # 1. Protocols
            cur.execute("""
                CREATE TABLE IF NOT EXISTS experiment_protocols (
                    protocol_id TEXT PRIMARY KEY,
                    protocol_version TEXT,
                    dataset_id TEXT,
                    dataset_version TEXT,
                    bundle_id TEXT,
                    target_definition TEXT,
                    task_type TEXT,
                    feature_selection_policy TEXT,
                    split_config_json TEXT,
                    preprocessing_config_json TEXT,
                    target_metrics_json TEXT,
                    schema_snapshot_json TEXT,
                    protocol_hash TEXT,
                    created_at TEXT
                )
            """)

            # 2. Experiments
            cur.execute("""
                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id TEXT PRIMARY KEY,
                    problem_id TEXT,
                    dataset_id TEXT,
                    bundle_id TEXT,
                    algorithm_id TEXT,
                    algorithm_version TEXT,
                    implementation_id TEXT,
                    phase_26_analysis_id TEXT,
                    phase_27_decision_id TEXT,
                    experiment_protocol_id TEXT,
                    task_type TEXT,
                    paradigm TEXT,
                    modality TEXT,
                    split_strategy TEXT,
                    validation_strategy TEXT,
                    preprocessing_protocol_json TEXT,
                    random_seed INTEGER,
                    fold_count INTEGER,
                    repeat_count INTEGER,
                    computational_measurements_json TEXT,
                    warnings_json TEXT,
                    limitations_json TEXT,
                    evidence_ids_json TEXT,
                    provenance_ids_json TEXT,
                    created_at TEXT,
                    completed_at TEXT,
                    experiment_status TEXT,
                    snapshot_id TEXT,
                    FOREIGN KEY (experiment_protocol_id) REFERENCES experiment_protocols(protocol_id)
                )
            """)

            # 3. Experiment Algorithms
            cur.execute("""
                CREATE TABLE IF NOT EXISTS experiment_algorithms (
                    algorithm_id TEXT,
                    experiment_id TEXT,
                    algorithm_version TEXT,
                    implementation_id TEXT,
                    parameters_json TEXT,
                    PRIMARY KEY (algorithm_id, experiment_id),
                    FOREIGN KEY (experiment_id) REFERENCES experiments(experiment_id)
                )
            """)

            # 4. Experiment Runs
            cur.execute("""
                CREATE TABLE IF NOT EXISTS experiment_runs (
                    run_id TEXT PRIMARY KEY,
                    experiment_id TEXT,
                    repeat_index INTEGER,
                    aggregated_metrics_json TEXT,
                    total_fit_time REAL,
                    total_predict_time REAL,
                    FOREIGN KEY (experiment_id) REFERENCES experiments(experiment_id)
                )
            """)

            # 5. Experiment Folds
            cur.execute("""
                CREATE TABLE IF NOT EXISTS experiment_folds (
                    fold_id INTEGER,
                    experiment_id TEXT,
                    train_size INTEGER,
                    validation_size INTEGER,
                    test_size INTEGER,
                    metrics_json TEXT,
                    fit_time_seconds REAL,
                    predict_time_seconds REAL,
                    peak_memory_mb REAL,
                    random_seed INTEGER,
                    PRIMARY KEY (fold_id, experiment_id),
                    FOREIGN KEY (experiment_id) REFERENCES experiments(experiment_id)
                )
            """)

            # 6. Metric Definitions
            cur.execute("""
                CREATE TABLE IF NOT EXISTS experiment_metrics (
                    metric_id TEXT PRIMARY KEY,
                    name TEXT,
                    definition TEXT,
                    direction TEXT,
                    applicability_json TEXT,
                    aggregation_method TEXT
                )
            """)

            # 7. Metric Results
            cur.execute("""
                CREATE TABLE IF NOT EXISTS experiment_metric_results (
                    experiment_id TEXT,
                    metric_id TEXT,
                    mean_value REAL,
                    std_value REAL,
                    median_value REAL,
                    min_value REAL,
                    max_value REAL,
                    iqr_value REAL,
                    PRIMARY KEY (experiment_id, metric_id),
                    FOREIGN KEY (experiment_id) REFERENCES experiments(experiment_id)
                )
            """)

            # 8. Experiment Resources
            cur.execute("""
                CREATE TABLE IF NOT EXISTS experiment_resources (
                    measurement_id TEXT PRIMARY KEY,
                    experiment_id TEXT,
                    cpu_time_seconds REAL,
                    wall_time_seconds REAL,
                    peak_memory_mb REAL,
                    gpu_time_seconds REAL,
                    gpu_memory_mb REAL,
                    measurement_method TEXT,
                    hardware_identifier TEXT,
                    software_environment_json TEXT,
                    FOREIGN KEY (experiment_id) REFERENCES experiments(experiment_id)
                )
            """)

            # 9. Experiment Failures
            cur.execute("""
                CREATE TABLE IF NOT EXISTS experiment_failures (
                    failure_id TEXT PRIMARY KEY,
                    experiment_id TEXT,
                    category TEXT,
                    stage TEXT,
                    message TEXT,
                    exception_type TEXT,
                    recoverable INTEGER,
                    timestamp TEXT,
                    FOREIGN KEY (experiment_id) REFERENCES experiments(experiment_id)
                )
            """)

            # 10. Experiment Evidence
            cur.execute("""
                CREATE TABLE IF NOT EXISTS experiment_evidence (
                    evidence_id TEXT PRIMARY KEY,
                    experiment_id TEXT,
                    claim_type TEXT,
                    metric_name TEXT,
                    observed_value TEXT,
                    source_type TEXT,
                    experiment_run_id TEXT,
                    fold_id INTEGER,
                    method TEXT,
                    created_at TEXT,
                    FOREIGN KEY (experiment_id) REFERENCES experiments(experiment_id)
                )
            """)

            # 11. Experiment Provenance
            cur.execute("""
                CREATE TABLE IF NOT EXISTS experiment_provenance (
                    provenance_id TEXT PRIMARY KEY,
                    experiment_id TEXT,
                    source_artifact_id TEXT,
                    relation_type TEXT,
                    FOREIGN KEY (experiment_id) REFERENCES experiments(experiment_id)
                )
            """)

            # 12. Experiment Snapshots
            cur.execute("""
                CREATE TABLE IF NOT EXISTS experiment_snapshots (
                    snapshot_id TEXT PRIMARY KEY,
                    experiment_id TEXT,
                    dataset_version TEXT,
                    dataset_hash TEXT,
                    algorithm_version TEXT,
                    implementation_version TEXT,
                    protocol_version TEXT,
                    protocol_hash TEXT,
                    software_environment_json TEXT,
                    random_seed INTEGER,
                    feature_schema_hash TEXT,
                    preprocessing_config_hash TEXT,
                    experiment_config_hash TEXT,
                    snapshot_sha256 TEXT,
                    created_at TEXT,
                    FOREIGN KEY (experiment_id) REFERENCES experiments(experiment_id)
                )
            """)

            # 13. Experiment Comparisons
            cur.execute("""
                CREATE TABLE IF NOT EXISTS experiment_comparisons (
                    comparison_id TEXT PRIMARY KEY,
                    algorithm_a TEXT,
                    algorithm_b TEXT,
                    metric_name TEXT,
                    test_name TEXT,
                    statistic REAL,
                    p_value REAL,
                    effect_estimate REAL,
                    ci_lower REAL,
                    ci_upper REAL,
                    is_statistically_significant INTEGER,
                    assumptions_met INTEGER,
                    warnings_json TEXT
                )
            """)

            # 14. Experiment Environment
            cur.execute("""
                CREATE TABLE IF NOT EXISTS experiment_environment (
                    env_id TEXT PRIMARY KEY,
                    experiment_id TEXT,
                    python_version TEXT,
                    os_name TEXT,
                    processor TEXT,
                    packages_json TEXT,
                    FOREIGN KEY (experiment_id) REFERENCES experiments(experiment_id)
                )
            """)

            # 15. Experiment Baselines
            cur.execute("""
                CREATE TABLE IF NOT EXISTS experiment_baselines (
                    baseline_id TEXT PRIMARY KEY,
                    task_type TEXT,
                    baseline_algorithm TEXT,
                    metric_baseline_json TEXT
                )
            """)
            conn.commit()

    def save_protocol(self, protocol: ExperimentProtocol) -> None:
        """Saves an ExperimentProtocol."""
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("""
                INSERT OR REPLACE INTO experiment_protocols (
                    protocol_id, protocol_version, dataset_id, dataset_version,
                    bundle_id, target_definition, task_type, feature_selection_policy,
                    split_config_json, preprocessing_config_json, target_metrics_json,
                    schema_snapshot_json, protocol_hash, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                protocol.protocol_id,
                protocol.protocol_version,
                protocol.dataset_id,
                protocol.dataset_version,
                protocol.bundle_id,
                protocol.target_definition,
                protocol.task_type.value,
                protocol.feature_selection_policy,
                json.dumps(protocol.split_config.to_dict()),
                json.dumps(protocol.preprocessing_config.to_dict()),
                json.dumps(protocol.target_metrics),
                json.dumps(protocol.schema_snapshot),
                protocol.get_hash(),
                protocol.created_at,
            ))
            conn.commit()

    def get_protocol(self, protocol_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves an ExperimentProtocol by ID."""
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT * FROM experiment_protocols WHERE protocol_id = ?", (protocol_id,))
            row = cur.fetchone()
            if not row:
                return None
            res = dict(row)
            res["split_config"] = json.loads(res.pop("split_config_json"))
            res["preprocessing_config"] = json.loads(res.pop("preprocessing_config_json"))
            res["target_metrics"] = json.loads(res.pop("target_metrics_json"))
            res["schema_snapshot"] = json.loads(res.pop("schema_snapshot_json"))
            return res

    def save_experiment(
        self,
        record: AlgorithmExperimentRecord,
        snapshot: Optional[ExperimentSnapshot] = None,
        evidence: Optional[List[ExperimentEvidence]] = None,
    ) -> None:
        """Persists a complete experiment record along with its snapshot, folds, metrics, and evidence."""
        with self._get_connection() as conn:
            cur = conn.cursor()

            # Main experiment row
            cur.execute("""
                INSERT OR REPLACE INTO experiments (
                    experiment_id, problem_id, dataset_id, bundle_id, algorithm_id,
                    algorithm_version, implementation_id, phase_26_analysis_id,
                    phase_27_decision_id, experiment_protocol_id, task_type, paradigm,
                    modality, split_strategy, validation_strategy, preprocessing_protocol_json,
                    random_seed, fold_count, repeat_count, computational_measurements_json,
                    warnings_json, limitations_json, evidence_ids_json, provenance_ids_json,
                    created_at, completed_at, experiment_status, snapshot_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                record.experiment_id,
                record.problem_id,
                record.dataset_id,
                record.bundle_id,
                record.algorithm_id,
                record.algorithm_version,
                record.implementation_id,
                record.phase_26_analysis_id,
                record.phase_27_decision_id,
                record.experiment_protocol_id,
                record.task_type.value,
                record.paradigm,
                record.modality,
                record.split_strategy.value,
                record.validation_strategy,
                json.dumps(record.preprocessing_protocol),
                record.random_seed,
                record.fold_count,
                record.repeat_count,
                json.dumps(record.computational_measurements),
                json.dumps(record.warnings),
                json.dumps(record.limitations),
                json.dumps(record.evidence_ids),
                json.dumps(record.provenance_ids),
                record.created_at,
                record.completed_at,
                record.experiment_status.value,
                record.snapshot_id,
            ))

            # Folds
            for fold in record.fold_results:
                cur.execute("""
                    INSERT OR REPLACE INTO experiment_folds (
                        fold_id, experiment_id, train_size, validation_size, test_size,
                        metrics_json, fit_time_seconds, predict_time_seconds, peak_memory_mb, random_seed
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    fold["fold_id"],
                    record.experiment_id,
                    fold["train_size"],
                    fold["validation_size"],
                    fold.get("test_size", 0),
                    json.dumps(fold.get("metrics", {})),
                    fold.get("fit_time_seconds", 0.0),
                    fold.get("predict_time_seconds", 0.0),
                    fold.get("peak_memory_mb"),
                    fold.get("random_seed", 42),
                ))

            # Metric Results
            for m_id, stats in record.metric_results.items():
                cur.execute("""
                    INSERT OR REPLACE INTO experiment_metric_results (
                        experiment_id, metric_id, mean_value, std_value, median_value,
                        min_value, max_value, iqr_value
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    record.experiment_id,
                    m_id,
                    stats.get("mean", 0.0),
                    stats.get("std", 0.0),
                    stats.get("median", 0.0),
                    stats.get("min", 0.0),
                    stats.get("max", 0.0),
                    stats.get("iqr", 0.0),
                ))

            # Failures
            for fail in record.failure_events:
                cur.execute("""
                    INSERT OR REPLACE INTO experiment_failures (
                        failure_id, experiment_id, category, stage, message, exception_type, recoverable, timestamp
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    fail.get("failure_id", "FAIL-0"),
                    record.experiment_id,
                    fail.get("category", "UNKNOWN_ERROR"),
                    fail.get("stage", "UNKNOWN"),
                    fail.get("message", ""),
                    fail.get("exception_type", "Exception"),
                    1 if fail.get("recoverable") else 0,
                    fail.get("timestamp", record.created_at),
                ))

            # Snapshot
            if snapshot:
                cur.execute("""
                    INSERT OR REPLACE INTO experiment_snapshots (
                        snapshot_id, experiment_id, dataset_version, dataset_hash,
                        algorithm_version, implementation_version, protocol_version,
                        protocol_hash, software_environment_json, random_seed,
                        feature_schema_hash, preprocessing_config_hash, experiment_config_hash,
                        snapshot_sha256, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    snapshot.snapshot_id,
                    snapshot.experiment_id,
                    snapshot.dataset_version,
                    snapshot.dataset_hash,
                    snapshot.algorithm_version,
                    snapshot.implementation_version,
                    snapshot.protocol_version,
                    snapshot.protocol_hash,
                    json.dumps(snapshot.software_environment),
                    snapshot.random_seed,
                    snapshot.feature_schema_hash,
                    snapshot.preprocessing_config_hash,
                    snapshot.experiment_config_hash,
                    snapshot.snapshot_sha256,
                    snapshot.created_at,
                ))

            # Evidence
            if evidence:
                for ev in evidence:
                    cur.execute("""
                        INSERT OR REPLACE INTO experiment_evidence (
                            evidence_id, experiment_id, claim_type, metric_name,
                            observed_value, source_type, experiment_run_id, fold_id, method, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        ev.evidence_id,
                        ev.experiment_id,
                        ev.claim_type,
                        ev.metric_name,
                        str(ev.observed_value),
                        ev.source_type.value,
                        ev.experiment_run_id,
                        ev.fold_id,
                        ev.method,
                        ev.created_at,
                    ))

            conn.commit()

    def get_experiment(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves an experiment by ID."""
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT * FROM experiments WHERE experiment_id = ?", (experiment_id,))
            row = cur.fetchone()
            if not row:
                return None
            res = dict(row)
            res["preprocessing_protocol"] = json.loads(res.pop("preprocessing_protocol_json"))
            res["computational_measurements"] = json.loads(res.pop("computational_measurements_json"))
            res["warnings"] = json.loads(res.pop("warnings_json"))
            res["limitations"] = json.loads(res.pop("limitations_json"))
            res["evidence_ids"] = json.loads(res.pop("evidence_ids_json"))
            res["provenance_ids"] = json.loads(res.pop("provenance_ids_json"))

            # Attach folds
            cur.execute("SELECT * FROM experiment_folds WHERE experiment_id = ? ORDER BY fold_id", (experiment_id,))
            fold_rows = cur.fetchall()
            folds = []
            for f in fold_rows:
                fd = dict(f)
                fd["metrics"] = json.loads(fd.pop("metrics_json"))
                folds.append(fd)
            res["fold_results"] = folds

            # Attach metric results
            cur.execute("SELECT * FROM experiment_metric_results WHERE experiment_id = ?", (experiment_id,))
            m_rows = cur.fetchall()
            metrics_dict = {}
            for m in m_rows:
                md = dict(m)
                m_id = md.pop("metric_id")
                md.pop("experiment_id", None)
                metrics_dict[m_id] = {
                    "mean": md["mean_value"],
                    "std": md["std_value"],
                    "median": md["median_value"],
                    "min": md["min_value"],
                    "max": md["max_value"],
                    "iqr": md["iqr_value"],
                }
            res["metric_results"] = metrics_dict

            # Attach failures
            cur.execute("SELECT * FROM experiment_failures WHERE experiment_id = ?", (experiment_id,))
            fail_rows = cur.fetchall()
            res["failure_events"] = [dict(fr) for fr in fail_rows]

            return res

    def list_experiments(self) -> List[Dict[str, Any]]:
        """Lists all registered experiments."""
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT * FROM experiments ORDER BY created_at DESC")
            rows = cur.fetchall()
            results = []
            for row in rows:
                item = dict(row)
                item.pop("preprocessing_protocol_json", None)
                item.pop("computational_measurements_json", None)
                item.pop("warnings_json", None)
                item.pop("limitations_json", None)
                item.pop("evidence_ids_json", None)
                item.pop("provenance_ids_json", None)
                results.append(item)
            return results

    def get_folds(self, experiment_id: str) -> List[Dict[str, Any]]:
        """Retrieves folds for an experiment."""
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT * FROM experiment_folds WHERE experiment_id = ? ORDER BY fold_id", (experiment_id,))
            rows = cur.fetchall()
            folds = []
            for r in rows:
                fd = dict(r)
                fd["metrics"] = json.loads(fd.pop("metrics_json"))
                folds.append(fd)
            return folds

    def get_metrics(self, experiment_id: str) -> Dict[str, Any]:
        """Retrieves metric results for an experiment."""
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT * FROM experiment_metric_results WHERE experiment_id = ?", (experiment_id,))
            rows = cur.fetchall()
            res = {}
            for r in rows:
                rd = dict(r)
                m_id = rd.pop("metric_id")
                res[m_id] = rd
            return res

    def get_resources(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves resource measurements for an experiment."""
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT * FROM experiment_resources WHERE experiment_id = ?", (experiment_id,))
            row = cur.fetchone()
            if not row:
                return None
            res = dict(row)
            res["software_environment"] = json.loads(res.pop("software_environment_json"))
            return res

    def get_failures(self, experiment_id: str) -> List[Dict[str, Any]]:
        """Retrieves failures for an experiment."""
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT * FROM experiment_failures WHERE experiment_id = ?", (experiment_id,))
            return [dict(r) for r in cur.fetchall()]

    def get_evidence(self, experiment_id: str) -> List[Dict[str, Any]]:
        """Retrieves evidence items for an experiment."""
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT * FROM experiment_evidence WHERE experiment_id = ?", (experiment_id,))
            return [dict(r) for r in cur.fetchall()]

    def get_snapshot(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves the reproducibility snapshot for an experiment."""
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT * FROM experiment_snapshots WHERE experiment_id = ?", (experiment_id,))
            row = cur.fetchone()
            if not row:
                return None
            res = dict(row)
            res["software_environment"] = json.loads(res.pop("software_environment_json"))
            return res

    def save_comparison(self, comp: StatisticalComparisonResult) -> None:
        """Saves a paired statistical comparison."""
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("""
                INSERT OR REPLACE INTO experiment_comparisons (
                    comparison_id, algorithm_a, algorithm_b, metric_name, test_name,
                    statistic, p_value, effect_estimate, ci_lower, ci_upper,
                    is_statistically_significant, assumptions_met, warnings_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                comp.comparison_id,
                comp.algorithm_a,
                comp.algorithm_b,
                comp.metric_name,
                comp.test_name.value,
                comp.statistic,
                comp.p_value,
                comp.effect_estimate,
                comp.ci_lower,
                comp.ci_upper,
                1 if comp.is_statistically_significant else 0,
                1 if comp.assumptions_met else 0,
                json.dumps(comp.warnings),
            ))
            conn.commit()
