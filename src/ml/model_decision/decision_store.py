"""
Phase 29: Decision Store - SQLite Relational Persistence.

Implements persistent relational storage across 18 dedicated tables for Phase 29:
1. decision_analyses
2. decision_analysis_inputs
3. decision_eligibility
4. experiment_comparability
5. performance_summaries
6. metric_comparisons
7. uncertainty_summaries
8. resource_summaries
9. failure_summaries
10. robustness_summaries
11. criterion_evaluations
12. decision_tradeoffs
13. pareto_analyses
14. decision_conflicts
15. decision_unresolved_questions
16. decision_evidence_links
17. decision_provenance_links
18. decision_snapshots
"""

import sqlite3
import json
import os
from typing import Dict, Any, List, Optional

from src.ml.model_decision.decision_schemas import (
    EmpiricalDecisionAnalysisRecord,
    DecisionAnalysisSnapshot,
    DecisionEligibilityAssessment,
    ExperimentComparabilityRecord,
    PerformanceSummaryItem,
    UncertaintySummaryItem,
    ResourceSummaryItem,
    FailureSummaryItem,
    RobustnessSummaryItem,
    EmpiricalCriterionEvaluation,
    DecisionTradeoffItem,
    ParetoAnalysisRecord,
    DecisionConflictItem,
    DecisionEvidenceLink,
    DecisionProvenanceLink,
)


class DecisionStore:
    """
    SQLite database store for Phase 29 empirical decision analyses.
    """

    def __init__(self, db_path: str = "data/model_decisions.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_db(self):
        with self._get_connection() as conn:
            # 1. decision_analyses
            conn.execute("""
                CREATE TABLE IF NOT EXISTS decision_analyses (
                    analysis_id TEXT PRIMARY KEY,
                    problem_id TEXT NOT NULL,
                    dataset_id TEXT NOT NULL,
                    dataset_version TEXT NOT NULL,
                    bundle_id TEXT,
                    decision_profile_id TEXT,
                    analysis_status TEXT NOT NULL,
                    candidate_algorithms_json TEXT NOT NULL,
                    comparison_metrics_json TEXT NOT NULL,
                    decision_snapshot_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
            """)

            # 2. decision_analysis_inputs
            conn.execute("""
                CREATE TABLE IF NOT EXISTS decision_analysis_inputs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    analysis_id TEXT NOT NULL,
                    experiment_id TEXT NOT NULL,
                    FOREIGN KEY (analysis_id) REFERENCES decision_analyses(analysis_id) ON DELETE CASCADE
                );
            """)

            # 3. decision_eligibility
            conn.execute("""
                CREATE TABLE IF NOT EXISTS decision_eligibility (
                    assessment_id TEXT PRIMARY KEY,
                    analysis_id TEXT NOT NULL,
                    experiment_id TEXT NOT NULL,
                    overall_status TEXT NOT NULL,
                    is_eligible INTEGER NOT NULL,
                    dimension_evaluations_json TEXT NOT NULL,
                    flagged_reasons_json TEXT NOT NULL,
                    leakage_flagged INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (analysis_id) REFERENCES decision_analyses(analysis_id) ON DELETE CASCADE
                );
            """)

            # 4. experiment_comparability
            conn.execute("""
                CREATE TABLE IF NOT EXISTS experiment_comparability (
                    comparability_id TEXT PRIMARY KEY,
                    analysis_id TEXT NOT NULL,
                    experiment_id_a TEXT NOT NULL,
                    experiment_id_b TEXT NOT NULL,
                    status TEXT NOT NULL,
                    dimension_compatibility_json TEXT NOT NULL,
                    incompatibility_reasons_json TEXT NOT NULL,
                    notes TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (analysis_id) REFERENCES decision_analyses(analysis_id) ON DELETE CASCADE
                );
            """)

            # 5. performance_summaries
            conn.execute("""
                CREATE TABLE IF NOT EXISTS performance_summaries (
                    summary_id TEXT PRIMARY KEY,
                    analysis_id TEXT NOT NULL,
                    algorithm_id TEXT NOT NULL,
                    metric_name TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    mean_value REAL,
                    median_value REAL,
                    std_value REAL,
                    variance_value REAL,
                    min_value REAL,
                    max_value REAL,
                    fold_dispersion REAL,
                    n_folds INTEGER NOT NULL,
                    n_runs INTEGER NOT NULL,
                    source_experiment_ids_json TEXT NOT NULL,
                    is_unknown INTEGER NOT NULL,
                    FOREIGN KEY (analysis_id) REFERENCES decision_analyses(analysis_id) ON DELETE CASCADE
                );
            """)

            # 6. metric_comparisons
            conn.execute("""
                CREATE TABLE IF NOT EXISTS metric_comparisons (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    analysis_id TEXT NOT NULL,
                    metric_name TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    FOREIGN KEY (analysis_id) REFERENCES decision_analyses(analysis_id) ON DELETE CASCADE
                );
            """)

            # 7. uncertainty_summaries
            conn.execute("""
                CREATE TABLE IF NOT EXISTS uncertainty_summaries (
                    uncertainty_id TEXT PRIMARY KEY,
                    analysis_id TEXT NOT NULL,
                    algorithm_id TEXT NOT NULL,
                    metric_name TEXT NOT NULL,
                    point_estimate REAL,
                    ci_lower REAL,
                    ci_upper REAL,
                    confidence_level REAL NOT NULL,
                    uncertainty_method TEXT NOT NULL,
                    is_unknown INTEGER NOT NULL,
                    source_experiment_ids_json TEXT NOT NULL,
                    FOREIGN KEY (analysis_id) REFERENCES decision_analyses(analysis_id) ON DELETE CASCADE
                );
            """)

            # 8. resource_summaries
            conn.execute("""
                CREATE TABLE IF NOT EXISTS resource_summaries (
                    resource_summary_id TEXT PRIMARY KEY,
                    analysis_id TEXT NOT NULL,
                    algorithm_id TEXT NOT NULL,
                    dimension TEXT NOT NULL,
                    observed_value REAL,
                    unit TEXT NOT NULL,
                    is_unknown INTEGER NOT NULL,
                    source_experiment_ids_json TEXT NOT NULL,
                    FOREIGN KEY (analysis_id) REFERENCES decision_analyses(analysis_id) ON DELETE CASCADE
                );
            """)

            # 9. failure_summaries
            conn.execute("""
                CREATE TABLE IF NOT EXISTS failure_summaries (
                    failure_summary_id TEXT PRIMARY KEY,
                    analysis_id TEXT NOT NULL,
                    algorithm_id TEXT NOT NULL,
                    total_runs_attempted INTEGER NOT NULL,
                    failed_runs_count INTEGER NOT NULL,
                    invalid_runs_count INTEGER NOT NULL,
                    failure_rate REAL,
                    failure_categories_json TEXT NOT NULL,
                    has_failure_data INTEGER NOT NULL,
                    source_experiment_ids_json TEXT NOT NULL,
                    FOREIGN KEY (analysis_id) REFERENCES decision_analyses(analysis_id) ON DELETE CASCADE
                );
            """)

            # 10. robustness_summaries
            conn.execute("""
                CREATE TABLE IF NOT EXISTS robustness_summaries (
                    robustness_id TEXT PRIMARY KEY,
                    analysis_id TEXT NOT NULL,
                    algorithm_id TEXT NOT NULL,
                    dimension TEXT NOT NULL,
                    observed_stability_score REAL,
                    is_unknown INTEGER NOT NULL,
                    evidence_description TEXT NOT NULL,
                    source_experiment_ids_json TEXT NOT NULL,
                    FOREIGN KEY (analysis_id) REFERENCES decision_analyses(analysis_id) ON DELETE CASCADE
                );
            """)

            # 11. criterion_evaluations
            conn.execute("""
                CREATE TABLE IF NOT EXISTS criterion_evaluations (
                    evaluation_id TEXT PRIMARY KEY,
                    analysis_id TEXT NOT NULL,
                    criterion_id TEXT NOT NULL,
                    criterion_name TEXT NOT NULL,
                    algorithm_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    hard_constraint INTEGER NOT NULL,
                    required_value_json TEXT,
                    observed_value_json TEXT,
                    explanation TEXT NOT NULL,
                    evidence_links_json TEXT NOT NULL,
                    FOREIGN KEY (analysis_id) REFERENCES decision_analyses(analysis_id) ON DELETE CASCADE
                );
            """)

            # 12. decision_tradeoffs
            conn.execute("""
                CREATE TABLE IF NOT EXISTS decision_tradeoffs (
                    tradeoff_id TEXT PRIMARY KEY,
                    analysis_id TEXT NOT NULL,
                    algorithm_a TEXT NOT NULL,
                    algorithm_b TEXT NOT NULL,
                    status TEXT NOT NULL,
                    tradeoff_summary TEXT NOT NULL,
                    dimension_comparisons_json TEXT NOT NULL,
                    evidence_links_json TEXT NOT NULL,
                    FOREIGN KEY (analysis_id) REFERENCES decision_analyses(analysis_id) ON DELETE CASCADE
                );
            """)

            # 12b. decision_alternatives
            conn.execute("""
                CREATE TABLE IF NOT EXISTS decision_alternatives (
                    alternative_id TEXT PRIMARY KEY,
                    analysis_id TEXT NOT NULL,
                    algorithm_id TEXT NOT NULL,
                    empirical_strengths_json TEXT NOT NULL,
                    empirical_limitations_json TEXT NOT NULL,
                    evidence_gaps_json TEXT NOT NULL,
                    criteria_alignment_summary TEXT NOT NULL,
                    is_pareto_efficient INTEGER,
                    FOREIGN KEY (analysis_id) REFERENCES decision_analyses(analysis_id) ON DELETE CASCADE
                );
            """)

            # 13. pareto_analyses
            conn.execute("""
                CREATE TABLE IF NOT EXISTS pareto_analyses (
                    pareto_id TEXT PRIMARY KEY,
                    analysis_id TEXT NOT NULL,
                    dimensions_json TEXT NOT NULL,
                    pareto_efficient_json TEXT NOT NULL,
                    dominated_json TEXT NOT NULL,
                    unclassified_json TEXT NOT NULL,
                    classifications_json TEXT NOT NULL,
                    notes TEXT NOT NULL,
                    FOREIGN KEY (analysis_id) REFERENCES decision_analyses(analysis_id) ON DELETE CASCADE
                );
            """)

            # 14. decision_conflicts
            conn.execute("""
                CREATE TABLE IF NOT EXISTS decision_conflicts (
                    conflict_id TEXT PRIMARY KEY,
                    analysis_id TEXT NOT NULL,
                    algorithm_id TEXT NOT NULL,
                    conflict_type TEXT NOT NULL,
                    description TEXT NOT NULL,
                    experiment_ids_json TEXT NOT NULL,
                    suggested_investigation TEXT,
                    FOREIGN KEY (analysis_id) REFERENCES decision_analyses(analysis_id) ON DELETE CASCADE
                );
            """)

            # 15. decision_unresolved_questions
            conn.execute("""
                CREATE TABLE IF NOT EXISTS decision_unresolved_questions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    analysis_id TEXT NOT NULL,
                    question TEXT NOT NULL,
                    FOREIGN KEY (analysis_id) REFERENCES decision_analyses(analysis_id) ON DELETE CASCADE
                );
            """)

            # 16. decision_evidence_links
            conn.execute("""
                CREATE TABLE IF NOT EXISTS decision_evidence_links (
                    link_id TEXT PRIMARY KEY,
                    analysis_id TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    target_finding TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    FOREIGN KEY (analysis_id) REFERENCES decision_analyses(analysis_id) ON DELETE CASCADE
                );
            """)

            # 17. decision_provenance_links
            conn.execute("""
                CREATE TABLE IF NOT EXISTS decision_provenance_links (
                    provenance_id TEXT PRIMARY KEY,
                    analysis_id TEXT NOT NULL,
                    phase_25_snapshot_id TEXT,
                    phase_26_snapshot_id TEXT,
                    phase_27_snapshot_id TEXT,
                    phase_28_snapshot_ids_json TEXT NOT NULL,
                    dataset_version TEXT NOT NULL,
                    code_version TEXT NOT NULL,
                    environment_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (analysis_id) REFERENCES decision_analyses(analysis_id) ON DELETE CASCADE
                );
            """)

            # 18. decision_snapshots
            conn.execute("""
                CREATE TABLE IF NOT EXISTS decision_snapshots (
                    snapshot_id TEXT PRIMARY KEY,
                    analysis_id TEXT NOT NULL,
                    snapshot_sha256 TEXT NOT NULL,
                    dataset_version TEXT NOT NULL,
                    decision_profile_id TEXT,
                    experiment_ids_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
            """)

    def save_analysis(self, record: EmpiricalDecisionAnalysisRecord, snapshot: Optional[DecisionAnalysisSnapshot] = None):
        """Saves a complete EmpiricalDecisionAnalysisRecord across all relational tables."""
        with self._get_connection() as conn:
            # 1. Main record
            conn.execute("""
                INSERT OR REPLACE INTO decision_analyses (
                    analysis_id, problem_id, dataset_id, dataset_version, bundle_id,
                    decision_profile_id, analysis_status, candidate_algorithms_json,
                    comparison_metrics_json, decision_snapshot_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                record.analysis_id, record.problem_id, record.dataset_id, record.dataset_version,
                record.bundle_id, record.decision_profile_id, record.analysis_status.value,
                json.dumps(record.candidate_algorithms), json.dumps(record.comparison_metrics),
                record.decision_snapshot_id, record.created_at, record.updated_at
            ))

            # 2. Inputs
            conn.execute("DELETE FROM decision_analysis_inputs WHERE analysis_id = ?", (record.analysis_id,))
            for exp_id in record.experiment_ids:
                conn.execute(
                    "INSERT INTO decision_analysis_inputs (analysis_id, experiment_id) VALUES (?, ?)",
                    (record.analysis_id, exp_id)
                )

            # 3. Eligibility
            conn.execute("DELETE FROM decision_eligibility WHERE analysis_id = ?", (record.analysis_id,))
            for exp_id, el in record.eligibility_assessments.items():
                conn.execute("""
                    INSERT INTO decision_eligibility (
                        assessment_id, analysis_id, experiment_id, overall_status, is_eligible,
                        dimension_evaluations_json, flagged_reasons_json, leakage_flagged, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    el.assessment_id, record.analysis_id, el.experiment_id, el.overall_status.value,
                    1 if el.is_eligible else 0,
                    json.dumps({k.value: v.value for k, v in el.dimension_evaluations.items()}),
                    json.dumps(el.flagged_reasons), 1 if el.leakage_flagged else 0, el.created_at
                ))

            # 4. Comparability
            conn.execute("DELETE FROM experiment_comparability WHERE analysis_id = ?", (record.analysis_id,))
            for comp in record.comparability_records:
                conn.execute("""
                    INSERT INTO experiment_comparability (
                        comparability_id, analysis_id, experiment_id_a, experiment_id_b,
                        status, dimension_compatibility_json, incompatibility_reasons_json, notes, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    comp.comparability_id, record.analysis_id, comp.experiment_id_a, comp.experiment_id_b,
                    comp.status.value, json.dumps({k.value: v for k, v in comp.dimension_compatibility.items()}),
                    json.dumps(comp.incompatibility_reasons), comp.notes, comp.created_at
                ))

            # 5. Performance Summaries
            conn.execute("DELETE FROM performance_summaries WHERE analysis_id = ?", (record.analysis_id,))
            for perf in record.performance_summaries:
                conn.execute("""
                    INSERT INTO performance_summaries (
                        summary_id, analysis_id, algorithm_id, metric_name, direction,
                        mean_value, median_value, std_value, variance_value, min_value, max_value,
                        fold_dispersion, n_folds, n_runs, source_experiment_ids_json, is_unknown
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    perf.summary_id, record.analysis_id, perf.algorithm_id, perf.metric_name,
                    perf.direction.value, perf.mean_value, perf.median_value, perf.std_value,
                    perf.variance_value, perf.min_value, perf.max_value, perf.fold_dispersion,
                    perf.n_folds, perf.n_runs, json.dumps(perf.source_experiment_ids),
                    1 if perf.is_unknown else 0
                ))

            # 7. Uncertainty Summaries
            conn.execute("DELETE FROM uncertainty_summaries WHERE analysis_id = ?", (record.analysis_id,))
            for unc in record.uncertainty_summaries:
                conn.execute("""
                    INSERT INTO uncertainty_summaries (
                        uncertainty_id, analysis_id, algorithm_id, metric_name, point_estimate,
                        ci_lower, ci_upper, confidence_level, uncertainty_method, is_unknown, source_experiment_ids_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    unc.uncertainty_id, record.analysis_id, unc.algorithm_id, unc.metric_name,
                    unc.point_estimate, unc.confidence_interval_lower, unc.confidence_interval_upper,
                    unc.confidence_level, unc.uncertainty_method, 1 if unc.is_unknown else 0,
                    json.dumps(unc.source_experiment_ids)
                ))

            # 8. Resource Summaries
            conn.execute("DELETE FROM resource_summaries WHERE analysis_id = ?", (record.analysis_id,))
            for res in record.resource_summaries:
                conn.execute("""
                    INSERT INTO resource_summaries (
                        resource_summary_id, analysis_id, algorithm_id, dimension, observed_value,
                        unit, is_unknown, source_experiment_ids_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    res.resource_summary_id, record.analysis_id, res.algorithm_id, res.dimension.value,
                    res.observed_value, res.unit, 1 if res.is_unknown else 0,
                    json.dumps(res.source_experiment_ids)
                ))

            # 9. Failure Summaries
            conn.execute("DELETE FROM failure_summaries WHERE analysis_id = ?", (record.analysis_id,))
            for fail in record.failure_summaries:
                conn.execute("""
                    INSERT INTO failure_summaries (
                        failure_summary_id, analysis_id, algorithm_id, total_runs_attempted,
                        failed_runs_count, invalid_runs_count, failure_rate, failure_categories_json,
                        has_failure_data, source_experiment_ids_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    fail.failure_summary_id, record.analysis_id, fail.algorithm_id, fail.total_runs_attempted,
                    fail.failed_runs_count, fail.invalid_runs_count, fail.failure_rate,
                    json.dumps(fail.failure_categories_observed), 1 if fail.has_failure_data else 0,
                    json.dumps(fail.source_experiment_ids)
                ))

            # 10. Robustness Summaries
            conn.execute("DELETE FROM robustness_summaries WHERE analysis_id = ?", (record.analysis_id,))
            for rob in record.robustness_summaries:
                conn.execute("""
                    INSERT INTO robustness_summaries (
                        robustness_id, analysis_id, algorithm_id, dimension, observed_stability_score,
                        is_unknown, evidence_description, source_experiment_ids_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    rob.robustness_id, record.analysis_id, rob.algorithm_id, rob.dimension.value,
                    rob.observed_stability_score, 1 if rob.is_unknown else 0,
                    rob.evidence_description, json.dumps(rob.source_experiment_ids)
                ))

            # 11. Criterion Evaluations
            conn.execute("DELETE FROM criterion_evaluations WHERE analysis_id = ?", (record.analysis_id,))
            for ceval in record.criterion_evaluations:
                conn.execute("""
                    INSERT INTO criterion_evaluations (
                        evaluation_id, analysis_id, criterion_id, criterion_name, algorithm_id,
                        status, hard_constraint, required_value_json, observed_value_json,
                        explanation, evidence_links_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    ceval.evaluation_id, record.analysis_id, ceval.criterion_id, ceval.criterion_name,
                    ceval.algorithm_id, ceval.status.value, 1 if ceval.hard_constraint else 0,
                    json.dumps(ceval.required_value), json.dumps(ceval.observed_value),
                    ceval.explanation, json.dumps(ceval.evidence_links)
                ))

            # 12. Decision Tradeoffs
            conn.execute("DELETE FROM decision_tradeoffs WHERE analysis_id = ?", (record.analysis_id,))
            for trade in record.tradeoffs:
                conn.execute("""
                    INSERT INTO decision_tradeoffs (
                        tradeoff_id, analysis_id, algorithm_a, algorithm_b, status,
                        tradeoff_summary, dimension_comparisons_json, evidence_links_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    trade.tradeoff_id, record.analysis_id, trade.algorithm_a, trade.algorithm_b,
                    trade.status.value, trade.tradeoff_summary, json.dumps(trade.dimension_comparisons),
                    json.dumps(trade.evidence_links)
                ))

            # 12b. Decision Alternatives
            conn.execute("DELETE FROM decision_alternatives WHERE analysis_id = ?", (record.analysis_id,))
            for alt in record.decision_alternatives:
                conn.execute("""
                    INSERT INTO decision_alternatives (
                        alternative_id, analysis_id, algorithm_id, empirical_strengths_json,
                        empirical_limitations_json, evidence_gaps_json, criteria_alignment_summary, is_pareto_efficient
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    alt.alternative_id, record.analysis_id, alt.algorithm_id,
                    json.dumps(alt.empirical_strengths), json.dumps(alt.empirical_limitations),
                    json.dumps(alt.evidence_gaps), alt.criteria_alignment_summary,
                    None if alt.is_pareto_efficient is None else (1 if alt.is_pareto_efficient else 0)
                ))

            # 13. Pareto Analyses
            if record.pareto_analysis:
                p = record.pareto_analysis
                conn.execute("DELETE FROM pareto_analyses WHERE analysis_id = ?", (record.analysis_id,))
                conn.execute("""
                    INSERT INTO pareto_analyses (
                        pareto_id, analysis_id, dimensions_json, pareto_efficient_json,
                        dominated_json, unclassified_json, classifications_json, notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    p.pareto_id, record.analysis_id, json.dumps(p.dimensions_evaluated),
                    json.dumps(p.pareto_efficient_algorithms), json.dumps(p.dominated_algorithms),
                    json.dumps(p.unclassified_algorithms),
                    json.dumps({k: v.value for k, v in p.classification_by_algorithm.items()}),
                    p.notes
                ))

            # 14. Decision Conflicts
            conn.execute("DELETE FROM decision_conflicts WHERE analysis_id = ?", (record.analysis_id,))
            for conf in record.conflicts:
                conn.execute("""
                    INSERT INTO decision_conflicts (
                        conflict_id, analysis_id, algorithm_id, conflict_type,
                        description, experiment_ids_json, suggested_investigation
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    conf.conflict_id, record.analysis_id, conf.algorithm_id, conf.conflict_type,
                    conf.description, json.dumps(conf.experiment_ids_involved), conf.suggested_investigation
                ))

            # 15. Unresolved Questions
            conn.execute("DELETE FROM decision_unresolved_questions WHERE analysis_id = ?", (record.analysis_id,))
            for q in record.unresolved_questions:
                conn.execute(
                    "INSERT INTO decision_unresolved_questions (analysis_id, question) VALUES (?, ?)",
                    (record.analysis_id, q)
                )

            # 16. Evidence Links
            conn.execute("DELETE FROM decision_evidence_links WHERE analysis_id = ?", (record.analysis_id,))
            for el in record.evidence_links:
                conn.execute("""
                    INSERT INTO decision_evidence_links (
                        link_id, analysis_id, source_type, source_id, target_finding, timestamp
                    ) VALUES (?, ?, ?, ?, ?, ?)
                """, (
                    el.link_id, record.analysis_id, el.source_type.value, el.source_id,
                    el.target_finding, el.timestamp
                ))

            # 17. Provenance Links
            conn.execute("DELETE FROM decision_provenance_links WHERE analysis_id = ?", (record.analysis_id,))
            for prov in record.provenance_links:
                conn.execute("""
                    INSERT INTO decision_provenance_links (
                        provenance_id, analysis_id, phase_25_snapshot_id, phase_26_snapshot_id,
                        phase_27_snapshot_id, phase_28_snapshot_ids_json, dataset_version,
                        code_version, environment_hash, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    prov.provenance_id, record.analysis_id, prov.phase_25_snapshot_id,
                    prov.phase_26_snapshot_id, prov.phase_27_snapshot_id,
                    json.dumps(prov.phase_28_snapshot_ids), prov.dataset_version,
                    prov.code_version, prov.environment_hash, prov.created_at
                ))

            # 18. Snapshot
            if snapshot:
                conn.execute("""
                    INSERT OR REPLACE INTO decision_snapshots (
                        snapshot_id, analysis_id, snapshot_sha256, dataset_version,
                        decision_profile_id, experiment_ids_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    snapshot.snapshot_id, snapshot.analysis_id, snapshot.snapshot_sha256,
                    snapshot.dataset_version, snapshot.decision_profile_id,
                    json.dumps(snapshot.experiment_ids), snapshot.created_at
                ))

    def list_analyses(self) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            rows = conn.execute("SELECT * FROM decision_analyses ORDER BY created_at DESC").fetchall()
            return [
                {
                    "analysis_id": r["analysis_id"],
                    "problem_id": r["problem_id"],
                    "dataset_id": r["dataset_id"],
                    "dataset_version": r["dataset_version"],
                    "bundle_id": r["bundle_id"],
                    "decision_profile_id": r["decision_profile_id"],
                    "analysis_status": r["analysis_status"],
                    "candidate_algorithms": json.loads(r["candidate_algorithms_json"]),
                    "comparison_metrics": json.loads(r["comparison_metrics_json"]),
                    "decision_snapshot_id": r["decision_snapshot_id"],
                    "created_at": r["created_at"],
                    "updated_at": r["updated_at"]
                }
                for r in rows
            ]

    def get_analysis(self, analysis_id: str) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            r = conn.execute("SELECT * FROM decision_analyses WHERE analysis_id = ?", (analysis_id,)).fetchone()
            if not r:
                return None

            # Gather sub-records
            inputs = [
                row["experiment_id"]
                for row in conn.execute("SELECT experiment_id FROM decision_analysis_inputs WHERE analysis_id = ?", (analysis_id,)).fetchall()
            ]

            eligibility = [
                dict(row) for row in conn.execute("SELECT * FROM decision_eligibility WHERE analysis_id = ?", (analysis_id,)).fetchall()
            ]

            comparability = [
                dict(row) for row in conn.execute("SELECT * FROM experiment_comparability WHERE analysis_id = ?", (analysis_id,)).fetchall()
            ]

            perf = [
                dict(row) for row in conn.execute("SELECT * FROM performance_summaries WHERE analysis_id = ?", (analysis_id,)).fetchall()
            ]

            unc = [
                dict(row) for row in conn.execute("SELECT * FROM uncertainty_summaries WHERE analysis_id = ?", (analysis_id,)).fetchall()
            ]

            res = [
                dict(row) for row in conn.execute("SELECT * FROM resource_summaries WHERE analysis_id = ?", (analysis_id,)).fetchall()
            ]

            fail = [
                dict(row) for row in conn.execute("SELECT * FROM failure_summaries WHERE analysis_id = ?", (analysis_id,)).fetchall()
            ]

            rob = [
                dict(row) for row in conn.execute("SELECT * FROM robustness_summaries WHERE analysis_id = ?", (analysis_id,)).fetchall()
            ]

            crit = [
                dict(row) for row in conn.execute("SELECT * FROM criterion_evaluations WHERE analysis_id = ?", (analysis_id,)).fetchall()
            ]

            trade = [
                dict(row) for row in conn.execute("SELECT * FROM decision_tradeoffs WHERE analysis_id = ?", (analysis_id,)).fetchall()
            ]

            alts = [
                {
                    "alternative_id": row["alternative_id"],
                    "algorithm_id": row["algorithm_id"],
                    "empirical_strengths": json.loads(row["empirical_strengths_json"]),
                    "empirical_limitations": json.loads(row["empirical_limitations_json"]),
                    "evidence_gaps": json.loads(row["evidence_gaps_json"]),
                    "criteria_alignment_summary": row["criteria_alignment_summary"],
                    "is_pareto_efficient": None if row["is_pareto_efficient"] is None else bool(row["is_pareto_efficient"]),
                }
                for row in conn.execute("SELECT * FROM decision_alternatives WHERE analysis_id = ?", (analysis_id,)).fetchall()
            ]

            pareto = conn.execute("SELECT * FROM pareto_analyses WHERE analysis_id = ?", (analysis_id,)).fetchone()
            pareto_dict = dict(pareto) if pareto else None

            conflicts = [
                dict(row) for row in conn.execute("SELECT * FROM decision_conflicts WHERE analysis_id = ?", (analysis_id,)).fetchall()
            ]

            evidence = [
                dict(row) for row in conn.execute("SELECT * FROM decision_evidence_links WHERE analysis_id = ?", (analysis_id,)).fetchall()
            ]

            prov = conn.execute("SELECT * FROM decision_provenance_links WHERE analysis_id = ?", (analysis_id,)).fetchone()
            prov_dict = dict(prov) if prov else None

            snap = conn.execute("SELECT * FROM decision_snapshots WHERE analysis_id = ?", (analysis_id,)).fetchone()
            snap_dict = dict(snap) if snap else None

            return {
                "analysis_id": r["analysis_id"],
                "problem_id": r["problem_id"],
                "dataset_id": r["dataset_id"],
                "dataset_version": r["dataset_version"],
                "bundle_id": r["bundle_id"],
                "decision_profile_id": r["decision_profile_id"],
                "analysis_status": r["analysis_status"],
                "candidate_algorithms": json.loads(r["candidate_algorithms_json"]),
                "comparison_metrics": json.loads(r["comparison_metrics_json"]),
                "experiment_ids": inputs,
                "eligibility_assessments": eligibility,
                "comparability_records": comparability,
                "performance_summaries": perf,
                "uncertainty_summaries": unc,
                "resource_summaries": res,
                "failure_summaries": fail,
                "robustness_summaries": rob,
                "criterion_evaluations": crit,
                "tradeoffs": trade,
                "decision_alternatives": alts,
                "pareto_analysis": pareto_dict,
                "conflicts": conflicts,
                "evidence_links": evidence,
                "provenance": prov_dict,
                "snapshot": snap_dict,
                "decision_snapshot_id": r["decision_snapshot_id"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"]
            }

    def get_snapshot(self, analysis_id: str) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            snap = conn.execute("SELECT * FROM decision_snapshots WHERE analysis_id = ?", (analysis_id,)).fetchone()
            if not snap:
                return None
            d = dict(snap)
            d["experiment_ids"] = json.loads(d["experiment_ids_json"])
            return d

    def get_eligibility(self, analysis_id: str) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            return [dict(row) for row in conn.execute("SELECT * FROM decision_eligibility WHERE analysis_id = ?", (analysis_id,)).fetchall()]

    def get_comparability(self, analysis_id: str) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            return [dict(row) for row in conn.execute("SELECT * FROM experiment_comparability WHERE analysis_id = ?", (analysis_id,)).fetchall()]

    def get_performance(self, analysis_id: str) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            return [dict(row) for row in conn.execute("SELECT * FROM performance_summaries WHERE analysis_id = ?", (analysis_id,)).fetchall()]

    def get_uncertainty(self, analysis_id: str) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            return [dict(row) for row in conn.execute("SELECT * FROM uncertainty_summaries WHERE analysis_id = ?", (analysis_id,)).fetchall()]

    def get_resources(self, analysis_id: str) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            return [dict(row) for row in conn.execute("SELECT * FROM resource_summaries WHERE analysis_id = ?", (analysis_id,)).fetchall()]

    def get_failures(self, analysis_id: str) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            return [dict(row) for row in conn.execute("SELECT * FROM failure_summaries WHERE analysis_id = ?", (analysis_id,)).fetchall()]

    def get_robustness(self, analysis_id: str) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            return [dict(row) for row in conn.execute("SELECT * FROM robustness_summaries WHERE analysis_id = ?", (analysis_id,)).fetchall()]

    def get_criteria(self, analysis_id: str) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            return [dict(row) for row in conn.execute("SELECT * FROM criterion_evaluations WHERE analysis_id = ?", (analysis_id,)).fetchall()]

    def get_tradeoffs(self, analysis_id: str) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            return [dict(row) for row in conn.execute("SELECT * FROM decision_tradeoffs WHERE analysis_id = ?", (analysis_id,)).fetchall()]

    def get_alternatives(self, analysis_id: str) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            return [
                {
                    "alternative_id": row["alternative_id"],
                    "algorithm_id": row["algorithm_id"],
                    "empirical_strengths": json.loads(row["empirical_strengths_json"]),
                    "empirical_limitations": json.loads(row["empirical_limitations_json"]),
                    "evidence_gaps": json.loads(row["evidence_gaps_json"]),
                    "criteria_alignment_summary": row["criteria_alignment_summary"],
                    "is_pareto_efficient": None if row["is_pareto_efficient"] is None else bool(row["is_pareto_efficient"]),
                }
                for row in conn.execute("SELECT * FROM decision_alternatives WHERE analysis_id = ?", (analysis_id,)).fetchall()
            ]

    def get_evidence(self, analysis_id: str) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            return [dict(row) for row in conn.execute("SELECT * FROM decision_evidence_links WHERE analysis_id = ?", (analysis_id,)).fetchall()]

    def clear(self):
        with self._get_connection() as conn:
            for tbl in [
                "decision_analysis_inputs", "decision_eligibility", "experiment_comparability",
                "performance_summaries", "metric_comparisons", "uncertainty_summaries",
                "resource_summaries", "failure_summaries", "robustness_summaries",
                "criterion_evaluations", "decision_tradeoffs", "decision_alternatives",
                "pareto_analyses", "decision_conflicts", "decision_unresolved_questions",
                "decision_evidence_links", "decision_provenance_links",
                "decision_snapshots", "decision_analyses"
            ]:
                conn.execute(f"DELETE FROM {tbl};")

