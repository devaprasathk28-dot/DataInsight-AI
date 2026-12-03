"""
Phase 27: Algorithm Decision & Suitability Persistence Store.
SQLite database storage for decision profiles, criteria, suitability evaluations,
trade-offs, conflicts, evidence links, snapshots, and unresolved questions.
Ensures relational cascade querying, indexation, and historical snapshot immutability.
"""

import sqlite3
import json
import os
from typing import Dict, Any, List, Optional
from src.ml.algorithm_decision.decision_schemas import (
    AlgorithmDecisionRecord,
    DecisionProfile,
    DecisionCriteriaProfile,
    DecisionCriterion,
    SuitabilityEvaluation,
    SuitabilityTradeoffRecord,
    SuitabilityConflictRecord,
    DecisionSupportSummary,
    DecisionEvidenceGraph,
)
from src.ml.algorithm_decision.decision_enums import (
    SuitabilityState,
    CriterionAlignmentState,
    CriterionPriority,
    CriterionDirection,
    CriterionCategory,
)
from src.ml.problem_dataset_algorithm.pda_enums import PDACompatibilityStatus, ConflictResolutionStatus

DEFAULT_DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
    "data",
    "algorithm_decision.db"
)


class DecisionStore:
    """SQLite-backed persistence layer for Phase 27 Decision Intelligence."""

    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_db(self):
        with self._get_connection() as conn:
            conn.executescript("""
            CREATE TABLE IF NOT EXISTS decision_profiles (
                decision_id TEXT PRIMARY KEY,
                problem_id TEXT NOT NULL,
                dataset_id TEXT NOT NULL,
                bundle_id TEXT,
                candidate_algorithms_json TEXT NOT NULL,
                criteria_profile_json TEXT NOT NULL,
                pda_analysis_ids_json TEXT NOT NULL,
                snapshot_ids_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS decision_criteria (
                criterion_id TEXT NOT NULL,
                decision_id TEXT NOT NULL,
                name TEXT NOT NULL,
                category TEXT NOT NULL,
                direction TEXT NOT NULL,
                priority TEXT NOT NULL,
                hard_constraint INTEGER NOT NULL,
                user_defined INTEGER NOT NULL,
                description TEXT NOT NULL,
                target_value TEXT,
                unit TEXT,
                source TEXT,
                PRIMARY KEY (criterion_id, decision_id),
                FOREIGN KEY (decision_id) REFERENCES decision_profiles (decision_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS suitability_evaluations (
                evaluation_id TEXT PRIMARY KEY,
                decision_id TEXT NOT NULL,
                analysis_id TEXT NOT NULL,
                algorithm_id TEXT NOT NULL,
                criterion_id TEXT NOT NULL,
                compatibility_state TEXT NOT NULL,
                criterion_alignment TEXT NOT NULL,
                hard_constraint INTEGER NOT NULL,
                priority TEXT NOT NULL,
                observed_value_json TEXT,
                required_value_json TEXT,
                evidence_ids_json TEXT NOT NULL,
                provenance_ids_json TEXT NOT NULL,
                explanation TEXT NOT NULL,
                limitations_json TEXT NOT NULL,
                unresolved_questions_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (decision_id) REFERENCES decision_profiles (decision_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS suitability_tradeoffs (
                tradeoff_id TEXT PRIMARY KEY,
                decision_id TEXT NOT NULL,
                criterion_a TEXT NOT NULL,
                criterion_b TEXT NOT NULL,
                algorithm_a TEXT NOT NULL,
                algorithm_b TEXT NOT NULL,
                alignment_a_crit_a TEXT NOT NULL,
                alignment_a_crit_b TEXT NOT NULL,
                alignment_b_crit_a TEXT NOT NULL,
                alignment_b_crit_b TEXT NOT NULL,
                evidence_ids_json TEXT NOT NULL,
                explanation TEXT NOT NULL,
                FOREIGN KEY (decision_id) REFERENCES decision_profiles (decision_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS suitability_conflicts (
                conflict_id TEXT PRIMARY KEY,
                decision_id TEXT NOT NULL,
                algorithm_id TEXT NOT NULL,
                criterion_id TEXT NOT NULL,
                conflicting_values_json TEXT NOT NULL,
                resolution_status TEXT NOT NULL,
                resolution_notes TEXT,
                evidence_ids_json TEXT NOT NULL,
                FOREIGN KEY (decision_id) REFERENCES decision_profiles (decision_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS decision_summaries (
                decision_id TEXT NOT NULL,
                algorithm_id TEXT NOT NULL,
                overall_suitability_state TEXT NOT NULL,
                satisfied_criteria_json TEXT NOT NULL,
                partially_satisfied_criteria_json TEXT NOT NULL,
                unmet_hard_constraints_json TEXT NOT NULL,
                unknown_criteria_json TEXT NOT NULL,
                conflicting_criteria_json TEXT NOT NULL,
                conditional_criteria_json TEXT NOT NULL,
                tradeoffs_identified_json TEXT NOT NULL,
                unresolved_questions_json TEXT NOT NULL,
                explanation TEXT NOT NULL,
                PRIMARY KEY (decision_id, algorithm_id),
                FOREIGN KEY (decision_id) REFERENCES decision_profiles (decision_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS decision_snapshots (
                snapshot_id TEXT PRIMARY KEY,
                decision_id TEXT NOT NULL,
                snapshot_payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (decision_id) REFERENCES decision_profiles (decision_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_dec_eval_algo ON suitability_evaluations(algorithm_id);
            CREATE INDEX IF NOT EXISTS idx_dec_eval_crit ON suitability_evaluations(criterion_id);
            CREATE INDEX IF NOT EXISTS idx_dec_eval_status ON suitability_evaluations(criterion_alignment);
            CREATE INDEX IF NOT EXISTS idx_dec_summary_status ON decision_summaries(overall_suitability_state);
            """)

    def save_decision_record(self, record: AlgorithmDecisionRecord):
        """Persists complete AlgorithmDecisionRecord transactionally."""
        with self._get_connection() as conn:
            profile = record.decision_profile
            conn.execute(
                """
                INSERT OR REPLACE INTO decision_profiles (
                    decision_id, problem_id, dataset_id, bundle_id,
                    candidate_algorithms_json, criteria_profile_json,
                    pda_analysis_ids_json, snapshot_ids_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    profile.decision_id,
                    profile.problem_id,
                    profile.dataset_id,
                    profile.bundle_id,
                    json.dumps(profile.candidate_algorithms),
                    json.dumps(profile.criteria_profile.model_dump()),
                    json.dumps(profile.pda_analysis_ids),
                    json.dumps(profile.snapshot_ids),
                    profile.created_at,
                )
            )

            # Save criteria
            for crit in profile.criteria_profile.criteria:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO decision_criteria (
                        criterion_id, decision_id, name, category, direction, priority,
                        hard_constraint, user_defined, description, target_value, unit, source
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        crit.criterion_id,
                        profile.decision_id,
                        crit.name,
                        crit.category.value,
                        crit.direction.value,
                        crit.priority.value,
                        1 if crit.hard_constraint else 0,
                        1 if crit.user_defined else 0,
                        crit.description,
                        json.dumps(crit.target_value) if crit.target_value is not None else None,
                        crit.unit,
                        crit.source,
                    )
                )

            # Save evaluations
            for seval in record.evaluations:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO suitability_evaluations (
                        evaluation_id, decision_id, analysis_id, algorithm_id, criterion_id,
                        compatibility_state, criterion_alignment, hard_constraint, priority,
                        observed_value_json, required_value_json, evidence_ids_json,
                        provenance_ids_json, explanation, limitations_json,
                        unresolved_questions_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        seval.evaluation_id,
                        seval.decision_id,
                        seval.analysis_id,
                        seval.algorithm_id,
                        seval.criterion_id,
                        seval.compatibility_state.value,
                        seval.criterion_alignment.value,
                        1 if seval.hard_constraint else 0,
                        seval.priority.value,
                        json.dumps(seval.observed_value),
                        json.dumps(seval.required_value),
                        json.dumps(seval.evidence_ids),
                        json.dumps(seval.provenance_ids),
                        seval.explanation,
                        json.dumps(seval.limitations),
                        json.dumps(seval.unresolved_questions),
                        seval.created_at,
                    )
                )

            # Save trade-offs
            for toff in record.tradeoffs:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO suitability_tradeoffs (
                        tradeoff_id, decision_id, criterion_a, criterion_b,
                        algorithm_a, algorithm_b, alignment_a_crit_a, alignment_a_crit_b,
                        alignment_b_crit_a, alignment_b_crit_b, evidence_ids_json, explanation
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        toff.tradeoff_id,
                        toff.decision_id,
                        toff.criterion_a,
                        toff.criterion_b,
                        toff.algorithm_a,
                        toff.algorithm_b,
                        toff.alignment_a_crit_a.value,
                        toff.alignment_a_crit_b.value,
                        toff.alignment_b_crit_a.value,
                        toff.alignment_b_crit_b.value,
                        json.dumps(toff.evidence_ids),
                        toff.explanation,
                    )
                )

            # Save conflicts
            for conf in record.conflicts:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO suitability_conflicts (
                        conflict_id, decision_id, algorithm_id, criterion_id,
                        conflicting_values_json, resolution_status, resolution_notes,
                        evidence_ids_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        conf.conflict_id,
                        conf.decision_id,
                        conf.algorithm_id,
                        conf.criterion_id,
                        json.dumps(conf.conflicting_values),
                        conf.resolution_status.value,
                        conf.resolution_notes,
                        json.dumps(conf.evidence_ids),
                    )
                )

            # Save summaries
            for algo_id, summary in record.summaries.items():
                conn.execute(
                    """
                    INSERT OR REPLACE INTO decision_summaries (
                        decision_id, algorithm_id, overall_suitability_state,
                        satisfied_criteria_json, partially_satisfied_criteria_json,
                        unmet_hard_constraints_json, unknown_criteria_json,
                        conflicting_criteria_json, conditional_criteria_json,
                        tradeoffs_identified_json, unresolved_questions_json, explanation
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        summary.decision_id,
                        summary.algorithm_id,
                        summary.overall_suitability_state.value,
                        json.dumps(summary.satisfied_criteria),
                        json.dumps(summary.partially_satisfied_criteria),
                        json.dumps(summary.unmet_hard_constraints),
                        json.dumps(summary.unknown_criteria),
                        json.dumps(summary.conflicting_criteria),
                        json.dumps(summary.conditional_criteria),
                        json.dumps(summary.tradeoffs_identified),
                        json.dumps(summary.unresolved_questions),
                        summary.explanation,
                    )
                )

            # Save snapshot
            conn.execute(
                """
                INSERT OR REPLACE INTO decision_snapshots (
                    snapshot_id, decision_id, snapshot_payload_json, created_at
                ) VALUES (?, ?, ?, ?)
                """,
                (
                    record.snapshot_id,
                    record.decision_id,
                    json.dumps(record.model_dump(), default=str),
                    record.created_at,
                )
            )

    def get_decision_record(self, decision_id: str) -> Optional[AlgorithmDecisionRecord]:
        """Loads complete AlgorithmDecisionRecord."""
        with self._get_connection() as conn:
            row = conn.execute("SELECT * FROM decision_profiles WHERE decision_id = ?", (decision_id,)).fetchone()
            if not row:
                return None

            # Load criteria profile
            crit_profile_dict = json.loads(row["criteria_profile_json"])
            criteria_profile = DecisionCriteriaProfile(**crit_profile_dict)

            decision_profile = DecisionProfile(
                decision_id=row["decision_id"],
                problem_id=row["problem_id"],
                dataset_id=row["dataset_id"],
                bundle_id=row["bundle_id"],
                candidate_algorithms=json.loads(row["candidate_algorithms_json"]),
                criteria_profile=criteria_profile,
                pda_analysis_ids=json.loads(row["pda_analysis_ids_json"]),
                created_at=row["created_at"],
                snapshot_ids=json.loads(row["snapshot_ids_json"]),
            )

            # Load evaluations
            eval_rows = conn.execute("SELECT * FROM suitability_evaluations WHERE decision_id = ?", (decision_id,)).fetchall()
            evaluations = [
                SuitabilityEvaluation(
                    evaluation_id=er["evaluation_id"],
                    decision_id=er["decision_id"],
                    analysis_id=er["analysis_id"],
                    algorithm_id=er["algorithm_id"],
                    criterion_id=er["criterion_id"],
                    compatibility_state=PDACompatibilityStatus(er["compatibility_state"]),
                    criterion_alignment=CriterionAlignmentState(er["criterion_alignment"]),
                    hard_constraint=bool(er["hard_constraint"]),
                    priority=CriterionPriority(er["priority"]),
                    observed_value=json.loads(er["observed_value_json"]) if er["observed_value_json"] else None,
                    required_value=json.loads(er["required_value_json"]) if er["required_value_json"] else None,
                    evidence_ids=json.loads(er["evidence_ids_json"]),
                    provenance_ids=json.loads(er["provenance_ids_json"]),
                    explanation=er["explanation"],
                    limitations=json.loads(er["limitations_json"]),
                    unresolved_questions=json.loads(er["unresolved_questions_json"]),
                    created_at=er["created_at"],
                )
                for er in eval_rows
            ]

            # Load trade-offs
            toff_rows = conn.execute("SELECT * FROM suitability_tradeoffs WHERE decision_id = ?", (decision_id,)).fetchall()
            tradeoffs = [
                SuitabilityTradeoffRecord(
                    tradeoff_id=tr["tradeoff_id"],
                    decision_id=tr["decision_id"],
                    criterion_a=tr["criterion_a"],
                    criterion_b=tr["criterion_b"],
                    algorithm_a=tr["algorithm_a"],
                    algorithm_b=tr["algorithm_b"],
                    alignment_a_crit_a=CriterionAlignmentState(tr["alignment_a_crit_a"]),
                    alignment_a_crit_b=CriterionAlignmentState(tr["alignment_a_crit_b"]),
                    alignment_b_crit_a=CriterionAlignmentState(tr["alignment_b_crit_a"]),
                    alignment_b_crit_b=CriterionAlignmentState(tr["alignment_b_crit_b"]),
                    evidence_ids=json.loads(tr["evidence_ids_json"]),
                    explanation=tr["explanation"],
                )
                for tr in toff_rows
            ]

            # Load conflicts
            conf_rows = conn.execute("SELECT * FROM suitability_conflicts WHERE decision_id = ?", (decision_id,)).fetchall()
            conflicts = [
                SuitabilityConflictRecord(
                    conflict_id=cr["conflict_id"],
                    decision_id=cr["decision_id"],
                    algorithm_id=cr["algorithm_id"],
                    criterion_id=cr["criterion_id"],
                    conflicting_values=json.loads(cr["conflicting_values_json"]),
                    resolution_status=ConflictResolutionStatus(cr["resolution_status"]),
                    resolution_notes=cr["resolution_notes"],
                    evidence_ids=json.loads(cr["evidence_ids_json"]),
                )
                for cr in conf_rows
            ]

            # Load summaries
            sum_rows = conn.execute("SELECT * FROM decision_summaries WHERE decision_id = ?", (decision_id,)).fetchall()
            summaries = {
                sr["algorithm_id"]: DecisionSupportSummary(
                    decision_id=sr["decision_id"],
                    algorithm_id=sr["algorithm_id"],
                    overall_suitability_state=SuitabilityState(sr["overall_suitability_state"]),
                    satisfied_criteria=json.loads(sr["satisfied_criteria_json"]),
                    partially_satisfied_criteria=json.loads(sr["partially_satisfied_criteria_json"]),
                    unmet_hard_constraints=json.loads(sr["unmet_hard_constraints_json"]),
                    unknown_criteria=json.loads(sr["unknown_criteria_json"]),
                    conflicting_criteria=json.loads(sr["conflicting_criteria_json"]),
                    conditional_criteria=json.loads(sr["conditional_criteria_json"]),
                    tradeoffs_identified=json.loads(sr["tradeoffs_identified_json"]),
                    unresolved_questions=json.loads(sr["unresolved_questions_json"]),
                    explanation=sr["explanation"],
                )
                for sr in sum_rows
            }

            # Snapshot row
            snap_row = conn.execute("SELECT * FROM decision_snapshots WHERE decision_id = ?", (decision_id,)).fetchone()
            snapshot_id = snap_row["snapshot_id"] if snap_row else f"SNAP-DEC-{decision_id}"

            # Reconstruct minimal evidence graph
            nodes = []
            edges = []
            if snap_row:
                snap_payload = json.loads(snap_row["snapshot_payload_json"])
                if "evidence_graph" in snap_payload:
                    return AlgorithmDecisionRecord(**snap_payload)

            return AlgorithmDecisionRecord(
                decision_id=decision_id,
                decision_profile=decision_profile,
                evaluations=evaluations,
                tradeoffs=tradeoffs,
                conflicts=conflicts,
                summaries=summaries,
                evidence_graph=DecisionEvidenceGraph(nodes=nodes, edges=edges),
                snapshot_id=snapshot_id,
                created_at=row["created_at"],
                is_immutable=True,
            )

    def list_decision_records(self) -> List[Dict[str, Any]]:
        """Lists all registered decision analyses (unranked)."""
        with self._get_connection() as conn:
            rows = conn.execute("""
                SELECT p.decision_id, p.problem_id, p.dataset_id, p.candidate_algorithms_json,
                       p.created_at, s.snapshot_id
                FROM decision_profiles p
                LEFT JOIN decision_snapshots s ON p.decision_id = s.decision_id
                ORDER BY p.created_at DESC
            """).fetchall()

            results = []
            for r in rows:
                results.append({
                    "decision_id": r["decision_id"],
                    "problem_id": r["problem_id"],
                    "dataset_id": r["dataset_id"],
                    "candidate_algorithms": json.loads(r["candidate_algorithms_json"]),
                    "snapshot_id": r["snapshot_id"],
                    "created_at": r["created_at"],
                })
            return results
