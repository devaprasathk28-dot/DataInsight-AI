"""
Phase 29: Failure Synthesis Engine.

Synthesizes failure events and failure rates from Phase 28 experiments.
CRITICAL INVARIANTS:
- Explicit distinction between ZERO_FAILURES_OBSERVED and NO_FAILURE_DATA_AVAILABLE.
- Failed or invalid experiments are retained with complete audit visibility.
- Failure rates are computed transparently.
"""

from typing import Dict, Any, List, Optional
import uuid

from src.ml.model_decision.decision_schemas import FailureSummaryItem


class FailureSynthesisEngine:
    """
    Synthesizes empirical execution failures and computes failure rates.
    """

    @classmethod
    def synthesize_failures(
        cls,
        algorithm_id: str,
        experiment_records: List[Dict[str, Any]]
    ) -> FailureSummaryItem:
        """
        Aggregates failure telemetry across all planned and executed runs for an algorithm.
        """
        total_runs = 0
        failed_runs = 0
        invalid_runs = 0
        categories_set = set()
        source_exp_ids: List[str] = []

        relevant_experiments = [
            exp for exp in experiment_records
            if exp.get("algorithm_id") == algorithm_id
        ]

        if not relevant_experiments:
            return FailureSummaryItem(
                failure_summary_id=f"FAIL-{uuid.uuid4().hex[:8].upper()}",
                algorithm_id=algorithm_id,
                total_runs_attempted=0,
                failed_runs_count=0,
                invalid_runs_count=0,
                failure_rate=None,
                failure_categories_observed=[],
                has_failure_data=False,
                source_experiment_ids=[]
            )

        for exp in relevant_experiments:
            exp_id = exp.get("experiment_id", "")
            if exp_id and exp_id not in source_exp_ids:
                source_exp_ids.append(exp_id)

            status = exp.get("experiment_status", "UNKNOWN")
            total_runs += 1

            if status in ("FAILED",):
                failed_runs += 1
            elif status in ("INVALID",):
                invalid_runs += 1

            for fail in exp.get("failures", []):
                cat = fail.get("category") or fail.get("failure_category")
                if cat:
                    categories_set.add(str(cat))

        rate = (failed_runs + invalid_runs) / total_runs if total_runs > 0 else 0.0

        return FailureSummaryItem(
            failure_summary_id=f"FAIL-{uuid.uuid4().hex[:8].upper()}",
            algorithm_id=algorithm_id,
            total_runs_attempted=total_runs,
            failed_runs_count=failed_runs,
            invalid_runs_count=invalid_runs,
            failure_rate=rate,
            failure_categories_observed=sorted(list(categories_set)),
            has_failure_data=True,
            source_experiment_ids=source_exp_ids
        )
