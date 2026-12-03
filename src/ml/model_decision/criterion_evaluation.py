"""
Phase 29: Empirical Criterion Evaluation Engine.

Evaluates Phase 27 decision criteria against Phase 28 empirical measurements.
CRITICAL INVARIANTS:
- Phase 27 DecisionCriteriaProfile is strictly read-only and immutable.
- A REQUIRED criterion with unmeasured/UNKNOWN empirical evidence evaluates to UNKNOWN (not NOT_SATISFIED).
- Unspecified criteria have zero influence on evaluations.
- Evaluations generate explicit evidence references.
"""

from typing import Dict, Any, List, Optional
import uuid

from src.ml.model_decision.decision_enums import CriterionEvaluationStatus
from src.ml.model_decision.decision_schemas import (
    EmpiricalCriterionEvaluation,
    PerformanceSummaryItem,
    ResourceSummaryItem,
)


class CriterionEvaluationEngine:
    """
    Evaluates explicit decision criteria against synthesized empirical performance and resource summaries.
    """

    @classmethod
    def evaluate_criterion(
        cls,
        criterion: Dict[str, Any],
        algorithm_id: str,
        perf_summaries: List[PerformanceSummaryItem],
        res_summaries: List[ResourceSummaryItem],
    ) -> EmpiricalCriterionEvaluation:
        """
        Evaluates a single DecisionCriterion against empirical summaries for an algorithm.
        """
        c_id = criterion.get("criterion_id", f"CRIT-{uuid.uuid4().hex[:6]}")
        c_name = criterion.get("name", "Unnamed Criterion")
        hard_constraint = criterion.get("hard_constraint", False)
        target_val = criterion.get("target_value")
        crit_cat = str(criterion.get("category", "")).upper()

        matching_perf = [
            p for p in perf_summaries
            if p.algorithm_id == algorithm_id and (p.metric_name.lower() in c_name.lower() or c_id.lower() in p.metric_name.lower())
        ]

        matching_res = [
            r for r in res_summaries
            if r.algorithm_id == algorithm_id and (r.dimension.value.lower() in c_name.lower() or "latency" in c_name.lower() or "memory" in c_name.lower())
        ]

        # Case 1: Performance Metric Constraint
        if matching_perf:
            perf = matching_perf[0]
            if perf.is_unknown or perf.mean_value is None:
                return EmpiricalCriterionEvaluation(
                    evaluation_id=f"CEVAL-{uuid.uuid4().hex[:8].upper()}",
                    criterion_id=c_id,
                    criterion_name=c_name,
                    algorithm_id=algorithm_id,
                    status=CriterionEvaluationStatus.UNKNOWN,
                    hard_constraint=hard_constraint,
                    required_value=target_val,
                    observed_value=None,
                    explanation=f"Empirical metric for criterion '{c_name}' was not measured (UNKNOWN).",
                    evidence_links=perf.source_experiment_ids
                )
            
            obs = perf.mean_value
            op = str(criterion.get("operator", "")).strip()
            if target_val is not None and isinstance(target_val, (int, float)):
                tval = float(target_val)
                if op == ">=":
                    sat = (obs >= tval)
                elif op == ">":
                    sat = (obs > tval)
                elif op == "<=":
                    sat = (obs <= tval)
                elif op == "<":
                    sat = (obs < tval)
                elif op == "==":
                    sat = (abs(obs - tval) < 1e-6)
                elif op == "!=":
                    sat = (abs(obs - tval) >= 1e-6)
                else:
                    sat = (obs >= tval) if perf.direction.value == "HIGHER_IS_BETTER" else (obs <= tval)
                status = CriterionEvaluationStatus.SATISFIED if sat else CriterionEvaluationStatus.NOT_SATISFIED
                expl = f"Measured {perf.metric_name} is {obs:.4f}, target is {op or '>='} {target_val}."
            else:
                status = CriterionEvaluationStatus.SATISFIED
                expl = f"Empirical measurement available: {perf.metric_name} = {obs:.4f}."

            return EmpiricalCriterionEvaluation(
                evaluation_id=f"CEVAL-{uuid.uuid4().hex[:8].upper()}",
                criterion_id=c_id,
                criterion_name=c_name,
                algorithm_id=algorithm_id,
                status=status,
                hard_constraint=hard_constraint,
                required_value=target_val,
                observed_value=obs,
                explanation=expl,
                evidence_links=perf.source_experiment_ids
            )

        # Case 2: Resource Constraint (e.g. Latency, Memory)
        if matching_res:
            res = matching_res[0]
            if res.is_unknown or res.observed_value is None:
                return EmpiricalCriterionEvaluation(
                    evaluation_id=f"CEVAL-{uuid.uuid4().hex[:8].upper()}",
                    criterion_id=c_id,
                    criterion_name=c_name,
                    algorithm_id=algorithm_id,
                    status=CriterionEvaluationStatus.UNKNOWN,
                    hard_constraint=hard_constraint,
                    required_value=target_val,
                    observed_value=None,
                    explanation=f"Resource measurement for '{c_name}' was unobserved (UNKNOWN).",
                    evidence_links=res.source_experiment_ids
                )

            obs = res.observed_value
            if target_val is not None and isinstance(target_val, (int, float)):
                sat = (obs <= float(target_val))
                status = CriterionEvaluationStatus.SATISFIED if sat else CriterionEvaluationStatus.NOT_SATISFIED
                expl = f"Measured {res.dimension.value} is {obs:.4f} {res.unit}, target constraint is <= {target_val}."
            else:
                status = CriterionEvaluationStatus.SATISFIED
                expl = f"Measured {res.dimension.value} is {obs:.4f} {res.unit}."

            return EmpiricalCriterionEvaluation(
                evaluation_id=f"CEVAL-{uuid.uuid4().hex[:8].upper()}",
                criterion_id=c_id,
                criterion_name=c_name,
                algorithm_id=algorithm_id,
                status=status,
                hard_constraint=hard_constraint,
                required_value=target_val,
                observed_value=obs,
                explanation=expl,
                evidence_links=res.source_experiment_ids
            )

        # Case 3: No matching empirical measurement -> UNKNOWN
        return EmpiricalCriterionEvaluation(
            evaluation_id=f"CEVAL-{uuid.uuid4().hex[:8].upper()}",
            criterion_id=c_id,
            criterion_name=c_name,
            algorithm_id=algorithm_id,
            status=CriterionEvaluationStatus.UNKNOWN,
            hard_constraint=hard_constraint,
            required_value=target_val,
            observed_value=None,
            explanation=f"No matching empirical experiment data available for criterion '{c_name}'. Preserved as UNKNOWN.",
            evidence_links=[]
        )
