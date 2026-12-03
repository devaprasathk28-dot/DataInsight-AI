"""
Phase 29: Pareto Analysis Engine.

Performs multi-objective Pareto non-dominance classification across explicit dimensions.
CRITICAL INVARIANTS:
- Pareto efficiency is a mathematical non-dominance relation, NOT a recommendation.
- Never call a Pareto-efficient algorithm 'Best' or 'Winner'.
- Missing/UNKNOWN dimensions preclude unsupported dominance claims (unclassified as UNKNOWN).
"""

from typing import Dict, Any, List, Optional
import uuid

from src.ml.model_decision.decision_enums import ParetoStatus, MetricDirection
from src.ml.model_decision.decision_schemas import (
    ParetoAnalysisRecord,
    PerformanceSummaryItem,
    ResourceSummaryItem,
)


class ParetoAnalysisEngine:
    """
    Evaluates multi-objective Pareto non-dominance frontier.
    """

    @classmethod
    def compute_pareto_frontier(
        cls,
        algorithm_ids: List[str],
        perf_summaries: List[PerformanceSummaryItem],
        res_summaries: List[ResourceSummaryItem],
        evaluated_dimensions: Optional[List[str]] = None
    ) -> ParetoAnalysisRecord:
        """
        Computes Pareto non-dominance across specified performance and resource dimensions.
        """
        # Determine available dimensions if not explicitly provided
        all_perf_metrics = {p.metric_name for p in perf_summaries if not p.is_unknown}
        all_res_dims = {r.dimension.value for r in res_summaries if not r.is_unknown}
        
        dims = evaluated_dimensions or list(all_perf_metrics | all_res_dims)
        if not dims:
            return ParetoAnalysisRecord(
                pareto_id=f"PARETO-{uuid.uuid4().hex[:8].upper()}",
                dimensions_evaluated=[],
                pareto_efficient_algorithms=[],
                dominated_algorithms=[],
                unclassified_algorithms=algorithm_ids,
                classification_by_algorithm={a: ParetoStatus.UNKNOWN for a in algorithm_ids},
                notes="No empirical dimensions available to evaluate Pareto frontier."
            )

        # Build feature vector per algorithm: {algo_id: {dim: value}}
        algo_vectors: Dict[str, Dict[str, float]] = {}
        dim_directions: Dict[str, str] = {}
        unclassified: List[str] = []

        for p in perf_summaries:
            dim_directions[p.metric_name] = p.direction.value

        for r in res_summaries:
            # Resource metrics: lower is better
            dim_directions[r.dimension.value] = "LOWER_IS_BETTER"

        for algo in algorithm_ids:
            vector: Dict[str, float] = {}
            has_all_dims = True

            for dim in dims:
                # Check performance
                p_matches = [
                    p for p in perf_summaries
                    if p.algorithm_id == algo and p.metric_name == dim and not p.is_unknown and p.mean_value is not None
                ]
                if p_matches:
                    vector[dim] = p_matches[0].mean_value
                    continue

                # Check resources
                r_matches = [
                    r for r in res_summaries
                    if r.algorithm_id == algo and r.dimension.value == dim and not r.is_unknown and r.observed_value is not None
                ]
                if r_matches:
                    vector[dim] = r_matches[0].observed_value
                    continue

                has_all_dims = False
                break

            if has_all_dims and len(vector) == len(dims):
                algo_vectors[algo] = vector
            else:
                unclassified.append(algo)

        # Evaluate dominance among complete vectors
        pareto_efficient: List[str] = []
        dominated: List[str] = []
        classifications: Dict[str, ParetoStatus] = {a: ParetoStatus.UNKNOWN for a in unclassified}

        valid_algos = list(algo_vectors.keys())
        for i, a1 in enumerate(valid_algos):
            is_dom = False
            v1 = algo_vectors[a1]

            for j, a2 in enumerate(valid_algos):
                if i == j:
                    continue
                v2 = algo_vectors[a2]

                # Check if a2 dominates a1:
                # a2 >= a1 on all dims AND a2 > a1 on at least one dim
                a2_better_or_equal_all = True
                a2_strictly_better_one = False

                for dim in dims:
                    direction = dim_directions.get(dim, "HIGHER_IS_BETTER")
                    val1, val2 = v1[dim], v2[dim]

                    if direction == "HIGHER_IS_BETTER":
                        if val2 < val1 - 1e-7:
                            a2_better_or_equal_all = False
                            break
                        if val2 > val1 + 1e-7:
                            a2_strictly_better_one = True
                    else: # LOWER_IS_BETTER
                        if val2 > val1 + 1e-7:
                            a2_better_or_equal_all = False
                            break
                        if val2 < val1 - 1e-7:
                            a2_strictly_better_one = True

                if a2_better_or_equal_all and a2_strictly_better_one:
                    is_dom = True
                    break

            if is_dom:
                dominated.append(a1)
                classifications[a1] = ParetoStatus.DOMINATED
            else:
                pareto_efficient.append(a1)
                classifications[a1] = ParetoStatus.PARETO_EFFICIENT

        return ParetoAnalysisRecord(
            pareto_id=f"PARETO-{uuid.uuid4().hex[:8].upper()}",
            dimensions_evaluated=dims,
            pareto_efficient_algorithms=pareto_efficient,
            dominated_algorithms=dominated,
            unclassified_algorithms=unclassified,
            classification_by_algorithm=classifications,
            notes="Pareto efficiency is a mathematical non-dominance relation across evaluated dimensions, not a recommendation."
        )
