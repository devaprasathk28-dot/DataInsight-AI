"""
Phase 29: Decision Tradeoff Engine.

Identifies multi-criteria trade-offs between pairs of candidate algorithms.
CRITICAL INVARIANTS:
- Outputs TRADEOFF_PRESENT without declaring one algorithm as universally 'better'.
- Synthesizes both performance and computational resource dimensions.
- Missing dimensions result in INSUFFICIENT_EVIDENCE rather than false conclusions.
"""

from typing import Dict, Any, List, Optional
import uuid

from src.ml.model_decision.decision_enums import TradeoffStatus
from src.ml.model_decision.decision_schemas import (
    DecisionTradeoffItem,
    PerformanceSummaryItem,
    ResourceSummaryItem,
)


class DecisionTradeoffEngine:
    """
    Analyzes trade-offs between pairs of candidate algorithms across performance and resource dimensions.
    """

    @classmethod
    def analyze_pair(
        cls,
        algo_a: str,
        algo_b: str,
        perf_summaries: List[PerformanceSummaryItem],
        res_summaries: List[ResourceSummaryItem]
    ) -> DecisionTradeoffItem:
        """
        Compares two algorithms across all available performance and resource dimensions.
        """
        dim_comp: Dict[str, Dict[str, Any]] = {}
        tradeoff_points: List[str] = []
        evidence_links: List[str] = []

        a_better_dims = []
        b_better_dims = []

        # 1. Performance comparisons
        perf_a = {p.metric_name: p for p in perf_summaries if p.algorithm_id == algo_a and not p.is_unknown}
        perf_b = {p.metric_name: p for p in perf_summaries if p.algorithm_id == algo_b and not p.is_unknown}
        common_metrics = set(perf_a.keys()) & set(perf_b.keys())

        for m in common_metrics:
            pa, pb = perf_a[m], perf_b[m]
            va, vb = pa.mean_value, pb.mean_value
            if va is not None and vb is not None:
                higher_better = (pa.direction.value == "HIGHER_IS_BETTER")
                diff = va - vb
                dim_comp[m] = {
                    "algorithm_a": va,
                    "algorithm_b": vb,
                    "difference": diff,
                    "direction": pa.direction.value
                }
                evidence_links.extend(pa.source_experiment_ids + pb.source_experiment_ids)
                if abs(diff) > 1e-4:
                    if (diff > 0 and higher_better) or (diff < 0 and not higher_better):
                        a_better_dims.append(m)
                    else:
                        b_better_dims.append(m)

        # 2. Resource comparisons
        res_a = {r.dimension.value: r for r in res_summaries if r.algorithm_id == algo_a and not r.is_unknown}
        res_b = {r.dimension.value: r for r in res_summaries if r.algorithm_id == algo_b and not r.is_unknown}
        common_resources = set(res_a.keys()) & set(res_b.keys())

        for r in common_resources:
            ra, rb = res_a[r], res_b[r]
            va, vb = ra.observed_value, rb.observed_value
            if va is not None and vb is not None:
                diff = va - vb
                dim_comp[r] = {
                    "algorithm_a": va,
                    "algorithm_b": vb,
                    "difference": diff,
                    "unit": ra.unit
                }
                evidence_links.extend(ra.source_experiment_ids + rb.source_experiment_ids)
                if abs(diff) > 1e-4:
                    # Lower resource is better
                    if diff < 0:
                        a_better_dims.append(f"lower_{r.lower()}")
                    else:
                        b_better_dims.append(f"lower_{r.lower()}")

        if not dim_comp:
            return DecisionTradeoffItem(
                tradeoff_id=f"TRADEOFF-{uuid.uuid4().hex[:8].upper()}",
                algorithm_a=algo_a,
                algorithm_b=algo_b,
                status=TradeoffStatus.INSUFFICIENT_EVIDENCE,
                tradeoff_summary="Insufficient shared empirical metrics or resource measurements to evaluate trade-offs.",
                dimension_comparisons={},
                evidence_links=[]
            )

        if a_better_dims and b_better_dims:
            status = TradeoffStatus.TRADEOFF_PRESENT
            summary = (
                f"Trade-off identified: {algo_a} leads on [{', '.join(a_better_dims)}], "
                f"while {algo_b} leads on [{', '.join(b_better_dims)}]."
            )
        elif a_better_dims:
            status = TradeoffStatus.NO_TRADEOFF
            summary = f"No trade-off observed: {algo_a} demonstrates superior or equal values across evaluated dimensions [{', '.join(a_better_dims)}]."
        elif b_better_dims:
            status = TradeoffStatus.NO_TRADEOFF
            summary = f"No trade-off observed: {algo_b} demonstrates superior or equal values across evaluated dimensions [{', '.join(b_better_dims)}]."
        else:
            status = TradeoffStatus.NO_TRADEOFF
            summary = "No meaningful numerical difference observed across evaluated dimensions."

        return DecisionTradeoffItem(
            tradeoff_id=f"TRADEOFF-{uuid.uuid4().hex[:8].upper()}",
            algorithm_a=algo_a,
            algorithm_b=algo_b,
            status=status,
            tradeoff_summary=summary,
            dimension_comparisons=dim_comp,
            evidence_links=list(set(evidence_links))
        )
