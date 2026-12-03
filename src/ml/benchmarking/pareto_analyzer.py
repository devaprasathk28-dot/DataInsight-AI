"""
Phase 16: Pareto Frontier & Model Trade-Off Analyzer.
Computes multi-objective Pareto optimality between Predictive Performance
and Empirical Robustness, generating actionable trade-off explanations.
"""

from typing import Dict, List, Any, Optional
from src.ml.benchmarking.benchmark_schema import METRIC_DIRECTIONS


class ParetoAnalyzer:
    """Calculates non-dominated Pareto frontiers and synthesizes trade-off summaries."""

    @classmethod
    def compute_pareto_frontier(
        cls,
        ranked_candidates: List[Dict[str, Any]],
        primary_metric: str
    ) -> Dict[str, Any]:
        """
        Calculates Pareto efficiency between primary performance and robustness.
        Returns frontier points, dominated candidates, and pairwise trade-offs.
        """
        # Filter candidates that have both valid primary metric and robustness score
        valid_candidates = []
        direction = METRIC_DIRECTIONS.get(primary_metric, "HIGHER_IS_BETTER")
        is_higher_better = (direction == "HIGHER_IS_BETTER")

        for c in ranked_candidates:
            mean_val = c.get("primary_metric_mean")
            rob_val = c.get("robustness_score")
            if mean_val is not None and rob_val is not None:
                valid_candidates.append({
                    "model_name": c["model_name"],
                    "primary_metric": primary_metric,
                    "performance": float(mean_val),
                    "robustness": float(rob_val),
                    "cv_std": float(c.get("primary_metric_std", 0.0)),
                    "rank": c.get("rank")
                })

        if len(valid_candidates) < 2:
            return {
                "has_pareto": False,
                "reason": "At least 2 candidates with evaluated robustness are required for Pareto analysis.",
                "pareto_efficient_models": [],
                "dominated_models": [],
                "trade_offs": []
            }

        pareto_efficient = []
        dominated = []

        # Check Pareto dominance
        for i, a in enumerate(valid_candidates):
            is_dominated = False
            for j, b in enumerate(valid_candidates):
                if i == j:
                    continue

                # Compare Performance (respecting direction)
                if is_higher_better:
                    perf_better_or_eq = (b["performance"] >= a["performance"])
                    perf_strictly_better = (b["performance"] > a["performance"])
                else:
                    perf_better_or_eq = (b["performance"] <= a["performance"])
                    perf_strictly_better = (b["performance"] < a["performance"])

                # Robustness is always HIGHER_IS_BETTER (0 to 100)
                rob_better_or_eq = (b["robustness"] >= a["robustness"])
                rob_strictly_better = (b["robustness"] > a["robustness"])

                if (perf_better_or_eq and rob_better_or_eq) and (perf_strictly_better or rob_strictly_better):
                    is_dominated = True
                    break

            if is_dominated:
                dominated.append(a)
            else:
                pareto_efficient.append(a)

        # Generate pairwise trade-offs among Pareto-efficient models
        trade_offs = []
        for i in range(len(pareto_efficient)):
            for j in range(i + 1, len(pareto_efficient)):
                m1 = pareto_efficient[i]
                m2 = pareto_efficient[j]

                perf_diff = abs(m1["performance"] - m2["performance"])
                rob_diff = abs(m1["robustness"] - m2["robustness"])

                if is_higher_better:
                    higher_perf = m1 if m1["performance"] > m2["performance"] else m2
                    higher_rob = m1 if m1["robustness"] > m2["robustness"] else m2
                else:
                    higher_perf = m1 if m1["performance"] < m2["performance"] else m2
                    higher_rob = m1 if m1["robustness"] > m2["robustness"] else m2

                desc = (
                    f"{higher_perf['model_name']} provides higher observed {primary_metric} (Δ {perf_diff:.4f}), "
                    f"whereas {higher_rob['model_name']} provides stronger stress resilience (Δ {rob_diff:.1f} robustness points)."
                )

                trade_offs.append({
                    "model_a": m1["model_name"],
                    "model_b": m2["model_name"],
                    "performance_leader": higher_perf["model_name"],
                    "robustness_leader": higher_rob["model_name"],
                    "performance_delta": round(perf_diff, 4),
                    "robustness_delta": round(rob_diff, 1),
                    "trade_off_summary": desc
                })

        return {
            "has_pareto": True,
            "pareto_efficient_models": [p["model_name"] for p in pareto_efficient],
            "dominated_models": [d["model_name"] for d in dominated],
            "pareto_points": valid_candidates,
            "trade_offs": trade_offs
        }
