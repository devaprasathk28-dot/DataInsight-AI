"""
Phase 16: Model Ranker & Scorecard Generator.
Implements direction-aware candidate ranking, practical tie handling,
multi-dimensional scorecard construction, and evidence-grounded recommendation generation.
"""

from typing import Dict, List, Any, Optional
from src.ml.benchmarking.benchmark_schema import (
    METRIC_DIRECTIONS, PRACTICAL_TIE_TOLERANCE, RecommendationStatus,
    EvidenceQuality
)


class ModelRanker:
    """Ranks evaluated candidate models, handles ties, builds scorecards, and produces recommendation narratives."""

    @classmethod
    def rank_models(
        cls,
        candidate_evaluations: List[Dict[str, Any]],
        primary_metric: str
    ) -> List[Dict[str, Any]]:
        """
        Ranks candidate models using direction-aware primary metric mean,
        breaking ties using cross-validation stability and robustness.
        """
        direction = METRIC_DIRECTIONS.get(primary_metric, "HIGHER_IS_BETTER")
        is_higher_better = (direction == "HIGHER_IS_BETTER")

        # Separate failed evaluations from successful candidates
        successful = [c for c in candidate_evaluations if c.get("evaluation_success", False)]
        failed = [c for c in candidate_evaluations if not c.get("evaluation_success", False)]

        # Custom multi-key sorting
        def sort_key(c: Dict[str, Any]):
            val = float(c.get("primary_metric_mean", 0.0))
            std = float(c.get("primary_metric_std", 0.0))
            rob = float(c.get("robustness_score", 0.0) or 0.0)
            # If higher is better, negate val so lower sorted first in ascending order
            metric_order = -val if is_higher_better else val
            return (metric_order, std, -rob)

        sorted_candidates = sorted(successful, key=sort_key)

        # Assign ranks and detect practical ties
        ranked_results: List[Dict[str, Any]] = []
        n_candidates = len(sorted_candidates)

        for i, c in enumerate(sorted_candidates):
            current_rank = i + 1
            primary_val = float(c.get("primary_metric_mean", 0.0))

            # Check if tied with winner
            if i == 0:
                rec_status = RecommendationStatus.BENCHMARK_WINNER.value
            else:
                top_val = float(sorted_candidates[0].get("primary_metric_mean", 0.0))
                diff = abs(primary_val - top_val)
                if diff <= PRACTICAL_TIE_TOLERANCE:
                    rec_status = RecommendationStatus.PRACTICAL_TIE.value
                elif current_rank == 2:
                    rec_status = RecommendationStatus.RUNNER_UP.value
                else:
                    rec_status = RecommendationStatus.EVALUATED.value

            item = dict(c)
            item["rank"] = current_rank
            item["recommendation_status"] = rec_status
            ranked_results.append(item)

        # Append failed candidates at the bottom
        for f in failed:
            f_item = dict(f)
            f_item["rank"] = n_candidates + 1
            f_item["recommendation_status"] = RecommendationStatus.EVALUATION_FAILURE.value
            ranked_results.append(f_item)

        return ranked_results

    @classmethod
    def generate_recommendation_narrative(
        cls,
        ranked_candidates: List[Dict[str, Any]],
        task_type: str,
        primary_metric: str
    ) -> Dict[str, Any]:
        """
        Generates a non-causal, evidence-based recommendation narrative
        for the top-ranked candidate model.
        """
        successful = [c for c in ranked_candidates if c.get("recommendation_status") != RecommendationStatus.EVALUATION_FAILURE.value]
        if not successful:
            return {
                "recommended_model": None,
                "headline": "No candidate model evaluated successfully.",
                "rationale": "All candidate evaluations encountered runtime failures. Review diagnostic fold errors.",
                "contextual_disclaimer": "No recommendation can be made under current benchmark constraints."
            }

        winner = successful[0]
        model_name = winner["model_name"]
        primary_mean = winner.get("primary_metric_mean", 0.0)
        primary_std = winner.get("primary_metric_std", 0.0)
        stability_status = winner.get("cv_stability_status", "MODERATE_STABILITY")
        robustness_score = winner.get("robustness_score")
        evidence_quality = winner.get("evidence_quality", "MODERATE_EVIDENCE")

        # Check for ties
        ties = [c for c in successful[1:] if c.get("recommendation_status") == RecommendationStatus.PRACTICAL_TIE.value]

        if ties:
            tied_names = ", ".join([t["model_name"] for t in ties])
            tie_note = f" (effectively tied within +/-{PRACTICAL_TIE_TOLERANCE} tolerance with {tied_names})"
        else:
            tie_note = ""

        # Build narrative components
        headline = f"Best observed candidate under this benchmark configuration: {model_name}"

        rationale_parts = [
            f"{model_name} achieved the highest observed mean {primary_metric} ({primary_mean:.4f}){tie_note}."
        ]

        if primary_std <= 0.04:
            rationale_parts.append(f"It demonstrated high cross-validation stability with a low standard deviation of {primary_std:.4f}.")
        else:
            rationale_parts.append(f"Cross-validation stability recorded a standard deviation of {primary_std:.4f} across evaluation folds.")

        if robustness_score is not None:
            rationale_parts.append(f"Under simulated Phase 15 stress perturbations, it achieved an Empirical Robustness Score of {robustness_score:.1f}/100.")

        rationale = " ".join(rationale_parts)

        disclaimer = "Best among the evaluated candidates under the selected benchmark configuration. Does not guarantee future or production performance."

        return {
            "recommended_model": model_name,
            "headline": headline,
            "rationale": rationale,
            "evidence_quality": evidence_quality,
            "has_practical_ties": len(ties) > 0,
            "tied_models": [t["model_name"] for t in ties],
            "contextual_disclaimer": disclaimer
        }
