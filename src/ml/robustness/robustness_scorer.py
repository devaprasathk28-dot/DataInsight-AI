"""
Phase 15: Robustness Scorer & Profile Builder.
Aggregates normalized degradation across scenarios into an Empirical Robustness Score (0-100),
builds scenario profiles, and extracts worst-case vulnerability points.
"""

from typing import Dict, List, Any, Optional
import numpy as np

from src.ml.robustness.robustness_schema import (
    RobustnessStatus, THRESHOLD_ROBUST_MAX, THRESHOLD_SLIGHT_MAX,
    THRESHOLD_MODERATE_MAX, THRESHOLD_HIGH_MAX
)


class RobustnessScorer:
    """Computes empirical robustness scores and builds multi-scenario profiles."""

    @classmethod
    def score_benchmark(
        cls,
        scenario_results: List[Dict[str, Any]],
        baseline_metric_val: float
    ) -> Dict[str, Any]:
        """
        Calculates scenario scores, overall Empirical Robustness Score, and worst-case stress point.
        Excludes NOT_APPLICABLE scenarios from penalization.
        """
        scenario_scores: Dict[str, Optional[float]] = {}
        scenario_statuses: Dict[str, str] = {}
        scenario_degradations: Dict[str, List[float]] = {}

        applicable_count = 0
        failed_count = 0
        insufficient_evidence_count = 0

        # Group results by scenario
        for res in scenario_results:
            cat = res["scenario_category"]
            status = res["status"]

            if status == RobustnessStatus.NOT_APPLICABLE.value:
                scenario_scores[cat] = None
                scenario_statuses[cat] = RobustnessStatus.NOT_APPLICABLE.value
                continue

            if status == RobustnessStatus.EVALUATION_FAILURE.value:
                failed_count += 1
                scenario_statuses[cat] = RobustnessStatus.EVALUATION_FAILURE.value
                continue

            if status == RobustnessStatus.INSUFFICIENT_EVIDENCE.value:
                insufficient_evidence_count += 1
                scenario_statuses[cat] = RobustnessStatus.INSUFFICIENT_EVIDENCE.value
                continue

            # Consider only non-zero intensities for degradation scoring
            intensity = float(res.get("intensity", 0.0))
            # (Class imbalance baseline is 1.0)
            is_baseline_intensity = (intensity == 0.0) if cat != "class_imbalance" else (intensity == 1.0)

            if not is_baseline_intensity:
                norm_deg = float(res.get("normalized_degradation", 0.0))
                scenario_degradations.setdefault(cat, []).append(norm_deg)

        # Compute scenario-level score for each applicable category
        valid_scenario_scores = []
        for cat, deg_list in scenario_degradations.items():
            if deg_list:
                mean_deg = float(np.mean(deg_list))
                sc_score = round(max(0.0, min(100.0, 100.0 - mean_deg)), 1)
                scenario_scores[cat] = sc_score
                applicable_count += 1
                valid_scenario_scores.append(sc_score)

                # Scenario-level status from average degradation
                if mean_deg <= THRESHOLD_ROBUST_MAX:
                    scenario_statuses[cat] = RobustnessStatus.ROBUST.value
                elif mean_deg <= THRESHOLD_SLIGHT_MAX:
                    scenario_statuses[cat] = RobustnessStatus.SLIGHT_DEGRADATION.value
                elif mean_deg <= THRESHOLD_MODERATE_MAX:
                    scenario_statuses[cat] = RobustnessStatus.MODERATE_DEGRADATION.value
                elif mean_deg <= THRESHOLD_HIGH_MAX:
                    scenario_statuses[cat] = RobustnessStatus.HIGH_DEGRADATION.value
                else:
                    scenario_statuses[cat] = RobustnessStatus.SEVERE_DEGRADATION.value

        # Compute overall Empirical Robustness Score (0-100)
        if valid_scenario_scores:
            overall_score = round(float(np.mean(valid_scenario_scores)), 1)
            mean_overall_deg = 100.0 - overall_score

            if mean_overall_deg <= THRESHOLD_ROBUST_MAX:
                overall_status = RobustnessStatus.ROBUST
            elif mean_overall_deg <= THRESHOLD_SLIGHT_MAX:
                overall_status = RobustnessStatus.SLIGHT_DEGRADATION
            elif mean_overall_deg <= THRESHOLD_MODERATE_MAX:
                overall_status = RobustnessStatus.MODERATE_DEGRADATION
            elif mean_overall_deg <= THRESHOLD_HIGH_MAX:
                overall_status = RobustnessStatus.HIGH_DEGRADATION
            else:
                overall_status = RobustnessStatus.SEVERE_DEGRADATION
        else:
            overall_score = 0.0
            overall_status = RobustnessStatus.INSUFFICIENT_EVIDENCE

        # Find worst-case stress degradation point
        worst_scenario = "None"
        worst_intensity = "0"
        worst_degradation = 0.0
        worst_metric = baseline_metric_val
        worst_status = RobustnessStatus.ROBUST.value

        for res in scenario_results:
            if res.get("status") in [RobustnessStatus.NOT_APPLICABLE.value, RobustnessStatus.EVALUATION_FAILURE.value]:
                continue
            deg = float(res.get("normalized_degradation", 0.0))
            if deg > worst_degradation:
                worst_degradation = deg
                worst_scenario = res.get("scenario_category", "Unknown")
                worst_intensity = str(res.get("intensity_label") or res.get("intensity"))
                worst_metric = float(res.get("metric_stressed", baseline_metric_val))
                worst_status = res.get("status", RobustnessStatus.ROBUST.value)

        # Identify strongest and weakest applicable scenarios
        scored_scenarios = [(k, v) for k, v in scenario_scores.items() if v is not None]
        strongest_scenario = max(scored_scenarios, key=lambda x: x[1])[0] if scored_scenarios else "None"
        weakest_scenario = min(scored_scenarios, key=lambda x: x[1])[0] if scored_scenarios else "None"

        return {
            "robustness_score": overall_score,
            "overall_status": overall_status.value,
            "scenario_scores": scenario_scores,
            "scenario_statuses": scenario_statuses,
            "strongest_scenario": strongest_scenario,
            "weakest_scenario": weakest_scenario,
            "worst_case": {
                "scenario": worst_scenario,
                "intensity": worst_intensity,
                "max_degradation_pct": round(worst_degradation, 2),
                "stressed_metric": round(worst_metric, 4),
                "status": worst_status
            },
            "summary_counts": {
                "total_scenarios": len(scenario_scores),
                "applicable_scenarios": applicable_count,
                "failed_scenarios": failed_count,
                "insufficient_evidence_scenarios": insufficient_evidence_count
            }
        }
