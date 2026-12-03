"""
Phase 15: Robustness Recommendation Engine.
Produces actionable, non-causal operational guidance based on observed stress-test degradation.
"""

from typing import Dict, List, Any


class RobustnessRecommendations:
    """Generates empirical recommendations based on benchmark stress test profiles."""

    @classmethod
    def generate_recommendations(
        cls,
        benchmark_profile: Dict[str, Any],
        worst_case: Dict[str, Any],
        scenario_scores: Dict[str, Any],
        feature_sensitivities: List[Dict[str, Any]]
    ) -> List[Dict[str, str]]:
        """Produces prioritized, non-prescriptive empirical recommendations."""
        recommendations: List[Dict[str, str]] = []

        overall_score = benchmark_profile.get("robustness_score", 0.0)
        overall_status = benchmark_profile.get("overall_status", "ROBUST")
        worst_scenario = worst_case.get("scenario", "None")
        worst_deg = worst_case.get("max_degradation_pct", 0.0)

        # 1. Overall resilience assessment
        if overall_score >= 85.0:
            recommendations.append({
                "priority": "LOW",
                "category": "Overall Robustness",
                "recommendation": (
                    f"Model demonstrated strong resilience across tested perturbation scenarios (Empirical Robustness Score: {overall_score}/100). "
                    "Maintain standard monitoring in production, but note that simulated perturbations do not guarantee operational resilience against unforeseen corruptions."
                )
            })
        elif overall_score >= 65.0:
            recommendations.append({
                "priority": "MEDIUM",
                "category": "Overall Robustness",
                "recommendation": (
                    f"Model exhibited moderate sensitivity to simulated perturbations (Empirical Robustness Score: {overall_score}/100, Status: {overall_status}). "
                    "Review specific stress scenarios where degradation exceeded acceptable thresholds."
                )
            })
        else:
            recommendations.append({
                "priority": "HIGH",
                "category": "Overall Robustness",
                "recommendation": (
                    f"Significant performance vulnerability observed under stress testing (Empirical Robustness Score: {overall_score}/100, Status: {overall_status}). "
                    "Investigate data validation pipelines and preprocessing resilience before deployment."
                )
            })

        # 2. Worst-case scenario specific recommendation
        if worst_deg > 15.0:
            if worst_scenario == "missingness":
                recommendations.append({
                    "priority": "HIGH",
                    "category": "Missingness Resilience",
                    "recommendation": (
                        f"Worst-case stress point identified under Missingness perturbation ({worst_case.get('intensity')}) with {worst_deg:.1f}% degradation. "
                        "Model performance shows notable sensitivity to incomplete records; consider robust imputation or missingness indicator flags."
                    )
                })
            elif worst_scenario == "noise":
                recommendations.append({
                    "priority": "HIGH",
                    "category": "Noise Sensitivity",
                    "recommendation": (
                        f"Severe degradation ({worst_deg:.1f}%) observed under Gaussian noise injection ({worst_case.get('intensity')}). "
                        "Evaluate measurement precision in production data sources and verify feature scaling stability."
                    )
                })
            elif worst_scenario == "outliers":
                recommendations.append({
                    "priority": "HIGH",
                    "category": "Outlier Vulnerability",
                    "recommendation": (
                        f"Performance degraded by {worst_deg:.1f}% under controlled outlier stress ({worst_case.get('intensity')}). "
                        "Review outlier clipping (winsorization) or robust scaling options in the preprocessing pipeline."
                    )
                })
            elif worst_scenario == "distribution_shift":
                recommendations.append({
                    "priority": "HIGH",
                    "category": "Distribution Sensitivity",
                    "recommendation": (
                        f"Mean distribution shift ({worst_case.get('intensity')}) resulted in {worst_deg:.1f}% performance degradation. "
                        "Establish drift alarms on feature means and evaluate covariate shift adaptation protocols."
                    )
                })
            elif worst_scenario == "category_shift":
                recommendations.append({
                    "priority": "HIGH",
                    "category": "Categorical Robustness",
                    "recommendation": (
                        f"Encountered {worst_deg:.1f}% degradation under unseen category injection. "
                        "Ensure categorical encoders handle novel out-of-vocabulary levels gracefully in inference."
                    )
                })
            elif worst_scenario == "class_imbalance":
                recommendations.append({
                    "priority": "HIGH",
                    "category": "Imbalance Sensitivity",
                    "recommendation": (
                        f"Classification metrics showed strong sensitivity ({worst_deg:.1f}% drop) when minority class representation was curtailed. "
                        "Consider cost-sensitive loss functions or threshold tuning to preserve minority recall under shifting base rates."
                    )
                })

        # 3. Feature sensitivity guidance
        if feature_sensitivities:
            top_feature = feature_sensitivities[0]
            top_deg = top_feature.get("degradation_pct", 0.0)
            if top_deg > 10.0:
                recommendations.append({
                    "priority": "MEDIUM",
                    "category": "Feature Vulnerability",
                    "recommendation": (
                        f"Model performance showed highest sensitivity to stress on feature '{top_feature.get('feature')}' ({top_deg:.1f}% degradation). "
                        "Implement strict ingestion schema validation and outlier monitoring specifically for this feature."
                    )
                })

        # 4. Mandatory scientific caveats
        recommendations.append({
            "priority": "INFO",
            "category": "Scientific Scope",
            "recommendation": (
                "Empirical robustness benchmarks quantify observed degradation under controlled synthetic stress. "
                "These results provide relative pipeline comparisons rather than guarantees of operational reliability under unconstrained real-world environments."
            )
        })

        return recommendations
