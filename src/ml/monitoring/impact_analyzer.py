"""
Phase 14: Drift Impact Analyzer & Recommendation Engine.
Synthesizes dataset drift and empirical performance deltas into a composite Impact Assessment.
"""

from typing import Dict, List, Any, Optional
from src.ml.monitoring.monitoring_schema import (
    ImpactLevel, PerformanceStatus, DEFAULT_IMPACT_WEIGHTS,
    MANDATORY_MONITORING_LIMITATIONS, MetricDirection, METRIC_DIRECTIONS
)


class ImpactAnalyzer:
    """Combines Phase 13 statistical drift with Phase 14 empirical performance change."""

    @classmethod
    def compute_impact(
        cls,
        task_type: str,
        primary_metric: str,
        reference_metric: float,
        current_metric: float,
        metric_delta: float,
        relative_delta_pct: float,
        performance_status: str,
        drift_score: float = 0.0,
        drift_severity: str = "LOW",
        target_drift_detected: bool = False,
        top_drifted_features: Optional[List[Dict[str, Any]]] = None,
        model_feature_importances: Optional[Dict[str, float]] = None,
        uncertainty_info: Optional[Dict[str, Any]] = None,
        sample_count_cur: int = 100
    ) -> Dict[str, Any]:
        """
        Calculates composite Impact Score (0-100), Impact Level, Empirical Robustness,
        Feature Overlap, and Evidence-Based Recommendations.
        """
        if sample_count_cur < 30 or performance_status == PerformanceStatus.INSUFFICIENT_EVIDENCE.value:
            return {
                "impact_score": 0.0,
                "impact_level": ImpactLevel.INSUFFICIENT_EVIDENCE.value,
                "summary": "Insufficient evaluation sample size to assess empirical model impact reliably.",
                "component_scores": {},
                "feature_overlap": {},
                "empirical_robustness_indicator": 50.0,
                "recommendations": [{
                    "priority": "P1",
                    "category": "EVALUATION_DATA",
                    "recommendation": "Collect or register a valid evaluation dataset (N >= 30) before drawing performance conclusions."
                }],
                "statistical_limitations": MANDATORY_MONITORING_LIMITATIONS
            }

        direction = METRIC_DIRECTIONS.get(primary_metric, MetricDirection.HIGHER_IS_BETTER)

        # 1. Performance Change Score (0-100)
        # Measures magnitude of degradation
        perf_degradation_pct = 0.0
        if direction == MetricDirection.HIGHER_IS_BETTER:
            if metric_delta < 0:
                perf_degradation_pct = min(100.0, abs(relative_delta_pct))
        else:
            if metric_delta > 0:
                perf_degradation_pct = min(100.0, abs(relative_delta_pct))

        s_perf = min(100.0, perf_degradation_pct * 2.0)  # 50% relative degradation maps to 100

        # 2. Drift Evidence Score (0-100)
        s_drift = min(100.0, max(0.0, float(drift_score)))

        # 3. Target Drift Score (0-100)
        s_target = 100.0 if target_drift_detected else 0.0

        # 4. Feature Drift x Model Importance Overlap
        feature_overlap_details = cls._compute_feature_overlap(
            top_drifted_features=top_drifted_features or [],
            model_feature_importances=model_feature_importances or {}
        )
        s_overlap = feature_overlap_details.get("overlap_score", 0.0)

        # 5. Statistical Confidence Score (0-100)
        s_conf = 50.0  # baseline
        if uncertainty_info and uncertainty_info.get("uncertainty_status") == "COMPUTED":
            if uncertainty_info.get("is_significant"):
                s_conf = 100.0
            else:
                s_conf = 20.0

        # Composite Impact Score calculation
        # If performance improved or is stable, drift alone should NOT generate high impact!
        w = DEFAULT_IMPACT_WEIGHTS
        raw_impact_score = (
            w["performance_change"] * s_perf +
            w["drift_evidence"] * s_drift +
            w["target_drift"] * s_target +
            w["feature_importance_breadth"] * s_overlap +
            w["statistical_confidence"] * s_conf
        )

        # Dampen impact score if performance actually remained stable or improved
        if performance_status in [PerformanceStatus.STABLE.value, PerformanceStatus.IMPROVED.value]:
            # High drift + stable performance -> impact is capped at LOW/MODERATE
            raw_impact_score = min(raw_impact_score * 0.4, 30.0)

        impact_score = round(min(100.0, max(0.0, raw_impact_score)), 1)

        # Impact Level classification
        if impact_score < 15.0:
            impact_level = ImpactLevel.NO_EVIDENCE.value
        elif impact_score < 35.0:
            impact_level = ImpactLevel.LOW.value
        elif impact_score < 65.0:
            impact_level = ImpactLevel.MODERATE.value
        elif impact_score < 85.0:
            impact_level = ImpactLevel.HIGH.value
        else:
            impact_level = ImpactLevel.CRITICAL.value

        # Empirical Robustness Indicator (0-100)
        # High score: performance remained stable despite meaningful dataset drift.
        # Low score: performance degraded sharply under distribution shift.
        degrade_ratio = min(1.0, perf_degradation_pct / 100.0)
        drift_ratio = min(1.0, s_drift / 100.0)
        if performance_status == PerformanceStatus.IMPROVED.value:
            robustness_score = 100.0
        elif performance_status == PerformanceStatus.STABLE.value:
            robustness_score = round(max(50.0, 100.0 - (degrade_ratio * 30.0) + (drift_ratio * 15.0)), 1)
            robustness_score = min(100.0, robustness_score)
        else:
            robustness_score = round(max(0.0, 100.0 - (degrade_ratio * 100.0 + drift_ratio * 30.0)), 1)

        # Non-causal analytical summary
        summary = cls._generate_summary(
            drift_severity=drift_severity,
            performance_status=performance_status,
            primary_metric=primary_metric,
            metric_delta=metric_delta,
            impact_level=impact_level
        )

        # Evidence-based recommendations
        recommendations = cls._generate_recommendations(
            performance_status=performance_status,
            drift_severity=drift_severity,
            target_drift_detected=target_drift_detected,
            overlap_count=feature_overlap_details.get("overlap_count", 0),
            primary_metric=primary_metric,
            metric_delta=metric_delta
        )

        return {
            "impact_score": impact_score,
            "impact_level": impact_level,
            "summary": summary,
            "component_scores": {
                "performance_change": round(s_perf, 1),
                "drift_evidence": round(s_drift, 1),
                "target_drift": round(s_target, 1),
                "feature_overlap": round(s_overlap, 1),
                "statistical_confidence": round(s_conf, 1)
            },
            "feature_overlap": feature_overlap_details,
            "empirical_robustness_indicator": robustness_score,
            "recommendations": recommendations,
            "statistical_limitations": MANDATORY_MONITORING_LIMITATIONS
        }

    @classmethod
    def _compute_feature_overlap(
        cls,
        top_drifted_features: List[Dict[str, Any]],
        model_feature_importances: Dict[str, float]
    ) -> Dict[str, Any]:
        """Calculates association overlap between drifted features and model-important features."""
        if not model_feature_importances:
            return {
                "overlap_score": 0.0,
                "overlap_count": 0,
                "overlapping_features": [],
                "note": "Model feature importance weights unavailable for this architecture."
            }

        # Identify top model features (e.g. top 5 or features with > 5% importance)
        sorted_model_feats = sorted(
            model_feature_importances.items(), key=lambda x: x[1], reverse=True
        )
        top_model_feats = [f[0] for f in sorted_model_feats[:5]]

        drifted_names = set()
        for f in top_drifted_features:
            name = f.get("feature") or f.get("column_name")
            if name and f.get("status") in ["MODERATE", "HIGH", "CRITICAL"]:
                drifted_names.add(name)

        overlap = [f for f in top_model_feats if f in drifted_names]
        overlap_ratio = len(overlap) / max(1, len(top_model_feats))
        overlap_score = round(overlap_ratio * 100.0, 1)

        details = []
        for feat in overlap:
            imp = model_feature_importances.get(feat, 0.0)
            details.append({
                "feature": feat,
                "model_importance": round(imp, 4),
                "association_note": f"'{feat}' was both influential in the model and exhibited statistical distribution shift."
            })

        return {
            "overlap_score": overlap_score,
            "overlap_count": len(overlap),
            "top_model_features": top_model_feats,
            "overlapping_features": details
        }

    @classmethod
    def _generate_summary(
        cls,
        drift_severity: str,
        performance_status: str,
        primary_metric: str,
        metric_delta: float,
        impact_level: str
    ) -> str:
        """Constructs an objective, non-causal analytical summary."""
        direction_phrase = "decreased" if metric_delta < 0 else "increased"
        delta_str = f"{abs(metric_delta):.4f}"

        if performance_status in [PerformanceStatus.DEGRADED.value, PerformanceStatus.CRITICALLY_DEGRADED.value]:
            if drift_severity in ["HIGH", "CRITICAL"]:
                return (
                    f"Substantial dataset distribution shift coincided with an empirical decline in model {primary_metric} "
                    f"({direction_phrase} by {delta_str}). This observational association indicates potential drift impact "
                    f"({impact_level}) and warrants diagnostic investigation."
                )
            else:
                return (
                    f"Model performance {direction_phrase} by {delta_str} on {primary_metric} despite low observed "
                    f"dataset drift. Performance deterioration is likely driven by localized subpopulation shifts or "
                    f"unmeasured variance rather than global feature drift."
                )
        elif performance_status == PerformanceStatus.IMPROVED.value:
            return (
                f"Model performance improved on {primary_metric} ({direction_phrase} by {delta_str}) under the current dataset "
                f"distribution. Distribution changes have not adversely impaired empirical decision boundaries."
            )
        else:
            return (
                f"Model performance remained stable on {primary_metric} under the observed dataset transition "
                f"(Impact Level: {impact_level}). Current evaluation evidence does not indicate model degradation."
            )

    @classmethod
    def _generate_recommendations(
        cls,
        performance_status: str,
        drift_severity: str,
        target_drift_detected: bool,
        overlap_count: int,
        primary_metric: str,
        metric_delta: float
    ) -> List[Dict[str, Any]]:
        """Generates contextual, evidence-based recommendations."""
        recs = []

        if performance_status in [PerformanceStatus.DEGRADED.value, PerformanceStatus.CRITICALLY_DEGRADED.value]:
            if overlap_count > 0:
                recs.append({
                    "priority": "P1",
                    "category": "FEATURE_INVESTIGATION",
                    "recommendation": (
                        f"Investigate {overlap_count} high-importance model feature(s) that underwent distribution shifts. "
                        f"Evaluate whether feature transformations or recalibration are appropriate before full retraining."
                    )
                })
            if target_drift_detected:
                recs.append({
                    "priority": "P1",
                    "category": "TARGET_ALIGNMENT",
                    "recommendation": (
                        "Target distribution shifted between versions. Re-examine class prior distribution and validation "
                        "split strategy before making retraining decisions."
                    )
                })
            recs.append({
                "priority": "P2",
                "category": "CONTROLLED_EVALUATION",
                "recommendation": (
                    f"Conduct a controlled cross-evaluation benchmark comparing the existing model against a candidate model "
                    f"trained on the current data distribution to confirm if retraining yields actual empirical gains."
                )
            })
        elif performance_status == PerformanceStatus.STABLE.value and drift_severity in ["HIGH", "CRITICAL"]:
            recs.append({
                "priority": "P2",
                "category": "MONITORING_PERSISTENCE",
                "recommendation": (
                    "Continue monitoring; current model performance appears robust under the observed distribution shifts. "
                    "No immediate retraining intervention is required."
                )
            })
        elif performance_status == PerformanceStatus.IMPROVED.value:
            recs.append({
                "priority": "P3",
                "category": "PERFORMANCE_CONFIRMATION",
                "recommendation": (
                    f"Model shows empirical improvement ({primary_metric} +{abs(metric_delta):.4f}). Verify whether "
                    f"the current dataset exhibits a more separable distribution or less noisy labels."
                )
            })
        else:
            recs.append({
                "priority": "P3",
                "category": "STANDARD_CADENCE",
                "recommendation": "Performance and data distributions remain within acceptable operational monitoring thresholds."
            })

        return recs
