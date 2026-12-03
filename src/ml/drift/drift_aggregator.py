"""
Phase 13: Drift Aggregator.
Synthesizes multi-vector drift results into an interpretable 0-100 Drift Score,
severity level, alert state, and evidence-based recommendations.
"""

from typing import Dict, List, Any, Optional
import numpy as np

from src.ml.drift.drift_schema import (
    STATUS_NO_DRIFT,
    STATUS_LOW,
    STATUS_MODERATE,
    STATUS_HIGH,
    STATUS_CRITICAL,
    STATUS_INSUFFICIENT_DATA,
    STATUS_NOT_TESTABLE,
    SEVERITY_LOW,
    SEVERITY_MODERATE,
    SEVERITY_HIGH,
    SEVERITY_CRITICAL,
    ALERT_NO_ALERT,
    ALERT_INFO,
    ALERT_WARNING,
    ALERT_CRITICAL,
    DEFAULT_DRIFT_WEIGHTS,
    MANDATORY_STATISTICAL_LIMITATIONS
)


class DriftAggregator:
    """Aggregates feature and subsystem drift results into a composite score and action recommendations."""

    @classmethod
    def aggregate(
        cls,
        detection_result: Dict[str, Any],
        ref_snapshot: Optional[Dict[str, Any]] = None,
        cur_snapshot: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Combines raw detection metrics into a standardized Drift Report payload.
        """
        schema_drift = detection_result.get("schema_drift", {})
        feature_results = detection_result.get("feature_results", [])
        correlation_drift = detection_result.get("correlation_drift", {})
        missingness_drift = detection_result.get("missingness_drift", {})
        cardinality_drift = detection_result.get("cardinality_drift", {})
        target_drift = detection_result.get("target_drift", {})

        # 1. Feature counts and classification
        numeric_features = [f for f in feature_results if f.get("type") == "numeric"]
        categorical_features = [f for f in feature_results if f.get("type") == "categorical"]
        drifted_features = [f for f in feature_results if f.get("status") in [STATUS_LOW, STATUS_MODERATE, STATUS_HIGH, STATUS_CRITICAL]]
        high_drifted_features = [f for f in feature_results if f.get("status") in [STATUS_HIGH, STATUS_CRITICAL]]
        insufficient_data_features = [f for f in feature_results if f.get("status") == STATUS_INSUFFICIENT_DATA]

        # 2. Compute component scores (each 0 - 100)
        schema_score = float(schema_drift.get("schema_drift_score", 0.0))

        # Numeric component
        num_score = 0.0
        if numeric_features:
            num_drift_count = sum(1 for f in numeric_features if f["status"] in [STATUS_LOW, STATUS_MODERATE, STATUS_HIGH, STATUS_CRITICAL])
            high_num_count = sum(1 for f in numeric_features if f["status"] in [STATUS_HIGH, STATUS_CRITICAL])
            num_ratio = num_drift_count / len(numeric_features)
            high_ratio = high_num_count / len(numeric_features)
            num_score = min(100.0, (num_ratio * 60.0) + (high_ratio * 40.0))

        # Categorical component
        cat_score = 0.0
        if categorical_features:
            cat_drift_count = sum(1 for f in categorical_features if f["status"] in [STATUS_LOW, STATUS_MODERATE, STATUS_HIGH, STATUS_CRITICAL])
            high_cat_count = sum(1 for f in categorical_features if f["status"] in [STATUS_HIGH, STATUS_CRITICAL])
            cat_ratio = cat_drift_count / len(categorical_features)
            high_cat_ratio = high_cat_count / len(categorical_features)
            cat_score = min(100.0, (cat_ratio * 60.0) + (high_cat_ratio * 40.0))

        # Missingness component
        miss_delta = abs(missingness_drift.get("delta_pct", 0.0))
        miss_score = min(100.0, miss_delta * 4.0)

        # Cardinality component
        explosions = cardinality_drift.get("category_explosions_count", 0)
        card_score = min(100.0, explosions * 30.0)

        # Correlation component
        shifted_pairs = correlation_drift.get("shifted_pairs_count", 0)
        max_corr_delta = correlation_drift.get("max_correlation_delta", 0.0)
        corr_score = min(100.0, (shifted_pairs * 15.0) + (max_corr_delta * 50.0))

        # Target component
        target_score = 0.0
        has_target = target_drift.get("status") not in ["NOT_AVAILABLE", None]
        if has_target:
            t_status = target_drift.get("status")
            if t_status in [STATUS_CRITICAL, STATUS_HIGH]:
                target_score = 100.0
            elif t_status == STATUS_MODERATE:
                target_score = 60.0
            elif t_status == STATUS_LOW:
                target_score = 30.0

        # 3. Transparent Weighted Sum
        weights = dict(DEFAULT_DRIFT_WEIGHTS)
        if not has_target:
            # Re-normalize weights if target is not available
            target_w = weights.pop("target", 0.10)
            remaining_w_sum = sum(weights.values())
            for k in weights:
                weights[k] = weights[k] / remaining_w_sum

        composite_score = (
            weights.get("schema", 0.20) * schema_score +
            weights.get("numeric_distribution", 0.25) * num_score +
            weights.get("categorical_distribution", 0.20) * cat_score +
            weights.get("missingness", 0.10) * miss_score +
            weights.get("cardinality", 0.05) * card_score +
            weights.get("correlation", 0.10) * corr_score +
            (weights.get("target", 0.10) * target_score if has_target else 0.0)
        )
        final_score = float(round(max(0.0, min(100.0, composite_score)), 2))

        # 4. Severity and Alert Level Mapping
        if final_score <= 20.0:
            severity = SEVERITY_LOW
            alert_level = ALERT_NO_ALERT
        elif final_score <= 40.0:
            severity = SEVERITY_MODERATE
            alert_level = ALERT_INFO
        elif final_score <= 70.0:
            severity = SEVERITY_HIGH
            alert_level = ALERT_WARNING
        else:
            severity = SEVERITY_CRITICAL
            alert_level = ALERT_CRITICAL

        # 5. Sort top drifted features by severity priority
        status_priority = {
            STATUS_CRITICAL: 5,
            STATUS_HIGH: 4,
            STATUS_MODERATE: 3,
            STATUS_LOW: 2,
            STATUS_INSUFFICIENT_DATA: 1,
            STATUS_NO_DRIFT: 0,
            STATUS_NOT_TESTABLE: 0
        }
        sorted_features = sorted(
            feature_results,
            key=lambda x: (
                status_priority.get(x.get("status", ""), 0),
                x.get("psi") or 0.0,
                x.get("js_divergence") or 0.0,
                abs(x.get("missingness", {}).get("delta_pct", 0.0))
            ),
            reverse=True
        )

        # 6. Quality & Risk Snapshot Deltas from Phase 12
        quality_change = None
        risk_change = None
        if ref_snapshot and cur_snapshot:
            ref_q = ref_snapshot.get("quality_score")
            cur_q = cur_snapshot.get("quality_score")
            if ref_q is not None and cur_q is not None:
                quality_change = {
                    "reference_quality_score": round(float(ref_q), 2),
                    "current_quality_score": round(float(cur_q), 2),
                    "quality_score_delta": round(float(cur_q - ref_q), 2),
                    "label": "QUALITY_SCORE_CHANGE"
                }

            ref_risk = ref_snapshot.get("risk_snapshot", {})
            cur_risk = cur_snapshot.get("risk_snapshot", {})
            if ref_risk or cur_risk:
                r_ref_score = ref_risk.get("risk_score")
                r_cur_score = cur_risk.get("risk_score")
                risk_change = {
                    "reference_risk_score": r_ref_score,
                    "current_risk_score": r_cur_score,
                    "risk_score_delta": round(float(r_cur_score - r_ref_score), 2) if (r_ref_score and r_cur_score) else None
                }

        # 7. Evidence-Based Recommendations
        recommendations = cls._generate_recommendations(
            schema_drift=schema_drift,
            missingness_drift=missingness_drift,
            cardinality_drift=cardinality_drift,
            correlation_drift=correlation_drift,
            target_drift=target_drift,
            high_features=high_drifted_features,
            severity=severity
        )

        # 8. Human-readable summary
        summary = (
            f"Drift assessment for Current ({detection_result.get('current_version_id')}) vs Reference ({detection_result.get('reference_version_id')}): "
            f"Overall Drift Score is {final_score}/100 ({severity} severity, {alert_level}). "
            f"{len(drifted_features)} of {len(feature_results)} tested features exhibit distribution shifts "
            f"({len(high_drifted_features)} high severity)."
        )

        return {
            "drift_score": final_score,
            "severity": severity,
            "alert_level": alert_level,
            "summary": summary,
            "weights_used": weights,
            "component_scores": {
                "schema": round(schema_score, 2),
                "numeric_distribution": round(num_score, 2),
                "categorical_distribution": round(cat_score, 2),
                "missingness": round(miss_score, 2),
                "cardinality": round(card_score, 2),
                "correlation": round(corr_score, 2),
                "target": round(target_score, 2) if has_target else None
            },
            "statistics": {
                "total_features_tested": len(feature_results),
                "numeric_features_tested": len(numeric_features),
                "categorical_features_tested": len(categorical_features),
                "features_with_drift": len(drifted_features),
                "features_high_drift": len(high_drifted_features),
                "features_insufficient_data": len(insufficient_data_features)
            },
            "top_drifted_features": sorted_features[:8],
            "quality_change": quality_change,
            "risk_change": risk_change,
            "recommendations": recommendations,
            "statistical_limitations": MANDATORY_STATISTICAL_LIMITATIONS
        }

    @classmethod
    def _generate_recommendations(
        cls,
        schema_drift: Dict[str, Any],
        missingness_drift: Dict[str, Any],
        cardinality_drift: Dict[str, Any],
        correlation_drift: Dict[str, Any],
        target_drift: Dict[str, Any],
        high_features: List[Dict[str, Any]],
        severity: str
    ) -> List[Dict[str, str]]:
        """Generates evidence-based, actionable recommendations using non-causal language."""
        recs = []

        if schema_drift.get("removed_columns"):
            recs.append({
                "type": "SCHEMA_COMPATIBILITY",
                "priority": "HIGH",
                "recommendation": f"Verify downstream model pipeline inputs; {len(schema_drift['removed_columns'])} column(s) were removed: {schema_drift['removed_columns'][:3]}."
            })

        if schema_drift.get("added_columns"):
            recs.append({
                "type": "SCHEMA_EXPANSION",
                "priority": "MEDIUM",
                "recommendation": f"{len(schema_drift['added_columns'])} new column(s) detected. Ensure data preparation steps properly handle or ignore unexpected schema fields."
            })

        if abs(missingness_drift.get("delta_pct", 0.0)) >= 10.0:
            recs.append({
                "type": "MISSINGNESS_MONITORING",
                "priority": "HIGH",
                "recommendation": f"Global missingness shifted by {missingness_drift.get('delta_pct')}%. Investigate upstream collection pipelines for unpopulated fields."
            })

        if cardinality_drift.get("category_explosions_count", 0) > 0:
            recs.append({
                "type": "CARDINALITY_EXPANSION",
                "priority": "MEDIUM",
                "recommendation": f"Rapid cardinality expansion detected in {cardinality_drift['category_explosions_count']} feature(s). Inspect one-hot/categorical encoding boundaries."
            })

        if correlation_drift.get("shifted_pairs_count", 0) >= 3:
            recs.append({
                "type": "CORRELATION_STRUCTURE",
                "priority": "MEDIUM",
                "recommendation": f"{correlation_drift['shifted_pairs_count']} feature pair correlations shifted substantially (max delta: {correlation_drift['max_correlation_delta']}). Review feature interaction assumptions."
            })

        if target_drift.get("drift_detected"):
            recs.append({
                "type": "TARGET_DISTRIBUTION",
                "priority": "HIGH",
                "recommendation": f"Target variable '{target_drift.get('target_column')}' distribution changed significantly. Confirm whether evaluation benchmarks remain representative."
            })

        if high_features:
            top_names = [f["feature"] for f in high_features[:3]]
            recs.append({
                "type": "FEATURE_DISTRIBUTION",
                "priority": "HIGH" if severity in [SEVERITY_HIGH, SEVERITY_CRITICAL] else "MEDIUM",
                "recommendation": f"High statistical shift observed in features: {', '.join(top_names)}. Investigate population source changes; consider retraining only after validating impact on actual model metrics."
            })

        if not recs:
            recs.append({
                "type": "MONITORING_STATUS",
                "priority": "LOW",
                "recommendation": "Dataset distributions appear consistent with baseline reference. Continue regular scheduled monitoring."
            })

        return recs
