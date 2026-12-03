import pandas as pd
from src.core.schema import FEATURE_COLS

class QualityService:
    """Computes quality dimension scores, clean potential score, and complexity metrics."""

    @staticmethod
    def compute_quality_dimensions(features):
        missing = features["missing_percentage"]
        dup = features["duplicate_percentage"]
        outliers = features["outlier_percentage"]
        imbalance = features["class_imbalance"]

        completeness_score = max(0.0, min(100.0, 100.0 - missing * 2.5))
        consistency_score = max(0.0, min(100.0, 100.0 - dup * 3.0 - outliers * 0.8))
        balance_score = max(0.0, min(100.0, 100.0 - imbalance))
        reliability_score = max(0.0, min(100.0, 100.0 - (missing * 1.0 + dup * 1.5 + outliers * 1.0)))

        return {
            "completeness": round(completeness_score, 1),
            "consistency": round(consistency_score, 1),
            "balance": round(balance_score, 1),
            "reliability": round(reliability_score, 1)
        }

    @staticmethod
    def compute_overall_and_clean_score(features, model=None):
        dims = QualityService.compute_quality_dimensions(features)
        
        if model is not None:
            input_df = pd.DataFrame([features], columns=FEATURE_COLS)
            overall_score = float(model.predict(input_df)[0])
            overall_score = max(0.0, min(100.0, overall_score))

            clean_features = features.copy()
            clean_features["missing_percentage"] = 0.0
            clean_features["columns_with_missing"] = 0
            clean_features["max_missing_column"] = 0.0
            clean_features["mean_missing_per_column"] = 0.0
            clean_features["duplicate_percentage"] = 0.0
            clean_features["total_duplicate_rows"] = 0
            clean_features["outlier_percentage"] = 0.0
            clean_features["columns_with_outliers"] = 0
            clean_features["max_outlier_column"] = 0.0

            clean_df = pd.DataFrame([clean_features], columns=FEATURE_COLS)
            clean_score = float(model.predict(clean_df)[0])
            clean_score = max(overall_score, min(100.0, clean_score))
        else:
            overall_score = (dims["completeness"] + dims["consistency"] + dims["balance"] + dims["reliability"]) / 4.0
            clean_score = 100.0

        return {
            "overall_score": round(overall_score, 2),
            "clean_score": round(clean_score, 2),
            "improvement": round(clean_score - overall_score, 2),
            **dims
        }

    @staticmethod
    def compute_complexity(features):
        complexity_points = (
            min(25.0, features["feature_count"] * 0.4) +
            min(25.0, (features["sample_count"] / 1000.0) * 0.2) +
            min(20.0, features["missing_percentage"] * 0.5) +
            min(15.0, features["avg_skewness"] * 3.0) +
            min(15.0, features["class_imbalance"] * 0.15)
        )
        complexity_score = min(100.0, max(10.0, complexity_points))
        if complexity_score > 70:
            complexity_label = "Hard Complexity"
        elif complexity_score > 35:
            complexity_label = "Medium Complexity"
        else:
            complexity_label = "Easy Complexity"

        return {
            "score": round(complexity_score, 1),
            "label": complexity_label
        }
