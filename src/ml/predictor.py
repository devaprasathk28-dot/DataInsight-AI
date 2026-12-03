import pandas as pd
from src.core.schema import FEATURE_COLS
from src.services.model_service import ModelService
from src.analyzers.dataset_analyzer import DatasetAnalyzer

class QualityPredictor:
    """Predicts overall dataset quality score from raw CSV or feature dict."""

    def __init__(self, model=None):
        self.model = model or ModelService.load_model()

    def predict_from_features(self, features):
        if self.model is None:
            # Fallback to mean dimension score if model is unavailable
            from src.services.quality_service import QualityService
            dims = QualityService.compute_quality_dimensions(features)
            score = sum(dims.values()) / 4.0
        else:
            input_df = pd.DataFrame([features], columns=FEATURE_COLS)
            score = float(self.model.predict(input_df)[0])
            score = max(0.0, min(100.0, score))

        if score >= 90:
            category = "Excellent"
        elif score >= 75:
            category = "Good"
        elif score >= 50:
            category = "Average"
        else:
            category = "Poor"

        return {
            "quality_score": round(score, 2),
            "category": category
        }

    def predict_from_csv(self, csv_path):
        features = DatasetAnalyzer.analyze(csv_path)
        prediction = self.predict_from_features(features)
        return {
            "features": features,
            **prediction
        }
