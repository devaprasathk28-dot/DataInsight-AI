import joblib
import pandas as pd
from src.core.paths import BINARY_MODEL_FILE, BINARY_METRICS_CSV, BINARY_CONFUSION_MATRIX_CSV
from src.core.schema import FEATURE_COLS_V2
from src.analyzers.dataset_analyzer import DatasetAnalyzer

class BinaryReadinessPredictor:
    """Inference engine for prototype binary ML readiness classification."""

    def __init__(self, model_dict=None):
        if model_dict is None:
            model_dict = self.load_champion_model()
        
        if isinstance(model_dict, dict):
            self.model = model_dict.get("model")
            self.model_name = model_dict.get("name", "Prototype Binary Classifier")
        else:
            self.model = model_dict
            self.model_name = "Prototype Binary Classifier"

    @classmethod
    def load_champion_model(cls):
        if BINARY_MODEL_FILE.exists():
            try:
                return joblib.load(BINARY_MODEL_FILE)
            except Exception as e:
                print(f"Warning: Failed to load binary model from {BINARY_MODEL_FILE}: {e}")
                return None
        return None

    def predict_from_features(self, features_v2):
        if self.model is None:
            # Fallback heuristic if model file is unavailable
            missing = features_v2.get("missing_percentage", 0.0)
            dup = features_v2.get("duplicate_percentage", 0.0)
            outliers = features_v2.get("outlier_percentage", 0.0)
            is_ready = 1 if (missing < 15 and dup < 10 and outliers < 15) else 0
            proba = 0.85 if is_ready else 0.15
        else:
            input_df = pd.DataFrame([features_v2], columns=FEATURE_COLS_V2)
            is_ready = int(self.model.predict(input_df)[0])
            if hasattr(self.model, "predict_proba"):
                probas = self.model.predict_proba(input_df)[0]
                proba = float(probas[1])
            else:
                proba = float(is_ready)

        label = "ML_READY" if is_ready == 1 else "NOT_ML_READY"

        return {
            "class_id": is_ready,
            "prediction": label,
            "predicted_probability": round(proba, 4),
            "model_name": self.model_name
        }

    def predict_from_csv(self, csv_path):
        analysis = DatasetAnalyzer.analyze(csv_path)
        features_v2 = analysis["features_v2"]
        prediction = self.predict_from_features(features_v2)
        return {
            "analysis": analysis,
            **prediction
        }

    @staticmethod
    def get_binary_model_comparisons():
        if BINARY_METRICS_CSV.exists():
            try:
                df = pd.read_csv(BINARY_METRICS_CSV)
                return df.to_dict(orient="records")
            except Exception:
                return []
        return []

    @staticmethod
    def get_binary_confusion_matrix():
        if BINARY_CONFUSION_MATRIX_CSV.exists():
            try:
                df = pd.read_csv(BINARY_CONFUSION_MATRIX_CSV, index_col=0)
                return df.to_dict()
            except Exception:
                return {}
        return {}
