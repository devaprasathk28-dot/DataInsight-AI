import joblib
import pandas as pd
from src.core.paths import MODEL_FILE, FEATURE_IMPORTANCE_CSV, MODEL_COMPARISON_CSV

class ModelService:
    """Manages model serialization, loading, and output artifact reads."""

    _cached_model = None

    @classmethod
    def load_model(cls, force_reload=False):
        if cls._cached_model is not None and not force_reload:
            return cls._cached_model

        if MODEL_FILE.exists():
            try:
                cls._cached_model = joblib.load(MODEL_FILE)
                return cls._cached_model
            except Exception as e:
                print(f"Warning: Failed to load model from {MODEL_FILE}: {e}")
                return None
        return None

    @staticmethod
    def get_feature_importances():
        if FEATURE_IMPORTANCE_CSV.exists():
            try:
                df = pd.read_csv(FEATURE_IMPORTANCE_CSV)
                return df.to_dict(orient="records")
            except Exception:
                return []
        return []

    @staticmethod
    def get_model_comparisons():
        if MODEL_COMPARISON_CSV.exists():
            try:
                df = pd.read_csv(MODEL_COMPARISON_CSV)
                return df.to_dict(orient="records")
            except Exception:
                return []
        return []
