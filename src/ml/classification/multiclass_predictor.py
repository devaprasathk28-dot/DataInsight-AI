import joblib
import pandas as pd
from src.core.paths import (
    MULTICLASS_MODEL_FILE,
    MULTICLASS_METRICS_CSV,
    MULTICLASS_CONFUSION_MATRIX_CSV,
    MULTICLASS_PER_CLASS_CSV
)
from src.core.schema import FEATURE_COLS_V2
from src.analyzers.dataset_analyzer import DatasetAnalyzer
from src.ml.classification.generate_multiclass_dataset import MULTICLASS_LABELS

class MulticlassReadinessPredictor:
    """Inference engine for prototype 5-tier multiclass ML readiness classification."""

    def __init__(self, model_dict=None):
        if model_dict is None:
            model_dict = self.load_champion_model()

        if isinstance(model_dict, dict):
            self.model = model_dict.get("model")
            self.model_name = model_dict.get("name", "Prototype Multiclass Classifier")
            self.class_labels = model_dict.get("class_labels", MULTICLASS_LABELS)
        else:
            self.model = model_dict
            self.model_name = "Prototype Multiclass Classifier"
            self.class_labels = MULTICLASS_LABELS

    @classmethod
    def load_champion_model(cls):
        if MULTICLASS_MODEL_FILE.exists():
            try:
                return joblib.load(MULTICLASS_MODEL_FILE)
            except Exception as e:
                print(f"Warning: Failed to load multiclass model from {MULTICLASS_MODEL_FILE}: {e}")
                return None
        return None

    def predict_from_features(self, features_v2):
        if self.model is None:
            # Fallback heuristics
            missing = features_v2.get("missing_percentage", 0.0)
            dup = features_v2.get("duplicate_percentage", 0.0)
            if missing < 5 and dup < 2:
                cid = 4
            elif missing < 12 and dup < 5:
                cid = 3
            elif missing < 20 and dup < 10:
                cid = 2
            elif missing < 30:
                cid = 1
            else:
                cid = 0

            label = MULTICLASS_LABELS.get(cid, "MODERATE")
            class_probabilities = {MULTICLASS_LABELS[i]: (0.85 if i == cid else 0.0375) for i in range(5)}
        else:
            input_df = pd.DataFrame([features_v2], columns=FEATURE_COLS_V2)
            cid = int(self.model.predict(input_df)[0])
            label = self.class_labels.get(cid, str(cid))

            if hasattr(self.model, "predict_proba"):
                probas = self.model.predict_proba(input_df)[0]
                classes = list(getattr(self.model, "classes_", range(len(probas))))
                class_probabilities = {}
                for idx, c in enumerate(classes):
                    c_name = self.class_labels.get(int(c), str(c))
                    class_probabilities[c_name] = round(float(probas[idx]), 4)
            else:
                class_probabilities = {self.class_labels.get(i, str(i)): (1.0 if i == cid else 0.0) for i in range(5)}

        return {
            "class_id": cid,
            "prediction": label,
            "class_probabilities": class_probabilities,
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
    def get_multiclass_model_comparisons():
        if MULTICLASS_METRICS_CSV.exists():
            try:
                df = pd.read_csv(MULTICLASS_METRICS_CSV)
                return df.to_dict(orient="records")
            except Exception:
                return []
        return []

    @staticmethod
    def get_multiclass_confusion_matrix():
        if MULTICLASS_CONFUSION_MATRIX_CSV.exists():
            try:
                df = pd.read_csv(MULTICLASS_CONFUSION_MATRIX_CSV, index_col=0)
                return df.to_dict()
            except Exception:
                return {}
        return {}

    @staticmethod
    def get_multiclass_per_class_metrics():
        if MULTICLASS_PER_CLASS_CSV.exists():
            try:
                df = pd.read_csv(MULTICLASS_PER_CLASS_CSV)
                return df.to_dict(orient="records")
            except Exception:
                return []
        return []
