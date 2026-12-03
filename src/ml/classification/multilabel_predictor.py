import joblib
import pandas as pd
import numpy as np

from src.core.paths import (
    MULTILABEL_MODEL_FILE,
    MULTILABEL_METRICS_CSV,
    MULTILABEL_PER_LABEL_CSV
)
from src.core.schema import FEATURE_COLS_V2
from src.analyzers.dataset_analyzer import DatasetAnalyzer
from src.services.risk_service import RiskService
from src.ml.classification.generate_multilabel_dataset import MULTILABEL_RISK_NAMES

class MultilabelRiskPredictor:
    """Inference engine for prototype 10-label dataset risk classification & risk consensus."""

    def __init__(self, model_dict=None):
        if model_dict is None:
            model_dict = self.load_champion_model()

        if isinstance(model_dict, dict):
            self.model = model_dict.get("model")
            self.model_name = model_dict.get("name", "Prototype Multilabel Classifier")
            self.risk_names = model_dict.get("risk_names", MULTILABEL_RISK_NAMES)
        else:
            self.model = model_dict
            self.model_name = "Prototype Multilabel Classifier"
            self.risk_names = MULTILABEL_RISK_NAMES

    @classmethod
    def load_champion_model(cls):
        if MULTILABEL_MODEL_FILE.exists():
            try:
                return joblib.load(MULTILABEL_MODEL_FILE)
            except Exception as e:
                print(f"Warning: Failed to load multilabel model from {MULTILABEL_MODEL_FILE}: {e}")
                return None
        return None

    def predict_from_features(self, features_v2):
        if self.model is None:
            # Heuristic fallback if model uninitialized
            detected_risks = []
            per_label_probabilities = {}
            per_label_severity = {}

            mapping = {
                "MISSING_VALUES": features_v2.get("missing_percentage", 0) >= 10.0,
                "DUPLICATES": features_v2.get("duplicate_percentage", 0) >= 5.0,
                "OUTLIERS": features_v2.get("outlier_percentage", 0) >= 10.0,
                "CLASS_IMBALANCE": features_v2.get("class_imbalance", 0) >= 50.0,
                "HIGH_CARDINALITY": features_v2.get("high_cardinality_cols", 0) >= 1,
                "HIGH_CORRELATION": features_v2.get("redundant_feature_ratio", 0) >= 0.15,
                "LOW_VARIANCE": features_v2.get("zero_variance_columns", 0) >= 1,
                "SKEWED_FEATURES": features_v2.get("max_skewness", 0) >= 2.0,
                "TARGET_QUALITY_RISK": features_v2.get("target_missing_pct", 0) > 0.0,
                "SMALL_SAMPLE_SIZE": features_v2.get("sample_count", 1000) < 1000,
            }

            for risk, is_active in mapping.items():
                prob = 0.88 if is_active else 0.12
                per_label_probabilities[risk] = prob
                per_label_severity[risk] = "High" if prob > 0.75 else ("Moderate" if prob > 0.4 else "Low")
                if is_active:
                    detected_risks.append(risk)

            return {
                "detected_risks": detected_risks,
                "per_label_probabilities": per_label_probabilities,
                "per_label_severity": per_label_severity,
                "model_name": self.model_name
            }

        input_df = pd.DataFrame([features_v2], columns=FEATURE_COLS_V2)
        preds = self.model.predict(input_df)[0]

        # Calculate per-label probabilities
        probas = []
        if hasattr(self.model, "predict_proba"):
            try:
                raw_p = self.model.predict_proba(input_df)
                if isinstance(raw_p, list):  # MultiOutputClassifier
                    for p in raw_p:
                        probas.append(float(p[0][1]) if p.shape[1] > 1 else float(p[0][0]))
                elif isinstance(raw_p, np.ndarray):
                    probas = [float(val) for val in raw_p[0]]
            except Exception:
                probas = [float(val) for val in preds]
        else:
            probas = [float(val) for val in preds]

        detected_risks = []
        per_label_probabilities = {}
        per_label_severity = {}

        for idx, risk_name in enumerate(self.risk_names):
            val = int(preds[idx])
            prob = round(float(probas[idx]), 4) if idx < len(probas) else float(val)
            per_label_probabilities[risk_name] = prob

            if prob > 0.75:
                sev = "High"
            elif prob > 0.40:
                sev = "Moderate"
            else:
                sev = "Low"
            per_label_severity[risk_name] = sev

            if val == 1 or prob >= 0.5:
                detected_risks.append(risk_name)

        return {
            "detected_risks": detected_risks,
            "per_label_probabilities": per_label_probabilities,
            "per_label_severity": per_label_severity,
            "model_name": self.model_name
        }

    @staticmethod
    def compute_risk_consensus(rule_risks_v1, ml_prediction):
        """
        Risk Consensus Layer comparing Rule Engine output against ML Multilabel predictions.
        
        Consensus Categories:
          - AGREEMENT : Both Rule Engine and ML Model flag risk.
          - RULE_ONLY : Rule Engine flags risk, ML Model does not.
          - ML_ONLY   : ML Model flags risk, Rule Engine does not.
          - REVIEW    : Borderline / Disagreement requiring human audit.
        """
        # Map Rule Engine Risks (V1 features) to the 10 Multilabel risk keys
        rule_risk_map = {
            "MISSING_VALUES": rule_risks_v1.get("missing_risk", {}).get("level", "Low") in ["High", "Moderate"],
            "DUPLICATES": rule_risks_v1.get("duplicate_risk", {}).get("level", "Low") in ["High", "Moderate"],
            "OUTLIERS": rule_risks_v1.get("outlier_risk", {}).get("level", "Low") in ["High", "Moderate"],
            "CLASS_IMBALANCE": rule_risks_v1.get("imbalance_risk", {}).get("level", "Low") in ["High", "Moderate"],
            "HIGH_CARDINALITY": False,
            "HIGH_CORRELATION": rule_risks_v1.get("correlation_risk", {}).get("level", "Low") in ["High", "Moderate"],
            "LOW_VARIANCE": rule_risks_v1.get("variance_risk", {}).get("level", "Low") in ["High", "Moderate"],
            "SKEWED_FEATURES": False,
            "TARGET_QUALITY_RISK": False,
            "SMALL_SAMPLE_SIZE": False
        }

        ml_detected = set(ml_prediction.get("detected_risks", []))
        ml_probs = ml_prediction.get("per_label_probabilities", {})

        consensus_rows = []
        for risk_name in MULTILABEL_RISK_NAMES:
            r_flag = rule_risk_map.get(risk_name, False)
            m_flag = risk_name in ml_detected
            prob = ml_probs.get(risk_name, 0.0)

            if r_flag and m_flag:
                status = "AGREEMENT"
                desc = "Both Rule Engine and ML Model confirmed high risk."
            elif r_flag and not m_flag:
                if prob >= 0.35:
                    status = "REVIEW"
                    desc = "Rule flagged risk, ML model gave borderline probability."
                else:
                    status = "RULE_ONLY"
                    desc = "Deterministic rule flagged risk, ML model predicted safe."
            elif not r_flag and m_flag:
                status = "ML_ONLY"
                desc = "ML model detected subtle feature interaction risk missed by rule thresholds."
            else:
                status = "AGREEMENT"
                desc = "Both Rule Engine and ML Model confirmed clean status."

            consensus_rows.append({
                "risk_name": risk_name,
                "rule_engine_flag": r_flag,
                "ml_model_flag": m_flag,
                "ml_probability": prob,
                "consensus": status,
                "description": desc
            })

        return consensus_rows

    @staticmethod
    def get_multilabel_model_comparisons():
        if MULTILABEL_METRICS_CSV.exists():
            try:
                df = pd.read_csv(MULTILABEL_METRICS_CSV)
                return df.to_dict(orient="records")
            except Exception:
                return []
        return []

    @staticmethod
    def get_multilabel_per_label_metrics():
        if MULTILABEL_PER_LABEL_CSV.exists():
            try:
                df = pd.read_csv(MULTILABEL_PER_LABEL_CSV)
                return df.to_dict(orient="records")
            except Exception:
                return []
        return []
