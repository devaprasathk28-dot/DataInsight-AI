import pandas as pd
import numpy as np

# Optional SHAP import with fallback handling
try:
    import shap
    HAS_SHAP = True
except ImportError:
    shap = None
    HAS_SHAP = False

from src.core.schema import FEATURE_COLS_V1, FEATURE_COLS_V2
from src.services.model_service import ModelService
from src.ml.classification.binary_predictor import BinaryReadinessPredictor
from src.ml.classification.multiclass_predictor import MulticlassReadinessPredictor
from src.ml.classification.multilabel_predictor import MultilabelRiskPredictor

class ExplainabilityEngine:
    """Unified Explainable AI (XAI) engine across all four DataInsight AI ML paradigms."""

    @staticmethod
    def is_shap_available():
        return HAS_SHAP

    @classmethod
    def compute_global_importance(cls, model, feature_names):
        """Extracts global feature importances using model-native attributes or SHAP summary."""
        importances = []
        
        # Unwrap dictionary container if model is loaded as dict
        if isinstance(model, dict):
            model = model.get("model")

        if model is None:
            # Fallback uniform importances if model is uninitialized
            n = len(feature_names)
            return [{"feature": f, "importance": round(1.0 / n, 4), "percentage": round(100.0 / n, 2)} for f in feature_names[:10]]

        raw_importances = None

        if hasattr(model, "feature_importances_"):
            raw_importances = model.feature_importances_
        elif hasattr(model, "coef_"):
            coef = np.asarray(model.coef_)
            if coef.ndim == 1:
                raw_importances = np.abs(coef)
            elif coef.ndim == 2:
                raw_importances = np.mean(np.abs(coef), axis=0)
            else:
                raw_importances = np.abs(coef.flatten()[:len(feature_names)])
        elif hasattr(model, "estimators_"):  # MultiOutputClassifier or BinaryRelevance
            est_importances = []
            for est in model.estimators_:
                if hasattr(est, "feature_importances_"):
                    est_importances.append(est.feature_importances_)
                elif hasattr(est, "coef_"):
                    c = np.asarray(est.coef_)
                    if c.ndim == 1:
                        est_importances.append(np.abs(c))
                    else:
                        est_importances.append(np.mean(np.abs(c), axis=0))
            if est_importances:
                raw_importances = np.mean(est_importances, axis=0)

        if raw_importances is None or not hasattr(raw_importances, "__len__") or len(raw_importances) != len(feature_names):
            # Fallback heuristic weighting
            raw_importances = np.linspace(1.0, 0.1, len(feature_names))

        total_imp = np.sum(raw_importances) if np.sum(raw_importances) > 0 else 1.0
        
        sorted_pairs = sorted(
            zip(feature_names, raw_importances),
            key=lambda x: x[1],
            reverse=True
        )

        for feat, val in sorted_pairs:
            pct = float((val / total_imp) * 100.0)
            importances.append({
                "feature": feat,
                "importance": round(float(val), 4),
                "percentage": round(pct, 2)
            })

        return importances

    @classmethod
    def compute_local_explanation(cls, model, sample_features_dict, feature_names, model_type="multiclass"):
        """
        Computes local feature contribution weights for a specific dataset prediction.
        Uses SHAP TreeExplainer if compatible, otherwise uses model-native contribution fallback.
        """
        # Unwrap dictionary container if model is loaded as dict
        if isinstance(model, dict):
            model = model.get("model")

        input_df = pd.DataFrame([sample_features_dict], columns=feature_names)
        contributions = []
        shap_used = False

        # Attempt SHAP TreeExplainer for tree models
        if HAS_SHAP and model is not None:
            try:
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(input_df)

                if isinstance(shap_values, list):  # Multiclass or MultiOutput SHAP output
                    # Take max magnitude across classes
                    vals = np.mean([np.abs(sv[0]) for sv in shap_values], axis=0)
                elif isinstance(shap_values, np.ndarray):
                    if len(shap_values.shape) == 3:
                        vals = np.abs(shap_values[0, :, 0])
                    elif len(shap_values.shape) == 2:
                        vals = shap_values[0]
                    else:
                        vals = shap_values
                else:
                    vals = None

                if vals is not None and len(vals) == len(feature_names):
                    shap_used = True
                    for idx, feat in enumerate(feature_names):
                        weight = float(vals[idx])
                        contributions.append({
                            "feature": feat,
                            "value": float(sample_features_dict.get(feat, 0.0)),
                            "contribution": round(weight, 4),
                            "direction": "Supporting Risk" if weight > 0 else "Reducing Risk"
                        })
            except Exception as e:
                # SHAP fallback
                shap_used = False

        if not shap_used:
            # Fallback Local Contribution Calculation
            global_imps = cls.compute_global_importance(model, feature_names)
            imp_map = {item["feature"]: item["importance"] for item in global_imps}

            for feat in feature_names:
                val = float(sample_features_dict.get(feat, 0.0))
                imp = imp_map.get(feat, 0.01)
                
                # Normalize contribution direction
                if "missing" in feat or "duplicate" in feat or "outlier" in feat or "imbalance" in feat or "zero_variance" in feat:
                    weight = val * imp / (val + 1.0)
                    direction = "Increasing Health Risk" if val > 5.0 else "Healthy Range"
                else:
                    weight = imp * (1.0 if val > 0 else -0.5)
                    direction = "Favorable Quality Metric"

                contributions.append({
                    "feature": feat,
                    "value": round(val, 4),
                    "contribution": round(float(weight), 4),
                    "direction": direction
                })

        # Sort contributions by magnitude
        contributions = sorted(contributions, key=lambda x: abs(x["contribution"]), reverse=True)
        return contributions, shap_used

    @staticmethod
    def generate_dataset_evidence(features):
        """Maps raw profiling features into structured dataset evidence metrics."""
        return [
            {
                "metric": "Missing Values Percentage",
                "value": f"{features.get('missing_percentage', 0.0):.2f}%",
                "impact": "High Risk" if features.get('missing_percentage', 0) > 15 else "Low Risk",
                "description": "Proportion of missing cells across dataset."
            },
            {
                "metric": "Duplicate Rows Percentage",
                "value": f"{features.get('duplicate_percentage', 0.0):.2f}%",
                "impact": "High Risk" if features.get('duplicate_percentage', 0) > 10 else "Low Risk",
                "description": "Proportion of identical duplicate record rows."
            },
            {
                "metric": "Outlier Distortion Rate",
                "value": f"{features.get('outlier_percentage', 0.0):.2f}%",
                "impact": "Moderate Risk" if features.get('outlier_percentage', 0) > 12 else "Low Risk",
                "description": "Proportion of values exceeding 3 IQR numerical bounds."
            },
            {
                "metric": "Class Imbalance Ratio",
                "value": f"{features.get('class_imbalance', 0.0):.2f}%",
                "impact": "High Risk" if features.get('class_imbalance', 0) > 60 else "Balanced",
                "description": "Disparity between majority and minority target classes."
            },
            {
                "metric": "Zero Variance Columns",
                "value": str(int(features.get('zero_variance_columns', 0))),
                "impact": "Critical Risk" if features.get('zero_variance_columns', 0) > 0 else "Clean",
                "description": "Columns containing completely constant uninformative values."
            },
            {
                "metric": "Redundant Feature Ratio",
                "value": f"{features.get('redundant_feature_ratio', 0.0) * 100.0:.2f}%",
                "impact": "High Risk" if features.get('redundant_feature_ratio', 0) > 0.20 else "Low Risk",
                "description": "Pairwise multicollinearity redundancy ratio (|r| > 0.85)."
            }
        ]

    @staticmethod
    def explain_risk_consensus(risk_consensus_list):
        """Generates detailed diagnostic explanations for Rule Engine vs ML Model consensus statuses."""
        explanations = []
        for item in risk_consensus_list:
            r_name = item.get("risk_name")
            status = item.get("consensus")
            prob = item.get("ml_probability", 0.0)
            r_flag = item.get("rule_engine_flag", False)
            m_flag = item.get("ml_model_flag", False)

            if status == "AGREEMENT":
                if r_flag and m_flag:
                    text = f"High Confidence Risk ({r_name}): Deterministic rule threshold and ML model prediction ({prob * 100:.1f}%) both identified significant risk."
                else:
                    text = f"Confirmed Clean ({r_name}): Both rule thresholds and ML model confirmed healthy status."
            elif status == "RULE_ONLY":
                text = f"Deterministic Rule Trigger ({r_name}): Static rule threshold fired, but ML model predicted safe probability ({prob * 100:.1f}%). Re-evaluate hard cutoff."
            elif status == "ML_ONLY":
                text = f"Latent ML Pattern Detection ({r_name}): ML model detected subtle feature interaction risk ({prob * 100:.1f}%) missed by single-column rules."
            else:  # REVIEW
                text = f"Human Audit Required ({r_name}): Borderline ML probability ({prob * 100:.1f}%) creates uncertainty. Inspect underlying feature distributions."

            explanations.append({
                "risk_name": r_name,
                "consensus_status": status,
                "explanation": text,
                "recommendation": "Inspect dataset columns" if "Risk" in text or "Audit" in text else "No action required"
            })
        return explanations

    @classmethod
    def explain_prediction(cls, model_type, features_v1, features_v2):
        """
        Unified XAI entry point returning comprehensive explanation payload for any ML paradigm.
        
        Supported model_types: 'regression', 'binary', 'multiclass', 'multilabel'.
        """
        features_dict = features_v2 if model_type in ["binary", "multiclass", "multilabel"] else features_v1
        feature_names = FEATURE_COLS_V2 if model_type in ["binary", "multiclass", "multilabel"] else FEATURE_COLS_V1

        # Load appropriate model
        if model_type == "regression":
            model = ModelService.load_model()
            prediction_label = "Quality Score Prediction"
        elif model_type == "binary":
            predictor = BinaryReadinessPredictor()
            model = predictor.model
            prediction = predictor.predict_from_features(features_v2)
            prediction_label = prediction.get("prediction", "ML_READY")
        elif model_type == "multiclass":
            predictor = MulticlassReadinessPredictor()
            model = predictor.model
            prediction = predictor.predict_from_features(features_v2)
            prediction_label = prediction.get("prediction", "MODERATE")
        elif model_type == "multilabel":
            predictor = MultilabelRiskPredictor()
            model = predictor.model
            prediction = predictor.predict_from_features(features_v2)
            prediction_label = f"{len(prediction.get('detected_risks', []))} Risks Detected"
        else:
            raise ValueError(f"Unsupported model_type: '{model_type}'")

        global_importances = cls.compute_global_importance(model, feature_names)
        local_contributions, shap_used = cls.compute_local_explanation(
            model, features_dict, feature_names, model_type=model_type
        )
        evidence = cls.generate_dataset_evidence(features_dict)

        # Risk consensus explanation if multilabel
        consensus_explanations = []
        if model_type == "multilabel":
            multilabel_predictor = MultilabelRiskPredictor()
            ml_prediction = multilabel_predictor.predict_from_features(features_v2)
            # Create dummy rule risk map
            dummy_rule_risks = {
                "missing_risk": {"level": "High" if features_v2.get("missing_percentage", 0) >= 10 else "Low"},
                "duplicate_risk": {"level": "High" if features_v2.get("duplicate_percentage", 0) >= 5 else "Low"},
                "outlier_risk": {"level": "High" if features_v2.get("outlier_percentage", 0) >= 10 else "Low"},
                "imbalance_risk": {"level": "High" if features_v2.get("class_imbalance", 0) >= 50 else "Low"},
                "correlation_risk": {"level": "High" if features_v2.get("redundant_feature_ratio", 0) >= 0.15 else "Low"},
                "variance_risk": {"level": "High" if features_v2.get("zero_variance_columns", 0) >= 1 else "Low"},
            }
            consensus_list = MultilabelRiskPredictor.compute_risk_consensus(dummy_rule_risks, ml_prediction)
            consensus_explanations = cls.explain_risk_consensus(consensus_list)

        return {
            "model_type": model_type,
            "prediction": prediction_label,
            "shap_enabled": shap_used,
            "explanation_method": "SHAP TreeExplainer" if shap_used else "Feature Weight Contribution Fallback",
            "global_feature_importance": global_importances[:10],
            "local_feature_contributions": local_contributions[:10],
            "dataset_evidence": evidence,
            "risk_consensus_explanations": consensus_explanations
        }
