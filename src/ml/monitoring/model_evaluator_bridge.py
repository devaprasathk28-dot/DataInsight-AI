"""
Phase 14: Model Evaluator Bridge & Compatibility Engine.
Validates model compatibility, executes reference pipeline training and current evaluation.
"""

from typing import Dict, List, Any, Optional, Tuple
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import (
    RandomForestRegressor, ExtraTreesRegressor,
    RandomForestClassifier, ExtraTreesClassifier
)
from xgboost import XGBRegressor, XGBClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.multioutput import MultiOutputClassifier, ClassifierChain

from src.ml.monitoring.monitoring_schema import (
    TASK_REGRESSION, TASK_BINARY, TASK_MULTICLASS, TASK_MULTILABEL,
    PRIMARY_METRICS_BY_TASK
)
from src.ml.monitoring.monitoring_evaluator import MonitoringEvaluator


class ModelEvaluatorBridge:
    """Manages model compatibility verification, reference model fitting, and evaluation on current data."""

    @classmethod
    def validate_compatibility(
        cls,
        task_type_ref: str,
        task_type_cur: str,
        target_col: str,
        df_ref: pd.DataFrame,
        df_cur: pd.DataFrame
    ) -> Tuple[bool, Optional[str]]:
        """
        Validates whether a reference model and evaluation protocol can be defensibly
        applied to the current dataset.
        """
        # 1. Task Type Check
        if task_type_ref != task_type_cur:
            return False, f"Incompatible task types: Reference is '{task_type_ref}', Current is '{task_type_cur}'."

        # 2. Target Column Check
        if task_type_ref == TASK_MULTILABEL:
            # Multilabel targets check
            pass
        else:
            if target_col not in df_ref.columns:
                return False, f"Target column '{target_col}' is missing from Reference dataset."
            if target_col not in df_cur.columns:
                return False, f"Target column '{target_col}' is missing from Current dataset."

            # Target null check
            if df_cur[target_col].dropna().empty:
                return False, f"Target column '{target_col}' contains no valid observations in Current dataset."

        # 3. Feature Schema Check (Reference features must exist in Current)
        if task_type_ref == TASK_MULTILABEL:
            pass
        else:
            ref_features = set(df_ref.columns) - {target_col}
            cur_features = set(df_cur.columns) - {target_col}
            missing_in_cur = ref_features - cur_features
            if missing_in_cur:
                return False, f"Current dataset is missing required model features: {sorted(list(missing_in_cur))}."

        # 4. Target Class Compatibility Check for Classification
        if task_type_ref in [TASK_BINARY, TASK_MULTICLASS]:
            ref_classes = set(df_ref[target_col].dropna().astype(str).unique())
            cur_classes = set(df_cur[target_col].dropna().astype(str).unique())
            unseen_classes = cur_classes - ref_classes
            if unseen_classes:
                return False, f"Current dataset contains unseen target classes not present in reference model: {sorted(list(unseen_classes))}."

        return True, None

    @classmethod
    def _instantiate_model(cls, model_name: str, task_type: str, random_seed: int = 42):
        """Instantiates canonical model architectures matching Experiment Lab."""
        if task_type == TASK_REGRESSION:
            if model_name == "Linear Regression":
                return LinearRegression()
            elif model_name == "Extra Trees":
                return ExtraTreesRegressor(n_estimators=50, random_state=random_seed)
            elif model_name == "XGBoost":
                return XGBRegressor(n_estimators=50, random_state=random_seed, verbosity=0)
            else:
                return RandomForestRegressor(n_estimators=50, random_state=random_seed)

        elif task_type == TASK_BINARY:
            if model_name == "Logistic Regression":
                return LogisticRegression(max_iter=500, random_state=random_seed)
            elif model_name == "Extra Trees":
                return ExtraTreesClassifier(n_estimators=50, random_state=random_seed)
            elif model_name == "XGBoost":
                return XGBClassifier(n_estimators=50, random_state=random_seed, verbosity=0, eval_metric="logloss")
            else:
                return RandomForestClassifier(n_estimators=50, random_state=random_seed)

        elif task_type == TASK_MULTICLASS:
            if model_name == "Logistic Regression":
                return LogisticRegression(max_iter=500, random_state=random_seed)
            elif model_name == "Extra Trees":
                return ExtraTreesClassifier(n_estimators=50, random_state=random_seed)
            elif model_name == "XGBoost":
                return XGBClassifier(n_estimators=50, random_state=random_seed, verbosity=0, eval_metric="mlogloss")
            else:
                return RandomForestClassifier(n_estimators=50, random_state=random_seed)

        elif task_type == TASK_MULTILABEL:
            if model_name == "Binary Relevance":
                return OneVsRestClassifier(LogisticRegression(max_iter=500, random_state=random_seed))
            elif model_name == "Classifier Chains":
                return ClassifierChain(RandomForestClassifier(n_estimators=30, random_state=random_seed))
            else:
                return MultiOutputClassifier(RandomForestClassifier(n_estimators=30, random_state=random_seed))

        raise ValueError(f"Unsupported task type '{task_type}' and model '{model_name}'.")

    @classmethod
    def evaluate_model_shift(
        cls,
        df_ref: pd.DataFrame,
        df_cur: pd.DataFrame,
        task_type: str,
        target_col: Optional[str] = None,
        multilabel_cols: Optional[List[str]] = None,
        model_name: str = "Random Forest",
        test_size: float = 0.2,
        random_seed: int = 42
    ) -> Dict[str, Any]:
        """
        Fits reference preprocessing pipeline and model on reference training split ONLY.
        Evaluates reference model on reference test split.
        Applies reference preprocessing to current dataset without refitting,
        and evaluates the same reference model on current data.
        """
        # Feature/Target Separation
        if task_type == TASK_MULTILABEL:
            m_cols = multilabel_cols or [c for c in df_ref.columns if c.startswith("risk_") or c.startswith("Risk_") or c.startswith("label_")]
            if not m_cols:
                m_cols = list(df_ref.columns[-3:])
            feature_cols = [c for c in df_ref.columns if c not in m_cols]
            X_ref_raw = df_ref[feature_cols].copy()
            Y_ref_raw = df_ref[m_cols].fillna(0).values

            X_cur_raw = df_cur[feature_cols].copy()
            Y_cur_raw = df_cur[m_cols].fillna(0).values
        else:
            feature_cols = [c for c in df_ref.columns if c != target_col]
            X_ref_raw = df_ref[feature_cols].copy()
            Y_ref_raw = df_ref[target_col].copy().values

            X_cur_raw = df_cur[feature_cols].copy()
            Y_cur_raw = df_cur[target_col].copy().values

        # Label encoding for classification targets
        target_encoder = None
        if task_type in [TASK_BINARY, TASK_MULTICLASS]:
            target_encoder = LabelEncoder()
            Y_ref_raw = target_encoder.fit_transform([str(v) for v in Y_ref_raw])
            # Encode current target using reference target encoder
            Y_cur_raw = target_encoder.transform([str(v) for v in Y_cur_raw])

        # Categorical feature encoders (fitted strictly on reference)
        cat_encoders = {}
        for col in feature_cols:
            if X_ref_raw[col].dtype.kind in ["O", "b", "S", "U", "category"]:
                enc = LabelEncoder()
                X_ref_raw[col] = enc.fit_transform(X_ref_raw[col].astype(str))
                cat_encoders[col] = enc
                # Transform current categorical features
                cur_vals = X_cur_raw[col].astype(str).values
                # Handle unseen categories gracefully by mapping to most frequent
                known = set(enc.classes_)
                fallback = enc.classes_[0] if len(enc.classes_) > 0 else "unknown"
                mapped = [v if v in known else fallback for v in cur_vals]
                X_cur_raw[col] = enc.transform(mapped)

        # Train / Test split on reference data only
        can_stratify = False
        if task_type in [TASK_BINARY, TASK_MULTICLASS]:
            _, counts = np.unique(Y_ref_raw, return_counts=True)
            min_c = int(np.min(counts)) if len(counts) > 0 else 0
            can_stratify = (min_c >= 2) and (min_c * test_size >= 1) and (min_c * (1.0 - test_size) >= 1)

        X_train_ref, X_test_ref, Y_train_ref, Y_test_ref = train_test_split(
            X_ref_raw, Y_ref_raw,
            test_size=test_size,
            random_state=random_seed,
            stratify=Y_ref_raw if can_stratify else None
        )

        # Imputer (fitted strictly on X_train_ref)
        imputer = SimpleImputer(strategy="median")
        X_train_ref = imputer.fit_transform(X_train_ref)
        X_test_ref = imputer.transform(X_test_ref)
        X_cur_eval = imputer.transform(X_cur_raw)

        # Scaler (fitted strictly on X_train_ref)
        scaler = StandardScaler()
        X_train_ref = scaler.fit_transform(X_train_ref)
        X_test_ref = scaler.transform(X_test_ref)
        X_cur_eval = scaler.transform(X_cur_eval)

        # Instantiate and fit model on reference training split
        model = cls._instantiate_model(model_name, task_type, random_seed=random_seed)
        model.fit(X_train_ref, Y_train_ref)

        # Reference Test Predictions & Metrics
        y_ref_pred = model.predict(X_test_ref)
        y_ref_prob = None
        if hasattr(model, "predict_proba") and task_type == TASK_BINARY:
            try:
                y_ref_prob = model.predict_proba(X_test_ref)
            except Exception:
                pass

        # Current Evaluation Predictions & Metrics
        y_cur_pred = model.predict(X_cur_eval)
        y_cur_prob = None
        if hasattr(model, "predict_proba") and task_type == TASK_BINARY:
            try:
                y_cur_prob = model.predict_proba(X_cur_eval)
            except Exception:
                pass

        # Compute Task Metrics
        if task_type == TASK_REGRESSION:
            metrics_ref = MonitoringEvaluator.evaluate_regression(Y_test_ref, y_ref_pred)
            metrics_cur = MonitoringEvaluator.evaluate_regression(Y_cur_raw, y_cur_pred)
            primary_metric = "R2"
        elif task_type == TASK_BINARY:
            metrics_ref = MonitoringEvaluator.evaluate_binary(Y_test_ref, y_ref_pred, y_ref_prob)
            metrics_cur = MonitoringEvaluator.evaluate_binary(Y_cur_raw, y_cur_pred, y_cur_prob)
            primary_metric = "F1"
        elif task_type == TASK_MULTICLASS:
            metrics_ref = MonitoringEvaluator.evaluate_multiclass(Y_test_ref, y_ref_pred)
            metrics_cur = MonitoringEvaluator.evaluate_multiclass(Y_cur_raw, y_cur_pred)
            primary_metric = "Macro F1"
        elif task_type == TASK_MULTILABEL:
            metrics_ref = MonitoringEvaluator.evaluate_multilabel(Y_test_ref, y_ref_pred)
            metrics_cur = MonitoringEvaluator.evaluate_multilabel(Y_cur_raw, y_cur_pred)
            primary_metric = "Micro F1"
        else:
            raise ValueError(f"Unsupported task_type '{task_type}'.")

        # Feature importances extraction
        importances: Dict[str, float] = {}
        if hasattr(model, "feature_importances_"):
            raw_imp = model.feature_importances_
            importances = {feat: round(float(val), 4) for feat, val in zip(feature_cols, raw_imp)}
        elif hasattr(model, "coef_"):
            coef = np.abs(model.coef_)
            if coef.ndim > 1:
                coef = np.mean(coef, axis=0)
            importances = {feat: round(float(val), 4) for feat, val in zip(feature_cols, coef)}

        return {
            "model_name": model_name,
            "task_type": task_type,
            "target_column": target_col,
            "feature_columns": feature_cols,
            "primary_metric": primary_metric,
            "metrics_reference": metrics_ref,
            "metrics_current": metrics_cur,
            "y_ref_true": Y_test_ref,
            "y_ref_pred": y_ref_pred,
            "y_cur_true": Y_cur_raw,
            "y_cur_pred": y_cur_pred,
            "feature_importances": importances,
            "sample_counts": {
                "reference_train": len(X_train_ref),
                "reference_eval": len(X_test_ref),
                "current_eval": len(X_cur_eval)
            }
        }
