"""
Phase 17: Out-of-Fold (OOF) Calibration Engine.
Generates leakage-free probability predictions using strict cross-validation fold isolation.
All preprocessing (encoding, imputing, scaling) is fitted strictly on the training fold
and applied out-of-fold to the validation fold.
"""

from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer

from src.ml.benchmarking.benchmark_schema import (
    TASK_REGRESSION, TASK_BINARY, TASK_MULTICLASS, TASK_MULTILABEL,
    MINIMUM_EVALUATION_SAMPLES
)
from src.ml.benchmarking.cv_engine import CVEngine
from src.ml.benchmarking.model_candidate_registry import ModelCandidateRegistry
from src.ml.calibration.calibration_schema import ProbabilityType


class OOFCalibrationEngine:
    """Generates out-of-fold probability estimates without data leakage."""

    @classmethod
    def predict_evaluation_set(
        cls,
        df_train: pd.DataFrame,
        df_eval: pd.DataFrame,
        model_name: str,
        task_type: str,
        target_col: Optional[str] = None,
        multilabel_cols: Optional[List[str]] = None,
        random_seed: int = 42
    ) -> Dict[str, Any]:
        """Fit on reference data and evaluate a separate version without refitting."""
        if task_type == TASK_REGRESSION:
            return {"success": False, "message": "Probability calibration is not applicable to regression."}

        if task_type == TASK_MULTILABEL:
            label_cols = multilabel_cols or [
                col for col in df_train.columns
                if col.startswith("risk_") or col.startswith("label_")
            ]
            if not label_cols:
                raise ValueError("No multilabel target columns were specified or detected.")
            feature_cols = [col for col in df_train.columns if col not in label_cols]
            y_train = df_train[label_cols].fillna(0).to_numpy(dtype=int)
            y_eval = df_eval[label_cols].fillna(0).to_numpy(dtype=int)
            class_labels = label_cols
            target_identifier = ",".join(label_cols)
        else:
            if not target_col:
                target_col = "readiness_tier" if "readiness_tier" in df_train.columns else df_train.columns[-1]
            if target_col not in df_eval.columns:
                raise ValueError(f"Evaluation dataset is missing target column '{target_col}'.")
            feature_cols = [col for col in df_train.columns if col != target_col]
            y_train = df_train[target_col].to_numpy()
            y_eval = df_eval[target_col].to_numpy()
            target_identifier = target_col
            class_labels = None

        missing_columns = [col for col in feature_cols if col not in df_eval.columns]
        if missing_columns:
            raise ValueError(f"Evaluation dataset is missing feature columns: {missing_columns}")

        x_train = df_train[feature_cols].copy()
        x_eval = df_eval[feature_cols].copy()
        for col in feature_cols:
            if x_train[col].dtype.kind in ["O", "b", "S", "U", "category"]:
                encoder = LabelEncoder()
                x_train[col] = encoder.fit_transform(x_train[col].astype(str))
                known = set(encoder.classes_)
                fallback = encoder.classes_[0]
                x_eval[col] = encoder.transform([
                    value if value in known else fallback
                    for value in x_eval[col].astype(str)
                ])

        imputer = SimpleImputer(strategy="median")
        x_train_imputed = imputer.fit_transform(x_train)
        x_eval_imputed = imputer.transform(x_eval)
        scaler = StandardScaler()
        x_train_scaled = scaler.fit_transform(x_train_imputed)
        x_eval_scaled = scaler.transform(x_eval_imputed)

        if task_type in [TASK_BINARY, TASK_MULTICLASS]:
            target_encoder = LabelEncoder()
            y_train_encoded = target_encoder.fit_transform([str(value) for value in y_train])
            known_targets = set(target_encoder.classes_)
            unknown_targets = sorted({str(value) for value in y_eval} - known_targets)
            if unknown_targets:
                raise ValueError(
                    "Evaluation dataset contains target classes absent from the reference dataset: "
                    f"{unknown_targets}"
                )
            y_eval_encoded = target_encoder.transform([str(value) for value in y_eval])
            class_labels = [str(value) for value in target_encoder.classes_]
        else:
            y_train_encoded = y_train
            y_eval_encoded = y_eval

        model = ModelCandidateRegistry.instantiate_model(task_type, model_name, random_seed)
        model.fit(x_train_scaled, y_train_encoded)
        raw_probabilities = model.predict_proba(x_eval_scaled)

        if task_type == TASK_BINARY:
            probabilities = np.asarray(raw_probabilities)
            if probabilities.ndim != 2 or probabilities.shape[1] < 2:
                raise ValueError("Binary model did not return probabilities for both classes.")
            positive_index = list(model.classes_).index(1)
            probabilities = probabilities[:, positive_index]
        elif task_type == TASK_MULTICLASS:
            raw_probabilities = np.asarray(raw_probabilities, dtype=float)
            probabilities = np.zeros((len(df_eval), len(class_labels)), dtype=float)
            for source_index, class_value in enumerate(model.classes_):
                probabilities[:, int(class_value)] = raw_probabilities[:, source_index]
        else:
            if isinstance(raw_probabilities, list):
                probabilities = np.column_stack([
                    item[:, list(estimator.classes_).index(1)]
                    for item, estimator in zip(raw_probabilities, model.estimators_)
                ])
            else:
                probabilities = np.asarray(raw_probabilities, dtype=float)

        return {
            "success": True,
            "task_type": task_type,
            "target": target_identifier,
            "probability_type": ProbabilityType.PREDICT_PROBA.value,
            "y_true": np.asarray(y_eval_encoded),
            "y_prob": probabilities,
            "class_labels": class_labels
        }

    @classmethod
    def generate_oof_predictions(
        cls,
        df: pd.DataFrame,
        model_name: str,
        task_type: str,
        target_col: Optional[str] = None,
        multilabel_cols: Optional[List[str]] = None,
        cv_folds: int = 5,
        random_seed: int = 42
    ) -> Dict[str, Any]:
        """
        Executes cross-validation to produce out-of-fold probability predictions.
        Guarantees that no model observation is ever evaluated on its own training data.
        """
        if task_type == TASK_REGRESSION:
            return {
                "success": False,
                "task_type": task_type,
                "probability_type": ProbabilityType.UNAVAILABLE.value,
                "message": "Regression models produce point estimates and do not output calibrated probabilities. Evaluation status: NOT_APPLICABLE.",
                "y_true_oof": None,
                "y_prob_oof": None
            }

        # 1. Feature / Target Separation
        if task_type == TASK_MULTILABEL:
            m_cols = multilabel_cols or [c for c in df.columns if c.startswith("risk_") or c.startswith("label_")]
            if not m_cols:
                m_cols = list(df.columns[-3:])
            feature_cols = [c for c in df.columns if c not in m_cols]
            X_df = df[feature_cols].copy()
            Y_raw = df[m_cols].fillna(0).values.astype(int)
            target_identifier = ",".join(m_cols)
            class_labels = m_cols
        else:
            if not target_col:
                target_col = "readiness_tier" if "readiness_tier" in df.columns else df.columns[-1]
            feature_cols = [c for c in df.columns if c != target_col]
            X_df = df[feature_cols].copy()
            Y_raw = df[target_col].copy().values
            target_identifier = target_col
            class_labels = None

        n_samples = len(df)

        # 2. Check model probability support
        meta = ModelCandidateRegistry.get_model_metadata(task_type, model_name)
        if not meta or not meta.get("supports_proba", False):
            return {
                "success": False,
                "task_type": task_type,
                "probability_type": ProbabilityType.UNAVAILABLE.value,
                "message": f"Candidate model '{model_name}' does not expose predict_proba() for task '{task_type}'.",
                "y_true_oof": None,
                "y_prob_oof": None
            }

        # 3. Cross-Validation Splitter
        splitter, effective_folds = CVEngine.get_cv_splitter(
            task_type=task_type,
            Y=Y_raw,
            cv_folds=cv_folds,
            random_seed=random_seed
        )

        oof_true_list: List[np.ndarray] = []
        oof_prob_list: List[np.ndarray] = []
        fold_diagnostics: List[Dict[str, Any]] = []

        for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(X_df, Y_raw if task_type != TASK_MULTILABEL else None)):
            fold_num = fold_idx + 1
            X_train_fold = X_df.iloc[train_idx].copy()
            X_val_fold = X_df.iloc[val_idx].copy()

            Y_train_fold = Y_raw[train_idx]
            Y_val_fold = Y_raw[val_idx]

            # -------------------------------------------------------------
            # LEAKAGE PREVENTION: FIT ENCODERS / SCALERS SOLELY ON TRAIN
            # -------------------------------------------------------------
            for col in feature_cols:
                if X_train_fold[col].dtype.kind in ["O", "b", "S", "U", "category"]:
                    enc = LabelEncoder()
                    X_train_fold[col] = enc.fit_transform(X_train_fold[col].astype(str))

                    val_vals = X_val_fold[col].astype(str).values
                    known = set(enc.classes_)
                    fallback = enc.classes_[0] if len(enc.classes_) > 0 else "unknown"
                    val_mapped = [v if v in known else fallback for v in val_vals]
                    X_val_fold[col] = enc.transform(val_mapped)

            imputer = SimpleImputer(strategy="median")
            X_train_imp = imputer.fit_transform(X_train_fold)
            X_val_imp = imputer.transform(X_val_fold)

            scaler = StandardScaler()
            X_train_sc = scaler.fit_transform(X_train_imp)
            X_val_sc = scaler.transform(X_val_imp)

            # Target encoding for binary / multiclass
            if task_type in [TASK_BINARY, TASK_MULTICLASS]:
                target_enc = LabelEncoder()
                Y_train_sc = target_enc.fit_transform([str(v) for v in Y_train_fold])
                known_y = set(target_enc.classes_)
                fallback_y = target_enc.classes_[0]
                val_y_mapped = [str(v) if str(v) in known_y else fallback_y for v in Y_val_fold]
                Y_val_sc = target_enc.transform(val_y_mapped)
                if class_labels is None:
                    class_labels = [str(c) for c in target_enc.classes_]
            else:
                Y_train_sc = Y_train_fold
                Y_val_sc = Y_val_fold

            # -------------------------------------------------------------
            # FIT MODEL ON TRAIN FOLD & PREDICT OUT-OF-FOLD
            # -------------------------------------------------------------
            try:
                model_inst = ModelCandidateRegistry.instantiate_model(
                    task_type=task_type,
                    model_name=model_name,
                    random_seed=random_seed + fold_num
                )
                model_inst.fit(X_train_sc, Y_train_sc)

                # Extract probabilities
                if task_type == TASK_BINARY:
                    probs = model_inst.predict_proba(X_val_sc)
                    if probs.ndim == 2 and probs.shape[1] >= 2:
                        y_val_prob = probs[:, 1]
                    else:
                        y_val_prob = probs.ravel()
                elif task_type == TASK_MULTICLASS:
                    y_val_prob = model_inst.predict_proba(X_val_sc)
                elif task_type == TASK_MULTILABEL:
                    raw_probs = model_inst.predict_proba(X_val_sc)
                    if isinstance(raw_probs, list):
                        # MultiOutputClassifier returns list of arrays of shape (n_val, 2)
                        y_val_prob = np.column_stack([
                            p[:, 1] if (p.ndim == 2 and p.shape[1] >= 2) else p.ravel()
                            for p in raw_probs
                        ])
                    elif isinstance(raw_probs, np.ndarray):
                        y_val_prob = raw_probs
                    else:
                        raise ValueError(f"Unsupported multilabel probability return type: {type(raw_probs)}")

                oof_true_list.append(Y_val_sc)
                oof_prob_list.append(y_val_prob)

                fold_diagnostics.append({
                    "fold_number": fold_num,
                    "val_sample_count": len(val_idx),
                    "status": "SUCCESS"
                })
            except Exception as e:
                fold_diagnostics.append({
                    "fold_number": fold_num,
                    "val_sample_count": len(val_idx),
                    "status": "FAILED",
                    "error": str(e)
                })

        if not oof_true_list or not oof_prob_list:
            return {
                "success": False,
                "task_type": task_type,
                "probability_type": ProbabilityType.UNAVAILABLE.value,
                "message": f"Failed to generate out-of-fold probability predictions for '{model_name}'.",
                "y_true_oof": None,
                "y_prob_oof": None
            }

        y_true_oof = np.concatenate(oof_true_list, axis=0)
        y_prob_oof = np.concatenate(oof_prob_list, axis=0)

        return {
            "success": True,
            "task_type": task_type,
            "target": target_identifier,
            "probability_type": ProbabilityType.PREDICT_PROBA.value,
            "total_samples": len(y_true_oof),
            "effective_cv_folds": effective_folds,
            "class_labels": class_labels,
            "fold_diagnostics": fold_diagnostics,
            "y_true_oof": y_true_oof,
            "y_prob_oof": y_prob_oof
        }
