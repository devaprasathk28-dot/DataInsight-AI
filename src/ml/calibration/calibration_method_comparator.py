"""
Phase 17: Calibration Method Comparator.
Evaluates and compares uncalibrated vs Platt scaling (sigmoid) vs Isotonic regression
under strict data-leakage prevention (inner CV / outer fold isolation).
Reports predictive performance vs probability calibration trade-offs.
"""

from typing import Dict, List, Any, Optional
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, f1_score

from src.ml.benchmarking.benchmark_schema import (
    TASK_BINARY, TASK_MULTICLASS, TASK_MULTILABEL
)
from src.ml.benchmarking.cv_engine import CVEngine
from src.ml.benchmarking.model_candidate_registry import ModelCandidateRegistry
from src.ml.calibration.calibration_schema import CalibrationMethod
from src.ml.calibration.calibration_evaluator import CalibrationEvaluator


class CalibrationMethodComparator:
    """Evaluates alternative probability calibration methods with strict leakage prevention."""

    @classmethod
    def compare_calibration_methods(
        cls,
        df: pd.DataFrame,
        model_name: str,
        task_type: str,
        target_col: Optional[str] = None,
        multilabel_cols: Optional[List[str]] = None,
        cv_folds: int = 5,
        random_seed: int = 42,
        methods: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Executes leak-free comparative calibration evaluation across methods.
        Each method learns calibration parameters strictly within training folds (via inner CV)
        and evaluates out-of-fold on validation data.
        """
        if task_type not in [TASK_BINARY, TASK_MULTICLASS]:
            return {
                "applicable": False,
                "reason": f"Calibration method comparison is currently configured for binary and multiclass tasks (task: {task_type}).",
                "methods_evaluated": []
            }

        methods_to_run = methods or [
            CalibrationMethod.NONE.value,
            CalibrationMethod.SIGMOID.value,
            CalibrationMethod.ISOTONIC.value
        ]

        if not target_col:
            target_col = "readiness_tier" if "readiness_tier" in df.columns else df.columns[-1]

        feature_cols = [c for c in df.columns if c != target_col]
        X_df = df[feature_cols].copy()
        Y_raw = df[target_col].copy().values
        categorical_cols = [
            col for col in feature_cols
            if X_df[col].dtype.kind in ["O", "b", "S", "U", "category"]
        ]
        numeric_cols = [col for col in feature_cols if col not in categorical_cols]
        transformers = []
        if numeric_cols:
            transformers.append((
                "numeric",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ]),
                numeric_cols
            ))
        if categorical_cols:
            transformers.append((
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore"))
                ]),
                categorical_cols
            ))
        preprocessing = ColumnTransformer(transformers, remainder="drop")

        # Splitter
        splitter, effective_folds = CVEngine.get_cv_splitter(
            task_type=task_type,
            Y=Y_raw,
            cv_folds=cv_folds,
            random_seed=random_seed
        )

        results_by_method: Dict[str, Dict[str, Any]] = {}

        for method in methods_to_run:
            oof_y_true: List[np.ndarray] = []
            oof_y_prob: List[np.ndarray] = []
            oof_y_pred: List[np.ndarray] = []

            for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(X_df, Y_raw)):
                fold_num = fold_idx + 1
                X_train_fold = X_df.iloc[train_idx].copy()
                X_val_fold = X_df.iloc[val_idx].copy()
                Y_train_fold = Y_raw[train_idx]
                Y_val_fold = Y_raw[val_idx]

                target_enc = LabelEncoder()
                Y_train_sc = target_enc.fit_transform([str(v) for v in Y_train_fold])
                known_y = set(target_enc.classes_)
                unknown_y = sorted({str(v) for v in Y_val_fold} - known_y)
                if unknown_y:
                    raise ValueError(f"Validation fold contains unseen target classes: {unknown_y}")
                Y_val_sc = target_enc.transform([str(v) for v in Y_val_fold])

                # Instantiate base model
                base_inst = ModelCandidateRegistry.instantiate_model(
                    task_type=task_type,
                    model_name=model_name,
                    random_seed=random_seed + fold_num
                )
                estimator = Pipeline([
                    ("preprocessor", preprocessing),
                    ("classifier", base_inst)
                ])

                if method == CalibrationMethod.NONE.value:
                    model = estimator
                    model.fit(X_train_fold, Y_train_sc)
                else:
                    # CalibratedClassifierCV fitted strictly on train fold using internal 3-fold CV
                    # Its cloned pipeline also fits preprocessing within each inner training fold.
                    inner_cv = min(3, max(2, len(train_idx) // 10))
                    model = CalibratedClassifierCV(
                        estimator=estimator,
                        method=method,
                        cv=inner_cv
                    )
                    model.fit(X_train_fold, Y_train_sc)

                y_pred_val = model.predict(X_val_fold)
                probs_val = model.predict_proba(X_val_fold)

                if task_type == TASK_BINARY:
                    p_val = probs_val[:, 1] if (probs_val.ndim == 2 and probs_val.shape[1] >= 2) else probs_val.ravel()
                else:
                    p_val = probs_val

                oof_y_true.append(Y_val_sc)
                oof_y_prob.append(p_val)
                oof_y_pred.append(y_pred_val)

            y_true_all = np.concatenate(oof_y_true, axis=0)
            y_prob_all = np.concatenate(oof_y_prob, axis=0)
            y_pred_all = np.concatenate(oof_y_pred, axis=0)

            acc = float(accuracy_score(y_true_all, y_pred_all))
            avg = "binary" if task_type == TASK_BINARY else "macro"
            f1 = float(f1_score(y_true_all, y_pred_all, average=avg, zero_division=0))

            if task_type == TASK_BINARY:
                cal_metrics = CalibrationEvaluator.compute_binary_metrics(y_true_all, y_prob_all)
            else:
                cal_metrics = CalibrationEvaluator.compute_multiclass_metrics(y_true_all, y_prob_all)

            results_by_method[method] = {
                "method": method,
                "accuracy": round(acc, 4),
                "f1_score": round(f1, 4),
                "brier_score": cal_metrics.get("brier_score"),
                "log_loss": cal_metrics.get("log_loss"),
                "ece": cal_metrics.get("ece"),
                "mce": cal_metrics.get("mce"),
                "calibration_status": cal_metrics.get("calibration_status")
            }

        # Compute trade-offs against uncalibrated baseline (NONE)
        base_res = results_by_method.get(CalibrationMethod.NONE.value, {})
        trade_offs: List[Dict[str, Any]] = []

        for m_name, m_res in results_by_method.items():
            if m_name == CalibrationMethod.NONE.value:
                continue

            delta_ece = round(m_res["ece"] - base_res.get("ece", 0.0), 4) if (m_res.get("ece") is not None and base_res.get("ece") is not None) else None
            delta_brier = round(m_res["brier_score"] - base_res.get("brier_score", 0.0), 4) if (m_res.get("brier_score") is not None and base_res.get("brier_score") is not None) else None
            delta_f1 = round(m_res["f1_score"] - base_res.get("f1_score", 0.0), 4) if (m_res.get("f1_score") is not None and base_res.get("f1_score") is not None) else None
            delta_acc = round(m_res["accuracy"] - base_res.get("accuracy", 0.0), 4) if (m_res.get("accuracy") is not None and base_res.get("accuracy") is not None) else None

            # Interpretive trade-off narrative
            if delta_ece is not None and delta_ece < -0.01:
                if delta_f1 is not None and delta_f1 < -0.01:
                    narrative = (
                        f"{m_name.capitalize()} calibration reduced observed ECE by {abs(delta_ece):.4f} "
                        f"while observed F1 decreased by {abs(delta_f1):.4f}. "
                        "Probability reliability improved with slight trade-off in discrimination."
                    )
                else:
                    narrative = (
                        f"{m_name.capitalize()} calibration reduced observed ECE by {abs(delta_ece):.4f} "
                        f"while preserving predictive performance (delta F1: {delta_f1:+.4f})."
                    )
            elif delta_ece is not None and delta_ece > 0.01:
                narrative = (
                    f"{m_name.capitalize()} calibration did not improve ECE on this evaluation "
                    f"(delta ECE: {delta_ece:+.4f}, delta F1: {delta_f1:+.4f})."
                )
            else:
                narrative = f"{m_name.capitalize()} calibration produced minor metric adjustments (delta ECE: {delta_ece:+.4f})."

            trade_offs.append({
                "method": m_name,
                "delta_ece": delta_ece,
                "delta_brier": delta_brier,
                "delta_f1": delta_f1,
                "delta_accuracy": delta_acc,
                "trade_off_narrative": narrative
            })

        return {
            "applicable": True,
            "baseline_method": CalibrationMethod.NONE.value,
            "methods_evaluated": list(results_by_method.values()),
            "trade_offs": trade_offs
        }
