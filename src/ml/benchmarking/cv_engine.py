"""
Phase 16: Leakage-Free Cross-Validation Engine.
Guarantees strict fold isolation where all preprocessing (encoding, imputation, scaling)
is fitted strictly on the training fold and applied out-of-fold to the validation fold.
"""

import time
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer

from src.ml.benchmarking.benchmark_schema import (
    TASK_REGRESSION, TASK_BINARY, TASK_MULTICLASS, TASK_MULTILABEL,
    MINIMUM_EVALUATION_SAMPLES
)
from src.ml.monitoring.monitoring_evaluator import MonitoringEvaluator
from src.ml.benchmarking.model_candidate_registry import ModelCandidateRegistry


class CVEngine:
    """Orchestrates cross-validation evaluation with rigorous data-leakage protection."""

    @classmethod
    def get_cv_splitter(
        cls,
        task_type: str,
        Y: np.ndarray,
        cv_folds: int = 5,
        random_seed: int = 42
    ) -> Tuple[Any, int]:
        """
        Determines and configures the appropriate cross-validation splitter.
        Returns (splitter_instance, effective_cv_folds).
        """
        n_samples = len(Y)
        if n_samples < 2:
            raise ValueError(f"Dataset has only {n_samples} samples. At least 2 are required for CV.")

        effective_folds = cv_folds
        if n_samples < effective_folds:
            effective_folds = n_samples

        if task_type in [TASK_BINARY, TASK_MULTICLASS]:
            _, counts = np.unique(Y, return_counts=True)
            min_class_cnt = int(np.min(counts)) if len(counts) > 0 else 0
            if min_class_cnt < 2:
                # If least populated class has only 1 sample, StratifiedKFold cannot work safely.
                # Fallback to KFold to prevent hard crash
                splitter = KFold(n_splits=effective_folds, shuffle=True, random_state=random_seed)
                return splitter, effective_folds
            if min_class_cnt < effective_folds:
                effective_folds = min_class_cnt

            splitter = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=random_seed)
            return splitter, effective_folds
        else:
            # Regression and Multilabel use standard KFold
            splitter = KFold(n_splits=effective_folds, shuffle=True, random_state=random_seed)
            return splitter, effective_folds

    @classmethod
    def evaluate_model_cv(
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
        Executes cross-validation on a candidate model with strict fold-isolated preprocessing.
        Returns detailed fold metrics, summary statistics, and timing diagnostics.
        """
        # 1. Feature / Target Separation
        if task_type == TASK_MULTILABEL:
            m_cols = multilabel_cols or [c for c in df.columns if c.startswith("risk_") or c.startswith("label_")]
            if not m_cols:
                m_cols = list(df.columns[-3:])
            feature_cols = [c for c in df.columns if c not in m_cols]
            X_df = df[feature_cols].copy()
            Y_raw = df[m_cols].fillna(0).values
            target_identifier = ",".join(m_cols)
        else:
            if not target_col:
                target_col = "readiness_tier" if "readiness_tier" in df.columns else df.columns[-1]
            feature_cols = [c for c in df.columns if c != target_col]
            X_df = df[feature_cols].copy()
            Y_raw = df[target_col].copy().values
            target_identifier = target_col

        n_samples = len(df)
        if n_samples < MINIMUM_EVALUATION_SAMPLES:
            sample_warning = f"Evaluation sample count ({n_samples}) is below minimum threshold ({MINIMUM_EVALUATION_SAMPLES})."
        else:
            sample_warning = None

        # Determine splitter
        splitter, effective_folds = cls.get_cv_splitter(
            task_type=task_type,
            Y=Y_raw,
            cv_folds=cv_folds,
            random_seed=random_seed
        )

        fold_results: List[Dict[str, Any]] = []
        total_fit_time = 0.0
        total_infer_time = 0.0

        for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(X_df, Y_raw if task_type != TASK_MULTILABEL else None)):
            fold_num = fold_idx + 1
            X_train_fold = X_df.iloc[train_idx].copy()
            X_val_fold = X_df.iloc[val_idx].copy()

            if task_type == TASK_MULTILABEL:
                Y_train_fold = Y_raw[train_idx]
                Y_val_fold = Y_raw[val_idx]
            else:
                Y_train_fold = Y_raw[train_idx]
                Y_val_fold = Y_raw[val_idx]

            # -------------------------------------------------------------
            # STRICT LEAKAGE PREVENTION: FIT PREPROCESSING ON TRAIN FOLD ONLY
            # -------------------------------------------------------------
            cat_encoders: Dict[str, LabelEncoder] = {}
            for col in feature_cols:
                if X_train_fold[col].dtype.kind in ["O", "b", "S", "U", "category"]:
                    enc = LabelEncoder()
                    X_train_fold[col] = enc.fit_transform(X_train_fold[col].astype(str))
                    cat_encoders[col] = enc

                    # Transform validation fold using training encoder (handle unseen categories gracefully)
                    val_vals = X_val_fold[col].astype(str).values
                    known = set(enc.classes_)
                    fallback = enc.classes_[0] if len(enc.classes_) > 0 else "unknown"
                    val_mapped = [v if v in known else fallback for v in val_vals]
                    X_val_fold[col] = enc.transform(val_mapped)

            # Fit imputer strictly on train fold
            imputer = SimpleImputer(strategy="median")
            X_train_imp = imputer.fit_transform(X_train_fold)
            X_val_imp = imputer.transform(X_val_fold)

            # Fit scaler strictly on train fold
            scaler = StandardScaler()
            X_train_sc = scaler.fit_transform(X_train_imp)
            X_val_sc = scaler.transform(X_val_imp)

            # Target encoding for classification (fitted strictly on train fold)
            if task_type in [TASK_BINARY, TASK_MULTICLASS]:
                target_enc = LabelEncoder()
                Y_train_sc = target_enc.fit_transform([str(v) for v in Y_train_fold])
                # Safe validation target mapping
                known_y = set(target_enc.classes_)
                fallback_y = target_enc.classes_[0]
                val_y_mapped = [str(v) if str(v) in known_y else fallback_y for v in Y_val_fold]
                Y_val_sc = target_enc.transform(val_y_mapped)
            else:
                Y_train_sc = Y_train_fold
                Y_val_sc = Y_val_fold

            # -------------------------------------------------------------
            # FIT CANDIDATE MODEL ON TRANSFORMED TRAIN FOLD
            # -------------------------------------------------------------
            try:
                model_inst = ModelCandidateRegistry.instantiate_model(
                    task_type=task_type,
                    model_name=model_name,
                    random_seed=random_seed + fold_num
                )
                t_fit_start = time.time()
                model_inst.fit(X_train_sc, Y_train_sc)
                fit_duration = round(time.time() - t_fit_start, 4)
                total_fit_time += fit_duration

                t_infer_start = time.time()
                y_pred = model_inst.predict(X_val_sc)
                infer_duration = round(time.time() - t_infer_start, 4)
                total_infer_time += infer_duration

                y_prob = None
                if hasattr(model_inst, "predict_proba") and task_type == TASK_BINARY:
                    try:
                        y_prob = model_inst.predict_proba(X_val_sc)
                    except Exception:
                        pass

                # Calculate metrics for this fold
                if task_type == TASK_REGRESSION:
                    metrics = MonitoringEvaluator.evaluate_regression(Y_val_sc, y_pred)
                elif task_type == TASK_BINARY:
                    metrics = MonitoringEvaluator.evaluate_binary(Y_val_sc, y_pred, y_prob)
                elif task_type == TASK_MULTICLASS:
                    metrics = MonitoringEvaluator.evaluate_multiclass(Y_val_sc, y_pred)
                elif task_type == TASK_MULTILABEL:
                    metrics = MonitoringEvaluator.evaluate_multilabel(Y_val_sc, y_pred)

                fold_results.append({
                    "fold_number": fold_num,
                    "train_sample_count": len(train_idx),
                    "val_sample_count": len(val_idx),
                    "metrics": metrics,
                    "fit_duration_sec": fit_duration,
                    "infer_duration_sec": infer_duration,
                    "status": "SUCCESS"
                })

            except Exception as e:
                fold_results.append({
                    "fold_number": fold_num,
                    "train_sample_count": len(train_idx),
                    "val_sample_count": len(val_idx),
                    "metrics": {},
                    "fit_duration_sec": 0.0,
                    "infer_duration_sec": 0.0,
                    "status": "FAILED",
                    "error": str(e)
                })

        return {
            "model_name": model_name,
            "task_type": task_type,
            "target": target_identifier,
            "total_samples": n_samples,
            "cv_folds_requested": cv_folds,
            "cv_folds_executed": len(fold_results),
            "effective_cv_folds": effective_folds,
            "sample_warning": sample_warning,
            "total_fit_time_sec": round(total_fit_time, 4),
            "total_infer_time_sec": round(total_infer_time, 4),
            "fold_results": fold_results
        }
