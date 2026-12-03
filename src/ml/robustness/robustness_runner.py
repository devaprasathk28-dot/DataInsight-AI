"""
Phase 15: Robustness Benchmark Runner & Orchestrator.
Fits reference pipeline on reference training split, runs baseline evaluation, executes controlled
perturbations on evaluation copies without refitting/retraining, builds robustness curves,
evaluates feature sensitivities, and packages complete benchmark reports.
"""

from typing import Dict, List, Any, Optional
import copy
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer

from src.ml.monitoring.monitoring_schema import (
    TASK_REGRESSION, TASK_BINARY, TASK_MULTICLASS, TASK_MULTILABEL,
    PRIMARY_METRICS_BY_TASK, METRIC_DIRECTIONS
)
from src.ml.monitoring.model_evaluator_bridge import ModelEvaluatorBridge
from src.ml.monitoring.monitoring_evaluator import MonitoringEvaluator
from src.ml.robustness.robustness_schema import (
    RobustnessStatus, PerturbationCategory, DEFAULT_INTENSITIES,
    INTENSITY_LABELS, MINIMUM_EVALUATION_SAMPLES, MANDATORY_ROBUSTNESS_CAVEATS
)
from src.ml.robustness.perturbation_engine import PerturbationEngine
from src.ml.robustness.robustness_evaluator import RobustnessEvaluator
from src.ml.robustness.robustness_scorer import RobustnessScorer
from src.ml.robustness.robustness_recommendations import RobustnessRecommendations


class RobustnessRunner:
    """Executes end-to-end Model Robustness & Resilience Benchmark."""

    @classmethod
    def run_benchmark(
        cls,
        df_ref: pd.DataFrame,
        df_eval: Optional[pd.DataFrame] = None,
        task_type: str = "multiclass",
        target_column: Optional[str] = None,
        multilabel_cols: Optional[List[str]] = None,
        model_name: str = "Random Forest",
        scenarios: Optional[List[str]] = None,
        n_bootstrap: int = 1000,
        random_seed: int = 42
    ) -> Dict[str, Any]:
        """
        Executes a controlled robustness benchmark.
        If df_eval is None, the reference test split is used as baseline evaluation data.
        """
        # 1. Validate Target and Features
        if task_type == TASK_MULTILABEL:
            m_cols = multilabel_cols or [c for c in df_ref.columns if c.startswith("risk_") or c.startswith("Risk_") or c.startswith("label_")]
            if not m_cols:
                m_cols = list(df_ref.columns[-3:])
            feature_cols = [c for c in df_ref.columns if c not in m_cols]
            target_col = None
        else:
            if not target_column:
                target_column = "readiness_tier" if "readiness_tier" in df_ref.columns else df_ref.columns[-1]
            target_col = target_column
            feature_cols = [c for c in df_ref.columns if c != target_col]
            m_cols = None

        primary_metric = PRIMARY_METRICS_BY_TASK.get(task_type, "F1")

        # 2. Fit Reference Preprocessing and Reference Model
        X_ref_raw = df_ref[feature_cols].copy()
        if task_type == TASK_MULTILABEL:
            Y_ref_raw = df_ref[m_cols].fillna(0).values
        else:
            Y_ref_raw = df_ref[target_col].copy().values

        # Target encoding for classification
        target_encoder = None
        if task_type in [TASK_BINARY, TASK_MULTICLASS]:
            target_encoder = LabelEncoder()
            Y_ref_raw = target_encoder.fit_transform([str(v) for v in Y_ref_raw])

        # Categorical feature encoders (fitted on reference)
        cat_encoders: Dict[str, LabelEncoder] = {}
        for col in feature_cols:
            if X_ref_raw[col].dtype.kind in ["O", "b", "S", "U", "category"]:
                enc = LabelEncoder()
                X_ref_raw[col] = enc.fit_transform(X_ref_raw[col].astype(str))
                cat_encoders[col] = enc

        # Train / Test split on reference data
        can_stratify = False
        if task_type in [TASK_BINARY, TASK_MULTICLASS]:
            _, counts = np.unique(Y_ref_raw, return_counts=True)
            min_c = int(np.min(counts)) if len(counts) > 0 else 0
            can_stratify = (min_c >= 2) and (min_c * 0.2 >= 1) and (min_c * 0.8 >= 1)

        X_train_ref, X_test_ref, Y_train_ref, Y_test_ref = train_test_split(
            X_ref_raw, Y_ref_raw,
            test_size=0.2,
            random_state=random_seed,
            stratify=Y_ref_raw if can_stratify else None
        )

        # Imputer and Scaler fitted on reference train split ONLY
        imputer = SimpleImputer(strategy="median")
        X_train_ref_imp = imputer.fit_transform(X_train_ref)
        scaler = StandardScaler()
        X_train_ref_sc = scaler.fit_transform(X_train_ref_imp)

        # Fit Reference Model
        model = ModelEvaluatorBridge._instantiate_model(model_name, task_type, random_seed=random_seed)
        model.fit(X_train_ref_sc, Y_train_ref)

        # 3. Establish Baseline Evaluation Data
        if df_eval is not None and not df_eval.empty:
            df_eval_baseline = df_eval.copy(deep=True)
        else:
            # Reconstruct evaluation dataframe from untouched reference test split
            eval_indices = X_test_ref.index
            df_eval_baseline = df_ref.loc[eval_indices].copy(deep=True)

        # Transform and evaluate baseline data
        def transform_features(df_subset: pd.DataFrame) -> np.ndarray:
            """Applies reference-fitted encoders, imputer, and scaler without refitting."""
            df_proc = df_subset[feature_cols].copy()
            for c, enc in cat_encoders.items():
                cur_vals = df_proc[c].astype(str).values
                known = set(enc.classes_)
                fallback = enc.classes_[0] if len(enc.classes_) > 0 else "unknown"
                mapped = [v if v in known else fallback for v in cur_vals]
                df_proc[c] = enc.transform(mapped)
            arr_imp = imputer.transform(df_proc)
            return scaler.transform(arr_imp)

        def extract_targets(df_subset: pd.DataFrame) -> np.ndarray:
            """Extracts and encodes targets matching reference encoding."""
            if task_type == TASK_MULTILABEL:
                return df_subset[m_cols].fillna(0).values
            raw_y = df_subset[target_col].copy().values
            if target_encoder is not None:
                # Handle potential unseen labels in eval gracefully
                known = set(target_encoder.classes_)
                fallback = target_encoder.classes_[0]
                mapped = [str(v) if str(v) in known else fallback for v in raw_y]
                return target_encoder.transform(mapped)
            return raw_y

        X_base_trans = transform_features(df_eval_baseline)
        Y_base_eval = extract_targets(df_eval_baseline)

        y_base_pred = model.predict(X_base_trans)
        y_base_prob = None
        if hasattr(model, "predict_proba") and task_type == TASK_BINARY:
            try:
                y_base_prob = model.predict_proba(X_base_trans)
            except Exception:
                pass

        # Compute Baseline Metrics
        if task_type == TASK_REGRESSION:
            base_metrics = MonitoringEvaluator.evaluate_regression(Y_base_eval, y_base_pred)
        elif task_type == TASK_BINARY:
            base_metrics = MonitoringEvaluator.evaluate_binary(Y_base_eval, y_base_pred, y_base_prob)
        elif task_type == TASK_MULTICLASS:
            base_metrics = MonitoringEvaluator.evaluate_multiclass(Y_base_eval, y_base_pred)
        elif task_type == TASK_MULTILABEL:
            base_metrics = MonitoringEvaluator.evaluate_multilabel(Y_base_eval, y_base_pred)
        else:
            raise ValueError(f"Unsupported task_type '{task_type}'.")

        baseline_metric_val = float(base_metrics.get(primary_metric, 0.0))

        # 4. Execute Selected Perturbation Scenarios
        selected_scenarios = scenarios or PerturbationEngine.get_default_scenarios()
        scenario_results: List[Dict[str, Any]] = []
        robustness_curves: Dict[str, List[Dict[str, Any]]] = {}

        for scenario_cat in selected_scenarios:
            intensities = PerturbationEngine.get_default_intensities(scenario_cat)
            curve_points: List[Dict[str, Any]] = []

            for intensity in intensities:
                label = INTENSITY_LABELS.get(scenario_cat, {}).get(intensity, str(intensity))

                # Perturb evaluation dataset copy independently
                perturbed_df, meta = PerturbationEngine.run_single_perturbation(
                    df_baseline=df_eval_baseline,
                    category=scenario_cat,
                    intensity=intensity,
                    task_type=task_type,
                    target_col=target_col,
                    multilabel_cols=m_cols,
                    feature_cols=feature_cols,
                    random_seed=random_seed
                )

                if not meta.get("applicable", True):
                    res_item = {
                        "scenario_id": f"{scenario_cat}_{intensity}",
                        "scenario_category": scenario_cat,
                        "intensity": intensity,
                        "intensity_label": label,
                        "metric_baseline": baseline_metric_val,
                        "metric_stressed": baseline_metric_val,
                        "absolute_delta": 0.0,
                        "relative_degradation": 0.0,
                        "normalized_degradation": 0.0,
                        "status": RobustnessStatus.NOT_APPLICABLE.value,
                        "sample_size": len(df_eval_baseline),
                        "affected_features": [],
                        "reason": meta.get("reason", "Not applicable to dataset or task."),
                        "confidence_interval": None
                    }
                    scenario_results.append(res_item)
                    curve_points.append({
                        "intensity": intensity,
                        "label": label,
                        "metric": baseline_metric_val,
                        "normalized_degradation": 0.0,
                        "status": RobustnessStatus.NOT_APPLICABLE.value
                    })
                    continue

                # Sample size safety check
                sample_size = len(perturbed_df)
                if sample_size < MINIMUM_EVALUATION_SAMPLES:
                    res_item = {
                        "scenario_id": f"{scenario_cat}_{intensity}",
                        "scenario_category": scenario_cat,
                        "intensity": intensity,
                        "intensity_label": label,
                        "metric_baseline": baseline_metric_val,
                        "metric_stressed": 0.0,
                        "absolute_delta": 0.0,
                        "relative_degradation": 0.0,
                        "normalized_degradation": 0.0,
                        "status": RobustnessStatus.INSUFFICIENT_EVIDENCE.value,
                        "sample_size": sample_size,
                        "affected_features": meta.get("affected_features", []),
                        "reason": f"Sample size ({sample_size}) falls below safety threshold ({MINIMUM_EVALUATION_SAMPLES}).",
                        "confidence_interval": None
                    }
                    scenario_results.append(res_item)
                    curve_points.append({
                        "intensity": intensity,
                        "label": label,
                        "metric": baseline_metric_val,
                        "normalized_degradation": 0.0,
                        "status": RobustnessStatus.INSUFFICIENT_EVIDENCE.value
                    })
                    continue

                # Transform perturbed data and evaluate fitted reference model
                try:
                    X_pert_trans = transform_features(perturbed_df)
                    Y_pert_eval = extract_targets(perturbed_df)

                    y_pert_pred = model.predict(X_pert_trans)
                    y_pert_prob = None
                    if hasattr(model, "predict_proba") and task_type == TASK_BINARY:
                        try:
                            y_pert_prob = model.predict_proba(X_pert_trans)
                        except Exception:
                            pass

                    if task_type == TASK_REGRESSION:
                        stressed_metrics = MonitoringEvaluator.evaluate_regression(Y_pert_eval, y_pert_pred)
                    elif task_type == TASK_BINARY:
                        stressed_metrics = MonitoringEvaluator.evaluate_binary(Y_pert_eval, y_pert_pred, y_pert_prob)
                    elif task_type == TASK_MULTICLASS:
                        stressed_metrics = MonitoringEvaluator.evaluate_multiclass(Y_pert_eval, y_pert_pred)
                    elif task_type == TASK_MULTILABEL:
                        stressed_metrics = MonitoringEvaluator.evaluate_multilabel(Y_pert_eval, y_pert_pred)

                    stressed_metric_val = float(stressed_metrics.get(primary_metric, 0.0))

                    deg_info = RobustnessEvaluator.calculate_degradation(
                        baseline_val=baseline_metric_val,
                        stressed_val=stressed_metric_val,
                        metric_name=primary_metric
                    )

                    # Bootstrap uncertainty for non-zero intensities
                    is_zero_intensity = (intensity == 0.0) if scenario_cat != "class_imbalance" else (intensity == 1.0)
                    ci_info = None
                    if not is_zero_intensity and sample_size >= MINIMUM_EVALUATION_SAMPLES:
                        ci_info = RobustnessEvaluator.estimate_paired_uncertainty(
                            task_type=task_type,
                            metric_name=primary_metric,
                            y_true=Y_base_eval if sample_size == len(Y_base_eval) else Y_pert_eval,
                            y_baseline_pred=y_base_pred if sample_size == len(y_base_pred) else y_base_pred[:sample_size],
                            y_stressed_pred=y_pert_pred,
                            n_bootstrap=n_bootstrap,
                            random_seed=random_seed
                        )

                    res_item = {
                        "scenario_id": f"{scenario_cat}_{intensity}",
                        "scenario_category": scenario_cat,
                        "intensity": intensity,
                        "intensity_label": label,
                        "metric_baseline": baseline_metric_val,
                        "metric_stressed": stressed_metric_val,
                        "absolute_delta": deg_info["absolute_delta"],
                        "relative_degradation": deg_info["relative_degradation_pct"],
                        "normalized_degradation": deg_info["normalized_degradation"],
                        "status": deg_info["status"],
                        "sample_size": sample_size,
                        "affected_features": meta.get("affected_features", []),
                        "confidence_interval": ci_info.get("confidence_interval") if ci_info else None,
                        "is_significant": ci_info.get("is_significant", False) if ci_info else False
                    }
                    scenario_results.append(res_item)
                    curve_points.append({
                        "intensity": intensity,
                        "label": label,
                        "metric": stressed_metric_val,
                        "normalized_degradation": deg_info["normalized_degradation"],
                        "status": deg_info["status"]
                    })

                except Exception as e:
                    res_item = {
                        "scenario_id": f"{scenario_cat}_{intensity}",
                        "scenario_category": scenario_cat,
                        "intensity": intensity,
                        "intensity_label": label,
                        "metric_baseline": baseline_metric_val,
                        "metric_stressed": 0.0,
                        "absolute_delta": 0.0,
                        "relative_degradation": 100.0,
                        "normalized_degradation": 100.0,
                        "status": RobustnessStatus.EVALUATION_FAILURE.value,
                        "sample_size": sample_size,
                        "affected_features": meta.get("affected_features", []),
                        "reason": f"Evaluation pipeline failed on perturbed data: {str(e)}",
                        "confidence_interval": None
                    }
                    scenario_results.append(res_item)
                    curve_points.append({
                        "intensity": intensity,
                        "label": label,
                        "metric": 0.0,
                        "normalized_degradation": 100.0,
                        "status": RobustnessStatus.EVALUATION_FAILURE.value
                    })

            robustness_curves[scenario_cat] = curve_points

        # 5. Feature Sensitivity Evaluation
        # Tests each feature under single-feature perturbation (Gaussian noise or missingness)
        feature_sensitivities: List[Dict[str, Any]] = []
        for feat in feature_cols:
            df_feat_pert = df_eval_baseline.copy(deep=True)
            if pd.api.types.is_numeric_dtype(df_feat_pert[feat]):
                series = df_feat_pert[feat].dropna()
                std = float(series.std()) if not series.empty else 1.0
                if std == 0.0 or np.isnan(std):
                    std = 1.0
                rng = np.random.RandomState(random_seed)
                df_feat_pert[feat] = df_feat_pert[feat].astype(float) + rng.normal(0.0, 1.0 * std, size=len(df_feat_pert))
                stress_type = "Gaussian Noise (1.0 sigma)"
            else:
                rng = np.random.RandomState(random_seed)
                mask = rng.rand(len(df_feat_pert)) < 0.30
                if df_feat_pert[feat].dtype.name != "object":
                    df_feat_pert[feat] = df_feat_pert[feat].astype(object)
                df_feat_pert.loc[mask, feat] = "__UNSEEN_CATEGORY__"
                stress_type = "Category Shift (30%)"

            try:
                X_f_trans = transform_features(df_feat_pert)
                y_f_pred = model.predict(X_f_trans)
                y_f_prob = model.predict_proba(X_f_trans) if (hasattr(model, "predict_proba") and task_type == TASK_BINARY) else None

                if task_type == TASK_REGRESSION:
                    f_metrics = MonitoringEvaluator.evaluate_regression(Y_base_eval, y_f_pred)
                elif task_type == TASK_BINARY:
                    f_metrics = MonitoringEvaluator.evaluate_binary(Y_base_eval, y_f_pred, y_f_prob)
                elif task_type == TASK_MULTICLASS:
                    f_metrics = MonitoringEvaluator.evaluate_multiclass(Y_base_eval, y_f_pred)
                elif task_type == TASK_MULTILABEL:
                    f_metrics = MonitoringEvaluator.evaluate_multilabel(Y_base_eval, y_f_pred)

                f_val = float(f_metrics.get(primary_metric, 0.0))
                deg = RobustnessEvaluator.calculate_degradation(baseline_metric_val, f_val, primary_metric)
                feature_sensitivities.append({
                    "feature": feat,
                    "stress_applied": stress_type,
                    "stressed_metric": f_val,
                    "degradation_pct": deg["normalized_degradation"],
                    "status": deg["status"]
                })
            except Exception:
                feature_sensitivities.append({
                    "feature": feat,
                    "stress_applied": stress_type,
                    "stressed_metric": 0.0,
                    "degradation_pct": 100.0,
                    "status": RobustnessStatus.EVALUATION_FAILURE.value
                })

        feature_sensitivities.sort(key=lambda x: x["degradation_pct"], reverse=True)

        # 6. Aggregate Robustness Profile and Score
        profile = RobustnessScorer.score_benchmark(scenario_results, baseline_metric_val)

        # 7. Generate Actionable Empirical Recommendations
        recommendations = RobustnessRecommendations.generate_recommendations(
            benchmark_profile=profile,
            worst_case=profile["worst_case"],
            scenario_scores=profile["scenario_scores"],
            feature_sensitivities=feature_sensitivities
        )

        return {
            "model_name": model_name,
            "task_type": task_type,
            "target_column": target_col or "multilabel_targets",
            "primary_metric": primary_metric,
            "baseline_metric": baseline_metric_val,
            "baseline_metrics_all": base_metrics,
            "robustness_score": profile["robustness_score"],
            "overall_status": profile["overall_status"],
            "scenario_scores": profile["scenario_scores"],
            "scenario_statuses": profile["scenario_statuses"],
            "strongest_scenario": profile["strongest_scenario"],
            "weakest_scenario": profile["weakest_scenario"],
            "worst_case": profile["worst_case"],
            "summary_counts": profile["summary_counts"],
            "scenario_results": scenario_results,
            "robustness_curves": robustness_curves,
            "feature_sensitivities": feature_sensitivities,
            "recommendations": recommendations,
            "caveats": MANDATORY_ROBUSTNESS_CAVEATS,
            "evaluation_sample_size": len(df_eval_baseline),
            "seed": random_seed
        }
