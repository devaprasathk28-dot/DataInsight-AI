"""
Phase 17: Calibration Runner & Benchmark Orchestrator.
Coordinates out-of-fold probability extraction, metric evaluation,
calibration method comparisons, cross-version shifts, and robustness stress calibration.
"""

from typing import Dict, List, Any, Optional
import numpy as np
import pandas as pd

from src.ml.benchmarking.benchmark_schema import (
    TASK_REGRESSION, TASK_BINARY, TASK_MULTICLASS, TASK_MULTILABEL
)
from src.ml.calibration.calibration_schema import (
    CalibrationStatus, ProbabilityType, MANDATORY_CALIBRATION_CAVEATS,
    DEFAULT_CALIBRATION_BINS
)
from src.ml.calibration.calibration_evaluator import CalibrationEvaluator
from src.ml.calibration.oof_calibration_engine import OOFCalibrationEngine
from src.ml.calibration.calibration_method_comparator import CalibrationMethodComparator
from src.ml.robustness.perturbation_engine import PerturbationEngine
from src.ml.benchmarking.model_candidate_registry import ModelCandidateRegistry


class CalibrationRunner:
    """Orchestrates comprehensive model calibration and decision reliability benchmarks."""

    @classmethod
    def run_calibration(
        cls,
        df_ref: pd.DataFrame,
        model_name: str,
        task_type: str,
        target_col: Optional[str] = None,
        multilabel_cols: Optional[List[str]] = None,
        cv_folds: int = 5,
        random_seed: int = 42,
        n_bins: int = DEFAULT_CALIBRATION_BINS,
        run_method_comparison: bool = True,
        df_eval: Optional[pd.DataFrame] = None,
        run_robustness_calibration: bool = False,
        robustness_scenario: str = "gaussian_noise",
        robustness_intensity: float = 0.25
    ) -> Dict[str, Any]:
        """
        Executes end-to-end calibration benchmark.
        Returns comprehensive report with metrics, bins, reliability curves,
        threshold curves, confidence-vs-error analysis, method comparisons, and caveats.
        """
        # 1. Regression Task Guard
        if task_type == TASK_REGRESSION:
            return {
                "success": True,
                "task_type": task_type,
                "model_name": model_name,
                "target": target_col,
                "calibration_status": CalibrationStatus.NOT_APPLICABLE.value,
                "primary_calibration_metric": "NOT_APPLICABLE",
                "brier_score": None,
                "log_loss": None,
                "ece": None,
                "mce": None,
                "sample_size": len(df_ref),
                "probability_type": ProbabilityType.UNAVAILABLE.value,
                "explanation": (
                    "Ordinary point regression models estimate conditional expectations E[Y|X] "
                    "rather than calibrated probability distributions over discrete outcomes. "
                    "Per scientific protocol, probabilistic calibration is NOT_APPLICABLE."
                ),
                "bins": [],
                "reliability_diagram": [],
                "confidence_error_analysis": {},
                "threshold_curve": {},
                "method_comparison": {"applicable": False},
                "version_comparison": None,
                "robustness_calibration": None,
                "interpretation": "Regression models do not output probability mass functions; calibration metrics are not applicable.",
                "caveats": MANDATORY_CALIBRATION_CAVEATS
            }

        # 2. Check model registration and probability support
        meta = ModelCandidateRegistry.get_model_metadata(task_type, model_name)
        if not meta or not meta.get("supports_proba", False):
            return {
                "success": True,
                "task_type": task_type,
                "model_name": model_name,
                "target": target_col,
                "calibration_status": CalibrationStatus.PROBABILITY_UNAVAILABLE.value,
                "primary_calibration_metric": "ECE",
                "brier_score": None,
                "log_loss": None,
                "ece": None,
                "mce": None,
                "sample_size": len(df_ref),
                "probability_type": ProbabilityType.UNAVAILABLE.value,
                "explanation": f"Candidate model '{model_name}' does not implement predict_proba() for task '{task_type}'.",
                "bins": [],
                "reliability_diagram": [],
                "confidence_error_analysis": {},
                "threshold_curve": {},
                "method_comparison": {"applicable": False},
                "version_comparison": None,
                "robustness_calibration": None,
                "interpretation": f"Probability estimates are unavailable for {model_name}; calibration cannot be evaluated.",
                "caveats": MANDATORY_CALIBRATION_CAVEATS
            }

        # 3. Generate Out-of-Fold Predictions on Reference Data (Zero Leakage)
        oof_res = OOFCalibrationEngine.generate_oof_predictions(
            df=df_ref,
            model_name=model_name,
            task_type=task_type,
            target_col=target_col,
            multilabel_cols=multilabel_cols,
            cv_folds=cv_folds,
            random_seed=random_seed
        )

        if not oof_res.get("success"):
            return {
                "success": False,
                "task_type": task_type,
                "model_name": model_name,
                "target": target_col,
                "calibration_status": CalibrationStatus.PROBABILITY_UNAVAILABLE.value,
                "error": oof_res.get("message", "Failed to generate out-of-fold probability estimates.")
            }

        y_true_oof = oof_res["y_true_oof"]
        y_prob_oof = oof_res["y_prob_oof"]
        target_name = oof_res["target"]

        # 4. Compute Core Calibration Metrics based on Task Type
        if task_type == TASK_BINARY:
            cal_eval = CalibrationEvaluator.compute_binary_metrics(y_true_oof, y_prob_oof, n_bins)
            primary_metric = "ECE"
            class_metrics = None
            label_metrics = None
        elif task_type == TASK_MULTICLASS:
            cal_eval = CalibrationEvaluator.compute_multiclass_metrics(
                y_true=y_true_oof,
                y_prob=y_prob_oof,
                class_names=oof_res.get("class_labels"),
                n_bins=n_bins
            )
            primary_metric = "Macro ECE"
            class_metrics = cal_eval.get("class_metrics")
            label_metrics = None
        elif task_type == TASK_MULTILABEL:
            cal_eval = CalibrationEvaluator.compute_multilabel_metrics(
                y_true=y_true_oof,
                y_prob=y_prob_oof,
                label_names=oof_res.get("class_labels"),
                n_bins=n_bins
            )
            primary_metric = "Macro ECE"
            class_metrics = None
            label_metrics = cal_eval.get("label_metrics")
        else:
            raise ValueError(f"Unsupported task type for calibration: {task_type}")

        # 5. Method Comparison (Uncalibrated vs Sigmoid vs Isotonic)
        method_comp = {"applicable": False}
        if run_method_comparison and task_type in [TASK_BINARY, TASK_MULTICLASS]:
            try:
                method_comp = CalibrationMethodComparator.compare_calibration_methods(
                    df=df_ref,
                    model_name=model_name,
                    task_type=task_type,
                    target_col=target_col,
                    cv_folds=cv_folds,
                    random_seed=random_seed
                )
            except Exception as e:
                method_comp = {"applicable": False, "error": str(e)}

        # 6. Evaluation Version Shift Analysis (if df_eval provided)
        version_comp = None
        if df_eval is not None and len(df_eval) > 0:
            try:
                eval_predictions = OOFCalibrationEngine.predict_evaluation_set(
                    df_train=df_ref,
                    df_eval=df_eval,
                    model_name=model_name,
                    task_type=task_type,
                    target_col=target_col,
                    multilabel_cols=multilabel_cols,
                    random_seed=random_seed
                )
                if eval_predictions.get("success"):
                    if task_type == TASK_BINARY:
                        eval_metrics = CalibrationEvaluator.compute_binary_metrics(
                            eval_predictions["y_true"], eval_predictions["y_prob"], n_bins
                        )
                    elif task_type == TASK_MULTICLASS:
                        eval_metrics = CalibrationEvaluator.compute_multiclass_metrics(
                            eval_predictions["y_true"], eval_predictions["y_prob"], eval_predictions.get("class_labels"), n_bins
                        )
                    else:
                        eval_metrics = CalibrationEvaluator.compute_multilabel_metrics(
                            eval_predictions["y_true"], eval_predictions["y_prob"], eval_predictions.get("class_labels"), n_bins
                        )

                    ref_ece = cal_eval.get("ece", 0.0)
                    eval_ece = eval_metrics.get("ece", 0.0)
                    delta_ece = round(eval_ece - ref_ece, 4)

                    version_comp = {
                        "reference_ece": ref_ece,
                        "evaluation_ece": eval_ece,
                        "delta_ece": delta_ece,
                        "reference_brier": cal_eval.get("brier_score"),
                        "evaluation_brier": eval_metrics.get("brier_score"),
                        "evaluation_status": eval_metrics.get("calibration_status"),
                        "version_shift_narrative": (
                            f"Calibration error changed by {delta_ece:+.4f} when the reference-trained model "
                            f"was evaluated on the new dataset version "
                            f"(Reference ECE: {ref_ece:.4f} -> Evaluation ECE: {eval_ece:.4f})."
                        )
                    }
            except Exception as e:
                version_comp = {"error": str(e)}

        # 7. Robustness Stress Calibration (Optional)
        robustness_cal = None
        if run_robustness_calibration:
            try:
                # Perturb reference dataset under selected stress scenario
                feat_cols = [c for c in df_ref.columns if c != target_col]
                df_pert, _ = PerturbationEngine.run_single_perturbation(
                    df_baseline=df_ref,
                    category=robustness_scenario,
                    intensity=robustness_intensity,
                    task_type=task_type,
                    target_col=target_col,
                    multilabel_cols=multilabel_cols,
                    feature_cols=feat_cols,
                    random_seed=random_seed + 200
                )
                pert_oof = OOFCalibrationEngine.generate_oof_predictions(
                    df=df_pert,
                    model_name=model_name,
                    task_type=task_type,
                    target_col=target_col,
                    multilabel_cols=multilabel_cols,
                    cv_folds=cv_folds,
                    random_seed=random_seed
                )
                if pert_oof.get("success"):
                    if task_type == TASK_BINARY:
                        pert_metrics = CalibrationEvaluator.compute_binary_metrics(
                            pert_oof["y_true_oof"], pert_oof["y_prob_oof"], n_bins
                        )
                    elif task_type == TASK_MULTICLASS:
                        pert_metrics = CalibrationEvaluator.compute_multiclass_metrics(
                            pert_oof["y_true_oof"], pert_oof["y_prob_oof"], pert_oof.get("class_labels"), n_bins
                        )
                    else:
                        pert_metrics = CalibrationEvaluator.compute_multilabel_metrics(
                            pert_oof["y_true_oof"], pert_oof["y_prob_oof"], pert_oof.get("class_labels"), n_bins
                        )

                    robustness_cal = {
                        "scenario": robustness_scenario,
                        "intensity": robustness_intensity,
                        "baseline_ece": cal_eval.get("ece"),
                        "perturbed_ece": pert_metrics.get("ece"),
                        "delta_ece": round(pert_metrics.get("ece", 0.0) - cal_eval.get("ece", 0.0), 4),
                        "perturbed_brier": pert_metrics.get("brier_score"),
                        "label": "Calibration under simulated perturbation."
                    }
            except Exception as e:
                robustness_cal = {"error": str(e)}

        # 8. Evidence-Based Interpretation
        ece_val = cal_eval.get("ece", 0.0)
        status_val = cal_eval.get("calibration_status")
        conf_analysis = cal_eval.get("confidence_error_analysis", {})
        has_high_err = conf_analysis.get("has_high_confidence_error", False)

        if status_val == CalibrationStatus.WELL_CALIBRATED.value:
            interp = f"Candidate model '{model_name}' demonstrated close empirical probability calibration (ECE: {ece_val:.4f})."
        elif status_val == CalibrationStatus.MODERATE_CALIBRATION_ERROR.value:
            interp = f"Candidate model '{model_name}' exhibited moderate calibration error (ECE: {ece_val:.4f}) across evaluated probability bins."
        else:
            interp = f"Candidate model '{model_name}' showed elevated calibration discrepancies (ECE: {ece_val:.4f}, status: {status_val})."

        if has_high_err:
            interp += " Attention: High-confidence predictions had elevated observed error rates. Confidence should not be conflated with certainty."

        return {
            "success": True,
            "task_type": task_type,
            "model_name": model_name,
            "target": target_name,
            "sample_size": cal_eval.get("sample_size", len(y_true_oof)),
            "primary_calibration_metric": primary_metric,
            "brier_score": cal_eval.get("brier_score"),
            "log_loss": cal_eval.get("log_loss"),
            "ece": cal_eval.get("ece"),
            "mce": cal_eval.get("mce"),
            "calibration_status": status_val,
            "probability_type": ProbabilityType.PREDICT_PROBA.value,
            "bins": cal_eval.get("bins", []),
            "reliability_diagram": cal_eval.get("reliability_diagram", []),
            "confidence_error_analysis": cal_eval.get("confidence_error_analysis", {}),
            "threshold_curve": cal_eval.get("threshold_curve", {}),
            "class_metrics": class_metrics,
            "label_metrics": label_metrics,
            "method_comparison": method_comp,
            "version_comparison": version_comp,
            "robustness_calibration": robustness_cal,
            "interpretation": interp,
            "caveats": MANDATORY_CALIBRATION_CAVEATS
        }
