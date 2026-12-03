"""
Phase 18: Selective Prediction Runner.
Orchestrates end-to-end selective prediction evaluation, out-of-fold probability generation,
risk-coverage analysis, abstention threshold sweeps, class decomposition, and review queue construction.
"""

from typing import Dict, List, Any, Optional
import numpy as np
import pandas as pd

from src.ml.benchmarking.benchmark_schema import (
    TASK_REGRESSION, TASK_BINARY, TASK_MULTICLASS, TASK_MULTILABEL,
    MINIMUM_EVALUATION_SAMPLES
)
from src.ml.benchmarking.model_candidate_registry import ModelCandidateRegistry
from src.ml.calibration.oof_calibration_engine import OOFCalibrationEngine
from src.ml.selective_prediction.selective_schema import (
    SelectiveStatus, MINIMUM_SELECTIVE_SAMPLES,
    DEFAULT_COVERAGE_GRID, DEFAULT_CONFIDENCE_THRESHOLDS,
    MANDATORY_SELECTIVE_CAVEATS
)
from src.ml.selective_prediction.confidence_analyzer import ConfidenceAnalyzer
from src.ml.selective_prediction.risk_coverage import RiskCoverageEngine
from src.ml.selective_prediction.threshold_analyzer import ThresholdAnalyzer
from src.ml.selective_prediction.class_selective_analysis import ClassSelectiveAnalyzer
from src.ml.selective_prediction.abstention_engine import AbstentionEngine
from src.ml.selective_prediction.selective_evaluator import SelectiveEvaluator
from src.ml.selective_prediction.selective_comparator import SelectiveComparator


class SelectiveRunner:
    """Coordinates end-to-end selective prediction and abstention intelligence evaluation."""

    @classmethod
    def run_selective_evaluation(
        cls,
        df_ref: pd.DataFrame,
        model_name: str,
        task_type: str,
        target_col: Optional[str] = None,
        multilabel_cols: Optional[List[str]] = None,
        cv_folds: int = 5,
        random_seed: int = 42,
        df_eval: Optional[pd.DataFrame] = None,
        run_method_comparison: bool = False,
        run_robustness: bool = False,
        robustness_scenario: str = "gaussian_noise",
        robustness_intensity: float = 0.25,
        n_bootstraps: int = 500
    ) -> Dict[str, Any]:
        """
        Executes selective prediction and abstention evaluation with strict leakage prevention.
        """
        # 1. Regression Guard
        if task_type == TASK_REGRESSION:
            return {
                "success": False,
                "status": SelectiveStatus.SELECTIVE_PREDICTION_NOT_APPLICABLE.value,
                "task_type": task_type,
                "model_name": model_name,
                "message": (
                    "Selective prediction based on classification confidence is NOT APPLICABLE to regression models. "
                    "Ordinary point predictions lack probabilistic confidence semantics; pseudo-confidence is strictly rejected."
                ),
                "caveats": MANDATORY_SELECTIVE_CAVEATS
            }

        # 2. Sample Size Safety Guard (N < 30)
        n_samples = len(df_ref)
        if n_samples < MINIMUM_SELECTIVE_SAMPLES:
            return {
                "success": False,
                "status": SelectiveStatus.INSUFFICIENT_EVIDENCE.value,
                "task_type": task_type,
                "model_name": model_name,
                "sample_size": n_samples,
                "message": f"Sample size (N={n_samples}) is below minimum policy threshold (N={MINIMUM_SELECTIVE_SAMPLES}). Evidence is insufficient for selective prediction conclusions.",
                "caveats": MANDATORY_SELECTIVE_CAVEATS
            }

        # 3. Model Probability Support Check
        meta = ModelCandidateRegistry.get_model_metadata(task_type, model_name)
        if not meta or not meta.get("supports_proba", False):
            return {
                "success": False,
                "status": SelectiveStatus.PROBABILITY_UNAVAILABLE.value,
                "task_type": task_type,
                "model_name": model_name,
                "message": f"Candidate model '{model_name}' does not expose predict_proba() for task '{task_type}'. Confidence analysis cannot be performed without valid probabilities.",
                "caveats": MANDATORY_SELECTIVE_CAVEATS
            }

        # 4. Generate Probabilities (OOF on Reference, or Eval Set if provided)
        if df_eval is not None and not df_eval.empty:
            eval_oof = OOFCalibrationEngine.predict_evaluation_set(
                df_train=df_ref,
                df_eval=df_eval,
                model_name=model_name,
                task_type=task_type,
                target_col=target_col,
                multilabel_cols=multilabel_cols,
                random_seed=random_seed
            )
            y_true = eval_oof["y_true"]
            y_prob = eval_oof["y_prob"]
            class_labels = eval_oof.get("class_labels")
            target_name = eval_oof.get("target")
            eval_mode = "cross_version_evaluation"
            effective_folds = 1
        else:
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
                    "status": SelectiveStatus.PROBABILITY_UNAVAILABLE.value,
                    "task_type": task_type,
                    "model_name": model_name,
                    "message": oof_res.get("message", "Failed to generate OOF probabilities."),
                    "caveats": MANDATORY_SELECTIVE_CAVEATS
                }
            y_true = oof_res["y_true_oof"]
            y_prob = oof_res["y_prob_oof"]
            class_labels = oof_res.get("class_labels")
            target_name = oof_res.get("target")
            eval_mode = "out_of_fold_cv"
            effective_folds = oof_res.get("effective_cv_folds", cv_folds)

        # 5. Extract Confidences, Predictions, Risk Categories
        conf_data = ConfidenceAnalyzer.extract_confidence_and_predictions(
            y_prob=y_prob,
            task_type=task_type
        )
        confidences = conf_data["confidences"]
        predictions = conf_data["predictions"]
        risk_categories = conf_data["risk_categories"]

        # 6. Compute Risk-Coverage Curve & AURC
        rc_results = RiskCoverageEngine.compute_risk_coverage_curve(
            confidences=confidences,
            predictions=predictions,
            y_true=y_true,
            task_type=task_type
        )

        # 7. Compute Threshold Sweeps (0.50 to 0.95)
        thresh_results = ThresholdAnalyzer.evaluate_threshold_sweep(
            confidences=confidences,
            predictions=predictions,
            y_true=y_true,
            task_type=task_type
        )

        # 8. Identify Observed Operating Points
        operating_points = ThresholdAnalyzer.identify_observed_operating_points(
            threshold_results=thresh_results
        )

        # 9. Risk-Target Matrix
        risk_target_matrix = ThresholdAnalyzer.evaluate_risk_target_matrix(
            threshold_results=thresh_results
        )

        # 10. Confidence Buckets & High-Confidence Error Analysis
        conf_buckets = ConfidenceAnalyzer.compute_confidence_buckets(
            confidences=confidences,
            predictions=predictions,
            y_true=y_true,
            task_type=task_type
        )
        high_conf_errors = ConfidenceAnalyzer.evaluate_high_confidence_errors(
            confidences=confidences,
            predictions=predictions,
            y_true=y_true,
            task_type=task_type
        )

        # 11. Class-Wise Selective Analysis
        # Determine operating threshold for class evaluation
        best_pt = operating_points.get("best_f1_operating_point") or {}
        chosen_thresh = best_pt.get("confidence_threshold", 0.50)
        class_results = ClassSelectiveAnalyzer.evaluate_class_selective_metrics(
            confidences=confidences,
            predictions=predictions,
            y_true=y_true,
            task_type=task_type,
            class_labels=class_labels,
            confidence_threshold=chosen_thresh
        )

        # 12. Human Review Queue Construction
        high_risk_classes = [
            c["class_index"] for c in class_results
            if c.get("risk_flag") == "HIGH_SELECTIVE_RISK"
        ]
        review_queue = AbstentionEngine.build_review_queue(
            confidences=confidences,
            predictions=predictions,
            y_true=y_true,
            task_type=task_type,
            abstention_threshold=chosen_thresh,
            high_risk_classes=high_risk_classes,
            max_queue_items=50
        )

        # 13. Joint Performance Gain
        joint_performance = SelectiveEvaluator.compute_joint_performance_gain(
            full_coverage_metrics=rc_results.get("full_coverage_metrics", {}),
            operating_point=best_pt
        )

        # 14. Bootstrap Uncertainty Estimation
        bootstrap_ci = SelectiveEvaluator.compute_bootstrap_uncertainty(
            confidences=confidences,
            predictions=predictions,
            y_true=y_true,
            task_type=task_type,
            n_bootstraps=n_bootstraps,
            random_seed=random_seed
        )

        # 15. Optional: Calibration Method Comparison
        method_comparison = None
        if run_method_comparison and task_type in [TASK_BINARY, TASK_MULTICLASS]:
            try:
                method_comparison = SelectiveComparator.compare_calibration_methods_selective(
                    df=df_ref,
                    model_name=model_name,
                    task_type=task_type,
                    target_col=target_col,
                    multilabel_cols=multilabel_cols,
                    cv_folds=cv_folds,
                    random_seed=random_seed
                )
            except Exception as e:
                method_comparison = {"applicable": False, "error": str(e)}

        # 16. Optional: Robustness Perturbation Evaluation
        robustness_comparison = None
        if run_robustness:
            try:
                from src.ml.robustness.perturbation_engine import PerturbationEngine
                feat_cols = [c for c in df_ref.columns if c != target_col]
                scenario_cat = "noise" if "noise" in robustness_scenario else robustness_scenario
                df_perturbed, _ = PerturbationEngine.run_single_perturbation(
                    df_baseline=df_ref,
                    category=scenario_cat,
                    intensity=robustness_intensity,
                    task_type=task_type,
                    target_col=target_col,
                    multilabel_cols=multilabel_cols,
                    feature_cols=feat_cols,
                    random_seed=random_seed + 200
                )
                pert_eval = cls.run_selective_evaluation(
                    df_ref=df_perturbed,
                    model_name=model_name,
                    task_type=task_type,
                    target_col=target_col,
                    multilabel_cols=multilabel_cols,
                    cv_folds=cv_folds,
                    random_seed=random_seed,
                    run_robustness=False,
                    n_bootstraps=50
                )
                if pert_eval.get("success"):
                    robustness_comparison = SelectiveComparator.compare_robustness_selective(
                        baseline_selective=rc_results,
                        perturbed_selective=pert_eval,
                        scenario_name=robustness_scenario,
                        intensity=robustness_intensity
                    )
            except Exception as e:
                robustness_comparison = {"error": str(e)}

        # Extract primary metrics
        aurc = rc_results["aurc"]
        norm_aurc = rc_results["normalized_aurc"]
        full_risk = rc_results["full_coverage_risk"]
        checkpoints = rc_results["key_checkpoints"]

        return {
            "success": True,
            "status": SelectiveStatus.READY.value,
            "model_name": model_name,
            "task_type": task_type,
            "target": target_name,
            "sample_size": n_samples,
            "evaluation_mode": eval_mode,
            "effective_cv_folds": effective_folds,
            "class_labels": class_labels,
            # Primary metrics
            "aurc": aurc,
            "normalized_aurc": norm_aurc,
            "full_coverage_risk": full_risk,
            "full_coverage_metrics": rc_results["full_coverage_metrics"],
            "key_checkpoints": checkpoints,
            # Curves and tables
            "risk_coverage_curve": rc_results["curve"],
            "threshold_sweep": thresh_results,
            "observed_operating_points": operating_points,
            "risk_target_matrix": risk_target_matrix,
            "confidence_buckets": conf_buckets,
            "high_confidence_errors": high_conf_errors,
            "class_selective_metrics": class_results,
            "review_queue": review_queue,
            "joint_performance_gain": joint_performance,
            "bootstrap_uncertainty": bootstrap_ci,
            "method_comparison": method_comparison,
            "robustness_comparison": robustness_comparison,
            "caveats": MANDATORY_SELECTIVE_CAVEATS
        }
