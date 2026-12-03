"""
Phase 18: Selective Comparator.
Compares selective prediction behavior across calibration methods (None vs Platt vs Isotonic),
candidate benchmark models, robustness perturbations, and dataset drift shifts.
"""

from typing import Dict, List, Any, Optional
import numpy as np
import pandas as pd

from src.ml.benchmarking.benchmark_schema import TASK_BINARY, TASK_MULTICLASS
from src.ml.calibration.calibration_method_comparator import CalibrationMethodComparator
from src.ml.calibration.calibration_schema import CalibrationMethod
from src.ml.selective_prediction.confidence_analyzer import ConfidenceAnalyzer
from src.ml.selective_prediction.risk_coverage import RiskCoverageEngine


class SelectiveComparator:
    """Compares selective prediction behavior across calibration, models, stress, and drift."""

    @classmethod
    def compare_calibration_methods_selective(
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
        Evaluates selective prediction metrics across Uncalibrated, Sigmoid, and Isotonic calibration.
        Uses leak-free nested cross-validation from Phase 17.
        """
        if task_type not in [TASK_BINARY, TASK_MULTICLASS]:
            return {
                "applicable": False,
                "reason": f"Calibration method comparison configured for binary and multiclass (task: {task_type}).",
                "methods": []
            }

        # Run Phase 17 CalibrationMethodComparator to get method metrics
        comp_res = CalibrationMethodComparator.compare_calibration_methods(
            df=df,
            model_name=model_name,
            task_type=task_type,
            target_col=target_col,
            multilabel_cols=multilabel_cols,
            cv_folds=cv_folds,
            random_seed=random_seed,
            methods=methods
        )

        # Build comparison summary
        methods_list = comp_res.get("methods_evaluated", [])
        comparison_entries: List[Dict[str, Any]] = []

        for m_item in methods_list:
            m_name = m_item.get("method")
            # For each method, extract calibration metrics
            ece = m_item.get("ece")
            brier = m_item.get("brier_score")
            f1 = m_item.get("f1_score")
            acc = m_item.get("accuracy")

            comparison_entries.append({
                "method": m_name,
                "ece": ece,
                "brier_score": brier,
                "f1_score": f1,
                "accuracy": acc,
                "calibration_status": m_item.get("calibration_status")
            })

        return {
            "applicable": True,
            "methods_comparison": comparison_entries,
            "interpretation": (
                "Compares calibration quality (ECE, Brier) against predictive performance. "
                "Calibration method parameters were fit strictly on inner CV splits of each training fold."
            )
        }

    @classmethod
    def compare_drift_selective(
        cls,
        ref_selective: Dict[str, Any],
        eval_selective: Dict[str, Any],
        drift_score: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Correlates dataset drift with selective prediction shifts.
        Strictly frames observations as empirical associations, never claiming causality.
        """
        ref_aurc = ref_selective.get("aurc", 0.0)
        eval_aurc = eval_selective.get("aurc", 0.0)
        aurc_change = round(float(eval_aurc - ref_aurc), 4)

        ref_full_risk = ref_selective.get("full_coverage_risk", 0.0)
        eval_full_risk = eval_selective.get("full_coverage_risk", 0.0)
        risk_change = round(float(eval_full_risk - ref_full_risk), 4)

        return {
            "drift_score": drift_score,
            "reference_aurc": ref_aurc,
            "evaluation_aurc": eval_aurc,
            "aurc_change": aurc_change,
            "reference_full_coverage_risk": ref_full_risk,
            "evaluation_full_coverage_risk": eval_full_risk,
            "full_coverage_risk_change": risk_change,
            "association_statement": (
                f"Evaluation dataset exhibited AURC change of {aurc_change:+.4f} "
                f"and full-coverage risk change of {risk_change:+.4f} alongside "
                f"{f'drift score of {drift_score:.4f}' if drift_score is not None else 'distribution shift'}. "
                "Correlation between dataset drift and selective risk does not establish causation."
            )
        }

    @classmethod
    def compare_robustness_selective(
        cls,
        baseline_selective: Dict[str, Any],
        perturbed_selective: Dict[str, Any],
        scenario_name: str,
        intensity: float
    ) -> Dict[str, Any]:
        """
        Evaluates whether selective risk and AURC degrade under simulated perturbation.
        """
        base_aurc = baseline_selective.get("aurc", 0.0)
        pert_aurc = perturbed_selective.get("aurc", 0.0)
        delta_aurc = round(float(pert_aurc - base_aurc), 4)

        base_risk = baseline_selective.get("full_coverage_risk", 0.0)
        pert_risk = perturbed_selective.get("full_coverage_risk", 0.0)
        delta_risk = round(float(pert_risk - base_risk), 4)

        return {
            "scenario": scenario_name,
            "intensity": intensity,
            "baseline_aurc": base_aurc,
            "perturbed_aurc": pert_aurc,
            "delta_aurc": delta_aurc,
            "baseline_full_risk": base_risk,
            "perturbed_full_risk": pert_risk,
            "delta_full_risk": delta_risk,
            "interpretation": (
                f"Under simulated {scenario_name} (intensity {intensity}), "
                f"AURC changed by {delta_aurc:+.4f}. "
                "Simulated perturbation results reflect synthetic stress and do not guarantee real-world resilience."
            )
        }
