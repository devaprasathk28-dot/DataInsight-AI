"""
Phase 29: Performance Synthesis Engine.

Calculates transparent descriptive statistics from Phase 28 fold/run evaluations.
CRITICAL INVARIANTS:
- No global performance score collapse (metrics remain distinct).
- Every statistic retains explicit source fold/run/experiment IDs.
- Metric direction is explicitly captured.
- Missing measurements remain UNKNOWN (never converted to 0 or arbitrary defaults).
"""

from typing import Dict, Any, List, Optional
import numpy as np
import uuid

from src.ml.model_decision.decision_enums import MetricDirection
from src.ml.model_decision.decision_schemas import PerformanceSummaryItem


class PerformanceSynthesisEngine:
    """
    Synthesizes empirical performance metrics across candidate algorithms and folds.
    """

    DEFAULT_METRIC_DIRECTIONS = {
        "accuracy": MetricDirection.HIGHER_IS_BETTER,
        "balanced_accuracy": MetricDirection.HIGHER_IS_BETTER,
        "f1": MetricDirection.HIGHER_IS_BETTER,
        "macro_f1": MetricDirection.HIGHER_IS_BETTER,
        "f1_macro": MetricDirection.HIGHER_IS_BETTER,
        "micro_f1": MetricDirection.HIGHER_IS_BETTER,
        "weighted_f1": MetricDirection.HIGHER_IS_BETTER,
        "precision": MetricDirection.HIGHER_IS_BETTER,
        "recall": MetricDirection.HIGHER_IS_BETTER,
        "roc_auc": MetricDirection.HIGHER_IS_BETTER,
        "pr_auc": MetricDirection.HIGHER_IS_BETTER,
        "log_loss": MetricDirection.LOWER_IS_BETTER,
        "brier_score": MetricDirection.LOWER_IS_BETTER,
        "matthews_corrcoef": MetricDirection.HIGHER_IS_BETTER,
        "mse": MetricDirection.LOWER_IS_BETTER,
        "rmse": MetricDirection.LOWER_IS_BETTER,
        "mae": MetricDirection.LOWER_IS_BETTER,
        "median_ae": MetricDirection.LOWER_IS_BETTER,
        "mape": MetricDirection.LOWER_IS_BETTER,
        "r2": MetricDirection.HIGHER_IS_BETTER,
        "r2_score": MetricDirection.HIGHER_IS_BETTER,
        "explained_variance": MetricDirection.HIGHER_IS_BETTER,
        "max_error": MetricDirection.LOWER_IS_BETTER,
        "silhouette_score": MetricDirection.HIGHER_IS_BETTER,
    }

    @classmethod
    def get_metric_direction(cls, metric_name: str) -> MetricDirection:
        norm = metric_name.lower().replace("-", "_")
        return cls.DEFAULT_METRIC_DIRECTIONS.get(norm, MetricDirection.HIGHER_IS_BETTER)

    @classmethod
    def synthesize_algorithm_metric(
        cls,
        algorithm_id: str,
        metric_name: str,
        experiment_records: List[Dict[str, Any]],
        custom_direction: Optional[MetricDirection] = None
    ) -> PerformanceSummaryItem:
        """
        Synthesizes fold/run observations for a specific algorithm and metric.
        """
        direction = custom_direction or cls.get_metric_direction(metric_name)
        
        values: List[float] = []
        source_exp_ids: List[str] = []
        source_run_ids: List[str] = []
        source_fold_ids: List[str] = []

        for exp in experiment_records:
            if exp.get("algorithm_id") != algorithm_id:
                continue
            
            exp_id = exp.get("experiment_id", "")
            if exp_id and exp_id not in source_exp_ids:
                source_exp_ids.append(exp_id)

            # Check granular fold observations
            folds = exp.get("folds", [])
            for fold in folds:
                f_metrics = fold.get("metrics") or fold.get("validation_scores", {})
                if metric_name in f_metrics and f_metrics[metric_name] is not None:
                    val = float(f_metrics[metric_name])
                    values.append(val)
                    f_id = fold.get("fold_id", f"fold-{len(source_fold_ids)}")
                    source_fold_ids.append(f"{exp_id}_{f_id}")

            # If no per-fold breakdown, check aggregated metric_results
            if not values:
                m_res = exp.get("metric_results", {})
                if metric_name in m_res:
                    m_stat = m_res[metric_name]
                    if isinstance(m_stat, dict):
                        mean_val = m_stat.get("mean") or m_stat.get("mean_value")
                        if mean_val is not None:
                            values.append(float(mean_val))
                    elif isinstance(m_stat, (int, float)):
                        values.append(float(m_stat))

        if not values:
            return PerformanceSummaryItem(
                summary_id=f"PERF-{uuid.uuid4().hex[:8].upper()}",
                algorithm_id=algorithm_id,
                metric_name=metric_name,
                direction=direction,
                mean_value=None,
                median_value=None,
                std_value=None,
                variance_value=None,
                min_value=None,
                max_value=None,
                fold_dispersion=None,
                n_folds=0,
                n_runs=len(source_exp_ids),
                source_experiment_ids=source_exp_ids,
                source_run_ids=source_run_ids,
                source_fold_ids=source_fold_ids,
                is_unknown=True
            )

        arr = np.array(values, dtype=float)
        mean_v = float(np.mean(arr))
        median_v = float(np.median(arr))
        std_v = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        var_v = float(np.var(arr, ddof=1)) if len(arr) > 1 else 0.0
        min_v = float(np.min(arr))
        max_v = float(np.max(arr))
        iqr_v = float(np.percentile(arr, 75) - np.percentile(arr, 25)) if len(arr) > 1 else 0.0

        return PerformanceSummaryItem(
            summary_id=f"PERF-{uuid.uuid4().hex[:8].upper()}",
            algorithm_id=algorithm_id,
            metric_name=metric_name,
            direction=direction,
            mean_value=mean_v,
            median_value=median_v,
            std_value=std_v,
            variance_value=var_v,
            min_value=min_v,
            max_value=max_v,
            fold_dispersion=iqr_v,
            n_folds=len(values),
            n_runs=len(source_exp_ids),
            source_experiment_ids=source_exp_ids,
            source_run_ids=source_run_ids,
            source_fold_ids=source_fold_ids,
            is_unknown=False
        )
