"""
Phase 14: Metric Evaluator & Direction-Aware Performance Comparator.
Computes task metrics and compares performance between Reference and Current datasets.
"""

from typing import Dict, List, Any, Optional
import numpy as np
from sklearn.metrics import (
    mean_absolute_error, root_mean_squared_error, r2_score, mean_absolute_percentage_error,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, hamming_loss, jaccard_score, zero_one_loss
)

from src.ml.monitoring.monitoring_schema import (
    METRIC_DIRECTIONS, MetricDirection, PerformanceStatus,
    DEGRADATION_THRESHOLD_MODERATE, DEGRADATION_THRESHOLD_CRITICAL
)


class MonitoringEvaluator:
    """Calculates task-specific evaluation metrics and computes direction-aware deltas."""

    @classmethod
    def evaluate_regression(cls, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculates MAE, RMSE, R2, and optionally MAPE."""
        mae = float(mean_absolute_error(y_true, y_pred))
        rmse = float(root_mean_squared_error(y_true, y_pred))
        r2 = float(r2_score(y_true, y_pred))

        metrics = {
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "R2": round(r2, 4)
        }

        # Safe MAPE calculation only if no zero or near-zero target values exist
        if np.all(np.abs(y_true) > 1e-5):
            try:
                mape = float(mean_absolute_percentage_error(y_true, y_pred))
                metrics["MAPE"] = round(mape, 4)
            except Exception:
                pass

        return metrics

    @classmethod
    def evaluate_binary(
        cls,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """Calculates Accuracy, Precision, Recall, F1, ROC-AUC, and PR-AUC."""
        acc = float(accuracy_score(y_true, y_pred))
        prec = float(precision_score(y_true, y_pred, zero_division=0))
        rec = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))

        roc_auc = 0.5
        pr_auc = 0.5
        if y_prob is not None:
            try:
                # Handle 1D probabilities or 2D [:, 1]
                probs = y_prob[:, 1] if (hasattr(y_prob, "ndim") and y_prob.ndim == 2) else y_prob
                if len(np.unique(y_true)) > 1:
                    roc_auc = float(roc_auc_score(y_true, probs))
                    pr_auc = float(average_precision_score(y_true, probs))
            except Exception:
                pass

        return {
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1": round(f1, 4),
            "ROC-AUC": round(roc_auc, 4),
            "PR-AUC": round(pr_auc, 4)
        }

    @classmethod
    def evaluate_multiclass(
        cls,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        class_labels: Optional[List[Any]] = None
    ) -> Dict[str, Any]:
        """Calculates Accuracy, Macro/Weighted F1, Macro Precision, Macro Recall, and per-class metrics."""
        acc = float(accuracy_score(y_true, y_pred))
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
        macro_prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
        macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))

        res: Dict[str, Any] = {
            "Accuracy": round(acc, 4),
            "Macro F1": round(macro_f1, 4),
            "Weighted F1": round(weighted_f1, 4),
            "Macro Precision": round(macro_prec, 4),
            "Macro Recall": round(macro_rec, 4)
        }

        # Per-class breakdown
        try:
            classes = class_labels if class_labels is not None else np.unique(np.concatenate([y_true, y_pred]))
            per_class_f1 = f1_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
            res["class_metrics"] = {
                str(cls_val): {"F1": round(float(f1_val), 4)}
                for cls_val, f1_val in zip(classes, per_class_f1)
            }
        except Exception:
            res["class_metrics"] = {}

        return res

    @classmethod
    def evaluate_multilabel(
        cls,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        label_names: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Calculates Micro/Macro/Weighted F1, Hamming Loss, Jaccard Score, Subset Accuracy, and per-label F1."""
        micro_f1 = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
        h_loss = float(hamming_loss(y_true, y_pred))
        j_score = float(jaccard_score(y_true, y_pred, average="samples", zero_division=0))
        subset_acc = float(1.0 - zero_one_loss(y_true, y_pred))

        res: Dict[str, Any] = {
            "Micro F1": round(micro_f1, 4),
            "Macro F1": round(macro_f1, 4),
            "Weighted F1": round(weighted_f1, 4),
            "Hamming Loss": round(h_loss, 4),
            "Jaccard Score": round(j_score, 4),
            "Subset Accuracy": round(subset_acc, 4)
        }

        # Per-label metrics
        try:
            num_labels = y_true.shape[1] if hasattr(y_true, "shape") and len(y_true.shape) > 1 else 0
            if num_labels > 0:
                names = label_names if (label_names and len(label_names) == num_labels) else [f"Label_{i}" for i in range(num_labels)]
                per_label = {}
                for i, name in enumerate(names):
                    f1_i = float(f1_score(y_true[:, i], y_pred[:, i], zero_division=0))
                    per_label[name] = {"F1": round(f1_i, 4)}
                res["label_metrics"] = per_label
            else:
                res["label_metrics"] = {}
        except Exception:
            res["label_metrics"] = {}

        return res

    @classmethod
    def compare_metrics(
        cls,
        metrics_ref: Dict[str, Any],
        metrics_cur: Dict[str, Any],
        primary_metric_key: str
    ) -> Dict[str, Any]:
        """
        Compares reference vs current metrics respecting directionality.
        Computes absolute delta, relative delta %, and metric-level performance status.
        """
        comparison_results: List[Dict[str, Any]] = []
        overall_status = PerformanceStatus.STABLE

        for metric_name, ref_val in metrics_ref.items():
            if metric_name in ["class_metrics", "label_metrics"]:
                continue
            if metric_name not in metrics_cur:
                continue

            try:
                ref_num = float(ref_val)
                cur_num = float(metrics_cur[metric_name])
            except (ValueError, TypeError):
                continue

            direction = METRIC_DIRECTIONS.get(metric_name, MetricDirection.HIGHER_IS_BETTER)
            abs_delta = round(cur_num - ref_num, 4)

            # Relative delta with epsilon protection
            denominator = abs(ref_num) if abs(ref_num) > 1e-6 else 1e-4
            rel_delta_pct = round(((cur_num - ref_num) / denominator) * 100.0, 2)

            # Classify status based on direction
            if direction == MetricDirection.HIGHER_IS_BETTER:
                # Lower score means degradation
                if abs_delta <= -DEGRADATION_THRESHOLD_CRITICAL or rel_delta_pct <= -25.0:
                    status = PerformanceStatus.CRITICALLY_DEGRADED
                elif abs_delta <= -DEGRADATION_THRESHOLD_MODERATE or rel_delta_pct <= -5.0:
                    status = PerformanceStatus.DEGRADED
                elif abs_delta >= DEGRADATION_THRESHOLD_MODERATE or rel_delta_pct >= 5.0:
                    status = PerformanceStatus.IMPROVED
                else:
                    status = PerformanceStatus.STABLE
            else:
                # Lower is better (errors): higher score means degradation
                if abs_delta >= DEGRADATION_THRESHOLD_CRITICAL or rel_delta_pct >= 25.0:
                    status = PerformanceStatus.CRITICALLY_DEGRADED
                elif abs_delta >= DEGRADATION_THRESHOLD_MODERATE or rel_delta_pct >= 5.0:
                    status = PerformanceStatus.DEGRADED
                elif abs_delta <= -DEGRADATION_THRESHOLD_MODERATE or rel_delta_pct <= -5.0:
                    status = PerformanceStatus.IMPROVED
                else:
                    status = PerformanceStatus.STABLE

            item = {
                "metric": metric_name,
                "direction": direction.value,
                "reference": ref_num,
                "current": cur_num,
                "delta": abs_delta,
                "relative_delta_pct": rel_delta_pct,
                "status": status.value,
                "is_primary": (metric_name == primary_metric_key)
            }
            comparison_results.append(item)

            if metric_name == primary_metric_key:
                overall_status = status

        # Compare class-level breakdowns if available
        class_comparison = {}
        ref_classes = metrics_ref.get("class_metrics", {})
        cur_classes = metrics_cur.get("class_metrics", {})
        if ref_classes and cur_classes:
            for c_name, c_dict in ref_classes.items():
                if c_name in cur_classes:
                    r_f1 = c_dict.get("F1", 0.0)
                    c_f1 = cur_classes[c_name].get("F1", 0.0)
                    class_comparison[c_name] = {
                        "reference_f1": r_f1,
                        "current_f1": c_f1,
                        "delta": round(c_f1 - r_f1, 4)
                    }

        # Compare label-level breakdowns if available
        label_comparison = {}
        ref_labels = metrics_ref.get("label_metrics", {})
        cur_labels = metrics_cur.get("label_metrics", {})
        if ref_labels and cur_labels:
            for l_name, l_dict in ref_labels.items():
                if l_name in cur_labels:
                    r_f1 = l_dict.get("F1", 0.0)
                    c_f1 = cur_labels[l_name].get("F1", 0.0)
                    label_comparison[l_name] = {
                        "reference_f1": r_f1,
                        "current_f1": c_f1,
                        "delta": round(c_f1 - r_f1, 4)
                    }

        return {
            "overall_status": overall_status.value,
            "metric_comparisons": comparison_results,
            "class_comparisons": class_comparison,
            "label_comparisons": label_comparison
        }
