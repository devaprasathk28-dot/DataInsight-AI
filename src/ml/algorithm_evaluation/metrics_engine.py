"""Phase 28 — Task-Aware Metrics Engine.

Provides:
- Strict metric definitions with direction and mathematical applicability
- Task-aware metric computation without hidden single-score aggregation
- Adversarial rejection of invalid metric/task combinations
"""

import math
from typing import Any, Dict, List, Optional
import numpy as np

from src.ml.algorithm_evaluation.evaluation_enums import MetricDirection, TaskType
from src.ml.algorithm_evaluation.evaluation_schemas import MetricDefinition


class MetricCalculationError(ValueError):
    """Raised when metric computation fails or is mathematically invalid."""
    pass


class MetricsEngine:
    """Manages the catalog of metrics and computes task-appropriate empirical measurements."""

    # Canonical Registry of Metrics
    CATALOG: Dict[str, MetricDefinition] = {
        # Binary Classification
        "accuracy": MetricDefinition(
            metric_id="accuracy",
            name="Accuracy",
            definition="Fraction of correctly predicted samples.",
            direction=MetricDirection.HIGHER_IS_BETTER,
            applicability=[
                TaskType.BINARY_CLASSIFICATION,
                TaskType.MULTICLASS_CLASSIFICATION,
                TaskType.MULTILABEL_CLASSIFICATION,
            ],
            aggregation_method="MEAN",
            min_value=0.0,
            max_value=1.0,
        ),
        "balanced_accuracy": MetricDefinition(
            metric_id="balanced_accuracy",
            name="Balanced Accuracy",
            definition="Average of recall obtained on each class.",
            direction=MetricDirection.HIGHER_IS_BETTER,
            applicability=[
                TaskType.BINARY_CLASSIFICATION,
                TaskType.MULTICLASS_CLASSIFICATION,
            ],
            aggregation_method="MEAN",
            min_value=0.0,
            max_value=1.0,
        ),
        "precision": MetricDefinition(
            metric_id="precision",
            name="Precision",
            definition="True positives / (True positives + False positives).",
            direction=MetricDirection.HIGHER_IS_BETTER,
            applicability=[TaskType.BINARY_CLASSIFICATION],
            aggregation_method="MEAN",
            min_value=0.0,
            max_value=1.0,
        ),
        "recall": MetricDefinition(
            metric_id="recall",
            name="Recall",
            definition="True positives / (True positives + False negatives).",
            direction=MetricDirection.HIGHER_IS_BETTER,
            applicability=[TaskType.BINARY_CLASSIFICATION],
            aggregation_method="MEAN",
            min_value=0.0,
            max_value=1.0,
        ),
        "f1": MetricDefinition(
            metric_id="f1",
            name="F1 Score",
            definition="Harmonic mean of precision and recall.",
            direction=MetricDirection.HIGHER_IS_BETTER,
            applicability=[TaskType.BINARY_CLASSIFICATION],
            aggregation_method="MEAN",
            min_value=0.0,
            max_value=1.0,
        ),
        "roc_auc": MetricDefinition(
            metric_id="roc_auc",
            name="ROC AUC",
            definition="Area under the Receiver Operating Characteristic curve.",
            direction=MetricDirection.HIGHER_IS_BETTER,
            applicability=[
                TaskType.BINARY_CLASSIFICATION,
                TaskType.MULTICLASS_CLASSIFICATION,
            ],
            aggregation_method="MEAN",
            min_value=0.0,
            max_value=1.0,
        ),
        "pr_auc": MetricDefinition(
            metric_id="pr_auc",
            name="PR AUC",
            definition="Area under the Precision-Recall curve.",
            direction=MetricDirection.HIGHER_IS_BETTER,
            applicability=[TaskType.BINARY_CLASSIFICATION],
            aggregation_method="MEAN",
            min_value=0.0,
            max_value=1.0,
        ),
        "log_loss": MetricDefinition(
            metric_id="log_loss",
            name="Log Loss",
            definition="Negative log-likelihood of the true labels given predicted probabilities.",
            direction=MetricDirection.LOWER_IS_BETTER,
            applicability=[
                TaskType.BINARY_CLASSIFICATION,
                TaskType.MULTICLASS_CLASSIFICATION,
            ],
            aggregation_method="MEAN",
            min_value=0.0,
            max_value=None,
        ),
        "brier_score": MetricDefinition(
            metric_id="brier_score",
            name="Brier Score",
            definition="Mean squared difference between predicted probability and actual outcome.",
            direction=MetricDirection.LOWER_IS_BETTER,
            applicability=[TaskType.BINARY_CLASSIFICATION],
            aggregation_method="MEAN",
            min_value=0.0,
            max_value=1.0,
        ),
        # Multiclass / Multilabel
        "macro_f1": MetricDefinition(
            metric_id="macro_f1",
            name="Macro F1",
            definition="Unweighted mean of F1 scores across classes.",
            direction=MetricDirection.HIGHER_IS_BETTER,
            applicability=[
                TaskType.BINARY_CLASSIFICATION,
                TaskType.MULTICLASS_CLASSIFICATION,
                TaskType.MULTILABEL_CLASSIFICATION,
            ],
            aggregation_method="MEAN",
            min_value=0.0,
            max_value=1.0,
        ),
        "weighted_f1": MetricDefinition(
            metric_id="weighted_f1",
            name="Weighted F1",
            definition="Support-weighted mean of F1 scores across classes.",
            direction=MetricDirection.HIGHER_IS_BETTER,
            applicability=[
                TaskType.BINARY_CLASSIFICATION,
                TaskType.MULTICLASS_CLASSIFICATION,
                TaskType.MULTILABEL_CLASSIFICATION,
            ],
            aggregation_method="MEAN",
            min_value=0.0,
            max_value=1.0,
        ),
        "macro_precision": MetricDefinition(
            metric_id="macro_precision",
            name="Macro Precision",
            definition="Unweighted mean of precision scores across classes.",
            direction=MetricDirection.HIGHER_IS_BETTER,
            applicability=[
                TaskType.MULTICLASS_CLASSIFICATION,
                TaskType.MULTILABEL_CLASSIFICATION,
            ],
            aggregation_method="MEAN",
            min_value=0.0,
            max_value=1.0,
        ),
        "macro_recall": MetricDefinition(
            metric_id="macro_recall",
            name="Macro Recall",
            definition="Unweighted mean of recall scores across classes.",
            direction=MetricDirection.HIGHER_IS_BETTER,
            applicability=[
                TaskType.MULTICLASS_CLASSIFICATION,
                TaskType.MULTILABEL_CLASSIFICATION,
            ],
            aggregation_method="MEAN",
            min_value=0.0,
            max_value=1.0,
        ),
        "hamming_loss": MetricDefinition(
            metric_id="hamming_loss",
            name="Hamming Loss",
            definition="Fraction of wrong labels in multilabel classification.",
            direction=MetricDirection.LOWER_IS_BETTER,
            applicability=[TaskType.MULTILABEL_CLASSIFICATION],
            aggregation_method="MEAN",
            min_value=0.0,
            max_value=1.0,
        ),
        "jaccard": MetricDefinition(
            metric_id="jaccard",
            name="Jaccard Similarity",
            definition="Intersection over union for multilabel sets.",
            direction=MetricDirection.HIGHER_IS_BETTER,
            applicability=[TaskType.MULTILABEL_CLASSIFICATION],
            aggregation_method="MEAN",
            min_value=0.0,
            max_value=1.0,
        ),
        # Regression
        "mae": MetricDefinition(
            metric_id="mae",
            name="Mean Absolute Error",
            definition="Mean absolute difference between predicted and true values.",
            direction=MetricDirection.LOWER_IS_BETTER,
            applicability=[TaskType.REGRESSION, TaskType.TIME_SERIES_FORECASTING],
            aggregation_method="MEAN",
            min_value=0.0,
            max_value=None,
        ),
        "mse": MetricDefinition(
            metric_id="mse",
            name="Mean Squared Error",
            definition="Mean squared difference between predicted and true values.",
            direction=MetricDirection.LOWER_IS_BETTER,
            applicability=[TaskType.REGRESSION, TaskType.TIME_SERIES_FORECASTING],
            aggregation_method="MEAN",
            min_value=0.0,
            max_value=None,
        ),
        "rmse": MetricDefinition(
            metric_id="rmse",
            name="Root Mean Squared Error",
            definition="Square root of mean squared error.",
            direction=MetricDirection.LOWER_IS_BETTER,
            applicability=[TaskType.REGRESSION, TaskType.TIME_SERIES_FORECASTING],
            aggregation_method="MEAN",
            min_value=0.0,
            max_value=None,
        ),
        "r2": MetricDefinition(
            metric_id="r2",
            name="R-squared",
            definition="Proportion of variance explained by model.",
            direction=MetricDirection.HIGHER_IS_BETTER,
            applicability=[TaskType.REGRESSION],
            aggregation_method="MEAN",
            min_value=None,
            max_value=1.0,
        ),
        "mape": MetricDefinition(
            metric_id="mape",
            name="Mean Absolute Percentage Error",
            definition="Mean percentage error between predictions and true values.",
            direction=MetricDirection.LOWER_IS_BETTER,
            applicability=[TaskType.REGRESSION, TaskType.TIME_SERIES_FORECASTING],
            aggregation_method="MEAN",
            min_value=0.0,
            max_value=None,
        ),
        "smape": MetricDefinition(
            metric_id="smape",
            name="Symmetric MAPE",
            definition="Symmetric mean absolute percentage error.",
            direction=MetricDirection.LOWER_IS_BETTER,
            applicability=[TaskType.REGRESSION, TaskType.TIME_SERIES_FORECASTING],
            aggregation_method="MEAN",
            min_value=0.0,
            max_value=200.0,
        ),
        "median_ae": MetricDefinition(
            metric_id="median_ae",
            name="Median Absolute Error",
            definition="Median of all absolute differences between target and prediction.",
            direction=MetricDirection.LOWER_IS_BETTER,
            applicability=[TaskType.REGRESSION],
            aggregation_method="MEDIAN",
            min_value=0.0,
            max_value=None,
        ),
    }

    @classmethod
    def get_metric(cls, metric_id: str) -> MetricDefinition:
        """Retrieve metric definition by ID."""
        key = metric_id.lower().strip()
        if key not in cls.CATALOG:
            raise KeyError(f"Metric '{metric_id}' not found in Phase 28 metrics catalog.")
        return cls.CATALOG[key]

    @classmethod
    def list_metrics(cls, task_type: Optional[TaskType] = None) -> List[MetricDefinition]:
        """List all metrics or filter by task applicability."""
        if task_type is None:
            return list(cls.CATALOG.values())
        return [m for m in cls.CATALOG.values() if task_type in m.applicability]

    @classmethod
    def validate_metric_applicability(cls, metric_id: str, task_type: TaskType) -> None:
        """Ensure metric is mathematically applicable to the given task."""
        metric_def = cls.get_metric(metric_id)
        if task_type not in metric_def.applicability:
            raise MetricCalculationError(
                f"Metric '{metric_id}' is not applicable to task type '{task_type.value}'. "
                f"Applicable tasks: {[t.value for t in metric_def.applicability]}"
            )

    @classmethod
    def calculate_metric(
        cls,
        metric_id: str,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None,
        task_type: TaskType = TaskType.BINARY_CLASSIFICATION,
    ) -> float:
        """Computes a specific metric value."""
        cls.validate_metric_applicability(metric_id, task_type)
        key = metric_id.lower().strip()

        y_t = np.asarray(y_true)
        y_p = np.asarray(y_pred)

        from sklearn import metrics as skm

        if key == "accuracy":
            return float(skm.accuracy_score(y_t, y_p))
        elif key == "balanced_accuracy":
            return float(skm.balanced_accuracy_score(y_t, y_p))
        elif key == "precision":
            return float(skm.precision_score(y_t, y_p, zero_division=0))
        elif key == "recall":
            return float(skm.recall_score(y_t, y_p, zero_division=0))
        elif key == "f1":
            return float(skm.f1_score(y_t, y_p, zero_division=0))
        elif key == "macro_f1":
            return float(skm.f1_score(y_t, y_p, average="macro", zero_division=0))
        elif key == "weighted_f1":
            return float(skm.f1_score(y_t, y_p, average="weighted", zero_division=0))
        elif key == "macro_precision":
            return float(skm.precision_score(y_t, y_p, average="macro", zero_division=0))
        elif key == "macro_recall":
            return float(skm.recall_score(y_t, y_p, average="macro", zero_division=0))
        elif key == "roc_auc":
            if y_prob is None:
                raise MetricCalculationError("ROC AUC calculation requires predicted probabilities (y_prob).")
            if task_type == TaskType.MULTICLASS_CLASSIFICATION:
                return float(skm.roc_auc_score(y_t, y_prob, multi_class="ovr"))
            prob_col = y_prob[:, 1] if y_prob.ndim == 2 and y_prob.shape[1] > 1 else y_prob
            return float(skm.roc_auc_score(y_t, prob_col))
        elif key == "pr_auc":
            if y_prob is None:
                raise MetricCalculationError("PR AUC calculation requires predicted probabilities (y_prob).")
            prob_col = y_prob[:, 1] if y_prob.ndim == 2 and y_prob.shape[1] > 1 else y_prob
            precision, recall, _ = skm.precision_recall_curve(y_t, prob_col)
            return float(skm.auc(recall, precision))
        elif key == "log_loss":
            if y_prob is None:
                raise MetricCalculationError("Log Loss calculation requires predicted probabilities (y_prob).")
            return float(skm.log_loss(y_t, y_prob))
        elif key == "brier_score":
            if y_prob is None:
                raise MetricCalculationError("Brier score calculation requires predicted probabilities (y_prob).")
            prob_col = y_prob[:, 1] if y_prob.ndim == 2 and y_prob.shape[1] > 1 else y_prob
            return float(skm.brier_score_loss(y_t, prob_col))
        elif key == "hamming_loss":
            return float(skm.hamming_loss(y_t, y_p))
        elif key == "jaccard":
            return float(skm.jaccard_score(y_t, y_p, average="macro", zero_division=0))
        # Regression
        elif key == "mae":
            return float(skm.mean_absolute_error(y_t, y_p))
        elif key == "mse":
            return float(skm.mean_squared_error(y_t, y_p))
        elif key == "rmse":
            return float(np.sqrt(skm.mean_squared_error(y_t, y_p)))
        elif key == "r2":
            return float(skm.r2_score(y_t, y_p))
        elif key == "median_ae":
            return float(skm.median_absolute_error(y_t, y_p))
        elif key == "mape":
            return float(skm.mean_absolute_percentage_error(y_t, y_p))
        elif key == "smape":
            denom = (np.abs(y_t) + np.abs(y_p)) / 2.0
            diff = np.abs(y_p - y_t)
            # Avoid divide by zero
            with np.errstate(divide="ignore", invalid="ignore"):
                val = np.where(denom == 0, 0.0, diff / denom)
            return float(np.mean(val) * 100.0)
        else:
            raise MetricCalculationError(f"Unsupported metric implementation for '{metric_id}'.")
