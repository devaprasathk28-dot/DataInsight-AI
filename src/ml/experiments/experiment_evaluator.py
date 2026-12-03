import numpy as np
from sklearn.metrics import (
    mean_absolute_error, root_mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, hamming_loss, jaccard_score, zero_one_loss
)

class ExperimentEvaluator:
    """Computes task-appropriate evaluation metrics across Regression, Binary, Multiclass, Multilabel."""

    @classmethod
    def evaluate_regression(cls, y_true, y_pred):
        mae = float(mean_absolute_error(y_true, y_pred))
        rmse = float(root_mean_squared_error(y_true, y_pred))
        r2 = float(r2_score(y_true, y_pred))
        return {
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "R2": round(r2, 4)
        }

    @classmethod
    def evaluate_binary(cls, y_true, y_pred, y_prob=None):
        acc = float(accuracy_score(y_true, y_pred))
        prec = float(precision_score(y_true, y_pred, zero_division=0))
        rec = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))

        roc_auc = 0.5
        pr_auc = 0.5
        if y_prob is not None:
            try:
                roc_auc = float(roc_auc_score(y_true, y_prob))
                pr_auc = float(average_precision_score(y_true, y_prob))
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
    def evaluate_multiclass(cls, y_true, y_pred, y_prob=None):
        acc = float(accuracy_score(y_true, y_pred))
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
        macro_prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
        macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))

        return {
            "Accuracy": round(acc, 4),
            "Macro F1": round(macro_f1, 4),
            "Weighted F1": round(weighted_f1, 4),
            "Macro Precision": round(macro_prec, 4),
            "Macro Recall": round(macro_rec, 4)
        }

    @classmethod
    def evaluate_multilabel(cls, y_true, y_pred):
        micro_f1 = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
        h_loss = float(hamming_loss(y_true, y_pred))
        j_score = float(jaccard_score(y_true, y_pred, average="samples", zero_division=0))
        subset_acc = float(1.0 - zero_one_loss(y_true, y_pred))

        return {
            "Micro F1": round(micro_f1, 4),
            "Macro F1": round(macro_f1, 4),
            "Weighted F1": round(weighted_f1, 4),
            "Hamming Loss": round(h_loss, 4),
            "Jaccard Score": round(j_score, 4),
            "Subset Accuracy": round(subset_acc, 4)
        }
