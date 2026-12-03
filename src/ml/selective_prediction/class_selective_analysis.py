"""
Phase 18: Class-Wise Selective Analysis.
Computes class-specific and label-specific selective prediction metrics,
identifies classes with elevated selective risk, and flags sparse support.
"""

from typing import Dict, List, Any, Optional
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score

from src.ml.benchmarking.benchmark_schema import (
    TASK_BINARY, TASK_MULTICLASS, TASK_MULTILABEL
)


class ClassSelectiveAnalyzer:
    """Computes class-wise and label-wise selective prediction characteristics."""

    @classmethod
    def evaluate_class_selective_metrics(
        cls,
        confidences: np.ndarray,
        predictions: np.ndarray,
        y_true: np.ndarray,
        task_type: str,
        class_labels: Optional[List[str]] = None,
        confidence_threshold: float = 0.50
    ) -> List[Dict[str, Any]]:
        """
        Calculates selective performance per class (or per label for multilabel).
        """
        y_t = np.asarray(y_true)
        n_samples = len(confidences)
        if n_samples == 0:
            return []

        if task_type in [TASK_BINARY, TASK_MULTICLASS]:
            # Distinct classes present
            classes = sorted(list(set(y_t).union(set(predictions))))
            labels_map = {
                c: (class_labels[i] if class_labels and i < len(class_labels) else str(c))
                for i, c in enumerate(classes)
            }

            results: List[Dict[str, Any]] = []

            for c in classes:
                c_name = labels_map[c]
                # True support
                support = int(np.sum(y_t == c))
                # Total predictions for class c
                pred_c_mask = (predictions == c)
                total_pred_c = int(np.sum(pred_c_mask))

                if total_pred_c == 0:
                    results.append({
                        "class_index": int(c),
                        "class_name": c_name,
                        "support": support,
                        "predictions_count": 0,
                        "accepted_count": 0,
                        "coverage": 0.0,
                        "abstention_rate": 1.0,
                        "selective_risk": None,
                        "precision": None,
                        "recall": 0.0 if support > 0 else None,
                        "f1": None,
                        "mean_confidence": None,
                        "risk_flag": "NO_PREDICTIONS"
                    })
                    continue

                # Accepted predictions for class c meeting threshold
                accepted_c_mask = pred_c_mask & (confidences >= confidence_threshold)
                acc_count = int(np.sum(accepted_c_mask))
                cov = round(float(acc_count / total_pred_c), 4)
                abstention = round(float(1.0 - cov), 4)

                if acc_count == 0:
                    results.append({
                        "class_index": int(c),
                        "class_name": c_name,
                        "support": support,
                        "predictions_count": total_pred_c,
                        "accepted_count": 0,
                        "coverage": 0.0,
                        "abstention_rate": 1.0,
                        "selective_risk": None,
                        "precision": None,
                        "recall": 0.0,
                        "f1": None,
                        "mean_confidence": round(float(np.mean(confidences[pred_c_mask])), 4),
                        "risk_flag": "ALL_ABSTAINED"
                    })
                    continue

                # Selective risk among accepted predictions for class c
                correct_accepted = int(np.sum((y_t[accepted_c_mask] == c)))
                errors_accepted = acc_count - correct_accepted
                c_risk = round(float(errors_accepted / acc_count), 4)
                prec = round(float(correct_accepted / acc_count), 4)

                # Recall among accepted vs total support
                rec = round(float(correct_accepted / support), 4) if support > 0 else 0.0
                if prec + rec > 0:
                    f1 = round(float(2 * prec * rec / (prec + rec)), 4)
                else:
                    f1 = 0.0

                mean_conf = round(float(np.mean(confidences[accepted_c_mask])), 4)

                # Flag elevated selective risk
                if c_risk >= 0.25 and acc_count >= 3:
                    risk_flag = "HIGH_SELECTIVE_RISK"
                elif acc_count < 5:
                    risk_flag = "LOW_SUPPORT"
                else:
                    risk_flag = "NORMAL"

                results.append({
                    "class_index": int(c),
                    "class_name": c_name,
                    "support": support,
                    "predictions_count": total_pred_c,
                    "accepted_count": acc_count,
                    "coverage": cov,
                    "abstention_rate": abstention,
                    "selective_risk": c_risk,
                    "precision": prec,
                    "recall": rec,
                    "f1": f1,
                    "mean_confidence": mean_conf,
                    "risk_flag": risk_flag
                })

            return results

        elif task_type == TASK_MULTILABEL:
            # Multi-label: Evaluate each label column independently
            n_labels = y_t.shape[1] if y_t.ndim == 2 else 1
            results: List[Dict[str, Any]] = []

            for l_idx in range(n_labels):
                l_name = class_labels[l_idx] if class_labels and l_idx < len(class_labels) else f"label_{l_idx}"
                y_l = y_t[:, l_idx]
                p_l = predictions[:, l_idx]
                # Label confidence
                c_l = confidences if confidences.ndim == 1 else confidences[:, l_idx]

                support = int(np.sum(y_l == 1))
                accepted_mask = c_l >= confidence_threshold
                acc_count = int(np.sum(accepted_mask))
                cov = round(float(acc_count / n_samples), 4)
                abstention = round(float(1.0 - cov), 4)

                if acc_count == 0:
                    results.append({
                        "class_index": l_idx,
                        "class_name": l_name,
                        "support": support,
                        "predictions_count": int(np.sum(p_l == 1)),
                        "accepted_count": 0,
                        "coverage": 0.0,
                        "abstention_rate": 1.0,
                        "selective_risk": None,
                        "precision": None,
                        "recall": 0.0,
                        "f1": None,
                        "mean_confidence": None,
                        "risk_flag": "ALL_ABSTAINED"
                    })
                    continue

                # Error rate on accepted predictions for label l
                sub_y_l = y_l[accepted_mask]
                sub_p_l = p_l[accepted_mask]
                err_count = int(np.sum(sub_y_l != sub_p_l))
                sel_risk = round(float(err_count / acc_count), 4)

                prec = float(precision_score(sub_y_l, sub_p_l, zero_division=0))
                rec = float(recall_score(sub_y_l, sub_p_l, zero_division=0))
                f1 = float(f1_score(sub_y_l, sub_p_l, zero_division=0))
                mean_conf = round(float(np.mean(c_l[accepted_mask])), 4)

                risk_flag = "HIGH_SELECTIVE_RISK" if (sel_risk >= 0.25 and acc_count >= 3) else "NORMAL"

                results.append({
                    "class_index": l_idx,
                    "class_name": l_name,
                    "support": support,
                    "predictions_count": int(np.sum(p_l == 1)),
                    "accepted_count": acc_count,
                    "coverage": cov,
                    "abstention_rate": abstention,
                    "selective_risk": sel_risk,
                    "precision": round(prec, 4),
                    "recall": round(rec, 4),
                    "f1": round(f1, 4),
                    "mean_confidence": mean_conf,
                    "risk_flag": risk_flag
                })

            return results

        return []
