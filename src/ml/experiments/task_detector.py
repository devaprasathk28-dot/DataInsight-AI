import pandas as pd
import numpy as np

class TaskDetector:
    """Automatic Task Detection Engine for User Dataset Target Columns."""

    @classmethod
    def detect_task(cls, df: pd.DataFrame, target_col: str = None, multilabel_cols: list = None):
        """
        Inspects dataset columns to infer the appropriate machine learning task type:
          - Regression
          - Binary Classification
          - Multiclass Classification
          - Multilabel Classification
        """
        if multilabel_cols and len(multilabel_cols) > 1:
            return {
                "task_type": "multilabel",
                "requires_target_selection": False,
                "target_columns": multilabel_cols,
                "num_targets": len(multilabel_cols),
                "description": f"Multilabel Classification across {len(multilabel_cols)} binary target columns.",
                "classes": multilabel_cols
            }

        if target_col is None or target_col not in df.columns:
            from src.core.schema import TARGET_CANDIDATES
            found_target = None
            for cand in TARGET_CANDIDATES:
                if cand in df.columns:
                    found_target = cand
                    break
            if found_target:
                target_col = found_target
            else:
                return {
                    "task_type": "unspecified",
                    "requires_target_selection": True,
                    "target_columns": [],
                    "num_targets": 0,
                    "n_classes": None,
                    "classes": [],
                    "description": "No target column specified or detected. Supervised learning requires an explicit target column."
                }

        col_data = df[target_col].dropna()
        n_unique = col_data.nunique()
        dtype_kind = col_data.dtype.kind

        # 1. Binary Classification (2 unique discrete values)
        if n_unique == 2:
            unique_vals = [str(v) for v in col_data.unique()]
            return {
                "task_type": "binary",
                "requires_target_selection": False,
                "target_columns": [target_col],
                "num_targets": 1,
                "n_classes": 2,
                "classes": unique_vals,
                "description": f"Binary Classification on target '{target_col}' with classes {unique_vals}."
            }

        # 2. Multiclass Classification (3 to 20 discrete categories)
        if (dtype_kind in ["O", "b", "S", "U", "category"]) or (dtype_kind in ["i", "u"] and 3 <= n_unique <= 20):
            unique_vals = [str(v) for v in col_data.unique()[:10]]
            return {
                "task_type": "multiclass",
                "requires_target_selection": False,
                "target_columns": [target_col],
                "num_targets": 1,
                "n_classes": n_unique,
                "classes": unique_vals,
                "description": f"Multiclass Classification on target '{target_col}' with {n_unique} unique classes."
            }

        # 3. Continuous Numeric Target -> Regression
        if dtype_kind in ["f", "i", "u"]:
            return {
                "task_type": "regression",
                "requires_target_selection": False,
                "target_columns": [target_col],
                "num_targets": 1,
                "n_classes": None,
                "classes": [],
                "description": f"Continuous Regression on target '{target_col}' (range: {col_data.min():.2f} to {col_data.max():.2f})."
            }

        # Default fallback
        return {
            "task_type": "multiclass",
            "requires_target_selection": False,
            "target_columns": [target_col],
            "num_targets": 1,
            "n_classes": n_unique,
            "classes": [str(v) for v in col_data.unique()[:5]],
            "description": f"Multiclass Classification fallback on target '{target_col}'."
        }
