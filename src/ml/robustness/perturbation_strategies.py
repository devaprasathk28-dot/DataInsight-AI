"""
Phase 15: Perturbation Strategies.
Implements non-destructive, reproducible data perturbation functions for each stress scenario.
Guarantees strict non-mutation of baseline datasets and isolation between intensities.
"""

from typing import Dict, List, Any, Optional, Tuple
import copy
import numpy as np
import pandas as pd

from src.ml.robustness.robustness_schema import (
    PerturbationCategory, INTENSITY_LABELS, TASK_REGRESSION, TASK_MULTILABEL
)


class PerturbationStrategies:
    """Provides pure, deterministic perturbation functions for evaluation data."""

    @classmethod
    def apply_missingness(
        cls,
        df: pd.DataFrame,
        intensity: float,
        target_col: Optional[str] = None,
        multilabel_cols: Optional[List[str]] = None,
        feature_cols: Optional[List[str]] = None,
        random_seed: int = 42
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Artificially introduces MCAR-style missing values into feature columns.
        Never alters target columns or identifier columns.
        """
        perturbed_df = df.copy(deep=True)
        if intensity <= 0.0:
            return perturbed_df, {
                "applicable": True,
                "affected_features": [],
                "affected_cells": 0,
                "affected_rows": 0,
                "description": "Baseline evaluation (0% synthetic missingness)"
            }

        protected = set()
        if target_col:
            protected.add(target_col)
        if multilabel_cols:
            protected.update(multilabel_cols)

        f_cols = [c for c in (feature_cols or df.columns) if c not in protected]
        if not f_cols:
            return perturbed_df, {
                "applicable": False,
                "reason": "No eligible feature columns available for missingness perturbation."
            }

        rng = np.random.RandomState(random_seed)
        total_cells = len(df) * len(f_cols)
        affected_cells = 0
        affected_row_set = set()
        affected_feature_set = set()

        for col in f_cols:
            # Mask approximately `intensity` fraction of rows
            mask = rng.rand(len(df)) < intensity
            num_masked = int(np.sum(mask))
            if num_masked > 0:
                affected_cells += num_masked
                affected_feature_set.add(col)
                # Mark rows
                row_indices = np.where(mask)[0]
                affected_row_set.update(row_indices)
                # Assign np.nan (cast to float only if integer to hold NaN)
                if pd.api.types.is_integer_dtype(perturbed_df[col]):
                    perturbed_df[col] = perturbed_df[col].astype(float)
                perturbed_df.loc[mask, col] = np.nan

        return perturbed_df, {
            "applicable": True,
            "affected_features": sorted(list(affected_feature_set)),
            "affected_cells": affected_cells,
            "affected_rows": len(affected_row_set),
            "intensity": intensity,
            "label": INTENSITY_LABELS.get(PerturbationCategory.MISSINGNESS.value, {}).get(intensity, f"{intensity*100:.1f}%")
        }

    @classmethod
    def apply_outliers(
        cls,
        df: pd.DataFrame,
        intensity: float,
        target_col: Optional[str] = None,
        multilabel_cols: Optional[List[str]] = None,
        feature_cols: Optional[List[str]] = None,
        random_seed: int = 42
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Introduces controlled extreme numeric outliers (+/- 4 standard deviations).
        Never alters target columns. Returns NOT_APPLICABLE if no numeric features exist.
        """
        perturbed_df = df.copy(deep=True)
        if intensity <= 0.0:
            return perturbed_df, {
                "applicable": True,
                "affected_features": [],
                "affected_cells": 0,
                "affected_rows": 0,
                "description": "Baseline evaluation (0% synthetic outliers)"
            }

        protected = set()
        if target_col:
            protected.add(target_col)
        if multilabel_cols:
            protected.update(multilabel_cols)

        all_features = [c for c in (feature_cols or df.columns) if c not in protected]
        # Identify numeric features
        num_cols = [c for c in all_features if pd.api.types.is_numeric_dtype(df[c])]
        if not num_cols:
            return perturbed_df, {
                "applicable": False,
                "reason": "No numeric feature columns found in dataset for outlier perturbation."
            }

        rng = np.random.RandomState(random_seed)
        affected_cells = 0
        affected_row_set = set()
        affected_feature_set = set()

        for col in num_cols:
            series = df[col].dropna()
            if series.empty:
                continue
            std = float(series.std())
            mean = float(series.mean())
            if std == 0.0 or np.isnan(std):
                std = 1.0

            mask = rng.rand(len(df)) < intensity
            num_outliers = int(np.sum(mask))
            if num_outliers > 0:
                affected_cells += num_outliers
                affected_feature_set.add(col)
                row_indices = np.where(mask)[0]
                affected_row_set.update(row_indices)

                # Random sign (+ or -)
                signs = rng.choice([-1.0, 1.0], size=num_outliers)
                outlier_values = mean + signs * 4.0 * std
                if pd.api.types.is_integer_dtype(perturbed_df[col]):
                    perturbed_df[col] = perturbed_df[col].astype(float)
                perturbed_df.loc[mask, col] = outlier_values

        return perturbed_df, {
            "applicable": True,
            "affected_features": sorted(list(affected_feature_set)),
            "affected_cells": affected_cells,
            "affected_rows": len(affected_row_set),
            "intensity": intensity,
            "label": INTENSITY_LABELS.get(PerturbationCategory.OUTLIERS.value, {}).get(intensity, f"{intensity*100:.1f}%")
        }

    @classmethod
    def apply_distribution_shift(
        cls,
        df: pd.DataFrame,
        intensity: float,
        target_col: Optional[str] = None,
        multilabel_cols: Optional[List[str]] = None,
        feature_cols: Optional[List[str]] = None,
        random_seed: int = 42
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Applies controlled mean shift (additive shift of intensity * std) to numeric features.
        Never alters target columns. Returns NOT_APPLICABLE if no numeric features exist.
        """
        perturbed_df = df.copy(deep=True)
        if intensity <= 0.0:
            return perturbed_df, {
                "applicable": True,
                "affected_features": [],
                "affected_cells": 0,
                "affected_rows": 0,
                "description": "Baseline evaluation (0.0 sigma distribution shift)"
            }

        protected = set()
        if target_col:
            protected.add(target_col)
        if multilabel_cols:
            protected.update(multilabel_cols)

        all_features = [c for c in (feature_cols or df.columns) if c not in protected]
        num_cols = [c for c in all_features if pd.api.types.is_numeric_dtype(df[c])]
        if not num_cols:
            return perturbed_df, {
                "applicable": False,
                "reason": "No numeric feature columns found in dataset for distribution shift perturbation."
            }

        affected_feature_set = set()
        for col in num_cols:
            series = df[col].dropna()
            if series.empty:
                continue
            std = float(series.std())
            if std == 0.0 or np.isnan(std):
                std = 1.0
            shift_amount = intensity * std
            perturbed_df[col] = perturbed_df[col].astype(float) + shift_amount
            affected_feature_set.add(col)

        return perturbed_df, {
            "applicable": True,
            "affected_features": sorted(list(affected_feature_set)),
            "affected_cells": len(df) * len(affected_feature_set),
            "affected_rows": len(df),
            "intensity": intensity,
            "label": INTENSITY_LABELS.get(PerturbationCategory.DISTRIBUTION_SHIFT.value, {}).get(intensity, f"{intensity:.2f} sigma")
        }

    @classmethod
    def apply_category_shift(
        cls,
        df: pd.DataFrame,
        intensity: float,
        target_col: Optional[str] = None,
        multilabel_cols: Optional[List[str]] = None,
        feature_cols: Optional[List[str]] = None,
        random_seed: int = 42
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Stresses categorical features by injecting unseen category tokens into a fraction of cells.
        Never alters target columns. Returns NOT_APPLICABLE if no categorical features exist.
        """
        perturbed_df = df.copy(deep=True)
        if intensity <= 0.0:
            return perturbed_df, {
                "applicable": True,
                "affected_features": [],
                "affected_cells": 0,
                "affected_rows": 0,
                "description": "Baseline evaluation (0% category shift)"
            }

        protected = set()
        if target_col:
            protected.add(target_col)
        if multilabel_cols:
            protected.update(multilabel_cols)

        all_features = [c for c in (feature_cols or df.columns) if c not in protected]
        # Identify categorical/string features
        cat_cols = [
            c for c in all_features
            if df[c].dtype.kind in ["O", "b", "S", "U", "category"]
        ]
        if not cat_cols:
            return perturbed_df, {
                "applicable": False,
                "reason": "No categorical feature columns found in dataset for category shift perturbation."
            }

        rng = np.random.RandomState(random_seed)
        affected_cells = 0
        affected_row_set = set()
        affected_feature_set = set()

        for col in cat_cols:
            mask = rng.rand(len(df)) < intensity
            num_injected = int(np.sum(mask))
            if num_injected > 0:
                affected_cells += num_injected
                affected_feature_set.add(col)
                row_indices = np.where(mask)[0]
                affected_row_set.update(row_indices)
                # Inject unseen synthetic category
                if perturbed_df[col].dtype.name != "object":
                    perturbed_df[col] = perturbed_df[col].astype(object)
                perturbed_df.loc[mask, col] = "__UNSEEN_SYNTHETIC_CATEGORY__"

        return perturbed_df, {
            "applicable": True,
            "affected_features": sorted(list(affected_feature_set)),
            "affected_cells": affected_cells,
            "affected_rows": len(affected_row_set),
            "intensity": intensity,
            "label": INTENSITY_LABELS.get(PerturbationCategory.CATEGORY_SHIFT.value, {}).get(intensity, f"{intensity*100:.1f}%")
        }

    @classmethod
    def apply_noise(
        cls,
        df: pd.DataFrame,
        intensity: float,
        target_col: Optional[str] = None,
        multilabel_cols: Optional[List[str]] = None,
        feature_cols: Optional[List[str]] = None,
        random_seed: int = 42
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Adds zero-mean Gaussian noise scaled by intensity * column standard deviation.
        Never alters target columns. Returns NOT_APPLICABLE if no numeric features exist.
        """
        perturbed_df = df.copy(deep=True)
        if intensity <= 0.0:
            return perturbed_df, {
                "applicable": True,
                "affected_features": [],
                "affected_cells": 0,
                "affected_rows": 0,
                "description": "Baseline evaluation (0.0 sigma Gaussian noise)"
            }

        protected = set()
        if target_col:
            protected.add(target_col)
        if multilabel_cols:
            protected.update(multilabel_cols)

        all_features = [c for c in (feature_cols or df.columns) if c not in protected]
        num_cols = [c for c in all_features if pd.api.types.is_numeric_dtype(df[c])]
        if not num_cols:
            return perturbed_df, {
                "applicable": False,
                "reason": "No numeric feature columns found in dataset for noise perturbation."
            }

        rng = np.random.RandomState(random_seed)
        affected_feature_set = set()
        for col in num_cols:
            series = df[col].dropna()
            if series.empty:
                continue
            std = float(series.std())
            if std == 0.0 or np.isnan(std):
                std = 1.0
            noise = rng.normal(loc=0.0, scale=intensity * std, size=len(df))
            perturbed_df[col] = perturbed_df[col].astype(float) + noise
            affected_feature_set.add(col)

        return perturbed_df, {
            "applicable": True,
            "affected_features": sorted(list(affected_feature_set)),
            "affected_cells": len(df) * len(affected_feature_set),
            "affected_rows": len(df),
            "intensity": intensity,
            "label": INTENSITY_LABELS.get(PerturbationCategory.NOISE.value, {}).get(intensity, f"{intensity:.2f} sigma")
        }

    @classmethod
    def apply_class_imbalance(
        cls,
        df: pd.DataFrame,
        intensity: float,
        task_type: str,
        target_col: Optional[str] = None,
        multilabel_cols: Optional[List[str]] = None,
        feature_cols: Optional[List[str]] = None,
        random_seed: int = 42
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Simulates class imbalance stress by controlled subsampling of the minority class(es).
        Intensity represents minority retention ratio (1.0 = baseline, 0.1 = severe 10% minority retention).
        NOT_APPLICABLE for regression and multilabel tasks.
        """
        perturbed_df = df.copy(deep=True)

        if task_type in [TASK_REGRESSION, TASK_MULTILABEL]:
            return perturbed_df, {
                "applicable": False,
                "reason": f"Class imbalance stress is not applicable to {task_type} tasks."
            }

        if not target_col or target_col not in df.columns:
            return perturbed_df, {
                "applicable": False,
                "reason": "Target column not specified or not found for class imbalance stress."
            }

        if intensity >= 1.0:
            return perturbed_df, {
                "applicable": True,
                "affected_features": [],
                "affected_cells": 0,
                "affected_rows": 0,
                "description": "Baseline evaluation (100% minority retention, untouched)"
            }

        # Identify class distribution
        class_counts = df[target_col].value_counts()
        if len(class_counts) < 2:
            return perturbed_df, {
                "applicable": False,
                "reason": "Dataset contains fewer than 2 classes; cannot simulate class imbalance."
            }

        majority_class = class_counts.index[0]
        rng = np.random.RandomState(random_seed)

        kept_indices = []
        for cls_name, count in class_counts.items():
            cls_indices = df[df[target_col] == cls_name].index.to_numpy()
            if cls_name == majority_class:
                kept_indices.extend(cls_indices)
            else:
                # Subsample minority class according to intensity
                n_keep = max(2, int(np.ceil(count * intensity)))
                selected = rng.choice(cls_indices, size=min(n_keep, len(cls_indices)), replace=False)
                kept_indices.extend(selected)

        subsampled_df = df.loc[sorted(kept_indices)].copy(deep=True)
        dropped_rows = len(df) - len(subsampled_df)

        return subsampled_df, {
            "applicable": True,
            "affected_features": [],
            "affected_cells": 0,
            "affected_rows": dropped_rows,
            "intensity": intensity,
            "remaining_rows": len(subsampled_df),
            "label": INTENSITY_LABELS.get(PerturbationCategory.CLASS_IMBALANCE.value, {}).get(intensity, f"{int(intensity*100)}% minority")
        }
