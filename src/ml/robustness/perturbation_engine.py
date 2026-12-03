"""
Phase 15: Perturbation Engine.
Coordinates stress testing scenarios, dispatches intensity runs, and enforces strict isolation.
Each scenario and intensity independently branches from the original evaluation dataset.
"""

from typing import Dict, List, Any, Optional, Tuple
import pandas as pd

from src.ml.robustness.robustness_schema import (
    PerturbationCategory, DEFAULT_INTENSITIES
)
from src.ml.robustness.perturbation_strategies import PerturbationStrategies


class PerturbationEngine:
    """Manages perturbation dispatching with strict scenario isolation."""

    @classmethod
    def run_single_perturbation(
        cls,
        df_baseline: pd.DataFrame,
        category: str,
        intensity: float,
        task_type: str,
        target_col: Optional[str] = None,
        multilabel_cols: Optional[List[str]] = None,
        feature_cols: Optional[List[str]] = None,
        random_seed: int = 42
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Executes a single perturbation independently on a clean copy of df_baseline.
        Ensures scenario A does not contaminate scenario B and intensity i does not contaminate i+1.
        """
        # Always make a fresh copy to guarantee absolute scenario isolation
        fresh_copy = df_baseline.copy(deep=True)

        if category == PerturbationCategory.MISSINGNESS.value:
            return PerturbationStrategies.apply_missingness(
                fresh_copy, intensity=intensity, target_col=target_col,
                multilabel_cols=multilabel_cols, feature_cols=feature_cols,
                random_seed=random_seed
            )
        elif category == PerturbationCategory.OUTLIERS.value:
            return PerturbationStrategies.apply_outliers(
                fresh_copy, intensity=intensity, target_col=target_col,
                multilabel_cols=multilabel_cols, feature_cols=feature_cols,
                random_seed=random_seed
            )
        elif category == PerturbationCategory.DISTRIBUTION_SHIFT.value:
            return PerturbationStrategies.apply_distribution_shift(
                fresh_copy, intensity=intensity, target_col=target_col,
                multilabel_cols=multilabel_cols, feature_cols=feature_cols,
                random_seed=random_seed
            )
        elif category == PerturbationCategory.CATEGORY_SHIFT.value:
            return PerturbationStrategies.apply_category_shift(
                fresh_copy, intensity=intensity, target_col=target_col,
                multilabel_cols=multilabel_cols, feature_cols=feature_cols,
                random_seed=random_seed
            )
        elif category == PerturbationCategory.NOISE.value:
            return PerturbationStrategies.apply_noise(
                fresh_copy, intensity=intensity, target_col=target_col,
                multilabel_cols=multilabel_cols, feature_cols=feature_cols,
                random_seed=random_seed
            )
        elif category == PerturbationCategory.CLASS_IMBALANCE.value:
            return PerturbationStrategies.apply_class_imbalance(
                fresh_copy, intensity=intensity, task_type=task_type,
                target_col=target_col, multilabel_cols=multilabel_cols,
                feature_cols=feature_cols, random_seed=random_seed
            )
        else:
            return fresh_copy, {
                "applicable": False,
                "reason": f"Unknown perturbation category '{category}'."
            }

    @classmethod
    def get_default_scenarios(cls) -> List[str]:
        """Returns the canonical list of 6 perturbation scenarios."""
        return [
            PerturbationCategory.MISSINGNESS.value,
            PerturbationCategory.OUTLIERS.value,
            PerturbationCategory.DISTRIBUTION_SHIFT.value,
            PerturbationCategory.CATEGORY_SHIFT.value,
            PerturbationCategory.NOISE.value,
            PerturbationCategory.CLASS_IMBALANCE.value
        ]

    @classmethod
    def get_default_intensities(cls, category: str) -> List[float]:
        """Returns default intensity levels for a given category."""
        return DEFAULT_INTENSITIES.get(category, [0.0, 0.1, 0.25, 0.5])
