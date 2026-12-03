"""Phase 28 — Split Engine and Validation Feasibility.

Handles dataset splitting protocols:
- K_FOLD, REPEATED_K_FOLD
- STRATIFIED_K_FOLD, REPEATED_STRATIFIED_K_FOLD
- GROUP_K_FOLD, STRATIFIED_GROUP_K_FOLD
- TIME_SERIES_SPLIT
- HOLDOUT, GROUP_HOLDOUT, TEMPORAL_HOLDOUT

Adversarial Rules:
1. Regression tasks CANNOT use stratified splits.
2. Classification with insufficient minority class count (< fold_count) is rejected.
3. Temporal splits preserve chronological order without random shuffling.
4. Group splits guarantee zero cross-contamination between train and validation.
"""

from typing import Any, Dict, Generator, List, Optional, Tuple
import numpy as np
import pandas as pd

from src.ml.algorithm_evaluation.evaluation_enums import SplitStrategy, TaskType
from src.ml.algorithm_evaluation.evaluation_schemas import ExperimentSplitConfig


class SplitFeasibilityError(ValueError):
    """Raised when a split strategy is invalid or infeasible for dataset properties."""
    pass


class SplitEngine:
    """Validates split feasibility and generates train/val indices safely."""

    @staticmethod
    def validate_split_feasibility(
        df: pd.DataFrame,
        split_config: ExperimentSplitConfig,
        task_type: TaskType,
        target_column: Optional[str] = None,
    ) -> List[str]:
        """Validate if the split configuration is feasible given the dataset and task.
        
        Returns a list of warning/error strings. If critical errors occur, raises SplitFeasibilityError.
        """
        issues = []
        n_samples = len(df)

        if n_samples < 2:
            raise SplitFeasibilityError(f"Dataset has only {n_samples} samples; minimum 2 required for splitting.")

        fold_count = split_config.fold_count
        if fold_count < 2 and split_config.split_strategy not in [
            SplitStrategy.HOLDOUT,
            SplitStrategy.GROUP_HOLDOUT,
            SplitStrategy.TEMPORAL_HOLDOUT,
        ]:
            raise SplitFeasibilityError(f"Fold count must be >= 2 for CV strategies, got {fold_count}.")

        # Rule 1: Regression cannot use stratified splitting
        if task_type == TaskType.REGRESSION and split_config.split_strategy in [
            SplitStrategy.STRATIFIED_K_FOLD,
            SplitStrategy.REPEATED_STRATIFIED_K_FOLD,
            SplitStrategy.STRATIFIED_GROUP_K_FOLD,
        ]:
            raise SplitFeasibilityError(
                f"Split strategy '{split_config.split_strategy.value}' is mathematically invalid for REGRESSION task."
            )

        # Rule 2: Stratified splits require sufficient class counts
        if split_config.split_strategy in [
            SplitStrategy.STRATIFIED_K_FOLD,
            SplitStrategy.REPEATED_STRATIFIED_K_FOLD,
            SplitStrategy.STRATIFIED_GROUP_K_FOLD,
        ]:
            strat_col = split_config.stratify_column or target_column
            if not strat_col or strat_col not in df.columns:
                raise SplitFeasibilityError(
                    f"Stratification column '{strat_col}' missing from dataset for stratified splitting."
                )
            counts = df[strat_col].value_counts()
            min_count = counts.min()
            if min_count < fold_count:
                raise SplitFeasibilityError(
                    f"Stratification infeasible: least populated class has {min_count} members, "
                    f"which is less than fold_count={fold_count}."
                )

        # Rule 3: Group splits require valid group column with sufficient unique groups
        if split_config.split_strategy in [
            SplitStrategy.GROUP_K_FOLD,
            SplitStrategy.STRATIFIED_GROUP_K_FOLD,
            SplitStrategy.GROUP_HOLDOUT,
        ]:
            if not split_config.group_column or split_config.group_column not in df.columns:
                raise SplitFeasibilityError(
                    f"Group split requested but group column '{split_config.group_column}' not found in dataset."
                )
            n_groups = df[split_config.group_column].nunique()
            if split_config.split_strategy in [SplitStrategy.GROUP_K_FOLD, SplitStrategy.STRATIFIED_GROUP_K_FOLD]:
                if n_groups < fold_count:
                    raise SplitFeasibilityError(
                        f"Group split infeasible: number of distinct groups ({n_groups}) is less than fold_count ({fold_count})."
                    )

        # Rule 4: Temporal splits require temporal column or valid index
        if split_config.split_strategy in [SplitStrategy.TIME_SERIES_SPLIT, SplitStrategy.TEMPORAL_HOLDOUT]:
            if split_config.temporal_column and split_config.temporal_column not in df.columns:
                raise SplitFeasibilityError(
                    f"Temporal split requested but temporal column '{split_config.temporal_column}' not found in dataset."
                )

        return issues

    @classmethod
    def generate_splits(
        cls,
        df: pd.DataFrame,
        split_config: ExperimentSplitConfig,
        task_type: TaskType,
        target_column: Optional[str] = None,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Generates list of (train_indices, val_indices) according to protocol."""
        cls.validate_split_feasibility(df, split_config, task_type, target_column)
        n_samples = len(df)
        indices = np.arange(n_samples)

        strat_col = split_config.stratify_column or target_column
        group_col = split_config.group_column
        temporal_col = split_config.temporal_column

        # Holdout splits
        if split_config.split_strategy == SplitStrategy.HOLDOUT:
            if strat_col and strat_col in df.columns and task_type != TaskType.REGRESSION:
                from sklearn.model_selection import train_test_split
                train_idx, val_idx = train_test_split(
                    indices,
                    test_size=split_config.validation_ratio,
                    random_state=split_config.random_seed,
                    shuffle=split_config.shuffle,
                    stratify=df[strat_col].values,
                )
            else:
                from sklearn.model_selection import train_test_split
                train_idx, val_idx = train_test_split(
                    indices,
                    test_size=split_config.validation_ratio,
                    random_state=split_config.random_seed,
                    shuffle=split_config.shuffle,
                )
            return [(train_idx, val_idx)]

        elif split_config.split_strategy == SplitStrategy.GROUP_HOLDOUT:
            from sklearn.model_selection import GroupShuffleSplit
            gss = GroupShuffleSplit(
                n_splits=1,
                test_size=split_config.validation_ratio,
                random_state=split_config.random_seed,
            )
            groups = df[group_col].values
            train_idx, val_idx = next(gss.split(indices, groups=groups))
            return [(train_idx, val_idx)]

        elif split_config.split_strategy == SplitStrategy.TEMPORAL_HOLDOUT:
            # Temporal holdout preserves order, no shuffling
            if temporal_col and temporal_col in df.columns:
                sorted_idx = df.sort_values(by=temporal_col).index.values
            else:
                sorted_idx = indices
            split_point = int(n_samples * (1.0 - split_config.validation_ratio))
            train_idx = sorted_idx[:split_point]
            val_idx = sorted_idx[split_point:]
            return [(train_idx, val_idx)]

        elif split_config.split_strategy == SplitStrategy.TIME_SERIES_SPLIT:
            from sklearn.model_selection import TimeSeriesSplit
            if temporal_col and temporal_col in df.columns:
                sorted_df = df.sort_values(by=temporal_col)
                sorted_indices = sorted_df.index.values
            else:
                sorted_indices = indices

            tscv = TimeSeriesSplit(n_splits=split_config.fold_count)
            splits = []
            for tr_pos, val_pos in tscv.split(sorted_indices):
                splits.append((sorted_indices[tr_pos], sorted_indices[val_pos]))
            return splits

        elif split_config.split_strategy == SplitStrategy.GROUP_K_FOLD:
            from sklearn.model_selection import GroupKFold
            gkf = GroupKFold(n_splits=split_config.fold_count)
            groups = df[group_col].values
            return list(gkf.split(indices, groups=groups))

        elif split_config.split_strategy == SplitStrategy.STRATIFIED_GROUP_K_FOLD:
            from sklearn.model_selection import StratifiedGroupKFold
            sgkf = StratifiedGroupKFold(
                n_splits=split_config.fold_count,
                shuffle=split_config.shuffle,
                random_state=split_config.random_seed if split_config.shuffle else None,
            )
            groups = df[group_col].values
            y = df[strat_col].values
            return list(sgkf.split(indices, y=y, groups=groups))

        elif split_config.split_strategy == SplitStrategy.STRATIFIED_K_FOLD:
            from sklearn.model_selection import StratifiedKFold
            skf = StratifiedKFold(
                n_splits=split_config.fold_count,
                shuffle=split_config.shuffle,
                random_state=split_config.random_seed if split_config.shuffle else None,
            )
            y = df[strat_col].values
            return list(skf.split(indices, y=y))

        elif split_config.split_strategy == SplitStrategy.REPEATED_STRATIFIED_K_FOLD:
            from sklearn.model_selection import RepeatedStratifiedKFold
            rskf = RepeatedStratifiedKFold(
                n_splits=split_config.fold_count,
                n_repeats=split_config.repeat_count,
                random_state=split_config.random_seed,
            )
            y = df[strat_col].values
            return list(rskf.split(indices, y=y))

        elif split_config.split_strategy == SplitStrategy.REPEATED_K_FOLD:
            from sklearn.model_selection import RepeatedKFold
            rkf = RepeatedKFold(
                n_splits=split_config.fold_count,
                n_repeats=split_config.repeat_count,
                random_state=split_config.random_seed,
            )
            return list(rkf.split(indices))

        else:  # K_FOLD
            from sklearn.model_selection import KFold
            kf = KFold(
                n_splits=split_config.fold_count,
                shuffle=split_config.shuffle,
                random_state=split_config.random_seed if split_config.shuffle else None,
            )
            return list(kf.split(indices))
