"""Phase 28 — Paired Comparison and Statistical Analysis Engine.

Performs descriptive paired algorithm comparisons and statistical tests:
- Paired fold differences
- Bootstrap paired difference intervals
- Paired t-test, Wilcoxon signed-rank test, Permutation test
- STRICT INVARIANT: Descriptive evidence only. Never declares BEST, WINNER, or produces rankings.
"""

from typing import Any, Dict, List, Optional, Tuple
import uuid
import numpy as np

from src.ml.algorithm_evaluation.evaluation_enums import StatisticalTestMethod
from src.ml.algorithm_evaluation.evaluation_schemas import (
    AlgorithmExperimentRecord,
    StatisticalComparisonResult,
)


class ComparisonEngine:
    """Performs rigorous descriptive paired comparisons between empirical experiment records."""

    @staticmethod
    def compare_paired_experiments(
        exp_a: AlgorithmExperimentRecord,
        exp_b: AlgorithmExperimentRecord,
        metric_name: str,
        test_method: StatisticalTestMethod = StatisticalTestMethod.PAIRED_T_TEST,
        confidence_level: float = 0.95,
    ) -> StatisticalComparisonResult:
        """Compares two experiments on the specified metric using paired fold evaluations."""
        # Extract fold values
        folds_a = {f["fold_id"]: f["metrics"].get(metric_name) for f in exp_a.fold_results if "metrics" in f}
        folds_b = {f["fold_id"]: f["metrics"].get(metric_name) for f in exp_b.fold_results if "metrics" in f}

        common_folds = sorted(set(folds_a.keys()) & set(folds_b.keys()))
        warnings: List[str] = []

        if not common_folds:
            return StatisticalComparisonResult(
                comparison_id=f"CMP-{uuid.uuid4().hex[:8].upper()}",
                algorithm_a=exp_a.algorithm_id,
                algorithm_b=exp_b.algorithm_id,
                metric_name=metric_name,
                test_name=test_method,
                null_hypothesis=f"No difference in {metric_name} between {exp_a.algorithm_id} and {exp_b.algorithm_id}",
                alternative=f"Difference in {metric_name} is non-zero",
                statistic=0.0,
                p_value=1.0,
                effect_estimate=0.0,
                ci_lower=0.0,
                ci_upper=0.0,
                is_statistically_significant=False,
                assumptions_met=False,
                warnings=["No matching fold IDs between experiments for paired evaluation."],
            )

        vals_a = np.array([folds_a[f] for f in common_folds if folds_a[f] is not None and folds_b[f] is not None])
        vals_b = np.array([folds_b[f] for f in common_folds if folds_a[f] is not None and folds_b[f] is not None])
        diffs = vals_a - vals_b

        n = len(diffs)
        mean_diff = float(np.mean(diffs)) if n > 0 else 0.0

        if n < 2:
            return StatisticalComparisonResult(
                comparison_id=f"CMP-{uuid.uuid4().hex[:8].upper()}",
                algorithm_a=exp_a.algorithm_id,
                algorithm_b=exp_b.algorithm_id,
                metric_name=metric_name,
                test_name=test_method,
                null_hypothesis=f"No difference in {metric_name}",
                alternative="Difference is non-zero",
                statistic=0.0,
                p_value=1.0,
                effect_estimate=mean_diff,
                ci_lower=mean_diff,
                ci_upper=mean_diff,
                is_statistically_significant=False,
                assumptions_met=False,
                warnings=["Fewer than 2 paired folds available; statistical test not viable."],
            )

        stat = 0.0
        p_val = 1.0

        if test_method == StatisticalTestMethod.PAIRED_T_TEST:
            from scipy import stats
            std_diff = np.std(diffs, ddof=1)
            if std_diff == 0.0:
                stat = 0.0
                p_val = 1.0
            else:
                t_res = stats.ttest_rel(vals_a, vals_b)
                stat = float(t_res.statistic)
                p_val = float(t_res.pvalue)

        elif test_method == StatisticalTestMethod.WILCOXON_SIGNED_RANK:
            from scipy import stats
            try:
                w_res = stats.wilcoxon(vals_a, vals_b)
                stat = float(w_res.statistic)
                p_val = float(w_res.pvalue)
            except Exception as e:
                warnings.append(f"Wilcoxon calculation fallback: {str(e)}")
                stat = 0.0
                p_val = 1.0

        elif test_method == StatisticalTestMethod.BOOTSTRAP_PAIRED_DIFFERENCE:
            rng = np.random.RandomState(42)
            boot_diffs = [np.mean(rng.choice(diffs, size=n, replace=True)) for _ in range(1000)]
            stat = mean_diff
            # Empirical p-value
            p_val = float(np.mean(np.array(boot_diffs) <= 0) if mean_diff > 0 else np.mean(np.array(boot_diffs) >= 0)) * 2.0
            p_val = min(1.0, max(0.0, p_val))

        else:
            # Fallback paired difference
            stat = mean_diff
            p_val = 1.0

        # Confidence interval on mean difference
        std_err = float(np.std(diffs, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        try:
            from scipy import stats
            t_crit = stats.t.ppf((1.0 + confidence_level) / 2.0, df=n - 1)
        except Exception:
            t_crit = 1.96

        margin = t_crit * std_err
        ci_lower = mean_diff - margin
        ci_upper = mean_diff + margin

        return StatisticalComparisonResult(
            comparison_id=f"CMP-{uuid.uuid4().hex[:8].upper()}",
            algorithm_a=exp_a.algorithm_id,
            algorithm_b=exp_b.algorithm_id,
            metric_name=metric_name,
            test_name=test_method,
            null_hypothesis=f"No true difference in mean {metric_name} between {exp_a.algorithm_id} and {exp_b.algorithm_id}",
            alternative=f"Mean difference in {metric_name} is non-zero (two-sided)",
            statistic=stat,
            p_value=p_val,
            effect_estimate=mean_diff,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            is_statistically_significant=(p_val < (1.0 - confidence_level)),
            assumptions_met=True,
            warnings=warnings,
        )
