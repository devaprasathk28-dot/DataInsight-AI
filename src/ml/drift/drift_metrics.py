"""
Statistical and distribution distance metrics for Phase 13 Dataset Drift.
"""

from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import pandas as pd
import scipy.stats as stats
from scipy.spatial.distance import jensenshannon


def compute_psi(ref_series: pd.Series, cur_series: pd.Series, num_buckets: int = 10) -> Optional[float]:
    """
    Computes the Population Stability Index (PSI) between reference and current numeric distributions.
    Uses reference quantile boundaries with epsilon smoothing (1e-4) to handle empty buckets.
    """
    ref_clean = ref_series.dropna().to_numpy()
    cur_clean = cur_series.dropna().to_numpy()

    if len(ref_clean) == 0 or len(cur_clean) == 0:
        return None

    # Determine quantile bins based on reference distribution
    quantiles = np.linspace(0, 100, num_buckets + 1)
    bin_edges = np.percentile(ref_clean, quantiles)
    bin_edges = np.unique(bin_edges)  # remove duplicate edges for discrete distributions

    if len(bin_edges) < 2:
        # Constant feature
        return 0.0 if np.array_equal(ref_clean, cur_clean) else 1.0

    # Ensure boundaries cover the current series range
    bin_edges[0] = min(bin_edges[0], cur_clean.min(), ref_clean.min()) - 1e-6
    bin_edges[-1] = max(bin_edges[-1], cur_clean.max(), ref_clean.max()) + 1e-6

    # Calculate bucket counts
    ref_counts, _ = np.histogram(ref_clean, bins=bin_edges)
    cur_counts, _ = np.histogram(cur_clean, bins=bin_edges)

    # Convert to proportions with epsilon smoothing
    eps = 1e-4
    ref_pct = np.maximum(ref_counts / len(ref_clean), eps)
    cur_pct = np.maximum(cur_counts / len(cur_clean), eps)

    # Re-normalize to sum to 1.0
    ref_pct /= ref_pct.sum()
    cur_pct /= cur_pct.sum()

    # PSI calculation: sum((cur - ref) * ln(cur / ref))
    psi_val = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return float(round(max(0.0, psi_val), 4))


def run_ks_test(ref_series: pd.Series, cur_series: pd.Series) -> Optional[Dict[str, float]]:
    """
    Performs a two-sample Kolmogorov-Smirnov test for continuous numeric distributions.
    """
    ref_clean = ref_series.dropna().to_numpy()
    cur_clean = cur_series.dropna().to_numpy()

    if len(ref_clean) == 0 or len(cur_clean) == 0:
        return None

    try:
        res = stats.ks_2samp(ref_clean, cur_clean)
        return {
            "statistic": float(round(res.statistic, 4)),
            "p_value": float(round(res.pvalue, 6))
        }
    except Exception:
        return None


def run_chi2_test(ref_series: pd.Series, cur_series: pd.Series) -> Optional[Dict[str, Any]]:
    """
    Performs a Chi-Square test of independence on categorical frequency distributions.
    Checks whether expected frequencies satisfy minimum assumptions (expected >= 5).
    """
    ref_clean = ref_series.dropna().astype(str)
    cur_clean = cur_series.dropna().astype(str)

    if len(ref_clean) == 0 or len(cur_clean) == 0:
        return None

    all_categories = sorted(list(set(ref_clean.unique()).union(set(cur_clean.unique()))))
    if len(all_categories) < 2:
        return None

    ref_counts = ref_clean.value_counts()
    cur_counts = cur_clean.value_counts()

    contingency = np.array([
        [ref_counts.get(cat, 0) for cat in all_categories],
        [cur_counts.get(cat, 0) for cat in all_categories]
    ])

    try:
        chi2, p_val, dof, expected = stats.chi2_contingency(contingency)
        valid_assumptions = bool(np.all(expected >= 5.0))
        return {
            "statistic": float(round(chi2, 4)),
            "p_value": float(round(p_val, 6)),
            "dof": int(dof),
            "valid_assumptions": valid_assumptions
        }
    except Exception:
        return None


def compute_js_divergence(ref_series: pd.Series, cur_series: pd.Series) -> Optional[float]:
    """
    Computes Jensen-Shannon divergence between discrete categorical probability distributions.
    Values range from 0.0 (identical) to 1.0 (completely disjoint).
    """
    ref_clean = ref_series.dropna().astype(str)
    cur_clean = cur_series.dropna().astype(str)

    if len(ref_clean) == 0 or len(cur_clean) == 0:
        return None

    all_categories = sorted(list(set(ref_clean.unique()).union(set(cur_clean.unique()))))
    if len(all_categories) == 0:
        return 0.0

    ref_counts = ref_clean.value_counts()
    cur_counts = cur_clean.value_counts()

    ref_prob = np.array([ref_counts.get(cat, 0) for cat in all_categories], dtype=float)
    cur_prob = np.array([cur_counts.get(cat, 0) for cat in all_categories], dtype=float)

    if ref_prob.sum() == 0 or cur_prob.sum() == 0:
        return None

    ref_prob /= ref_prob.sum()
    cur_prob /= cur_prob.sum()

    js_dist = jensenshannon(ref_prob, cur_prob, base=2)
    return float(round(float(js_dist), 4))


def benjamini_hochberg_correction(p_values_dict: Dict[str, Optional[float]]) -> Dict[str, Optional[float]]:
    """
    Applies the Benjamini-Hochberg procedure to control False Discovery Rate (FDR).
    Adjusts raw p-values for multiple hypothesis testing across features.
    
    Formula:
        p_adj(i) = min(1.0, (m / rank(i)) * p(i))
    with backward monotonicity enforcement:
        p_adj(i) = min(p_adj(i), p_adj(i+1))
    """
    valid_items = [(k, v) for k, v in p_values_dict.items() if v is not None and not np.isnan(v)]
    if not valid_items:
        return {k: None for k in p_values_dict}

    m = len(valid_items)
    # Sort ascending by p-value
    sorted_items = sorted(valid_items, key=lambda x: x[1])

    adjusted = {}
    prev_adj = 1.0

    # Calculate adjusted p-values from highest to lowest rank
    temp_adjs = []
    for rank, (name, p_val) in enumerate(reversed(sorted_items), start=1):
        actual_rank = m - rank + 1
        adj = min(1.0, (m / actual_rank) * p_val)
        temp_adjs.append((name, adj))

    # Enforce monotonicity
    monotone_adjs = []
    running_min = 1.0
    for name, adj in temp_adjs:
        running_min = min(running_min, adj)
        monotone_adjs.append((name, running_min))

    adjusted_dict = {name: float(round(val, 6)) for name, val in monotone_adjs}

    # Return full dictionary preserving keys
    result = {}
    for k in p_values_dict:
        result[k] = adjusted_dict.get(k)
    return result


def compute_numeric_summary_deltas(ref_series: pd.Series, cur_series: pd.Series) -> Dict[str, Any]:
    """
    Computes descriptive statistics and deltas (current - reference) for numeric features.
    """
    r_clean = ref_series.dropna().to_numpy()
    c_clean = cur_series.dropna().to_numpy()

    if len(r_clean) == 0 or len(c_clean) == 0:
        return {}

    r_mean, c_mean = float(np.mean(r_clean)), float(np.mean(c_clean))
    r_median, c_median = float(np.median(r_clean)), float(np.median(c_clean))
    r_std, c_std = float(np.std(r_clean, ddof=1)) if len(r_clean) > 1 else 0.0, float(np.std(c_clean, ddof=1)) if len(c_clean) > 1 else 0.0
    r_min, c_min = float(np.min(r_clean)), float(np.min(c_clean))
    r_max, c_max = float(np.max(r_clean)), float(np.max(c_clean))

    r_q25, c_q25 = float(np.percentile(r_clean, 25)), float(np.percentile(c_clean, 25))
    r_q75, c_q75 = float(np.percentile(r_clean, 75)), float(np.percentile(c_clean, 75))

    return {
        "reference_summary": {
            "mean": round(r_mean, 4), "median": round(r_median, 4), "std": round(r_std, 4),
            "min": round(r_min, 4), "max": round(r_max, 4), "q25": round(r_q25, 4), "q75": round(r_q75, 4)
        },
        "current_summary": {
            "mean": round(c_mean, 4), "median": round(c_median, 4), "std": round(c_std, 4),
            "min": round(c_min, 4), "max": round(c_max, 4), "q25": round(c_q25, 4), "q75": round(c_q75, 4)
        },
        "deltas": {
            "mean_delta": round(c_mean - r_mean, 4),
            "median_delta": round(c_median - r_median, 4),
            "std_delta": round(c_std - r_std, 4),
            "q25_delta": round(c_q25 - r_q25, 4),
            "q75_delta": round(c_q75 - r_q75, 4)
        }
    }
