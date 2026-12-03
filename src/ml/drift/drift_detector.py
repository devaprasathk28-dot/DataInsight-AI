"""
Phase 13: Core Dataset Drift Detector.
Compares Reference DataFrame against Current DataFrame across multiple dimensions.
"""

from typing import Dict, List, Any, Optional
import numpy as np
import pandas as pd

from src.ml.drift.drift_schema import (
    STATUS_NO_DRIFT,
    STATUS_LOW,
    STATUS_MODERATE,
    STATUS_HIGH,
    STATUS_CRITICAL,
    STATUS_INSUFFICIENT_DATA,
    STATUS_NOT_TESTABLE,
    DEFAULT_MIN_REFERENCE_SAMPLES,
    DEFAULT_MIN_CURRENT_SAMPLES,
    DEFAULT_ALPHA,
    PSI_THRESHOLD_MINIMAL,
    PSI_THRESHOLD_MODERATE
)
from src.ml.drift.drift_metrics import (
    compute_psi,
    run_ks_test,
    run_chi2_test,
    compute_js_divergence,
    benjamini_hochberg_correction,
    compute_numeric_summary_deltas
)


class DriftDetector:
    """Evaluates multi-vector dataset drift between Reference and Current DataFrames."""

    @classmethod
    def detect_drift(
        cls,
        df_ref: pd.DataFrame,
        df_cur: pd.DataFrame,
        reference_version_id: str = "REF",
        current_version_id: str = "CUR",
        target_column: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Executes comprehensive dataset drift detection comparing df_cur against df_ref.
        """
        cfg = config or {}
        min_ref_samples = cfg.get("min_ref_samples", DEFAULT_MIN_REFERENCE_SAMPLES)
        min_cur_samples = cfg.get("min_cur_samples", DEFAULT_MIN_CURRENT_SAMPLES)
        alpha = cfg.get("alpha", DEFAULT_ALPHA)

        # 1. Schema Drift Analysis
        schema_drift = cls._analyze_schema(df_ref, df_cur)

        # 2. Identify common columns to test
        ref_cols = set(df_ref.columns)
        cur_cols = set(df_cur.columns)
        common_cols = sorted(list(ref_cols.intersection(cur_cols)))

        # Target column handling
        target_col = target_column
        if target_col and target_col not in ref_cols and target_col not in cur_cols:
            target_col = None

        features_to_test = [c for c in common_cols if c != target_col]

        # 3. Feature-level drift analysis
        raw_p_values = {}
        feature_results = []

        for col in features_to_test:
            res = cls._analyze_feature_drift(
                df_ref[col],
                df_cur[col],
                col_name=col,
                min_ref_samples=min_ref_samples,
                min_cur_samples=min_cur_samples,
                alpha=alpha
            )
            feature_results.append(res)
            if res.get("p_value") is not None:
                raw_p_values[col] = res["p_value"]

        # 4. Multiple Testing Correction (Benjamini-Hochberg FDR)
        adjusted_p_values = benjamini_hochberg_correction(raw_p_values)
        for res in feature_results:
            col = res["feature"]
            if col in adjusted_p_values and adjusted_p_values[col] is not None:
                res["adjusted_p_value"] = adjusted_p_values[col]
                # Re-evaluate significance with adjusted p-value
                res = cls._recalibrate_status_with_fdr(res, alpha=alpha)

        # 5. Correlation Drift Analysis
        correlation_drift = cls._analyze_correlation_drift(df_ref, df_cur, features_to_test)

        # 6. Overall Missingness and Cardinality Summaries
        missingness_summary = cls._summarize_missingness(df_ref, df_cur, common_cols)
        cardinality_summary = cls._summarize_cardinality(df_ref, df_cur, common_cols)

        # 7. Target Drift Analysis
        target_drift = cls._analyze_target_drift(
            df_ref, df_cur, target_column=target_col, min_samples=min_ref_samples
        )

        return {
            "reference_version_id": reference_version_id,
            "current_version_id": current_version_id,
            "reference_shape": {"rows": int(df_ref.shape[0]), "columns": int(df_ref.shape[1])},
            "current_shape": {"rows": int(df_cur.shape[0]), "columns": int(df_cur.shape[1])},
            "schema_drift": schema_drift,
            "feature_results": feature_results,
            "correlation_drift": correlation_drift,
            "missingness_drift": missingness_summary,
            "cardinality_drift": cardinality_summary,
            "target_drift": target_drift
        }

    @classmethod
    def _analyze_schema(cls, df_ref: pd.DataFrame, df_cur: pd.DataFrame) -> Dict[str, Any]:
        """Detects column additions, removals, data type changes, and column reordering."""
        ref_cols = list(df_ref.columns)
        cur_cols = list(df_cur.columns)

        ref_set = set(ref_cols)
        cur_set = set(cur_cols)

        added = sorted(list(cur_set - ref_set))
        removed = sorted(list(ref_set - cur_set))
        common = sorted(list(ref_set.intersection(cur_set)))

        changed_dtypes = {}
        for col in common:
            ref_dtype = str(df_ref[col].dtype)
            cur_dtype = str(df_cur[col].dtype)
            if ref_dtype != cur_dtype:
                changed_dtypes[col] = {"reference_type": ref_dtype, "current_type": cur_dtype}

        # Check column order across common columns
        ref_common_order = [c for c in ref_cols if c in common]
        cur_common_order = [c for c in cur_cols if c in common]
        order_changed = ref_common_order != cur_common_order

        schema_changed = bool(added or removed or changed_dtypes or order_changed)

        # Calculate schema drift component score (0-100)
        schema_score = 0.0
        if removed:
            schema_score += min(50.0, len(removed) * 20.0)
        if added:
            schema_score += min(30.0, len(added) * 10.0)
        if changed_dtypes:
            schema_score += min(20.0, len(changed_dtypes) * 10.0)

        return {
            "schema_changed": schema_changed,
            "added_columns": added,
            "removed_columns": removed,
            "changed_dtypes": changed_dtypes,
            "column_order_changed": order_changed,
            "schema_drift_score": float(round(min(100.0, schema_score), 2))
        }

    @classmethod
    def _analyze_feature_drift(
        cls,
        ref_s: pd.Series,
        cur_s: pd.Series,
        col_name: str,
        min_ref_samples: int,
        min_cur_samples: int,
        alpha: float
    ) -> Dict[str, Any]:
        """Analyzes statistical and distribution drift for a single feature."""
        ref_clean = ref_s.dropna()
        cur_clean = cur_s.dropna()

        ref_n = len(ref_clean)
        cur_n = len(cur_clean)

        # Missingness computation
        ref_total = len(ref_s)
        cur_total = len(cur_s)
        ref_miss_pct = round((ref_total - ref_n) / ref_total * 100.0, 2) if ref_total > 0 else 0.0
        cur_miss_pct = round((cur_total - cur_n) / cur_total * 100.0, 2) if cur_total > 0 else 0.0
        miss_delta = round(cur_miss_pct - ref_miss_pct, 2)

        # Cardinality computation
        ref_uniq = int(ref_clean.nunique())
        cur_uniq = int(cur_clean.nunique())
        uniq_delta = cur_uniq - ref_uniq
        ref_uniq_ratio = round(ref_uniq / ref_n, 4) if ref_n > 0 else 0.0
        cur_uniq_ratio = round(cur_uniq / cur_n, 4) if cur_n > 0 else 0.0
        explosion = bool(cur_uniq > (2 * max(ref_uniq, 1)) and cur_uniq > 30)

        # Base result template
        res: Dict[str, Any] = {
            "feature": col_name,
            "type": "unknown",
            "status": STATUS_NO_DRIFT,
            "primary_metric": None,
            "metric_value": None,
            "p_value": None,
            "adjusted_p_value": None,
            "correction_method": "Benjamini-Hochberg (FDR)",
            "reference_samples": ref_n,
            "current_samples": cur_n,
            "missingness": {
                "reference_pct": ref_miss_pct,
                "current_pct": cur_miss_pct,
                "delta_pct": miss_delta
            },
            "cardinality": {
                "reference_unique": ref_uniq,
                "current_unique": cur_uniq,
                "delta_unique": uniq_delta,
                "category_explosion": explosion
            },
            "evidence": []
        }

        # Small sample protection
        if ref_n < min_ref_samples or cur_n < min_cur_samples:
            res["status"] = STATUS_INSUFFICIENT_DATA
            res["evidence"].append(f"Insufficient usable samples (Ref: {ref_n}, Cur: {cur_n}; Min required: {min_ref_samples}).")
            return res

        # Determine feature nature (numeric vs categorical)
        is_numeric = pd.api.types.is_numeric_dtype(ref_s) and pd.api.types.is_numeric_dtype(cur_s)

        if is_numeric and ref_uniq > 2:
            # Continuous / Ordinal Numeric
            res["type"] = "numeric"
            ks_res = run_ks_test(ref_s, cur_s)
            psi_val = compute_psi(ref_s, cur_s)
            deltas = compute_numeric_summary_deltas(ref_s, cur_s)

            res["primary_metric"] = "Kolmogorov-Smirnov"
            res["ks_statistic"] = ks_res["statistic"] if ks_res else None
            res["p_value"] = ks_res["p_value"] if ks_res else None
            res["metric_value"] = ks_res["statistic"] if ks_res else None
            res["psi"] = psi_val
            res["summary_deltas"] = deltas

            # Severity classification
            if psi_val is not None and psi_val >= PSI_THRESHOLD_MODERATE:
                res["status"] = STATUS_HIGH
                res["evidence"].append(f"Large population distribution shift detected (PSI = {psi_val} >= {PSI_THRESHOLD_MODERATE}).")
            elif ks_res and ks_res["p_value"] < (alpha / 5.0) and ks_res["statistic"] >= 0.20:
                res["status"] = STATUS_HIGH
                res["evidence"].append(f"Strong Kolmogorov-Smirnov distribution shift (KS = {ks_res['statistic']}, p = {ks_res['p_value']}).")
            elif psi_val is not None and psi_val >= PSI_THRESHOLD_MINIMAL:
                res["status"] = STATUS_MODERATE
                res["evidence"].append(f"Moderate population distribution shift detected (PSI = {psi_val}).")
            elif ks_res and ks_res["p_value"] < alpha and ks_res["statistic"] >= 0.10:
                res["status"] = STATUS_MODERATE
                res["evidence"].append(f"Statistically significant distribution shift (KS = {ks_res['statistic']}, p = {ks_res['p_value']}).")
            elif ks_res and ks_res["p_value"] < alpha:
                res["status"] = STATUS_LOW
                res["evidence"].append(f"Minor statistical distribution shift detected (KS = {ks_res['statistic']}, p = {ks_res['p_value']}).")
            else:
                res["status"] = STATUS_NO_DRIFT
                res["evidence"].append("No statistically significant distribution difference detected.")

        else:
            # Categorical / Low Cardinality Discrete
            res["type"] = "categorical"
            ref_cats = set(ref_clean.astype(str).unique())
            cur_cats = set(cur_clean.astype(str).unique())

            new_cats = sorted(list(cur_cats - ref_cats))
            lost_cats = sorted(list(ref_cats - cur_cats))
            chi2_res = run_chi2_test(ref_s, cur_s)
            js_div = compute_js_divergence(ref_s, cur_s)

            res["primary_metric"] = "Chi-Square" if (chi2_res and chi2_res["valid_assumptions"]) else "Jensen-Shannon"
            res["chi2_statistic"] = chi2_res["statistic"] if chi2_res else None
            res["p_value"] = chi2_res["p_value"] if chi2_res else None
            res["metric_value"] = chi2_res["statistic"] if (chi2_res and chi2_res["valid_assumptions"]) else js_div
            res["js_divergence"] = js_div
            res["new_categories"] = new_cats
            res["disappeared_categories"] = lost_cats

            # Severity classification
            if new_cats and len(new_cats) >= 3:
                res["status"] = STATUS_HIGH
                res["evidence"].append(f"Multiple new unseen categories appeared: {new_cats[:5]}.")
            elif js_div is not None and js_div >= 0.25:
                res["status"] = STATUS_HIGH
                res["evidence"].append(f"High categorical probability divergence (JS = {js_div}).")
            elif chi2_res and chi2_res["p_value"] < (alpha / 5.0):
                res["status"] = STATUS_HIGH
                res["evidence"].append(f"Substantial categorical distribution shift (Chi2 = {chi2_res['statistic']}, p = {chi2_res['p_value']}).")
            elif new_cats or lost_cats:
                res["status"] = STATUS_MODERATE
                res["evidence"].append(f"Category domain shifted (New: {len(new_cats)}, Lost: {len(lost_cats)}).")
            elif js_div is not None and js_div >= 0.10:
                res["status"] = STATUS_MODERATE
                res["evidence"].append(f"Moderate categorical probability divergence (JS = {js_div}).")
            elif chi2_res and chi2_res["p_value"] < alpha:
                res["status"] = STATUS_LOW
                res["evidence"].append(f"Mild categorical frequency change (p = {chi2_res['p_value']}).")
            else:
                res["status"] = STATUS_NO_DRIFT
                res["evidence"].append("Categorical frequencies remained consistent.")

        # Flag missingness drift impact
        if abs(miss_delta) >= 15.0:
            res["evidence"].append(f"Notable missing rate change: {ref_miss_pct}% -> {cur_miss_pct}% (delta: {miss_delta}%).")

        return res

    @classmethod
    def _recalibrate_status_with_fdr(cls, res: Dict[str, Any], alpha: float) -> Dict[str, Any]:
        """Adjusts feature drift status if FDR correction indicates false discovery risk."""
        adj_p = res.get("adjusted_p_value")
        if adj_p is not None and adj_p >= alpha:
            # P-value was significant before correction but NOT after FDR correction
            if res["status"] in [STATUS_LOW, STATUS_MODERATE]:
                # If PSI or JS divergence doesn't independently support drift, downgrade to NO_DRIFT
                psi = res.get("psi") or 0.0
                js = res.get("js_divergence") or 0.0
                new_cats = res.get("new_categories") or []
                if psi < PSI_THRESHOLD_MINIMAL and js < 0.10 and len(new_cats) == 0:
                    res["status"] = STATUS_NO_DRIFT
                    res["evidence"].append(f"FDR multiple-testing adjustment eliminated significance (adj_p = {adj_p} >= {alpha}).")
        return res

    @classmethod
    def _analyze_correlation_drift(
        cls, df_ref: pd.DataFrame, df_cur: pd.DataFrame, common_features: List[str]
    ) -> Dict[str, Any]:
        """Detects shifts in pairwise Pearson correlation matrices across common numeric features."""
        numeric_cols = [
            c for c in common_features
            if pd.api.types.is_numeric_dtype(df_ref[c]) and pd.api.types.is_numeric_dtype(df_cur[c])
            and df_ref[c].nunique() > 1 and df_cur[c].nunique() > 1
        ]

        if len(numeric_cols) < 2:
            return {
                "correlation_drift_detected": False,
                "shifted_pairs_count": 0,
                "max_correlation_delta": 0.0,
                "mean_correlation_delta": 0.0,
                "top_shifted_pairs": []
            }

        ref_corr = df_ref[numeric_cols].corr()
        cur_corr = df_cur[numeric_cols].corr()

        shifted_pairs = []
        all_deltas = []

        for i in range(len(numeric_cols)):
            for j in range(i + 1, len(numeric_cols)):
                c1, c2 = numeric_cols[i], numeric_cols[j]
                r_val = ref_corr.loc[c1, c2]
                c_val = cur_corr.loc[c1, c2]
                if pd.notna(r_val) and pd.notna(c_val):
                    delta = abs(c_val - r_val)
                    all_deltas.append(delta)
                    if delta >= 0.25:
                        shifted_pairs.append({
                            "feature_a": c1,
                            "feature_b": c2,
                            "reference_correlation": round(float(r_val), 4),
                            "current_correlation": round(float(c_val), 4),
                            "correlation_delta": round(float(c_val - r_val), 4),
                            "absolute_delta": round(float(delta), 4)
                        })

        shifted_pairs.sort(key=lambda x: x["absolute_delta"], reverse=True)
        mean_delta = float(np.mean(all_deltas)) if all_deltas else 0.0
        max_delta = float(np.max(all_deltas)) if all_deltas else 0.0

        return {
            "correlation_drift_detected": len(shifted_pairs) > 0,
            "shifted_pairs_count": len(shifted_pairs),
            "max_correlation_delta": round(max_delta, 4),
            "mean_correlation_delta": round(mean_delta, 4),
            "top_shifted_pairs": shifted_pairs[:10]
        }

    @classmethod
    def _summarize_missingness(
        cls, df_ref: pd.DataFrame, df_cur: pd.DataFrame, common_cols: List[str]
    ) -> Dict[str, Any]:
        """Calculates global missingness drift across common features."""
        if not common_cols:
            return {"overall_reference_missing_pct": 0.0, "overall_current_missing_pct": 0.0, "delta_pct": 0.0}

        ref_total_cells = df_ref[common_cols].size
        cur_total_cells = df_cur[common_cols].size

        ref_nulls = df_ref[common_cols].isna().sum().sum()
        cur_nulls = df_cur[common_cols].isna().sum().sum()

        ref_pct = round(float(ref_nulls / ref_total_cells * 100.0), 2) if ref_total_cells > 0 else 0.0
        cur_pct = round(float(cur_nulls / cur_total_cells * 100.0), 2) if cur_total_cells > 0 else 0.0
        delta = round(cur_pct - ref_pct, 2)

        return {
            "overall_reference_missing_pct": ref_pct,
            "overall_current_missing_pct": cur_pct,
            "delta_pct": delta,
            "severity": STATUS_HIGH if abs(delta) >= 15.0 else (STATUS_MODERATE if abs(delta) >= 5.0 else STATUS_LOW)
        }

    @classmethod
    def _summarize_cardinality(
        cls, df_ref: pd.DataFrame, df_cur: pd.DataFrame, common_cols: List[str]
    ) -> Dict[str, Any]:
        """Summarizes cardinality shifts and identifies potential category explosion."""
        explosions = []
        for col in common_cols:
            r_u = df_ref[col].nunique()
            c_u = df_cur[col].nunique()
            if c_u > (2 * max(r_u, 1)) and c_u > 30:
                explosions.append({"feature": col, "reference_unique": r_u, "current_unique": c_u})

        return {
            "category_explosions_count": len(explosions),
            "features_with_explosion": explosions
        }

    @classmethod
    def _analyze_target_drift(
        cls, df_ref: pd.DataFrame, df_cur: pd.DataFrame, target_column: Optional[str], min_samples: int
    ) -> Dict[str, Any]:
        """Evaluates drift in the target variable distribution if present."""
        if not target_column or target_column not in df_ref.columns or target_column not in df_cur.columns:
            return {
                "target_column": target_column,
                "status": "NOT_AVAILABLE",
                "drift_detected": False,
                "message": "Target column not specified or missing in one or both datasets."
            }

        ref_t = df_ref[target_column].dropna()
        cur_t = df_cur[target_column].dropna()

        if len(ref_t) < min_samples or len(cur_t) < min_samples:
            return {
                "target_column": target_column,
                "status": STATUS_INSUFFICIENT_DATA,
                "drift_detected": False,
                "message": "Insufficient target samples to conduct statistical test."
            }

        is_numeric = pd.api.types.is_numeric_dtype(ref_t) and pd.api.types.is_numeric_dtype(cur_t)
        uniq_ref = ref_t.nunique()

        if is_numeric and uniq_ref > 10:
            # Continuous regression target
            ks_res = run_ks_test(ref_t, cur_t)
            psi_val = compute_psi(ref_t, cur_t)
            drift_detected = bool((ks_res and ks_res["p_value"] < DEFAULT_ALPHA) or (psi_val and psi_val >= PSI_THRESHOLD_MINIMAL))
            return {
                "target_column": target_column,
                "task_category": "regression",
                "status": STATUS_HIGH if (psi_val and psi_val >= PSI_THRESHOLD_MODERATE) else (STATUS_MODERATE if drift_detected else STATUS_NO_DRIFT),
                "drift_detected": drift_detected,
                "ks_statistic": ks_res["statistic"] if ks_res else None,
                "p_value": ks_res["p_value"] if ks_res else None,
                "psi": psi_val,
                "reference_mean": round(float(ref_t.mean()), 4),
                "current_mean": round(float(cur_t.mean()), 4),
                "mean_delta": round(float(cur_t.mean() - ref_t.mean()), 4)
            }
        else:
            # Classification target (binary or multiclass)
            ref_dist = (ref_t.value_counts(normalize=True)).to_dict()
            cur_dist = (cur_t.value_counts(normalize=True)).to_dict()
            js_div = compute_js_divergence(ref_t, cur_t)
            chi2_res = run_chi2_test(ref_t, cur_t)

            drift_detected = bool((chi2_res and chi2_res["p_value"] < DEFAULT_ALPHA) or (js_div and js_div >= 0.10))
            return {
                "target_column": target_column,
                "task_category": "binary" if uniq_ref <= 2 else "multiclass",
                "status": STATUS_HIGH if (js_div and js_div >= 0.20) else (STATUS_MODERATE if drift_detected else STATUS_NO_DRIFT),
                "drift_detected": drift_detected,
                "chi2_statistic": chi2_res["statistic"] if chi2_res else None,
                "p_value": chi2_res["p_value"] if chi2_res else None,
                "js_divergence": js_div,
                "reference_distribution": {str(k): round(float(v), 4) for k, v in ref_dist.items()},
                "current_distribution": {str(k): round(float(v), 4) for k, v in cur_dist.items()}
            }
