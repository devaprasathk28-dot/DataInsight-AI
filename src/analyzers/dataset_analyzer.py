import pandas as pd
import numpy as np
import math
from src.core.schema import FEATURE_COLS_V1, FEATURE_COLS_V2, TARGET_CANDIDATES

def _compute_entropy(series):
    """Compute Shannon entropy for a pandas Series."""
    clean = series.dropna()
    if len(clean) == 0:
        return 0.0
    val_counts = clean.value_counts(normalize=True)
    return float(-sum(p * math.log2(p) for p in val_counts if p > 0))

class DatasetAnalyzer:
    """Advanced Dataset Intelligence Engine extracting column profiles & dataset-level metrics."""

    @staticmethod
    def analyze(file_path_or_df, target_column=None):
        if isinstance(file_path_or_df, pd.DataFrame):
            df = file_path_or_df.copy()
        else:
            try:
                df = pd.read_csv(file_path_or_df, encoding='utf-8')
            except Exception:
                try:
                    df = pd.read_csv(file_path_or_df, encoding='latin1')
                except Exception:
                    df = pd.read_csv(file_path_or_df, encoding='utf-8', errors='ignore')

        sample_count = len(df)
        feature_count = df.shape[1]
        memory_usage_mb = float(df.memory_usage(deep=True).sum() / (1024 * 1024))

        # Target Column Resolution (Strict: never silently guess last column)
        target_col = None
        if target_column and target_column in df.columns:
            target_col = target_column
        else:
            for cand in TARGET_CANDIDATES:
                if cand in df.columns:
                    target_col = cand
                    break

        # -----------------------------
        # Column Type Classification
        # -----------------------------
        numeric_cols = []
        categorical_cols = []
        boolean_cols = []
        datetime_cols = []
        text_cols = []

        column_profiles = []

        for col in df.columns:
            series = df[col]
            n_rows = len(series)
            missing_count = int(series.isnull().sum())
            missing_pct = float(missing_count / n_rows * 100) if n_rows > 0 else 0.0
            n_unique = int(series.nunique(dropna=True))
            unique_pct = float(n_unique / n_rows * 100) if n_rows > 0 else 0.0
            is_target = (col == target_col)

            # Type Inference
            if pd.api.types.is_bool_dtype(series):
                col_type = "boolean"
                boolean_cols.append(col)
            elif pd.api.types.is_datetime64_any_dtype(series):
                col_type = "datetime"
                datetime_cols.append(col)
            elif pd.api.types.is_numeric_dtype(series):
                if n_unique <= 2 and set(series.dropna().unique()).issubset({0, 1, 0.0, 1.0}):
                    col_type = "boolean"
                    boolean_cols.append(col)
                else:
                    col_type = "numeric"
                    numeric_cols.append(col)
            else:
                sample_non_null = series.dropna().iloc[:20] if len(series.dropna()) > 0 else []
                is_dt = False
                if len(sample_non_null) > 0 and isinstance(sample_non_null.iloc[0], str):
                    try:
                        pd.to_datetime(sample_non_null, errors='raise')
                        is_dt = True
                    except Exception:
                        pass

                if is_dt:
                    col_type = "datetime"
                    datetime_cols.append(col)
                else:
                    s_clean_str = series.dropna().astype(str)
                    avg_len = s_clean_str.str.len().mean() if len(s_clean_str) > 0 else 0
                    max_len = s_clean_str.str.len().max() if len(s_clean_str) > 0 else 0
                    
                    if avg_len > 25 or max_len > 45 or (n_unique > n_rows * 0.7 and n_rows > 3):
                        col_type = "text"
                        text_cols.append(col)
                    else:
                        col_type = "categorical"
                        categorical_cols.append(col)

            profile = {
                "name": col,
                "dtype": str(series.dtype),
                "type": col_type,
                "role": "target" if is_target else "feature",
                "missing_pct": round(missing_pct, 2),
                "unique_pct": round(unique_pct, 2),
                "cardinality": n_unique,
                "risk_level": "low"
            }

            risk_factors = []
            if missing_pct > 15.0:
                risk_factors.append("High missing rate")
            if n_unique == 1:
                risk_factors.append("Constant column")
            elif n_unique == n_rows and n_rows > 10:
                risk_factors.append("Unique identifier candidate")

            if col_type == "numeric":
                s_clean = series.dropna()
                if len(s_clean) > 0:
                    var = float(s_clean.var()) if len(s_clean) > 1 else 0.0
                    std = float(s_clean.std()) if len(s_clean) > 1 else 0.0
                    skew = float(s_clean.skew()) if len(s_clean) > 2 else 0.0
                    kurt = float(s_clean.kurt()) if len(s_clean) > 3 else 0.0
                    mean_val = float(s_clean.mean())
                    median_val = float(s_clean.median())

                    Q1 = s_clean.quantile(0.25)
                    Q3 = s_clean.quantile(0.75)
                    IQR = Q3 - Q1
                    outliers = int(((s_clean < (Q1 - 1.5 * IQR)) | (s_clean > (Q3 + 1.5 * IQR))).sum())
                    outlier_pct = float(outliers / len(s_clean) * 100)
                    zero_pct = float((s_clean == 0).sum() / len(s_clean) * 100)
                    neg_pct = float((s_clean < 0).sum() / len(s_clean) * 100)

                    if var == 0:
                        risk_factors.append("Zero variance")
                    if outlier_pct > 10.0:
                        risk_factors.append("High outlier percentage")
                else:
                    var = std = skew = kurt = mean_val = median_val = outlier_pct = zero_pct = neg_pct = 0.0

                profile.update({
                    "mean": round(mean_val, 4),
                    "median": round(median_val, 4),
                    "std": round(std, 4),
                    "variance": round(var, 4),
                    "skewness": round(skew, 4),
                    "kurtosis": round(kurt, 4),
                    "outlier_pct": round(outlier_pct, 2),
                    "zero_pct": round(zero_pct, 2),
                    "negative_pct": round(neg_pct, 2)
                })

            elif col_type in ["categorical", "boolean", "text"]:
                s_clean = series.dropna()
                entropy_val = _compute_entropy(s_clean)
                dom_pct = float(s_clean.value_counts(normalize=True).max() * 100) if len(s_clean) > 0 else 0.0
                if dom_pct > 90.0:
                    risk_factors.append("Dominant category (>90%)")

                profile.update({
                    "entropy": round(entropy_val, 4),
                    "dominant_value_pct": round(dom_pct, 2)
                })

            profile["risk_level"] = "high" if len(risk_factors) >= 2 else ("moderate" if len(risk_factors) == 1 else "low")
            profile["risk_factors"] = risk_factors
            column_profiles.append(profile)

        num_numeric_cols = len(numeric_cols)
        num_categorical_cols = len(categorical_cols)
        num_boolean_cols = len(boolean_cols)
        num_datetime_cols = len(datetime_cols)
        num_text_cols = len(text_cols)

        # Missingness
        total_missing_cells = int(df.isnull().sum().sum())
        missing_percentage = float(total_missing_cells / df.size * 100) if df.size > 0 else 0.0
        columns_with_missing = int((df.isnull().sum() > 0).sum())
        col_missing_pcts = df.isnull().mean() * 100
        max_missing_column = float(col_missing_pcts.max()) if feature_count > 0 else 0.0
        mean_missing_per_column = float(col_missing_pcts.mean()) if feature_count > 0 else 0.0
        missingness_std = float(col_missing_pcts.std()) if feature_count > 1 else 0.0
        completely_missing_cols = int((df.isnull().sum() == sample_count).sum()) if sample_count > 0 else 0
        rows_with_missing = int(df.isnull().any(axis=1).sum())
        rows_with_missing_ratio = float(rows_with_missing / sample_count * 100) if sample_count > 0 else 0.0

        # Duplicates & Cardinality
        total_duplicate_rows = int(df.duplicated().sum())
        duplicate_percentage = float(total_duplicate_rows / sample_count * 100) if sample_count > 0 else 0.0

        unique_ratios = [p["unique_pct"] for p in column_profiles]
        average_unique_ratio = float(np.mean(unique_ratios)) if unique_ratios else 0.05
        max_unique_ratio = float(np.max(unique_ratios)) if unique_ratios else 0.05
        high_cardinality_cols = int(sum(1 for u in unique_ratios if u > 50.0))
        low_cardinality_cols = int(sum(1 for p in column_profiles if p["cardinality"] <= 5))
        constant_cols = int(sum(1 for p in column_profiles if p["cardinality"] == 1))
        near_constant_cols = int(sum(1 for p in column_profiles if p.get("dominant_value_pct", 0.0) >= 95.0))

        # Numerical Intelligence
        numeric_profiles = [p for p in column_profiles if p["type"] == "numeric"]
        if numeric_profiles:
            variances = [p["variance"] for p in numeric_profiles]
            stds = [p["std"] for p in numeric_profiles]
            skewness_vals = [abs(p["skewness"]) for p in numeric_profiles]
            kurtosis_vals = [abs(p["kurtosis"]) for p in numeric_profiles]
            zero_pcts = [p["zero_pct"] for p in numeric_profiles]
            neg_pcts = [p["negative_pct"] for p in numeric_profiles]
            outlier_pcts = [p["outlier_pct"] for p in numeric_profiles]

            avg_variance = float(np.mean(variances))
            median_variance = float(np.median(variances))
            avg_std = float(np.mean(stds))
            avg_skewness = float(np.mean(skewness_vals))
            max_skewness = float(np.max(skewness_vals))
            avg_kurtosis = float(np.mean(kurtosis_vals))
            max_kurtosis = float(np.max(kurtosis_vals))
            zero_value_pct = float(np.mean(zero_pcts))
            negative_value_pct = float(np.mean(neg_pcts))
            outlier_percentage = float(np.mean(outlier_pcts))
            columns_with_outliers = int(sum(1 for o in outlier_pcts if o > 0))
            max_outlier_column = float(np.max(outlier_pcts)) if outlier_pcts else 0.0
            zero_variance_columns = int(sum(1 for v in variances if v == 0))
        else:
            avg_variance = median_variance = avg_std = avg_skewness = max_skewness = 0.0
            avg_kurtosis = max_kurtosis = zero_value_pct = negative_value_pct = 0.0
            outlier_percentage = max_outlier_column = 0.0
            columns_with_outliers = zero_variance_columns = 0

        if np.isnan(avg_variance): avg_variance = 0.0
        if np.isnan(median_variance): median_variance = 0.0
        if np.isnan(avg_std): avg_std = 0.0
        if np.isnan(avg_skewness): avg_skewness = 0.0
        if np.isnan(max_skewness): max_skewness = 0.0
        if np.isnan(avg_kurtosis): avg_kurtosis = 0.0
        if np.isnan(max_kurtosis): max_kurtosis = 0.0

        # Categorical Intelligence
        cat_profiles = [p for p in column_profiles if p["type"] in ["categorical", "boolean"]]
        if cat_profiles:
            cat_counts = [p["cardinality"] for p in cat_profiles]
            entropies = [p["entropy"] for p in cat_profiles]
            dom_pcts = [p["dominant_value_pct"] for p in cat_profiles]

            avg_category_count = float(np.mean(cat_counts))
            max_category_count = float(np.max(cat_counts))
            avg_category_entropy = float(np.mean(entropies))
            rare_category_count = int(sum(1 for c in cat_counts if c > 20))
            dominant_category_pct = float(np.mean(dom_pcts))
            categorical_imbalance = float(np.max(dom_pcts) - np.min(dom_pcts)) if len(dom_pcts) > 1 else 0.0
        else:
            avg_category_count = max_category_count = avg_category_entropy = 0.0
            rare_category_count = dominant_category_pct = categorical_imbalance = 0.0

        # Correlation Intelligence
        highly_correlated_pairs = 0
        redundant_feature_ratio = 0.0
        correlation_density = 0.0
        num_df = df[numeric_cols] if numeric_cols else pd.DataFrame()

        if len(numeric_cols) > 1 and len(num_df) > 0:
            corr = num_df.corr().abs()
            upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
            stacked = upper.stack()
            if len(stacked) > 0:
                avg_correlation = float(stacked.mean())
                mean_abs_correlation = avg_correlation
                max_correlation = float(stacked.max())
                correlation_std = float(stacked.std())
                highly_correlated_pairs = int((stacked > 0.85).sum())
                redundant_feature_ratio = float(highly_correlated_pairs / len(stacked))
                correlation_density = float((stacked > 0.50).sum() / len(stacked))
            else:
                avg_correlation = mean_abs_correlation = max_correlation = correlation_std = 0.0
        else:
            avg_correlation = mean_abs_correlation = max_correlation = correlation_std = 0.0

        if np.isnan(avg_correlation): avg_correlation = 0.0
        if np.isnan(max_correlation): max_correlation = 0.0
        if np.isnan(correlation_std): correlation_std = 0.0

        # Target Analysis
        if target_col is not None and target_col in df.columns and sample_count > 0:
            target_series = df[target_col]
            target_type = "categorical" if target_col in (categorical_cols + boolean_cols + text_cols) else "numeric"
            target_missing_pct = float(target_series.isnull().mean() * 100)
            target_cardinality = int(target_series.nunique())
            target_entropy = _compute_entropy(target_series)

            counts = target_series.value_counts(normalize=True)
            num_classes = int(target_cardinality)
            majority_ratio = float(counts.max()) if len(counts) > 0 else 0.5
            minority_ratio = float(counts.min()) if len(counts) > 0 else 0.5
            imbalance_ratio = float(majority_ratio / max(0.0001, minority_ratio))
            class_imbalance = float((majority_ratio - minority_ratio) * 100) if len(counts) > 1 else 0.0
        else:
            target_type = "unknown"
            num_classes = 2
            majority_ratio = minority_ratio = 0.5
            imbalance_ratio = 1.0
            class_imbalance = 0.0
            target_missing_pct = target_entropy = 0.0
            target_cardinality = 0

        # Sparsity
        if num_numeric_cols > 0 and num_df.size > 0:
            sparsity = float((num_df == 0).sum().sum() / num_df.size)
        else:
            sparsity = 0.0

        # V1 Feature Vector (28 Features)
        features_v1 = {
            "sample_count": sample_count,
            "feature_count": feature_count,
            "memory_usage_mb": memory_usage_mb,
            "num_numeric_cols": num_numeric_cols,
            "num_categorical_cols": num_categorical_cols,
            "missing_percentage": missing_percentage,
            "columns_with_missing": columns_with_missing,
            "max_missing_column": max_missing_column,
            "mean_missing_per_column": mean_missing_per_column,
            "duplicate_percentage": duplicate_percentage,
            "total_duplicate_rows": total_duplicate_rows,
            "avg_variance": avg_variance,
            "avg_std": avg_std,
            "avg_skewness": avg_skewness,
            "avg_kurtosis": avg_kurtosis,
            "average_unique_ratio": average_unique_ratio,
            "zero_variance_columns": zero_variance_columns,
            "avg_correlation": avg_correlation,
            "max_correlation": max_correlation,
            "correlation_std": correlation_std,
            "highly_correlated_pairs": highly_correlated_pairs,
            "outlier_percentage": outlier_percentage,
            "columns_with_outliers": columns_with_outliers,
            "max_outlier_column": max_outlier_column,
            "class_imbalance": class_imbalance,
            "num_classes": num_classes,
            "majority_ratio": majority_ratio,
            "sparsity": sparsity,
            "total_missing_cells": total_missing_cells
        }

        # V2 Feature Vector (60 Features)
        features_v2 = {
            "sample_count": sample_count,
            "feature_count": feature_count,
            "memory_usage_mb": memory_usage_mb,
            "num_numeric_cols": num_numeric_cols,
            "num_categorical_cols": num_categorical_cols,
            "num_boolean_cols": num_boolean_cols,
            "num_datetime_cols": num_datetime_cols,
            "num_text_cols": num_text_cols,
            "numeric_ratio": float(num_numeric_cols / max(1, feature_count)),
            "categorical_ratio": float(num_categorical_cols / max(1, feature_count)),
            "feature_to_sample_ratio": float(feature_count / max(1, sample_count)),
            "missing_percentage": missing_percentage,
            "columns_with_missing": columns_with_missing,
            "max_missing_column": max_missing_column,
            "mean_missing_per_column": mean_missing_per_column,
            "missingness_std": missingness_std,
            "completely_missing_cols": completely_missing_cols,
            "rows_with_missing_ratio": rows_with_missing_ratio,
            "duplicate_percentage": duplicate_percentage,
            "total_duplicate_rows": total_duplicate_rows,
            "average_unique_ratio": average_unique_ratio,
            "max_unique_ratio": max_unique_ratio,
            "high_cardinality_cols": high_cardinality_cols,
            "low_cardinality_cols": low_cardinality_cols,
            "constant_cols": constant_cols,
            "near_constant_cols": near_constant_cols,
            "avg_variance": avg_variance,
            "median_variance": median_variance,
            "avg_std": avg_std,
            "avg_skewness": avg_skewness,
            "max_skewness": max_skewness,
            "avg_kurtosis": avg_kurtosis,
            "max_kurtosis": max_kurtosis,
            "zero_value_pct": zero_value_pct,
            "negative_value_pct": negative_value_pct,
            "zero_variance_columns": zero_variance_columns,
            "outlier_percentage": outlier_percentage,
            "columns_with_outliers": columns_with_outliers,
            "max_outlier_column": max_outlier_column,
            "avg_category_count": avg_category_count,
            "max_category_count": max_category_count,
            "avg_category_entropy": avg_category_entropy,
            "rare_category_count": rare_category_count,
            "dominant_category_pct": dominant_category_pct,
            "categorical_imbalance": categorical_imbalance,
            "avg_correlation": avg_correlation,
            "mean_abs_correlation": mean_abs_correlation,
            "max_correlation": max_correlation,
            "correlation_std": correlation_std,
            "highly_correlated_pairs": highly_correlated_pairs,
            "redundant_feature_ratio": redundant_feature_ratio,
            "correlation_density": correlation_density,
            "class_imbalance": class_imbalance,
            "num_classes": num_classes,
            "majority_ratio": majority_ratio,
            "minority_ratio": minority_ratio,
            "imbalance_ratio": imbalance_ratio,
            "target_missing_pct": target_missing_pct,
            "target_entropy": target_entropy,
            "sparsity": sparsity
        }

        # Full Analysis Result combining V1 top-level keys for 100% backwards compatibility
        result = {
            **features_v1,  # Merge V1 keys directly onto top-level dict
            "features": features_v1,
            "features_v2": features_v2,
            "dataset_summary": {
                "sample_count": sample_count,
                "feature_count": feature_count,
                "memory_usage_mb": round(memory_usage_mb, 4),
                "num_numeric_cols": num_numeric_cols,
                "num_categorical_cols": num_categorical_cols,
                "num_boolean_cols": num_boolean_cols,
                "num_datetime_cols": num_datetime_cols,
                "num_text_cols": num_text_cols,
                "feature_to_sample_ratio": round(feature_count / max(1, sample_count), 4)
            },
            "missingness": {
                "total_missing_cells": total_missing_cells,
                "missing_percentage": round(missing_percentage, 2),
                "columns_with_missing": columns_with_missing,
                "max_missing_column": round(max_missing_column, 2),
                "mean_missing_per_column": round(mean_missing_per_column, 2),
                "missingness_std": round(missingness_std, 2),
                "completely_missing_cols": completely_missing_cols,
                "rows_with_missing_ratio": round(rows_with_missing_ratio, 2)
            },
            "cardinality": {
                "average_unique_ratio": round(average_unique_ratio, 4),
                "max_unique_ratio": round(max_unique_ratio, 4),
                "high_cardinality_cols": high_cardinality_cols,
                "low_cardinality_cols": low_cardinality_cols,
                "constant_cols": constant_cols,
                "near_constant_cols": near_constant_cols
            },
            "numerical_analysis": {
                "avg_variance": round(avg_variance, 4),
                "median_variance": round(median_variance, 4),
                "avg_skewness": round(avg_skewness, 4),
                "max_skewness": round(max_skewness, 4),
                "avg_kurtosis": round(avg_kurtosis, 4),
                "max_kurtosis": round(max_kurtosis, 4),
                "zero_value_pct": round(zero_value_pct, 2),
                "negative_value_pct": round(negative_value_pct, 2),
                "outlier_percentage": round(outlier_percentage, 2),
                "columns_with_outliers": columns_with_outliers
            },
            "categorical_analysis": {
                "avg_category_count": round(avg_category_count, 2),
                "max_category_count": max_category_count,
                "avg_category_entropy": round(avg_category_entropy, 4),
                "rare_category_count": rare_category_count,
                "dominant_category_pct": round(dominant_category_pct, 2),
                "categorical_imbalance": round(categorical_imbalance, 2)
            },
            "correlation_analysis": {
                "avg_correlation": round(avg_correlation, 4),
                "mean_abs_correlation": round(mean_abs_correlation, 4),
                "max_correlation": round(max_correlation, 4),
                "highly_correlated_pairs": highly_correlated_pairs,
                "redundant_feature_ratio": round(redundant_feature_ratio, 4),
                "correlation_density": round(correlation_density, 4)
            },
            "target_analysis": {
                "target_column": target_col,
                "has_target": target_col is not None,
                "target_type": target_type if target_col is not None else "none",
                "num_classes": num_classes if target_col is not None else 0,
                "majority_ratio": round(majority_ratio, 4) if target_col is not None else 0.0,
                "minority_ratio": round(minority_ratio, 4) if target_col is not None else 0.0,
                "imbalance_ratio": round(imbalance_ratio, 2) if target_col is not None else 0.0,
                "class_imbalance": round(class_imbalance, 2) if target_col is not None else 0.0,
                "target_missing_pct": round(target_missing_pct, 2) if target_col is not None else 0.0,
                "target_entropy": round(target_entropy, 4) if target_col is not None else 0.0,
                "target_cardinality": target_cardinality if target_col is not None else 0
            },
            "column_profiles": column_profiles
        }

        return result

def analyze_dataset(file_path_or_df, target_column=None):
    return DatasetAnalyzer.analyze(file_path_or_df, target_column=target_column)
