# Authoritative Versioned Feature Schemas for DataInsight AI

# V1 Schema: 28 original features (Preserved for backwards compatibility with V1 regression models)
FEATURE_COLS_V1 = [
    "sample_count",
    "feature_count",
    "memory_usage_mb",
    "num_numeric_cols",
    "num_categorical_cols",
    "missing_percentage",
    "columns_with_missing",
    "max_missing_column",
    "mean_missing_per_column",
    "duplicate_percentage",
    "total_duplicate_rows",
    "avg_variance",
    "avg_std",
    "avg_skewness",
    "avg_kurtosis",
    "average_unique_ratio",
    "zero_variance_columns",
    "avg_correlation",
    "max_correlation",
    "correlation_std",
    "highly_correlated_pairs",
    "outlier_percentage",
    "columns_with_outliers",
    "max_outlier_column",
    "class_imbalance",
    "num_classes",
    "majority_ratio",
    "sparsity"
]

# V2 Schema: 60 canonical dataset-level features for Advanced Dataset Intelligence, Classification, and Multilabel Risk Models
FEATURE_COLS_V2 = [
    # 1. Structure
    "sample_count",
    "feature_count",
    "memory_usage_mb",
    "num_numeric_cols",
    "num_categorical_cols",
    "num_boolean_cols",
    "num_datetime_cols",
    "num_text_cols",
    "numeric_ratio",
    "categorical_ratio",
    "feature_to_sample_ratio",

    # 2. Missingness
    "missing_percentage",
    "columns_with_missing",
    "max_missing_column",
    "mean_missing_per_column",
    "missingness_std",
    "completely_missing_cols",
    "rows_with_missing_ratio",

    # 3. Duplicates & Cardinality
    "duplicate_percentage",
    "total_duplicate_rows",
    "average_unique_ratio",
    "max_unique_ratio",
    "high_cardinality_cols",
    "low_cardinality_cols",
    "constant_cols",
    "near_constant_cols",

    # 4. Numerical Intelligence
    "avg_variance",
    "median_variance",
    "avg_std",
    "avg_skewness",
    "max_skewness",
    "avg_kurtosis",
    "max_kurtosis",
    "zero_value_pct",
    "negative_value_pct",
    "zero_variance_columns",
    "outlier_percentage",
    "columns_with_outliers",
    "max_outlier_column",

    # 5. Categorical Intelligence
    "avg_category_count",
    "max_category_count",
    "avg_category_entropy",
    "rare_category_count",
    "dominant_category_pct",
    "categorical_imbalance",

    # 6. Correlation Intelligence
    "avg_correlation",
    "mean_abs_correlation",
    "max_correlation",
    "correlation_std",
    "highly_correlated_pairs",
    "redundant_feature_ratio",
    "correlation_density",

    # 7. Target Intelligence
    "class_imbalance",
    "num_classes",
    "majority_ratio",
    "minority_ratio",
    "imbalance_ratio",
    "target_missing_pct",
    "target_entropy",
    "sparsity"
]

# Alias for backwards compatibility
FEATURE_COLS = FEATURE_COLS_V1
TARGET_CANDIDATES = ["target", "class", "label", "target_class"]
