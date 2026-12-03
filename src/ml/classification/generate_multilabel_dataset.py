import numpy as np
import pandas as pd
from src.core.paths import MULTILABEL_DATA_FILE
from src.core.schema import FEATURE_COLS_V2

MULTILABEL_RISK_NAMES = [
    "MISSING_VALUES",
    "DUPLICATES",
    "OUTLIERS",
    "CLASS_IMBALANCE",
    "HIGH_CARDINALITY",
    "HIGH_CORRELATION",
    "LOW_VARIANCE",
    "SKEWED_FEATURES",
    "TARGET_QUALITY_RISK",
    "SMALL_SAMPLE_SIZE"
]

def generate_multilabel_risk_dataset(num_samples=1000, output_path=None):
    """
    Synthesizes profiling dataset with 60 V2 features and generates 10 simultaneous
    transparent binary risk targets based on explicit dataset thresholds.
    """
    output_path = output_path or MULTILABEL_DATA_FILE
    np.random.seed(42)

    # 1. Structure
    sample_count = np.random.randint(200, 50000, num_samples)
    feature_count = np.random.randint(5, 100, num_samples)
    memory_usage_mb = (sample_count * feature_count * 8) / (1024 * 1024)
    num_numeric_cols = np.array([np.random.randint(2, max(3, f)) for f in feature_count])
    num_categorical_cols = feature_count - num_numeric_cols
    num_boolean_cols = np.array([np.random.randint(0, max(1, int(c * 0.3))) for c in num_categorical_cols])
    num_datetime_cols = np.random.choice([0, 1, 2], size=num_samples, p=[0.7, 0.2, 0.1])
    num_text_cols = np.random.choice([0, 1], size=num_samples, p=[0.8, 0.2])

    numeric_ratio = num_numeric_cols / feature_count
    categorical_ratio = num_categorical_cols / feature_count
    feature_to_sample_ratio = feature_count / sample_count

    # 2. Missingness
    missing_percentage = np.random.uniform(0, 40, num_samples)
    columns_with_missing = np.array([np.random.randint(0, max(1, fn)) for fn in feature_count])
    max_missing_column = np.minimum(100.0, missing_percentage * np.random.uniform(1.1, 2.5))
    mean_missing_per_column = np.minimum(100.0, missing_percentage * np.random.uniform(0.5, 1.2))
    missingness_std = np.random.uniform(0, 15, num_samples)
    completely_missing_cols = np.random.choice([0, 1], size=num_samples, p=[0.9, 0.1])
    rows_with_missing_ratio = np.minimum(100.0, missing_percentage * np.random.uniform(1.2, 2.0))

    # 3. Duplicates & Cardinality
    duplicate_percentage = np.random.uniform(0, 20, num_samples)
    total_duplicate_rows = (sample_count * duplicate_percentage / 100.0).astype(int)
    average_unique_ratio = np.random.uniform(0.01, 0.8, num_samples)
    max_unique_ratio = np.minimum(1.0, average_unique_ratio * 1.5)
    high_cardinality_cols = np.random.choice([0, 1, 2], size=num_samples, p=[0.7, 0.2, 0.1])
    low_cardinality_cols = np.random.choice([1, 2, 3], size=num_samples)
    constant_cols = np.random.choice([0, 1, 2], size=num_samples, p=[0.75, 0.2, 0.05])
    near_constant_cols = np.random.choice([0, 1, 2], size=num_samples, p=[0.7, 0.2, 0.1])

    # 4. Numerical Intelligence
    avg_variance = np.random.uniform(0.2, 5.0, num_samples)
    median_variance = avg_variance * np.random.uniform(0.8, 1.2, num_samples)
    avg_std = np.sqrt(avg_variance)
    avg_skewness = np.random.uniform(0.0, 3.0, num_samples)
    max_skewness = avg_skewness * np.random.uniform(1.1, 2.5)
    avg_kurtosis = np.random.uniform(0.0, 10.0, num_samples)
    max_kurtosis = avg_kurtosis * np.random.uniform(1.1, 2.5)
    zero_value_pct = np.random.uniform(0, 30, num_samples)
    negative_value_pct = np.random.uniform(0, 20, num_samples)
    zero_variance_columns = constant_cols
    outlier_percentage = np.random.uniform(0, 30, num_samples)
    columns_with_outliers = np.array([np.random.randint(0, max(1, nn)) for nn in num_numeric_cols])
    max_outlier_column = np.minimum(100.0, outlier_percentage * np.random.uniform(1.2, 3.0))

    # 5. Categorical Intelligence
    avg_category_count = np.random.uniform(2, 15, num_samples)
    max_category_count = avg_category_count * np.random.uniform(1.2, 3.0)
    avg_category_entropy = np.random.uniform(0.5, 3.5, num_samples)
    rare_category_count = np.random.choice([0, 1, 2], size=num_samples, p=[0.8, 0.15, 0.05])
    dominant_category_pct = np.random.uniform(40, 95, num_samples)
    categorical_imbalance = np.random.uniform(10, 60, num_samples)

    # 6. Correlation Intelligence
    avg_correlation = np.random.uniform(0.1, 0.8, num_samples)
    mean_abs_correlation = avg_correlation
    max_correlation = np.minimum(0.99, avg_correlation + np.random.uniform(0.05, 0.3, num_samples))
    correlation_std = np.random.uniform(0.05, 0.25, num_samples)
    highly_correlated_pairs = np.array([np.random.randint(0, max(1, int(nn * 0.2))) for nn in num_numeric_cols])
    redundant_feature_ratio = highly_correlated_pairs / np.maximum(1, feature_count)
    correlation_density = np.random.uniform(0.0, 0.5, num_samples)

    # 7. Target Intelligence
    class_imbalance = np.random.uniform(0, 90, num_samples)
    num_classes = np.random.choice([2, 3, 4], size=num_samples, p=[0.6, 0.3, 0.1])
    majority_ratio = np.minimum(1.0, 0.5 + class_imbalance / 200.0)
    minority_ratio = np.maximum(0.01, 1.0 - majority_ratio)
    imbalance_ratio = majority_ratio / minority_ratio
    target_missing_pct = np.random.choice([0.0, 0.0, 0.0, 2.0, 5.0], size=num_samples)
    target_entropy = np.random.uniform(0.5, 2.0, num_samples)
    sparsity = np.random.uniform(0.0, 0.9, num_samples)

    # Transparent Multilabel Targets
    target_missing_values = (missing_percentage >= 10.0).astype(int)
    target_duplicates = (duplicate_percentage >= 5.0).astype(int)
    target_outliers = (outlier_percentage >= 10.0).astype(int)
    target_class_imbalance = (class_imbalance >= 50.0).astype(int)
    target_high_cardinality = (high_cardinality_cols >= 1).astype(int)
    target_high_correlation = (redundant_feature_ratio >= 0.15).astype(int)
    target_low_variance = (zero_variance_columns >= 1).astype(int)
    target_skewed_features = (max_skewness >= 2.0).astype(int)
    target_target_quality_risk = (target_missing_pct > 0.0).astype(int)
    target_small_sample_size = (sample_count < 1000).astype(int)

    data_dict = {
        "sample_count": sample_count,
        "feature_count": feature_count,
        "memory_usage_mb": memory_usage_mb,
        "num_numeric_cols": num_numeric_cols,
        "num_categorical_cols": num_categorical_cols,
        "num_boolean_cols": num_boolean_cols,
        "num_datetime_cols": num_datetime_cols,
        "num_text_cols": num_text_cols,
        "numeric_ratio": numeric_ratio,
        "categorical_ratio": categorical_ratio,
        "feature_to_sample_ratio": feature_to_sample_ratio,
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
        "sparsity": sparsity,

        # 10 Multilabel Target Columns
        "MISSING_VALUES": target_missing_values,
        "DUPLICATES": target_duplicates,
        "OUTLIERS": target_outliers,
        "CLASS_IMBALANCE": target_class_imbalance,
        "HIGH_CARDINALITY": target_high_cardinality,
        "HIGH_CORRELATION": target_high_correlation,
        "LOW_VARIANCE": target_low_variance,
        "SKEWED_FEATURES": target_skewed_features,
        "TARGET_QUALITY_RISK": target_target_quality_risk,
        "SMALL_SAMPLE_SIZE": target_small_sample_size
    }

    df = pd.DataFrame(data_dict)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print("=" * 60)
    print(" Prototype Multilabel Dataset Risk Benchmark Generated")
    print("=" * 60)
    print(f"Dataset Shape            : {df.shape}")
    print("\nPrevalence of Every Label:")
    prevalence_dict = {}
    for risk_name in MULTILABEL_RISK_NAMES:
        pos_count = int(df[risk_name].sum())
        pct = round(pos_count / num_samples * 100.0, 2)
        is_rare = pct < 15.0
        prevalence_dict[risk_name] = f"{pos_count}/{num_samples} ({pct}%){' [RARE LABEL]' if is_rare else ''}"
        print(f"  - {risk_name:<22}: {prevalence_dict[risk_name]}")

    print("=" * 60)
    return df

if __name__ == "__main__":
    generate_multilabel_risk_dataset(num_samples=1000)
