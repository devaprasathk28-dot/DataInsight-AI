import os
import numpy as np
import pandas as pd
from src.core.paths import SYNTHETIC_DATA_FILE
from src.core.schema import FEATURE_COLS

def generate_synthetic_dataset(num_samples=1000, output_path=None):
    output_path = output_path or SYNTHETIC_DATA_FILE
    np.random.seed(42)

    # 1. Structure
    sample_count = np.random.randint(500, 100000, num_samples)
    feature_count = np.random.randint(5, 100, num_samples)
    memory_usage_mb = (sample_count * feature_count * 8) / (1024 * 1024)
    num_numeric_cols = np.array([np.random.randint(2, max(3, f)) for f in feature_count])
    num_categorical_cols = feature_count - num_numeric_cols

    # 2. Missing Values
    missing_percentage = np.random.uniform(0, 40, num_samples)
    columns_with_missing = np.array([np.random.randint(0, max(1, fn)) for fn in feature_count])
    max_missing_column = np.minimum(100.0, missing_percentage * np.random.uniform(1.1, 2.5))
    mean_missing_per_column = np.minimum(100.0, missing_percentage * np.random.uniform(0.5, 1.2))

    # 3. Duplicates
    duplicate_percentage = np.random.uniform(0, 20, num_samples)
    total_duplicate_rows = (sample_count * duplicate_percentage / 100.0).astype(int)

    # 4. Statistics
    avg_variance = np.random.uniform(0.2, 5.0, num_samples)
    avg_std = np.sqrt(avg_variance)
    avg_skewness = np.random.uniform(0.0, 3.0, num_samples)
    avg_kurtosis = np.random.uniform(0.0, 10.0, num_samples)
    average_unique_ratio = np.random.uniform(0.01, 0.8, num_samples)
    zero_variance_columns = np.random.choice([0, 1, 2, 3], size=num_samples, p=[0.7, 0.2, 0.08, 0.02])

    # 5. Correlation
    avg_correlation = np.random.uniform(0.1, 0.8, num_samples)
    max_correlation = np.minimum(0.99, avg_correlation + np.random.uniform(0.05, 0.3, num_samples))
    correlation_std = np.random.uniform(0.05, 0.25, num_samples)
    highly_correlated_pairs = np.array([np.random.randint(0, max(1, int(nn * 0.2))) for nn in num_numeric_cols])

    # 6. Outliers
    outlier_percentage = np.random.uniform(0, 30, num_samples)
    columns_with_outliers = np.array([np.random.randint(0, max(1, nn)) for nn in num_numeric_cols])
    max_outlier_column = np.minimum(100.0, outlier_percentage * np.random.uniform(1.2, 3.0))

    # 7. Target Analysis
    class_imbalance = np.random.uniform(0, 90, num_samples)
    num_classes = np.random.choice([2, 3, 4], size=num_samples, p=[0.6, 0.3, 0.1])
    majority_ratio = np.minimum(1.0, 0.5 + class_imbalance / 200.0)
    sparsity = np.random.uniform(0.0, 0.9, num_samples)

    # Ground Truth Heuristic Score Formula
    quality_score = (
        100
        - 0.5 * missing_percentage
        - 0.4 * duplicate_percentage
        - 0.4 * outlier_percentage
        - 0.2 * class_imbalance
        - 1.5 * avg_skewness
        - 0.3 * avg_kurtosis
        - 4.0 * (zero_variance_columns + 1)
        - 8.0 * (highly_correlated_pairs / np.maximum(1.0, num_numeric_cols))
        - 3.0 * (columns_with_missing / np.maximum(1.0, feature_count))
        - 5.0 * sparsity
        + 5.0 * max_correlation
    )
    quality_score = np.clip(quality_score, 0, 100)

    data_dict = {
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
        "quality_score": quality_score
    }

    df = pd.DataFrame(data_dict)
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print("=" * 50)
    print(f" Synthetic {len(FEATURE_COLS)}-Feature Dataset Generated")
    print("=" * 50)
    print(f"Dataset Shape : {df.shape}")
    print(f"Saved To      : {output_path}")

    return df

if __name__ == "__main__":
    generate_synthetic_dataset(num_samples=1000)
