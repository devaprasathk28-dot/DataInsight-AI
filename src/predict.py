"""CLI predictor interface using 28-feature schema."""
import sys
from src.analyzers.dataset_analyzer import DatasetAnalyzer
from src.ml.predictor import QualityPredictor
from src.services.recommendation_service import RecommendationService
from src.core.schema import FEATURE_COLS

def main():
    print("=" * 60)
    print(f" DATASET INTELLIGENCE ANALYZER ({len(FEATURE_COLS)}-FEATURE AUTO-PROFILER) ")
    print("=" * 60)

    if len(sys.argv) > 1:
        file_path = sys.argv[1]
    else:
        file_path = input("Enter CSV path : ").strip()

    if not file_path:
        print("Error: No file path provided.")
        return

    features = DatasetAnalyzer.analyze(file_path)

    print("\n" + "-" * 40)
    print("Auto-Profiling Statistics Extracted:")
    print("-" * 40)
    print(f"Missing Values (%)           : {features['missing_percentage']:.2f}%")
    print(f"Duplicate Rows (%)           : {features['duplicate_percentage']:.2f}%")
    print(f"Outlier Percentage (%)       : {features['outlier_percentage']:.2f}%")
    print(f"Class Imbalance (%)          : {features['class_imbalance']:.2f}%")
    print(f"Average Correlation (0-1)    : {features['avg_correlation']:.2f}")
    print(f"Number of Samples            : {features['sample_count']}")
    print(f"Number of Features           : {features['feature_count']}")
    print(f"Average Feature Variance     : {features['avg_variance']:.2f}")
    print(f"Numeric Columns              : {features['num_numeric_cols']}")
    print(f"Categorical Columns          : {features['num_categorical_cols']}")
    print(f"Average absolute Skewness    : {features['avg_skewness']:.2f}")
    print(f"Average absolute Kurtosis    : {features['avg_kurtosis']:.2f}")
    print(f"Unique Values Ratio          : {features['average_unique_ratio']:.2f}")
    print(f"Memory Footprint             : {features['memory_usage_mb']:.2f} MB")
    print(f"Dataset Sparsity             : {features['sparsity']:.2f}")
    print("-" * 40)

    predictor = QualityPredictor()
    result = predictor.predict_from_features(features)

    print("\n" + "=" * 60)
    print(f"Predicted Dataset Quality Score : {result['quality_score']:.2f}/100")
    print(f"Dataset Category                : {result['category']}")
    print("=" * 60)

    print("\nActionable Recommendations:")
    if features["missing_percentage"] > 10:
        print("- Reduce missing values")
    if features["duplicate_percentage"] > 5:
        print("- Remove duplicate records")
    if features["outlier_percentage"] > 10:
        print("- Handle outliers")
    if features["class_imbalance"] > 40:
        print("- Balance target classes")
    if features["avg_correlation"] < 0.3:
        print("- Improve feature relationships")
    if features["sample_count"] < 1000:
        print("- Collect more data")
    if features["feature_count"] < 5:
        print("- Add more informative features")
    if features["avg_variance"] < 0.5:
        print("- Remove low variance features")

    print("\nPrediction Completed Successfully!")

if __name__ == "__main__":
    main()
