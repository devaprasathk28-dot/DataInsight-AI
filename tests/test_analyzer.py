import pytest
import pandas as pd
import numpy as np
from src.analyzers.dataset_analyzer import DatasetAnalyzer
from src.core.schema import FEATURE_COLS

def test_feature_schema_count():
    assert len(FEATURE_COLS) == 28

def test_standard_dataframe_analysis():
    df = pd.DataFrame({
        "num1": [1, 2, 3, 4, 100],
        "num2": [5, 6, 7, 8, 9],
        "cat1": ["a", "b", "a", "b", "a"],
        "target": [0, 1, 0, 1, 0]
    })
    features = DatasetAnalyzer.analyze(df)
    
    # Check that all 28 schema features are present
    for col in FEATURE_COLS:
        assert col in features, f"Missing feature column: {col}"
        assert not np.isnan(features[col]), f"NaN found in feature: {col}"

    assert features["sample_count"] == 5
    assert features["feature_count"] == 4
    assert features["num_numeric_cols"] in [2, 3]  # num1, num2 (target may be detected as boolean)
    assert features["num_categorical_cols"] == 1
    assert features["missing_percentage"] == 0.0
    assert features["duplicate_percentage"] == 0.0

def test_dataframe_with_missing_and_duplicates():
    df = pd.DataFrame({
        "num1": [1.0, np.nan, 1.0, 4.0, 5.0],
        "num2": [10, 20, 10, 40, 50],
        "cat1": ["x", "y", "x", "z", "w"]
    })
    features = DatasetAnalyzer.analyze(df)
    
    assert features["sample_count"] == 5
    assert features["missing_percentage"] > 0
    assert features["duplicate_percentage"] > 0  # row 0 and 2 are identical
    assert features["columns_with_missing"] == 1
    assert features["total_duplicate_rows"] == 1

def test_zero_variance_and_constant_column():
    df = pd.DataFrame({
        "constant": [5, 5, 5, 5, 5],
        "varying": [1, 2, 3, 4, 5]
    })
    features = DatasetAnalyzer.analyze(df)
    
    assert features["zero_variance_columns"] == 1
    assert features["avg_variance"] >= 0.0

def test_numeric_only_dataset():
    df = pd.DataFrame({
        "a": [1, 2, 3, 4],
        "b": [10, 20, 30, 40]
    })
    features = DatasetAnalyzer.analyze(df)
    assert features["num_categorical_cols"] == 0
    assert features["num_numeric_cols"] == 2

def test_categorical_only_dataset():
    df = pd.DataFrame({
        "a": ["x", "y", "z"],
        "b": ["u", "v", "w"]
    })
    features = DatasetAnalyzer.analyze(df)
    assert features["num_numeric_cols"] == 0
    assert features["num_categorical_cols"] == 2
    assert features["avg_variance"] == 0.0
