import pytest
import pandas as pd
import numpy as np
from src.analyzers.dataset_analyzer import DatasetAnalyzer
from src.core.schema import FEATURE_COLS_V1, FEATURE_COLS_V2

def test_feature_cols_v1_and_v2_counts():
    assert len(FEATURE_COLS_V1) == 28
    assert len(FEATURE_COLS_V2) == 60

def test_numerical_dataset_intelligence():
    df = pd.DataFrame({
        "n1": [1.0, 2.0, 3.0, 4.0, 100.0],
        "n2": [10.0, 20.0, 30.0, 40.0, 50.0],
        "n3": [0.0, 0.0, 0.0, 0.0, 1.0]
    })
    res = DatasetAnalyzer.analyze(df)
    
    num_analysis = res["numerical_analysis"]
    assert num_analysis["columns_with_outliers"] >= 1  # 100.0 in n1 is outlier
    assert num_analysis["avg_variance"] > 0.0
    assert num_analysis["avg_skewness"] > 0.0
    
    # Check features_v2 vector
    v2 = res["features_v2"]
    for col in FEATURE_COLS_V2:
        assert col in v2, f"Missing V2 feature: {col}"
        assert not np.isnan(v2[col]), f"NaN in V2 feature: {col}"

def test_categorical_dataset_intelligence():
    df = pd.DataFrame({
        "cat1": ["apple", "apple", "apple", "apple", "banana"],
        "cat2": ["x", "y", "z", "w", "v"],
        "bool1": [True, False, True, False, True]
    })
    res = DatasetAnalyzer.analyze(df)
    
    cat_analysis = res["categorical_analysis"]
    assert cat_analysis["avg_category_count"] > 1
    assert cat_analysis["dominant_category_pct"] > 40.0
    assert cat_analysis["avg_category_entropy"] > 0.0

def test_mixed_type_dataset_intelligence():
    df = pd.DataFrame({
        "age": [25, 30, np.nan, 45, 50],
        "city": ["NYC", "NYC", "LA", "SF", "NYC"],
        "is_active": [1, 0, 1, 1, 0],
        "joined_date": pd.to_datetime(["2020-01-01", "2021-05-10", "2022-03-15", "2023-08-20", "2024-02-01"]),
        "comments": [
            "This is a long description text field paragraph one.",
            "Another extended text response description paragraph two.",
            "Very long text description field exceeding length threshold easily.",
            "Detailed feedback comment explaining user thoughts thoroughly.",
            "Final notes regarding the dataset entry and column details."
        ]
    })
    res = DatasetAnalyzer.analyze(df)
    
    ds = res["dataset_summary"]
    assert ds["num_numeric_cols"] >= 1
    assert ds["num_categorical_cols"] >= 1
    assert ds["num_boolean_cols"] >= 1
    assert ds["num_datetime_cols"] >= 1
    assert ds["num_text_cols"] >= 1

    profiles = res["column_profiles"]
    assert len(profiles) == 5
    for p in profiles:
        assert "name" in p
        assert "dtype" in p
        assert "risk_level" in p

def test_edge_cases_constant_and_all_missing():
    df = pd.DataFrame({
        "constant_col": [7, 7, 7, 7, 7],
        "all_missing": [np.nan, np.nan, np.nan, np.nan, np.nan],
        "varying": [1, 2, 3, 4, 5]
    })
    res = DatasetAnalyzer.analyze(df)
    
    card = res["cardinality"]
    assert card["constant_cols"] >= 1
    
    miss = res["missingness"]
    assert miss["completely_missing_cols"] >= 1

def test_edge_case_single_column():
    df = pd.DataFrame({"single": [1, 2, 3, 4, 5]})
    res = DatasetAnalyzer.analyze(df)
    
    assert res["dataset_summary"]["feature_count"] == 1
    assert len(res["column_profiles"]) == 1
    assert res["correlation_analysis"]["avg_correlation"] == 0.0

def test_edge_case_duplicate_rows():
    df = pd.DataFrame({
        "a": [1, 2, 1, 2],
        "b": [10, 20, 10, 20]
    })
    res = DatasetAnalyzer.analyze(df)
    assert res["features"]["duplicate_percentage"] == 50.0

def test_v1_and_v2_vector_completeness():
    df = pd.DataFrame({
        "feature_1": np.random.randn(20),
        "feature_2": np.random.choice(["A", "B", "C"], 20),
        "target": np.random.choice([0, 1], 20)
    })
    res = DatasetAnalyzer.analyze(df)
    
    v1 = res["features"]
    v2 = res["features_v2"]

    assert len(v1) >= 28
    for col in FEATURE_COLS_V1:
        assert col in v1, f"Missing V1 column: {col}"

    assert len(v2) == 60
    for col in FEATURE_COLS_V2:
        assert col in v2, f"Missing V2 column: {col}"
