import pytest
import io
import pandas as pd
import numpy as np
from fastapi.testclient import TestClient

from src.ml.classification.generate_binary_dataset import generate_binary_readiness_dataset
from src.ml.classification.binary_trainer import BinaryModelTrainer
from src.ml.classification.binary_predictor import BinaryReadinessPredictor
from src.core.schema import FEATURE_COLS_V2
from src.api import app

client = TestClient(app)

def test_binary_dataset_generation(tmp_path):
    output_file = tmp_path / "test_binary_data.csv"
    df = generate_binary_readiness_dataset(num_samples=100, output_path=output_file)
    
    assert output_file.exists()
    assert len(df) == 100
    assert "is_ml_ready" in df.columns
    assert set(df["is_ml_ready"].unique()).issubset({0, 1})

def test_binary_training_and_metrics(tmp_path):
    data_file = tmp_path / "test_binary_data.csv"
    generate_binary_readiness_dataset(num_samples=150, output_path=data_file)

    champion_model, results_df = BinaryModelTrainer.train(data_path=data_file)
    
    assert champion_model is not None
    assert len(results_df) == 4  # Logistic Regression, RF, Extra Trees, XGBoost
    
    required_cols = ["Model", "Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC", "PR-AUC"]
    for col in required_cols:
        assert col in results_df.columns

def test_binary_predictor_inference():
    # First train champion model if not present
    BinaryModelTrainer.train()

    predictor = BinaryReadinessPredictor()
    assert predictor.model is not None

    # Dummy features dict
    dummy_v2 = {col: 0.1 for col in FEATURE_COLS_V2}
    dummy_v2["missing_percentage"] = 2.0
    dummy_v2["duplicate_percentage"] = 1.0
    dummy_v2["outlier_percentage"] = 2.0
    dummy_v2["class_imbalance"] = 10.0
    dummy_v2["zero_variance_columns"] = 0

    res = predictor.predict_from_features(dummy_v2)
    assert res["class_id"] in [0, 1]
    assert res["prediction"] in ["ML_READY", "NOT_ML_READY"]
    assert 0.0 <= res["predicted_probability"] <= 1.0
    assert "model_name" in res

def test_api_binary_classification_endpoint():
    csv_content = "num1,num2,cat1,target\n1,10,a,0\n2,20,b,1\n3,30,a,0\n4,40,b,1\n5,50,a,0\n"
    file_bytes = csv_content.encode("utf-8")

    response = client.post(
        "/api/classification/binary",
        files={"file": ("test_binary_dataset.csv", io.BytesIO(file_bytes), "text/csv")}
    )
    assert response.status_code == 200
    data = response.json()

    assert "prediction" in data
    assert data["prediction"] in ["ML_READY", "NOT_ML_READY"]
    assert "class_id" in data
    assert "predicted_probability" in data
    assert "model_name" in data
    assert "binary_model_comparisons" in data
    assert "confusion_matrix" in data

def test_api_analyze_includes_binary_payload():
    csv_content = "x,y,z\n1,10,0\n2,20,1\n3,30,0\n4,40,1\n"
    file_bytes = csv_content.encode("utf-8")

    response = client.post(
        "/api/analyze",
        files={"file": ("sample.csv", io.BytesIO(file_bytes), "text/csv")}
    )
    assert response.status_code == 200
    data = response.json()

    assert "binary_classification" in data
    bin_payload = data["binary_classification"]
    assert "prediction" in bin_payload
    assert "predicted_probability" in bin_payload
    assert "model_name" in bin_payload
