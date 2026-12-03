import pytest
import io
import pandas as pd
import numpy as np
from fastapi.testclient import TestClient

from src.ml.classification.generate_multiclass_dataset import generate_multiclass_readiness_dataset, MULTICLASS_LABELS
from src.ml.classification.multiclass_trainer import MulticlassModelTrainer
from src.ml.classification.multiclass_predictor import MulticlassReadinessPredictor
from src.core.schema import FEATURE_COLS_V2
from src.api import app

client = TestClient(app)

def test_multiclass_dataset_generation(tmp_path):
    output_file = tmp_path / "test_multiclass_data.csv"
    df = generate_multiclass_readiness_dataset(num_samples=150, output_path=output_file)
    
    assert output_file.exists()
    assert len(df) == 150
    assert "readiness_level" in df.columns
    unique_classes = set(df["readiness_level"].unique())
    assert unique_classes.issubset({0, 1, 2, 3, 4})

def test_multiclass_training_and_metrics(tmp_path):
    data_file = tmp_path / "test_multiclass_data.csv"
    generate_multiclass_readiness_dataset(num_samples=200, output_path=data_file)

    champion_model, results_df = MulticlassModelTrainer.train(data_path=data_file)
    
    assert champion_model is not None
    assert len(results_df) == 4  # Logistic Regression, RF, Extra Trees, XGBoost
    
    required_cols = ["Model", "Accuracy", "Macro F1", "Macro Precision", "Macro Recall", "Weighted F1", "ROC-AUC (OvR)"]
    for col in required_cols:
        assert col in results_df.columns

def test_multiclass_predictor_inference():
    MulticlassModelTrainer.train()

    predictor = MulticlassReadinessPredictor()
    assert predictor.model is not None

    dummy_v2 = {col: 0.1 for col in FEATURE_COLS_V2}
    dummy_v2["missing_percentage"] = 3.0
    dummy_v2["duplicate_percentage"] = 1.0
    dummy_v2["outlier_percentage"] = 2.0
    dummy_v2["class_imbalance"] = 10.0
    dummy_v2["zero_variance_columns"] = 0

    res = predictor.predict_from_features(dummy_v2)
    assert res["class_id"] in [0, 1, 2, 3, 4]
    assert res["prediction"] in list(MULTICLASS_LABELS.values())
    assert "class_probabilities" in res
    assert len(res["class_probabilities"]) == 5
    assert "model_name" in res

def test_api_multiclass_classification_endpoint():
    csv_content = "num1,num2,cat1,target\n1,10,a,0\n2,20,b,1\n3,30,a,2\n4,40,b,3\n5,50,a,4\n"
    file_bytes = csv_content.encode("utf-8")

    response = client.post(
        "/api/classification/multiclass",
        files={"file": ("test_multiclass_dataset.csv", io.BytesIO(file_bytes), "text/csv")}
    )
    assert response.status_code == 200
    data = response.json()

    assert "prediction" in data
    assert data["prediction"] in list(MULTICLASS_LABELS.values())
    assert "class_id" in data
    assert "class_probabilities" in data
    assert "model_name" in data
    assert "multiclass_model_comparisons" in data
    assert "confusion_matrix" in data

def test_api_analyze_includes_multiclass_payload():
    csv_content = "x,y,z\n1,10,0\n2,20,1\n3,30,0\n4,40,1\n"
    file_bytes = csv_content.encode("utf-8")

    response = client.post(
        "/api/analyze",
        files={"file": ("sample_multiclass.csv", io.BytesIO(file_bytes), "text/csv")}
    )
    assert response.status_code == 200
    data = response.json()

    assert "multiclass_classification" in data
    mc_payload = data["multiclass_classification"]
    assert "prediction" in mc_payload
    assert "class_probabilities" in mc_payload
    assert "model_name" in mc_payload
