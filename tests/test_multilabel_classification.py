import pytest
import io
import pandas as pd
import numpy as np
from fastapi.testclient import TestClient

from src.ml.classification.generate_multilabel_dataset import generate_multilabel_risk_dataset, MULTILABEL_RISK_NAMES
from src.ml.classification.multilabel_trainer import MultilabelModelTrainer
from src.ml.classification.multilabel_predictor import MultilabelRiskPredictor
from src.core.schema import FEATURE_COLS_V2
from src.api import app

client = TestClient(app)

def test_multilabel_dataset_generation(tmp_path):
    output_file = tmp_path / "test_multilabel_data.csv"
    df = generate_multilabel_risk_dataset(num_samples=150, output_path=output_file)
    
    assert output_file.exists()
    assert len(df) == 150
    for risk in MULTILABEL_RISK_NAMES:
        assert risk in df.columns
        assert set(df[risk].unique()).issubset({0, 1})

def test_multilabel_training_and_metrics(tmp_path):
    data_file = tmp_path / "test_multilabel_data.csv"
    generate_multilabel_risk_dataset(num_samples=200, output_path=data_file)

    champion_model, results_df = MultilabelModelTrainer.train(data_path=data_file)
    
    assert champion_model is not None
    assert len(results_df) == 3  # Binary Relevance, Classifier Chains, MultiOutputClassifier
    
    required_cols = ["Strategy", "Micro F1", "Macro F1", "Weighted F1", "Hamming Loss", "Jaccard Score", "Subset Accuracy"]
    for col in required_cols:
        assert col in results_df.columns

def test_multilabel_predictor_inference_and_consensus():
    MultilabelModelTrainer.train()

    predictor = MultilabelRiskPredictor()
    assert predictor.model is not None

    dummy_v2 = {col: 0.1 for col in FEATURE_COLS_V2}
    dummy_v2["missing_percentage"] = 15.0
    dummy_v2["duplicate_percentage"] = 8.0
    dummy_v2["outlier_percentage"] = 12.0
    dummy_v2["class_imbalance"] = 60.0
    dummy_v2["zero_variance_columns"] = 1
    dummy_v2["sample_count"] = 500

    res = predictor.predict_from_features(dummy_v2)
    assert "detected_risks" in res
    assert "per_label_probabilities" in res
    assert "per_label_severity" in res
    assert len(res["per_label_probabilities"]) == 10
    assert "model_name" in res

    # Test Risk Consensus Engine
    dummy_v1_risks = {
        "missing_risk": {"level": "High"},
        "duplicate_risk": {"level": "High"},
        "outlier_risk": {"level": "Low"},
        "imbalance_risk": {"level": "High"},
        "correlation_risk": {"level": "Low"},
        "variance_risk": {"level": "High"}
    }
    consensus = MultilabelRiskPredictor.compute_risk_consensus(dummy_v1_risks, res)
    assert len(consensus) == 10
    for row in consensus:
        assert "risk_name" in row
        assert "rule_engine_flag" in row
        assert "ml_model_flag" in row
        assert "consensus" in row
        assert row["consensus"] in ["AGREEMENT", "RULE_ONLY", "ML_ONLY", "REVIEW"]

def test_api_multilabel_classification_endpoint():
    csv_content = "num1,num2,cat1,target\n1,10,a,0\n2,20,b,1\n3,30,a,2\n4,40,b,3\n5,50,a,4\n"
    file_bytes = csv_content.encode("utf-8")

    response = client.post(
        "/api/classification/multilabel",
        files={"file": ("test_multilabel_dataset.csv", io.BytesIO(file_bytes), "text/csv")}
    )
    assert response.status_code == 200
    data = response.json()

    assert "detected_risks" in data
    assert "per_label_probabilities" in data
    assert "per_label_severity" in data
    assert "model_name" in data
    assert "risk_consensus" in data
    assert "multilabel_model_comparisons" in data
    assert "per_label_metrics" in data

def test_api_analyze_includes_multilabel_payload():
    csv_content = "x,y,z\n1,10,0\n2,20,1\n3,30,0\n4,40,1\n"
    file_bytes = csv_content.encode("utf-8")

    response = client.post(
        "/api/analyze",
        files={"file": ("sample_multilabel.csv", io.BytesIO(file_bytes), "text/csv")}
    )
    assert response.status_code == 200
    data = response.json()

    assert "multilabel_classification" in data
    assert "risk_consensus" in data
    mlabel_payload = data["multilabel_classification"]
    assert "detected_risks" in mlabel_payload
    assert "per_label_probabilities" in mlabel_payload
    assert "model_name" in mlabel_payload
