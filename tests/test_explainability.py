import pytest
import io
import pandas as pd
import numpy as np
from fastapi.testclient import TestClient

from src.ml.explainability.explainability_engine import ExplainabilityEngine
from src.core.schema import FEATURE_COLS_V1, FEATURE_COLS_V2
from src.api import app

client = TestClient(app)

def test_explainability_engine_shap_status():
    status = ExplainabilityEngine.is_shap_available()
    assert isinstance(status, bool)

def test_global_importance_calculation():
    # Test for V1 features (28) and V2 features (60)
    imps_v1 = ExplainabilityEngine.compute_global_importance(None, FEATURE_COLS_V1)
    assert len(imps_v1) == 10  # Returns top 10
    assert "feature" in imps_v1[0]
    assert "importance" in imps_v1[0]
    assert "percentage" in imps_v1[0]

    imps_v2 = ExplainabilityEngine.compute_global_importance(None, FEATURE_COLS_V2)
    assert len(imps_v2) == 10
    assert "feature" in imps_v2[0]

def test_local_explanation_and_evidence():
    dummy_v2 = {col: 0.1 for col in FEATURE_COLS_V2}
    dummy_v2["missing_percentage"] = 18.5
    dummy_v2["duplicate_percentage"] = 7.2
    dummy_v2["outlier_percentage"] = 14.1
    dummy_v2["class_imbalance"] = 62.0
    dummy_v2["zero_variance_columns"] = 1

    contributions, shap_used = ExplainabilityEngine.compute_local_explanation(
        model=None,
        sample_features_dict=dummy_v2,
        feature_names=FEATURE_COLS_V2,
        model_type="multiclass"
    )
    assert len(contributions) == len(FEATURE_COLS_V2)
    assert "feature" in contributions[0]
    assert "value" in contributions[0]
    assert "contribution" in contributions[0]
    assert "direction" in contributions[0]

    evidence = ExplainabilityEngine.generate_dataset_evidence(dummy_v2)
    assert len(evidence) == 6
    for ev in evidence:
        assert "metric" in ev
        assert "value" in ev
        assert "impact" in ev
        assert "description" in ev

def test_risk_consensus_explanations():
    dummy_consensus = [
        {
            "risk_name": "MISSING_VALUES",
            "rule_engine_flag": True,
            "ml_model_flag": True,
            "ml_probability": 0.92,
            "consensus": "AGREEMENT",
            "description": "High risk confirmed."
        },
        {
            "risk_name": "HIGH_CORRELATION",
            "rule_engine_flag": False,
            "ml_model_flag": True,
            "ml_probability": 0.81,
            "consensus": "ML_ONLY",
            "description": "ML model detected feature interaction risk."
        }
    ]
    explanations = ExplainabilityEngine.explain_risk_consensus(dummy_consensus)
    assert len(explanations) == 2
    assert explanations[0]["consensus_status"] == "AGREEMENT"
    assert "High Confidence Risk" in explanations[0]["explanation"]
    assert explanations[1]["consensus_status"] == "ML_ONLY"
    assert "Latent ML Pattern Detection" in explanations[1]["explanation"]

def test_explain_prediction_across_engines():
    dummy_v1 = {col: 0.1 for col in FEATURE_COLS_V1}
    dummy_v2 = {col: 0.1 for col in FEATURE_COLS_V2}

    for m_type in ["regression", "binary", "multiclass", "multilabel"]:
        res = ExplainabilityEngine.explain_prediction(m_type, dummy_v1, dummy_v2)
        assert res["model_type"] == m_type
        assert "prediction" in res
        assert "global_feature_importance" in res
        assert "local_feature_contributions" in res
        assert "dataset_evidence" in res

def test_api_explain_endpoint():
    csv_content = "num1,num2,cat1,target\n1,10,a,0\n2,20,b,1\n3,30,a,2\n4,40,b,3\n5,50,a,4\n"
    file_bytes = csv_content.encode("utf-8")

    for m_type in ["regression", "binary", "multiclass", "multilabel"]:
        response = client.post(
            f"/api/explain?model_type={m_type}",
            files={"file": ("test_explain.csv", io.BytesIO(file_bytes), "text/csv")}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["model_type"] == m_type
        assert "prediction" in data
        assert "global_feature_importance" in data
        assert "local_feature_contributions" in data
        assert "dataset_evidence" in data

def test_api_explain_invalid_model_type():
    csv_content = "x,y\n1,2\n"
    file_bytes = csv_content.encode("utf-8")

    response = client.post(
        "/api/explain?model_type=invalid_type",
        files={"file": ("test_invalid.csv", io.BytesIO(file_bytes), "text/csv")}
    )
    assert response.status_code == 400

def test_api_analyze_includes_explainability_payload():
    csv_content = "x,y,z\n1,10,0\n2,20,1\n3,30,0\n4,40,1\n"
    file_bytes = csv_content.encode("utf-8")

    response = client.post(
        "/api/analyze",
        files={"file": ("sample_explain.csv", io.BytesIO(file_bytes), "text/csv")}
    )
    assert response.status_code == 200
    data = response.json()

    assert "explainability" in data
    xai = data["explainability"]
    assert "regression" in xai
    assert "binary" in xai
    assert "multiclass" in xai
    assert "multilabel" in xai
