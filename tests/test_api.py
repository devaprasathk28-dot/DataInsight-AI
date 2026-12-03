import pytest
import io
from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)

def test_api_health_endpoint():
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["features_supported"] == 28
    assert "model_loaded" in data

def test_api_analyze_endpoint():
    csv_content = "col1,col2,target\n1,10,0\n2,20,1\n3,30,0\n4,40,1\n"
    file_bytes = csv_content.encode("utf-8")
    
    response = client.post(
        "/api/analyze",
        files={"file": ("test_dataset.csv", io.BytesIO(file_bytes), "text/csv")}
    )
    assert response.status_code == 200
    data = response.json()

    assert "features" in data
    assert "quality_scores" in data
    assert "complexity" in data
    assert "preprocessing_pipeline" in data
    assert "recommended_algorithms" in data
    assert "risks" in data

    scores = data["quality_scores"]
    assert "overall_score" in scores
    assert "completeness" in scores
    assert "consistency" in scores
    assert "balance" in scores
    assert "reliability" in scores

def test_api_analyze_invalid_file_extension():
    response = client.post(
        "/api/analyze",
        files={"file": ("test_file.txt", io.BytesIO(b"invalid text"), "text/plain")}
    )
    assert response.status_code == 400
    assert "Only CSV" in response.json()["detail"]
