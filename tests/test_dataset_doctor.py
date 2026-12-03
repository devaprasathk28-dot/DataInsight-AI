import pytest
import io
import pandas as pd
import numpy as np
from fastapi.testclient import TestClient

from src.services.dataset_doctor_service import DatasetDoctorService
from src.core.schema import FEATURE_COLS_V1, FEATURE_COLS_V2
from src.api import app

client = TestClient(app)

def test_priority_score_calculation():
    score1 = DatasetDoctorService.calculate_priority_score(severity="Critical", impact="High", evidence_strength=100.0, ml_relevance=90.0)
    score2 = DatasetDoctorService.calculate_priority_score(severity="Low", impact="Low", evidence_strength=20.0, ml_relevance=30.0)
    
    assert score1 > score2
    assert 0.0 <= score1 <= 100.0
    assert 0.0 <= score2 <= 100.0

def test_treatment_generation_for_categories():
    t_missing = DatasetDoctorService.generate_treatment("MISSING_VALUES", 18.5)
    assert "Median Imputation" in str(t_missing["methods"])
    assert "18.50%" in t_missing["rationale"]

    t_imbalance = DatasetDoctorService.generate_treatment("CLASS_IMBALANCE", 72.0)
    assert "SMOTE" in str(t_imbalance["methods"])
    assert "72.00%" in t_imbalance["rationale"]

def test_dataset_doctor_diagnosis_healthy():
    clean_v1 = {col: 0.0 for col in FEATURE_COLS_V1}
    clean_v2 = {col: 0.0 for col in FEATURE_COLS_V2}
    clean_v2["sample_count"] = 5000
    clean_v2["missing_percentage"] = 0.0
    clean_v2["duplicate_percentage"] = 0.0
    clean_v2["outlier_percentage"] = 0.0
    clean_v2["class_imbalance"] = 10.0
    clean_v2["zero_variance_columns"] = 0

    diagnosis = DatasetDoctorService.diagnose_dataset(clean_v1, clean_v2)
    assert diagnosis["overall_status"] in ["HEALTHY", "NEEDS_ATTENTION"]
    assert diagnosis["health_score"] >= 70.0
    assert diagnosis["diagnoses_count"] == 10

def test_dataset_doctor_diagnosis_corrupted():
    bad_v1 = {col: 0.0 for col in FEATURE_COLS_V1}
    bad_v2 = {col: 0.0 for col in FEATURE_COLS_V2}
    bad_v2["sample_count"] = 200
    bad_v2["missing_percentage"] = 35.0
    bad_v2["duplicate_percentage"] = 18.0
    bad_v2["outlier_percentage"] = 22.0
    bad_v2["class_imbalance"] = 85.0
    bad_v2["zero_variance_columns"] = 3

    diagnosis = DatasetDoctorService.diagnose_dataset(bad_v1, bad_v2)
    assert diagnosis["overall_status"] == "CRITICAL_ACTION_REQUIRED"
    assert diagnosis["health_score"] < 50.0
    assert len(diagnosis["action_plan"]) > 0

def test_api_dataset_doctor_endpoint():
    csv_content = "num1,num2,cat1,target\n1,10,a,0\n2,20,b,1\n3,30,a,2\n4,40,b,3\n5,50,a,4\n"
    file_bytes = csv_content.encode("utf-8")

    response = client.post(
        "/api/dataset-doctor",
        files={"file": ("test_doctor.csv", io.BytesIO(file_bytes), "text/csv")}
    )
    assert response.status_code == 200
    data = response.json()

    assert "overall_status" in data
    assert "health_score" in data
    assert "diagnoses" in data
    assert "action_plan" in data
    assert len(data["diagnoses"]) == 10

def test_api_analyze_includes_dataset_doctor_payload():
    csv_content = "x,y,z\n1,10,0\n2,20,1\n3,30,0\n4,40,1\n"
    file_bytes = csv_content.encode("utf-8")

    response = client.post(
        "/api/analyze",
        files={"file": ("sample_doctor.csv", io.BytesIO(file_bytes), "text/csv")}
    )
    assert response.status_code == 200
    data = response.json()

    assert "dataset_doctor" in data
    doc = data["dataset_doctor"]
    assert "overall_status" in doc
    assert "health_score" in doc
    assert "diagnoses" in doc
    assert "action_plan" in doc
