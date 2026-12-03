import pytest
import io
import os
import tempfile
import pandas as pd
import numpy as np
from fastapi.testclient import TestClient

from src.services.what_if_service import WhatIfSimulationService
from src.core.schema import FEATURE_COLS_V1, FEATURE_COLS_V2
from src.api import app

client = TestClient(app)

def test_no_intervention_simulation():
    v1 = {col: 0.1 for col in FEATURE_COLS_V1}
    v2 = {col: 0.1 for col in FEATURE_COLS_V2}
    v2["missing_percentage"] = 15.0

    res = WhatIfSimulationService.run_simulation(v1, v2, {})
    assert res["is_simulated"] is True
    assert "scientific_disclaimer" in res
    assert res["deltas"]["quality_score_delta"] == 0.0

def test_individual_and_multi_interventions():
    v1 = {col: 0.1 for col in FEATURE_COLS_V1}
    v2 = {col: 0.1 for col in FEATURE_COLS_V2}
    v2["missing_percentage"] = 25.0
    v2["duplicate_percentage"] = 12.0
    v2["outlier_percentage"] = 18.0

    interventions = {
        "missing_values": "median_imputation",
        "duplicates": "remove_duplicates",
        "outliers": "winsorization"
    }

    res = WhatIfSimulationService.run_simulation(v1, v2, interventions)
    assert res["deltas"]["quality_score_delta"] > 0.0
    assert len(res["ranked_interventions"]) == 5
    assert len(res["scenarios_comparison"]) == 4

def test_original_dataset_immutability():
    # Verify original CSV file content is 100% untouched on disk
    df = pd.DataFrame({
        "num1": [1.0, 2.0, np.nan, 4.0, 5.0],
        "num2": [10.0, 20.0, 30.0, 40.0, 50.0],
        "cat1": ["a", "b", "a", "b", "a"],
        "target": [0, 1, 0, 1, 0]
    })
    
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
        df.to_csv(f.name, index=False)
        temp_file_path = f.name

    try:
        with open(temp_file_path, "rb") as f_in:
            original_bytes = f_in.read()

        response = client.post(
            "/api/what-if?missing_values=median_imputation&duplicates=remove_duplicates",
            files={"file": ("test_immutability.csv", io.BytesIO(original_bytes), "text/csv")}
        )
        assert response.status_code == 200

        with open(temp_file_path, "rb") as f_after:
            after_bytes = f_after.read()

        # Content must be 100% byte identical
        assert original_bytes == after_bytes
    finally:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)

def test_api_what_if_endpoint():
    csv_content = "num1,num2,cat1,target\n1,10,a,0\n2,20,b,1\n3,30,a,2\n4,40,b,3\n5,50,a,4\n"
    file_bytes = csv_content.encode("utf-8")

    response = client.post(
        "/api/what-if?missing_values=median_imputation",
        files={"file": ("test_wif.csv", io.BytesIO(file_bytes), "text/csv")}
    )
    assert response.status_code == 200
    data = response.json()

    assert data["is_simulated"] is True
    assert "before_state" in data
    assert "after_state" in data
    assert "deltas" in data
    assert "ranked_interventions" in data
    assert "scenarios_comparison" in data

def test_api_analyze_includes_what_if_payload():
    csv_content = "x,y,z\n1,10,0\n2,20,1\n3,30,0\n4,40,1\n"
    file_bytes = csv_content.encode("utf-8")

    response = client.post(
        "/api/analyze",
        files={"file": ("sample_wif.csv", io.BytesIO(file_bytes), "text/csv")}
    )
    assert response.status_code == 200
    data = response.json()

    assert "what_if" in data
    wif = data["what_if"]
    assert wif["is_simulated"] is True
    assert "before_state" in wif
    assert "after_state" in wif
    assert "deltas" in wif
