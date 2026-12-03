import pytest
import pandas as pd
from src.generate_dataset import generate_synthetic_dataset
from src.ml.trainer import ModelTrainer
from src.ml.predictor import QualityPredictor
from src.services.model_service import ModelService
from src.analyzers.dataset_analyzer import DatasetAnalyzer

def test_synthetic_data_generation(tmp_path):
    output_file = tmp_path / "test_synthetic.csv"
    df = generate_synthetic_dataset(num_samples=50, output_path=output_file)
    assert output_file.exists()
    assert len(df) == 50
    assert "quality_score" in df.columns

def test_model_training_and_prediction(tmp_path):
    data_file = tmp_path / "test_data.csv"
    generate_synthetic_dataset(num_samples=100, output_path=data_file)
    
    # Train model
    model, results_df = ModelTrainer.train(data_path=data_file)
    assert model is not None
    assert len(results_df) == 3  # RF, Extra Trees, XGBoost

    # Test prediction
    predictor = QualityPredictor(model=model)
    dummy_df = pd.DataFrame({
        "a": [1, 2, 3, 4, 5],
        "b": [10, 20, 30, 40, 50]
    })
    features = DatasetAnalyzer.analyze(dummy_df)
    res = predictor.predict_from_features(features)
    
    assert "quality_score" in res
    assert 0.0 <= res["quality_score"] <= 100.0
    assert res["category"] in ["Poor", "Average", "Good", "Excellent"]
