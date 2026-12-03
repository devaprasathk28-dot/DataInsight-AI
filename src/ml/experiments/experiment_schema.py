from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

class ExperimentRequest(BaseModel):
    title: str = "Empirical ML Benchmark Experiment"
    target_column: Optional[str] = None
    multilabel_columns: Optional[List[str]] = None
    task_type: Optional[str] = None  # "regression", "binary", "multiclass", "multilabel"
    test_size: float = 0.2
    cv_folds: int = 5
    random_seed: int = 42
    candidate_models: Optional[List[str]] = None
    scenario_label: str = "Raw Dataset Baseline"

class ModelResult(BaseModel):
    model_name: str
    is_champion: bool = False
    metrics: Dict[str, float]
    cv_scores: Optional[List[float]] = None
    training_duration_sec: float = 0.0

class ExperimentReport(BaseModel):
    experiment_id: str
    title: str
    timestamp: str
    dataset_hash: str
    sample_count: int
    feature_count: int
    target_column: str
    task_type: str
    cv_folds: int
    test_size: float
    random_seed: int
    scenario_label: str
    is_simulated: bool = False
    champion_model: str
    primary_metric: str
    champion_score: float
    model_results: List[Dict[str, Any]]
