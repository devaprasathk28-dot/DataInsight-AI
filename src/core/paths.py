import os
from pathlib import Path

# Project Root Directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Standard Directories
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SRC_DIR = PROJECT_ROOT / "src"

# V1 Artifact File Paths
MODEL_FILE = MODELS_DIR / "quality_model.pkl"
EVALUATION_PLOT_FILE = MODELS_DIR / "evaluation_plot.png"
FEATURE_IMPORTANCE_PLOT_FILE = MODELS_DIR / "feature_importance.png"
FEATURE_IMPORTANCE_CSV = OUTPUTS_DIR / "feature_importance.csv"
MODEL_COMPARISON_CSV = OUTPUTS_DIR / "model_comparison.csv"
SYNTHETIC_DATA_FILE = DATA_DIR / "synthetic_dataset.csv"

# V2 Binary Classification Artifact File Paths
BINARY_MODEL_FILE = MODELS_DIR / "binary_readiness_model.pkl"
BINARY_DATA_FILE = DATA_DIR / "synthetic_binary_dataset.csv"
BINARY_METRICS_CSV = OUTPUTS_DIR / "binary_model_comparison.csv"
BINARY_CONFUSION_MATRIX_CSV = OUTPUTS_DIR / "binary_confusion_matrix.csv"

# V2 Multiclass Classification Artifact File Paths
MULTICLASS_MODEL_FILE = MODELS_DIR / "multiclass_readiness_model.pkl"
MULTICLASS_DATA_FILE = DATA_DIR / "synthetic_multiclass_dataset.csv"
MULTICLASS_METRICS_CSV = OUTPUTS_DIR / "multiclass_model_comparison.csv"
MULTICLASS_CONFUSION_MATRIX_CSV = OUTPUTS_DIR / "multiclass_confusion_matrix.csv"
MULTICLASS_PER_CLASS_CSV = OUTPUTS_DIR / "multiclass_per_class_metrics.csv"

# V2 Multilabel Classification Artifact File Paths
MULTILABEL_MODEL_FILE = MODELS_DIR / "multilabel_risk_model.pkl"
MULTILABEL_DATA_FILE = DATA_DIR / "synthetic_multilabel_dataset.csv"
MULTILABEL_METRICS_CSV = OUTPUTS_DIR / "multilabel_model_comparison.csv"
MULTILABEL_PER_LABEL_CSV = OUTPUTS_DIR / "multilabel_per_label_metrics.csv"

# Phase 10 ML Experiments Registry Path
EXPERIMENTS_DIR = DATA_DIR / "experiments"

# Phase 12 Dataset Versioning Registry DB Path
REGISTRY_DB_FILE = DATA_DIR / "registry.db"

def get_registry_db_path() -> Path:
    """Returns the configured registry database path, supporting environment-based test isolation and monkeypatching."""
    if Path(REGISTRY_DB_FILE) != DATA_DIR / "registry.db":
        return Path(REGISTRY_DB_FILE)
    env_path = os.environ.get("DATASET_REGISTRY_DB_PATH")
    if env_path:
        return Path(env_path)
    return Path(REGISTRY_DB_FILE)

# Ensure essential directories exist when module is imported
for directory in [DATA_DIR, MODELS_DIR, OUTPUTS_DIR, EXPERIMENTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)
