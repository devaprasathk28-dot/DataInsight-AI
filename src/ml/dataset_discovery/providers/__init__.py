"""
Phase 21: Dataset Providers Module.
"""

from src.ml.dataset_discovery.providers.huggingface_provider import HuggingFaceDatasetProvider
from src.ml.dataset_discovery.providers.kaggle_provider import KaggleDatasetProvider
from src.ml.dataset_discovery.providers.openml_provider import OpenMLDatasetProvider
from src.ml.dataset_discovery.providers.uci_provider import UCIDatasetProvider

__all__ = [
    "HuggingFaceDatasetProvider",
    "KaggleDatasetProvider",
    "OpenMLDatasetProvider",
    "UCIDatasetProvider"
]
