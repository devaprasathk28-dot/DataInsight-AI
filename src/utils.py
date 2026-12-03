# Utility functions for the Dataset Quality Score Predictor pipeline
import os

def ensure_dir(path):
    """Ensures that a directory exists."""
    os.makedirs(path, exist_ok=True)
