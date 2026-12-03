"""Backwards compatibility wrapper for model trainer."""
from src.ml.trainer import ModelTrainer

if __name__ == "__main__":
    ModelTrainer.train()
