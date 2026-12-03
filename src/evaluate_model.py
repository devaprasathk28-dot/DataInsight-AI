"""Backwards compatibility wrapper for model evaluator."""
from src.ml.evaluator import ModelEvaluator

if __name__ == "__main__":
    ModelEvaluator.evaluate()
