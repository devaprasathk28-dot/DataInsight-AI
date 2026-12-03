import os
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, explained_variance_score
from src.core.paths import (
    SYNTHETIC_DATA_FILE,
    MODEL_FILE,
    EVALUATION_PLOT_FILE,
    FEATURE_IMPORTANCE_PLOT_FILE,
    FEATURE_IMPORTANCE_CSV
)
from src.core.schema import FEATURE_COLS

class ModelEvaluator:
    """Evaluates champion model and generates visualization plots."""

    @staticmethod
    def evaluate(data_path=None, model_path=None):
        data_path = data_path or SYNTHETIC_DATA_FILE
        model_path = model_path or MODEL_FILE

        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found at {model_path}")
        if not data_path.exists():
            raise FileNotFoundError(f"Dataset file not found at {data_path}")

        model = joblib.load(model_path)
        df = pd.read_csv(data_path)

        X = df[FEATURE_COLS] if all(col in df.columns for col in FEATURE_COLS) else df.drop("quality_score", axis=1)
        y = df["quality_score"]

        predictions = model.predict(X)

        r2 = r2_score(y, predictions)
        mae = mean_absolute_error(y, predictions)
        rmse = float(np.sqrt(mean_squared_error(y, predictions)))
        ev = explained_variance_score(y, predictions)

        metrics = {
            "r2": round(r2, 4),
            "mae": round(mae, 3),
            "rmse": round(rmse, 3),
            "explained_variance": round(ev, 4)
        }

        print("=" * 50)
        print(" MODEL EVALUATION METRICS ")
        print("=" * 50)
        print(f"R² Score           : {metrics['r2']}")
        print(f"MAE                : {metrics['mae']}")
        print(f"RMSE               : {metrics['rmse']}")
        print(f"Explained Variance : {metrics['explained_variance']}")
        print("=" * 50)

        # Plot Actual vs Predicted
        plt.figure(figsize=(8, 6))
        plt.scatter(y, predictions, alpha=0.5, color="blue", edgecolors="k")
        plt.plot([y.min(), y.max()], [y.min(), y.max()], "r--", lw=2)
        plt.xlabel("Actual Quality Score")
        plt.ylabel("Predicted Quality Score")
        plt.title("Actual vs Predicted Dataset Quality Scores")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(EVALUATION_PLOT_FILE)
        plt.close()
        print(f"Evaluation plot saved to: {EVALUATION_PLOT_FILE}")

        # Plot Feature Importance if CSV exists
        if FEATURE_IMPORTANCE_CSV.exists():
            df_imp = pd.read_csv(FEATURE_IMPORTANCE_CSV)
            plt.figure(figsize=(10, 6))
            plt.barh(df_imp["Feature"][::-1], df_imp["Importance"][::-1], color="teal")
            plt.xlabel("Importance")
            plt.title("Random Forest Feature Importances")
            plt.tight_layout()
            plt.savefig(FEATURE_IMPORTANCE_PLOT_FILE)
            plt.close()
            print(f"Feature importance plot saved to: {FEATURE_IMPORTANCE_PLOT_FILE}")

        return metrics
