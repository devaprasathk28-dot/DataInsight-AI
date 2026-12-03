import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from src.core.paths import (
    SYNTHETIC_DATA_FILE,
    MODEL_FILE,
    MODEL_COMPARISON_CSV,
    FEATURE_IMPORTANCE_CSV
)
from src.core.schema import FEATURE_COLS

class ModelTrainer:
    """Trains regression models on profiling features and persists champion model."""

    @staticmethod
    def train(data_path=None):
        data_path = data_path or SYNTHETIC_DATA_FILE
        if not data_path.exists():
            raise FileNotFoundError(f"Training dataset not found at {data_path}")

        df = pd.read_csv(data_path)
        
        # Ensure target column exists
        if "quality_score" not in df.columns:
            raise KeyError("Dataset missing target column 'quality_score'")

        X = df[FEATURE_COLS] if all(col in df.columns for col in FEATURE_COLS) else df.drop("quality_score", axis=1)
        y = df["quality_score"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        print("=" * 50)
        print("Dataset Loaded Successfully")
        print("=" * 50)
        print(f"Training Samples : {len(X_train)}")
        print(f"Testing Samples  : {len(X_test)}")

        # 5-Fold CV on Random Forest baseline
        rf_baseline = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(rf_baseline, X, y, cv=kf, scoring="r2", n_jobs=-1)

        print("\n" + "=" * 50)
        print("5-Fold Cross Validation (Random Forest)")
        print("=" * 50)
        for i, score in enumerate(cv_scores, start=1):
            print(f"Fold {i} : {score:.4f}")
        print("-" * 50)
        print(f"Average R² : {cv_scores.mean():.4f}")
        print(f"Std Dev    : {cv_scores.std():.4f}")

        # Model Definitions
        models = {
            "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
            "Extra Trees": ExtraTreesRegressor(n_estimators=200, random_state=42, n_jobs=-1),
            "XGBoost": XGBRegressor(
                n_estimators=200, learning_rate=0.1, max_depth=6,
                random_state=42, objective="reg:squarederror", n_jobs=-1
            )
        }

        results = []
        best_model = None
        best_score = -999.0

        for name, model in models.items():
            print("\n" + "=" * 60)
            print(f"Training {name}")
            print("=" * 60)
            
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
            
            r2 = r2_score(y_test, predictions)
            mae = mean_absolute_error(y_test, predictions)
            rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
            
            results.append({
                "Model": name,
                "R²": round(r2, 4),
                "MAE": round(mae, 3),
                "RMSE": round(rmse, 3)
            })
            
            if r2 > best_score:
                best_score = r2
                best_model = model

        results_df = pd.DataFrame(results)
        print("\n" + "=" * 70)
        print("MODEL COMPARISON")
        print("=" * 70)
        print(results_df.to_string(index=False))
        print("=" * 70)

        # Save Best Model
        MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_model, MODEL_FILE)
        print(f"\nBest Model Saved Successfully: {MODEL_FILE}")

        # Save Comparison Results
        MODEL_COMPARISON_CSV.parent.mkdir(parents=True, exist_ok=True)
        results_df.to_csv(MODEL_COMPARISON_CSV, index=False)
        print(f"Saved comparison table to: {MODEL_COMPARISON_CSV}")

        # Feature Importances (Random Forest)
        rf_imp_model = models["Random Forest"]
        feature_importance = pd.DataFrame({
            "Feature": X.columns,
            "Importance": rf_imp_model.feature_importances_
        }).sort_values(by="Importance", ascending=False)

        feature_importance.to_csv(FEATURE_IMPORTANCE_CSV, index=False)
        print(f"Saved Feature Importances to: {FEATURE_IMPORTANCE_CSV}")

        return best_model, results_df
