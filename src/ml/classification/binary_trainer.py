import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from src.core.paths import (
    BINARY_DATA_FILE,
    BINARY_MODEL_FILE,
    BINARY_METRICS_CSV,
    BINARY_CONFUSION_MATRIX_CSV
)
from src.core.schema import FEATURE_COLS_V2

class BinaryModelTrainer:
    """Trains and compares prototype binary classifiers for dataset ML readiness."""

    @staticmethod
    def train(data_path=None):
        data_path = data_path or BINARY_DATA_FILE
        if not data_path.exists():
            from src.ml.classification.generate_binary_dataset import generate_binary_readiness_dataset
            generate_binary_readiness_dataset(num_samples=1000, output_path=data_path)

        df = pd.read_csv(data_path)
        if "is_ml_ready" not in df.columns:
            raise KeyError("Dataset missing target column 'is_ml_ready'")

        X = df[FEATURE_COLS_V2]
        y = df["is_ml_ready"]

        # Stratified Train-Test Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        print("=" * 60)
        print(" Binary ML Readiness Dataset Loaded")
        print("=" * 60)
        print(f"Training Samples    : {len(X_train)} (Positive: {y_train.sum()})")
        print(f"Testing Samples     : {len(X_test)} (Positive: {y_test.sum()})")

        candidate_models = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
            "Extra Trees": ExtraTreesClassifier(n_estimators=200, random_state=42, n_jobs=-1),
            "XGBoost": XGBClassifier(
                n_estimators=200, learning_rate=0.1, max_depth=6,
                random_state=42, eval_metric="logloss", n_jobs=-1
            )
        }

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        results = []
        best_model = None
        best_f1 = -1.0
        best_name = ""
        best_cm = None

        for name, model in candidate_models.items():
            print(f"\nTraining Candidate: {name} ...")
            model.fit(X_train, y_train)

            # Predict on test set
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred

            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            roc_auc = roc_auc_score(y_test, y_proba) if len(np.unique(y_test)) > 1 else 0.5
            pr_auc = average_precision_score(y_test, y_proba) if len(np.unique(y_test)) > 1 else 0.5
            cm = confusion_matrix(y_test, y_pred)

            results.append({
                "Model": name,
                "Accuracy": round(acc, 4),
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
                "F1 Score": round(f1, 4),
                "ROC-AUC": round(roc_auc, 4),
                "PR-AUC": round(pr_auc, 4)
            })

            if f1 > best_f1:
                best_f1 = f1
                best_model = model
                best_name = name
                best_cm = cm

        results_df = pd.DataFrame(results)

        print("\n" + "=" * 70)
        print(" BINARY CLASSIFIER COMPARISON MATRIX ")
        print("=" * 70)
        print(results_df.to_string(index=False))
        print("=" * 70)

        print(f"\nChampion Model Selected: {best_name} (F1 Score: {best_f1:.4f})")

        # Save Champion Model
        BINARY_MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": best_model, "name": best_name}, BINARY_MODEL_FILE)
        print(f"Champion binary model saved to: {BINARY_MODEL_FILE}")

        # Save Comparison CSV
        BINARY_METRICS_CSV.parent.mkdir(parents=True, exist_ok=True)
        results_df.to_csv(BINARY_METRICS_CSV, index=False)

        # Save Confusion Matrix CSV
        cm_df = pd.DataFrame(
            best_cm,
            index=["Actual NOT_ML_READY", "Actual ML_READY"],
            columns=["Predicted NOT_ML_READY", "Predicted ML_READY"]
        )
        cm_df.to_csv(BINARY_CONFUSION_MATRIX_CSV)

        return best_model, results_df
