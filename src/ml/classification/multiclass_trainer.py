import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from src.core.paths import (
    MULTICLASS_DATA_FILE,
    MULTICLASS_MODEL_FILE,
    MULTICLASS_METRICS_CSV,
    MULTICLASS_CONFUSION_MATRIX_CSV,
    MULTICLASS_PER_CLASS_CSV
)
from src.core.schema import FEATURE_COLS_V2
from src.ml.classification.generate_multiclass_dataset import MULTICLASS_LABELS, generate_multiclass_readiness_dataset

class MulticlassModelTrainer:
    """Trains and compares 5-class prototype multiclass ML readiness classifiers."""

    @staticmethod
    def train(data_path=None):
        data_path = data_path or MULTICLASS_DATA_FILE
        if not data_path.exists():
            generate_multiclass_readiness_dataset(num_samples=1000, output_path=data_path)

        df = pd.read_csv(data_path)
        if "readiness_level" not in df.columns:
            raise KeyError("Dataset missing target column 'readiness_level'")

        X = df[FEATURE_COLS_V2]
        y = df["readiness_level"]

        # Log Class Distribution
        class_dist = y.value_counts().to_dict()
        named_dist = {MULTICLASS_LABELS.get(k, str(k)): v for k, v in sorted(class_dist.items())}

        print("=" * 60)
        print(" Multiclass 5-Tier ML Readiness Dataset Loaded")
        print("=" * 60)
        print(f"Total Samples           : {len(df)}")
        print(f"Target Class Counts     : {named_dist}")

        # Stratified Train-Test Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        candidate_models = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
            "Extra Trees": ExtraTreesClassifier(n_estimators=200, random_state=42, n_jobs=-1),
            "XGBoost": XGBClassifier(
                n_estimators=200, learning_rate=0.1, max_depth=6,
                random_state=42, eval_metric="mlogloss", n_jobs=-1
            )
        }

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        results = []
        best_model = None
        best_macro_f1 = -1.0
        best_name = ""
        best_cm = None
        best_report = None

        for name, model in candidate_models.items():
            print(f"\nTraining Candidate: {name} ...")
            model.fit(X_train, y_train)

            y_pred = model.predict(X_test)
            try:
                y_proba = model.predict_proba(X_test)
            except Exception:
                y_proba = None

            acc = accuracy_score(y_test, y_pred)
            macro_prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
            macro_rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
            macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

            weighted_prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
            weighted_rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
            weighted_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

            # Multiclass OvR ROC-AUC
            if y_proba is not None and len(np.unique(y_test)) > 1:
                try:
                    roc_auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro")
                except Exception:
                    roc_auc = 0.5
            else:
                roc_auc = 0.5

            cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2, 3, 4])

            results.append({
                "Model": name,
                "Accuracy": round(acc, 4),
                "Macro F1": round(macro_f1, 4),
                "Macro Precision": round(macro_prec, 4),
                "Macro Recall": round(macro_rec, 4),
                "Weighted F1": round(weighted_f1, 4),
                "ROC-AUC (OvR)": round(roc_auc, 4)
            })

            # Selection based primarily on Macro F1
            if macro_f1 > best_macro_f1:
                best_macro_f1 = macro_f1
                best_model = model
                best_name = name
                best_cm = cm
                best_report = classification_report(
                    y_test, y_pred, labels=[0, 1, 2, 3, 4],
                    target_names=[MULTICLASS_LABELS[i] for i in range(5)],
                    output_dict=True, zero_division=0
                )

        results_df = pd.DataFrame(results)

        print("\n" + "=" * 75)
        print(" MULTICLASS CLASSIFIER COMPARISON MATRIX ")
        print("=" * 75)
        print(results_df.to_string(index=False))
        print("=" * 75)

        print(f"\nChampion Model Selected: {best_name} (Macro F1 Score: {best_macro_f1:.4f})")

        # Save Champion Model
        MULTICLASS_MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": best_model, "name": best_name, "class_labels": MULTICLASS_LABELS}, MULTICLASS_MODEL_FILE)
        print(f"Champion multiclass model saved to: {MULTICLASS_MODEL_FILE}")

        # Save Comparison CSV
        MULTICLASS_METRICS_CSV.parent.mkdir(parents=True, exist_ok=True)
        results_df.to_csv(MULTICLASS_METRICS_CSV, index=False)

        # Save Confusion Matrix CSV
        cm_labels = [f"{i}: {MULTICLASS_LABELS[i]}" for i in range(5)]
        cm_df = pd.DataFrame(best_cm, index=cm_labels, columns=cm_labels)
        cm_df.to_csv(MULTICLASS_CONFUSION_MATRIX_CSV)

        # Save Per-Class Metrics CSV
        per_class_rows = []
        for i in range(5):
            lbl_name = MULTICLASS_LABELS[i]
            if lbl_name in best_report:
                rep = best_report[lbl_name]
                per_class_rows.append({
                    "Class ID": i,
                    "Class Label": lbl_name,
                    "Precision": round(rep["precision"], 4),
                    "Recall": round(rep["recall"], 4),
                    "F1-Score": round(rep["f1-score"], 4),
                    "Support": int(rep["support"])
                })
        per_class_df = pd.DataFrame(per_class_rows)
        per_class_df.to_csv(MULTICLASS_PER_CLASS_CSV, index=False)

        return best_model, results_df
