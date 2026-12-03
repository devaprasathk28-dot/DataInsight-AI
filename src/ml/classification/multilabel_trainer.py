import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.multioutput import MultiOutputClassifier, ClassifierChain
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    hamming_loss,
    jaccard_score,
    accuracy_score,
    classification_report
)

from src.core.paths import (
    MULTILABEL_DATA_FILE,
    MULTILABEL_MODEL_FILE,
    MULTILABEL_METRICS_CSV,
    MULTILABEL_PER_LABEL_CSV
)
from src.core.schema import FEATURE_COLS_V2
from src.ml.classification.generate_multilabel_dataset import MULTILABEL_RISK_NAMES, generate_multilabel_risk_dataset

class BinaryRelevanceWrapper:
    """Wrapper implementing Binary Relevance strategy."""
    def __init__(self, base_estimator_cls, **kwargs):
        self.base_estimator_cls = base_estimator_cls
        self.kwargs = kwargs
        self.models = {}

    def fit(self, X, Y):
        for col in Y.columns:
            model = self.base_estimator_cls(**self.kwargs)
            model.fit(X, Y[col])
            self.models[col] = model
        return self

    def predict(self, X):
        preds = {}
        for col, model in self.models.items():
            preds[col] = model.predict(X)
        return pd.DataFrame(preds).values

    def predict_proba(self, X):
        probas = []
        for col, model in self.models.items():
            if hasattr(model, "predict_proba"):
                p = model.predict_proba(X)[:, 1]
            else:
                p = model.predict(X).astype(float)
            probas.append(p)
        return np.column_stack(probas)


class MultilabelModelTrainer:
    """Trains and compares multilabel dataset risk classifiers."""

    @staticmethod
    def train(data_path=None):
        data_path = data_path or MULTILABEL_DATA_FILE
        if not data_path.exists():
            generate_multilabel_risk_dataset(num_samples=1000, output_path=data_path)

        df = pd.read_csv(data_path)
        X = df[FEATURE_COLS_V2]
        Y = df[MULTILABEL_RISK_NAMES]

        print("=" * 60)
        print(" Multilabel Dataset Risk Benchmark Loaded")
        print("=" * 60)
        print(f"Total Samples           : {len(df)}")
        print(f"Number of Risk Labels   : {len(MULTILABEL_RISK_NAMES)}")
        print("\nPrevalence of Every Label before Training:")
        for name in MULTILABEL_RISK_NAMES:
            pos_cnt = int(Y[name].sum())
            pct = round(pos_cnt / len(df) * 100.0, 2)
            print(f"  - {name:<22}: {pos_cnt}/{len(df)} ({pct}%)")

        X_train, X_test, Y_train, Y_test = train_test_split(
            X, Y, test_size=0.2, random_state=42
        )

        candidate_strategies = {
            "Binary Relevance": BinaryRelevanceWrapper(RandomForestClassifier, n_estimators=100, random_state=42, n_jobs=-1),
            "Classifier Chains": ClassifierChain(
                estimator=XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42, eval_metric="logloss", n_jobs=-1),
                random_state=42
            ),
            "MultiOutputClassifier": MultiOutputClassifier(
                estimator=RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            )
        }

        results = []
        best_model = None
        best_micro_f1 = -1.0
        best_name = ""
        best_per_label = None

        for name, model in candidate_strategies.items():
            print(f"\nTraining Multilabel Strategy: {name} ...")
            model.fit(X_train, Y_train)

            Y_pred = model.predict(X_test)

            micro_f1 = f1_score(Y_test, Y_pred, average="micro", zero_division=0)
            macro_f1 = f1_score(Y_test, Y_pred, average="macro", zero_division=0)
            weighted_f1 = f1_score(Y_test, Y_pred, average="weighted", zero_division=0)
            h_loss = hamming_loss(Y_test, Y_pred)
            jaccard = jaccard_score(Y_test, Y_pred, average="samples", zero_division=0)
            subset_acc = accuracy_score(Y_test, Y_pred)

            results.append({
                "Strategy": name,
                "Micro F1": round(micro_f1, 4),
                "Macro F1": round(macro_f1, 4),
                "Weighted F1": round(weighted_f1, 4),
                "Hamming Loss": round(h_loss, 4),
                "Jaccard Score": round(jaccard, 4),
                "Subset Accuracy": round(subset_acc, 4)
            })

            # Calculate Per-Label Metrics
            per_label_dict = {}
            for idx, col in enumerate(MULTILABEL_RISK_NAMES):
                y_t = Y_test.iloc[:, idx]
                y_p = Y_pred[:, idx]
                p = precision_score(y_t, y_p, zero_division=0)
                r = recall_score(y_t, y_p, zero_division=0)
                f = f1_score(y_t, y_p, zero_division=0)
                per_label_dict[col] = {
                    "Precision": round(p, 4),
                    "Recall": round(r, 4),
                    "F1-Score": round(f, 4),
                    "Support": int(y_t.sum())
                }

            if micro_f1 > best_micro_f1:
                best_micro_f1 = micro_f1
                best_model = model
                best_name = name
                best_per_label = per_label_dict

        results_df = pd.DataFrame(results)

        print("\n" + "=" * 80)
        print(" MULTILABEL MODEL STRATEGY COMPARISON MATRIX ")
        print("=" * 80)
        print(results_df.to_string(index=False))
        print("=" * 80)

        print(f"\nChampion Strategy Selected: {best_name} (Micro F1 Score: {best_micro_f1:.4f})")

        # Save Champion Model
        MULTILABEL_MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": best_model, "name": best_name, "risk_names": MULTILABEL_RISK_NAMES}, MULTILABEL_MODEL_FILE)
        print(f"Champion multilabel model saved to: {MULTILABEL_MODEL_FILE}")

        # Save Comparison CSV
        MULTILABEL_METRICS_CSV.parent.mkdir(parents=True, exist_ok=True)
        results_df.to_csv(MULTILABEL_METRICS_CSV, index=False)

        # Save Per-Label Metrics CSV
        per_label_rows = []
        for risk, m in best_per_label.items():
            per_label_rows.append({
                "Risk Label": risk,
                "Precision": m["Precision"],
                "Recall": m["Recall"],
                "F1-Score": m["F1-Score"],
                "Positive Samples": m["Support"]
            })
        per_label_df = pd.DataFrame(per_label_rows)
        per_label_df.to_csv(MULTILABEL_PER_LABEL_CSV, index=False)

        return best_model, results_df
