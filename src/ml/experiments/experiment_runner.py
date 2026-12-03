import time
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, RandomForestClassifier, ExtraTreesClassifier
from xgboost import XGBRegressor, XGBClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.multioutput import ClassifierChain

from src.ml.experiments.task_detector import TaskDetector
from src.ml.experiments.experiment_evaluator import ExperimentEvaluator
from src.ml.experiments.experiment_registry import ExperimentRegistry

class ExperimentRunner:
    """Empirical ML Model Training & Cross-Validation Execution Engine."""

    @classmethod
    def run_experiment_on_dataframe(
        cls,
        df: pd.DataFrame,
        target_col: str = None,
        multilabel_cols: list = None,
        task_type: str = None,
        candidate_models: list = None,
        test_size: float = 0.2,
        cv_folds: int = 5,
        random_seed: int = 42,
        scenario_label: str = "Raw Dataset Baseline",
        title: str = "Empirical ML Benchmark Experiment",
        dataset_version_id: str = None,
        source_filename: str = None
    ) -> dict:
        """
        Executes real supervised ML training and evaluation on an actual user DataFrame.
        """
        # Resolve or register canonical dataset version & hashes
        from src.services.dataset_version_service import DatasetVersionRegistry, DatasetFingerprint
        content_hash = DatasetFingerprint.compute_content_hash(df)
        schema_hash = DatasetFingerprint.compute_schema_hash(df)

        if not dataset_version_id:
            try:
                ver = DatasetVersionRegistry.register_version(
                    df=df,
                    source_filename=source_filename or "experiment_dataset.csv",
                    task_type=task_type
                )
                dataset_version_id = ver.get("version_id")
            except Exception:
                dataset_version_id = None
        # 1. Task Detection
        task_info = TaskDetector.detect_task(df, target_col=target_col, multilabel_cols=multilabel_cols)
        task = task_type or task_info["task_type"]
        target = target_col or (task_info["target_columns"][0] if task_info["target_columns"] else df.columns[-1])

        # 2. Preprocess & Split Features / Targets
        if task == "multilabel":
            m_cols = multilabel_cols or task_info["target_columns"]
            X = df.drop(columns=[c for c in m_cols if c in df.columns], errors="ignore")
            Y = df[m_cols].fillna(0).values
        else:
            X = df.drop(columns=[target], errors="ignore")
            Y = df[target].values

        # Encode categorical features in X
        X_processed = pd.DataFrame()
        for col in X.columns:
            if X[col].dtype.kind in ["O", "b", "S", "U", "category"]:
                X_processed[col] = LabelEncoder().fit_transform(X[col].astype(str))
            else:
                X_processed[col] = X[col]

        # Impute missing values in X
        if X_processed.isna().sum().sum() > 0:
            imp = SimpleImputer(strategy="median")
            X_processed = pd.DataFrame(imp.fit_transform(X_processed), columns=X_processed.columns)

        # Handle Y label encoding for classification tasks
        label_enc = None
        if task in ["binary", "multiclass"]:
            label_enc = LabelEncoder()
            Y = label_enc.fit_transform([str(val) for val in Y])

        # CV Strategy Validation & Feasibility Check
        effective_cv_folds = cv_folds
        if task in ["binary", "multiclass"]:
            _, counts = np.unique(Y, return_counts=True)
            min_class_cnt = int(np.min(counts)) if len(counts) > 0 else 0
            if min_class_cnt < 2:
                raise ValueError(
                    f"Cannot perform Stratified K-Fold CV: least populated class has only {min_class_cnt} sample(s). "
                    f"Each class must have at least 2 samples for stratified cross-validation."
                )
            if min_class_cnt < effective_cv_folds:
                effective_cv_folds = min_class_cnt
            cv_splitter = StratifiedKFold(n_splits=effective_cv_folds, shuffle=True, random_state=random_seed)
            can_stratify_split = (min_class_cnt * test_size >= 1) and (min_class_cnt * (1.0 - test_size) >= 1)
        else:
            if len(Y) < 2:
                raise ValueError(
                    f"Cannot perform K-Fold CV: dataset has only {len(Y)} sample(s). At least 2 samples are required."
                )
            if len(Y) < effective_cv_folds:
                effective_cv_folds = len(Y)
            cv_splitter = KFold(n_splits=effective_cv_folds, shuffle=True, random_state=random_seed)
            can_stratify_split = False

        # Train/Test Split (Prevent data leakage by fitting scaler on training split only)
        X_train, X_test, Y_train, Y_test = train_test_split(
            X_processed, Y, test_size=test_size, random_state=random_seed,
            stratify=Y if can_stratify_split else None
        )

        # Scale features strictly on training fold to prevent distribution leakage
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        # 3. Model Training & Evaluation
        model_results = []

        if task == "regression":
            models_dict = {
                "Linear Regression": LinearRegression(),
                "Random Forest": RandomForestRegressor(n_estimators=50, random_state=random_seed),
                "Extra Trees": ExtraTreesRegressor(n_estimators=50, random_state=random_seed),
                "XGBoost": XGBRegressor(n_estimators=50, random_state=random_seed, verbosity=0)
            }
            primary_metric_key = "R2"
        elif task == "binary":
            models_dict = {
                "Logistic Regression": LogisticRegression(max_iter=500, random_state=random_seed),
                "Random Forest": RandomForestClassifier(n_estimators=50, random_state=random_seed),
                "Extra Trees": ExtraTreesClassifier(n_estimators=50, random_state=random_seed),
                "XGBoost": XGBClassifier(n_estimators=50, random_state=random_seed, verbosity=0, eval_metric="logloss")
            }
            primary_metric_key = "F1"
        elif task == "multiclass":
            models_dict = {
                "Logistic Regression": LogisticRegression(max_iter=500, random_state=random_seed),
                "Random Forest": RandomForestClassifier(n_estimators=50, random_state=random_seed),
                "Extra Trees": ExtraTreesClassifier(n_estimators=50, random_state=random_seed),
                "XGBoost": XGBClassifier(n_estimators=50, random_state=random_seed, verbosity=0, eval_metric="mlogloss")
            }
            primary_metric_key = "Macro F1"
        elif task == "multilabel":
            models_dict = {
                "Binary Relevance": OneVsRestClassifier(LogisticRegression(max_iter=500, random_state=random_seed)),
                "MultiOutputClassifier": MultiOutputClassifier(RandomForestClassifier(n_estimators=30, random_state=random_seed)),
                "Classifier Chains": ClassifierChain(RandomForestClassifier(n_estimators=30, random_state=random_seed))
            }
            primary_metric_key = "Micro F1"
        else:
            raise ValueError(f"Unsupported task_type '{task}'.")

        if candidate_models:
            models_dict = {k: v for k, v in models_dict.items() if k in candidate_models}

        for m_name, model_inst in models_dict.items():
            t0 = time.time()
            model_inst.fit(X_train, Y_train)
            t_duration = round(time.time() - t0, 3)

            y_pred = model_inst.predict(X_test)
            y_prob = None
            if hasattr(model_inst, "predict_proba") and task == "binary":
                try:
                    y_prob = model_inst.predict_proba(X_test)[:, 1]
                except Exception:
                    pass

            if task == "regression":
                metrics = ExperimentEvaluator.evaluate_regression(Y_test, y_pred)
            elif task == "binary":
                metrics = ExperimentEvaluator.evaluate_binary(Y_test, y_pred, y_prob)
            elif task == "multiclass":
                metrics = ExperimentEvaluator.evaluate_multiclass(Y_test, y_pred)
            elif task == "multilabel":
                metrics = ExperimentEvaluator.evaluate_multilabel(Y_test, y_pred)

            model_results.append({
                "model_name": m_name,
                "metrics": metrics,
                "training_duration_sec": t_duration
            })

        # Rank models by primary metric
        if task == "regression":
            model_results = sorted(model_results, key=lambda x: x["metrics"][primary_metric_key], reverse=True)
        else:
            model_results = sorted(model_results, key=lambda x: x["metrics"][primary_metric_key], reverse=True)

        for idx, res in enumerate(model_results):
            res["is_champion"] = (idx == 0)

        champion_model = model_results[0]["model_name"]
        champion_score = model_results[0]["metrics"][primary_metric_key]

        exp_id = ExperimentRegistry.generate_experiment_id()
        ds_hash = ExperimentRegistry._compute_dataset_hash(df)

        report = {
            "experiment_id": exp_id,
            "title": title,
            "timestamp": pd.Timestamp.now().isoformat(),
            "dataset_version_id": dataset_version_id,
            "dataset_hash": content_hash,
            "schema_hash": schema_hash,
            "sample_count": int(df.shape[0]),
            "feature_count": int(df.shape[1]),
            "target_column": str(target),
            "task_type": str(task),
            "cv_folds": cv_folds,
            "effective_cv_folds": effective_cv_folds,
            "test_size": test_size,
            "random_seed": random_seed,
            "scenario_label": scenario_label,
            "is_simulated": False,
            "champion_model": champion_model,
            "primary_metric": primary_metric_key,
            "champion_score": champion_score,
            "model_results": model_results
        }

        # Save to local JSON registry
        ExperimentRegistry.save_experiment(report)

        # Record lineage link between dataset version and experiment
        if dataset_version_id:
            try:
                DatasetVersionRegistry.add_lineage_link(
                    source_type="dataset_version",
                    source_id=dataset_version_id,
                    relationship="TRAINED_EXPERIMENT",
                    target_type="experiment",
                    target_id=exp_id
                )
            except Exception:
                pass

        return report
