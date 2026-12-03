"""
Phase 16: Model Candidate Registry.
Maintains controlled ML candidate model definitions, hyperparameter defaults,
task compatibility, and model instantiation across all four paradigms.
"""

from typing import Dict, List, Any, Optional
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor,
    RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.multioutput import MultiOutputClassifier, ClassifierChain

from src.ml.benchmarking.benchmark_schema import (
    TASK_REGRESSION, TASK_BINARY, TASK_MULTICLASS, TASK_MULTILABEL
)


class ModelCandidateRegistry:
    """Central registry of supported ML candidate models for empirical benchmarking."""

    REGISTRY: Dict[str, Dict[str, Dict[str, Any]]] = {
        TASK_REGRESSION: {
            "Linear Regression": {
                "family": "Linear",
                "class": LinearRegression,
                "default_params": {},
                "supports_seed": False,
                "supports_proba": False,
                "supports_xai": True,
                "description": "Ordinary Least Squares linear regression baseline."
            },
            "Ridge": {
                "family": "Linear",
                "class": Ridge,
                "default_params": {"alpha": 1.0},
                "supports_seed": True,
                "supports_proba": False,
                "supports_xai": True,
                "description": "L2-regularized linear model addressing multicollinearity."
            },
            "Random Forest Regressor": {
                "family": "Tree Ensemble",
                "class": RandomForestRegressor,
                "default_params": {"n_estimators": 50, "max_depth": 10},
                "supports_seed": True,
                "supports_proba": False,
                "supports_xai": True,
                "description": "Non-linear bagging ensemble of decision trees."
            },
            "Gradient Boosting Regressor": {
                "family": "Boosting",
                "class": GradientBoostingRegressor,
                "default_params": {"n_estimators": 50, "max_depth": 4, "learning_rate": 0.1},
                "supports_seed": True,
                "supports_proba": False,
                "supports_xai": True,
                "description": "Sequential additive boosting ensemble optimizing pseudo-residuals."
            },
            "HistGradientBoostingRegressor": {
                "family": "Boosting",
                "class": HistGradientBoostingRegressor,
                "default_params": {"max_iter": 50, "max_depth": 6, "learning_rate": 0.1},
                "supports_seed": True,
                "supports_proba": False,
                "supports_xai": False,
                "description": "Histogram-based gradient boosting optimized for numeric efficiency."
            }
        },
        TASK_BINARY: {
            "Logistic Regression": {
                "family": "Linear",
                "class": LogisticRegression,
                "default_params": {"max_iter": 500},
                "supports_seed": True,
                "supports_proba": True,
                "supports_xai": True,
                "description": "Log-odds linear classifier with L2 penalty."
            },
            "Random Forest Classifier": {
                "family": "Tree Ensemble",
                "class": RandomForestClassifier,
                "default_params": {"n_estimators": 50, "max_depth": 10},
                "supports_seed": True,
                "supports_proba": True,
                "supports_xai": True,
                "description": "Bagging ensemble of decision tree classifiers."
            },
            "Gradient Boosting Classifier": {
                "family": "Boosting",
                "class": GradientBoostingClassifier,
                "default_params": {"n_estimators": 50, "max_depth": 4, "learning_rate": 0.1},
                "supports_seed": True,
                "supports_proba": True,
                "supports_xai": True,
                "description": "Sequential boosting ensemble optimizing log-loss."
            },
            "HistGradientBoostingClassifier": {
                "family": "Boosting",
                "class": HistGradientBoostingClassifier,
                "default_params": {"max_iter": 50, "max_depth": 6, "learning_rate": 0.1},
                "supports_seed": True,
                "supports_proba": True,
                "supports_xai": False,
                "description": "Binned gradient boosting classifier for tabular data."
            }
        },
        TASK_MULTICLASS: {
            "Logistic Regression": {
                "family": "Linear",
                "class": LogisticRegression,
                "default_params": {"max_iter": 500},
                "supports_seed": True,
                "supports_proba": True,
                "supports_xai": True,
                "description": "Multinomial or OvR logistic regression."
            },
            "Random Forest Classifier": {
                "family": "Tree Ensemble",
                "class": RandomForestClassifier,
                "default_params": {"n_estimators": 50, "max_depth": 10},
                "supports_seed": True,
                "supports_proba": True,
                "supports_xai": True,
                "description": "Multiclass bagging ensemble of decision trees."
            },
            "Gradient Boosting Classifier": {
                "family": "Boosting",
                "class": GradientBoostingClassifier,
                "default_params": {"n_estimators": 50, "max_depth": 4, "learning_rate": 0.1},
                "supports_seed": True,
                "supports_proba": True,
                "supports_xai": True,
                "description": "Multiclass gradient boosted decision trees."
            },
            "HistGradientBoostingClassifier": {
                "family": "Boosting",
                "class": HistGradientBoostingClassifier,
                "default_params": {"max_iter": 50, "max_depth": 6, "learning_rate": 0.1},
                "supports_seed": True,
                "supports_proba": True,
                "supports_xai": False,
                "description": "Histogram-binned multiclass gradient boosting."
            }
        },
        TASK_MULTILABEL: {
            "Binary Relevance": {
                "family": "Reduction",
                "class": OneVsRestClassifier,
                "base_class": LogisticRegression,
                "base_params": {"max_iter": 500},
                "default_params": {},
                "supports_seed": True,
                "supports_proba": True,
                "supports_xai": True,
                "description": "Decomposes multilabel task into independent binary logistic classifiers."
            },
            "MultiOutputClassifier": {
                "family": "Reduction",
                "class": MultiOutputClassifier,
                "base_class": RandomForestClassifier,
                "base_params": {"n_estimators": 30, "max_depth": 8},
                "default_params": {},
                "supports_seed": True,
                "supports_proba": True,
                "supports_xai": True,
                "description": "Fits one Random Forest classifier per target label."
            },
            "Classifier Chains": {
                "family": "Sequential Reduction",
                "class": ClassifierChain,
                "base_class": RandomForestClassifier,
                "base_params": {"n_estimators": 30, "max_depth": 8},
                "default_params": {},
                "supports_seed": True,
                "supports_proba": True,
                "supports_xai": True,
                "description": "Chains binary classifiers conditioning each on preceding labels."
            }
        }
    }

    @classmethod
    def get_supported_models(cls, task_type: str) -> List[str]:
        """Returns list of candidate model names compatible with the given task type."""
        task_dict = cls.REGISTRY.get(task_type, {})
        return list(task_dict.keys())

    @classmethod
    def get_model_metadata(cls, task_type: str, model_name: str) -> Optional[Dict[str, Any]]:
        """Returns metadata for a specific candidate model under a task."""
        return cls.REGISTRY.get(task_type, {}).get(model_name)

    @classmethod
    def get_model_metadata_serializable(cls, task_type: str, model_name: str) -> Optional[Dict[str, Any]]:
        """Returns JSON-safe metadata with python class objects converted to string names."""
        meta = cls.get_model_metadata(task_type, model_name)
        if not meta:
            return None
        clean = dict(meta)
        if "class" in clean and hasattr(clean["class"], "__name__"):
            clean["class"] = clean["class"].__name__
        if "base_class" in clean and hasattr(clean["base_class"], "__name__"):
            clean["base_class"] = clean["base_class"].__name__
        return clean

    @classmethod
    def instantiate_model(cls, task_type: str, model_name: str, random_seed: int = 42) -> Any:
        """
        Instantiates a candidate model instance with deterministic random seeds and defaults.
        Raises ValueError if model_name is not registered for task_type.
        """
        meta = cls.get_model_metadata(task_type, model_name)
        if not meta:
            raise ValueError(
                f"Model '{model_name}' is not registered for task type '{task_type}'. "
                f"Available models: {cls.get_supported_models(task_type)}"
            )

        model_cls = meta["class"]
        params = dict(meta.get("default_params", {}))

        # Multilabel composite models wrapping a base estimator
        if task_type == TASK_MULTILABEL:
            base_cls = meta["base_class"]
            base_params = dict(meta.get("base_params", {}))
            if meta.get("supports_seed", False):
                base_params["random_state"] = random_seed
            base_inst = base_cls(**base_params)

            if model_cls == ClassifierChain:
                return ClassifierChain(base_inst, order="random", random_state=random_seed)
            elif model_cls == OneVsRestClassifier:
                return OneVsRestClassifier(base_inst)
            elif model_cls == MultiOutputClassifier:
                return MultiOutputClassifier(base_inst)

        # Standard regression or single-target classification models
        if meta.get("supports_seed", False):
            params["random_state"] = random_seed

        return model_cls(**params)
