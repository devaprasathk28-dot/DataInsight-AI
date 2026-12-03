"""
Phase 25: Algorithm Capability Schema.
Defines granular capability dimensions including tasks, modalities, feature types,
probabilistic output, calibration, computational behavior, interpretability, and explainability.
"""

from enum import Enum
from typing import List, Optional, Dict, Any, Union
from pydantic import BaseModel, Field, ConfigDict
from src.ml.algorithm_registry.base_enums import CapabilityState


class TaskCapability(str, Enum):
    # Supervised
    BINARY_CLASSIFICATION = "BINARY_CLASSIFICATION"
    MULTICLASS_CLASSIFICATION = "MULTICLASS_CLASSIFICATION"
    MULTILABEL_CLASSIFICATION = "MULTILABEL_CLASSIFICATION"
    REGRESSION = "REGRESSION"
    MULTIOUTPUT_CLASSIFICATION = "MULTIOUTPUT_CLASSIFICATION"
    MULTIOUTPUT_REGRESSION = "MULTIOUTPUT_REGRESSION"
    ORDINAL_CLASSIFICATION = "ORDINAL_CLASSIFICATION"
    RANKING = "RANKING"
    SURVIVAL_ANALYSIS = "SURVIVAL_ANALYSIS"
    FORECASTING = "FORECASTING"
    SEQUENCE_PREDICTION = "SEQUENCE_PREDICTION"
    # Unsupervised
    CLUSTERING = "CLUSTERING"
    DIMENSIONALITY_REDUCTION = "DIMENSIONALITY_REDUCTION"
    ANOMALY_DETECTION = "ANOMALY_DETECTION"
    DENSITY_ESTIMATION = "DENSITY_ESTIMATION"
    ASSOCIATION_RULE_MINING = "ASSOCIATION_RULE_MINING"
    REPRESENTATION_LEARNING = "REPRESENTATION_LEARNING"
    # Reinforcement
    VALUE_ESTIMATION = "VALUE_ESTIMATION"
    POLICY_LEARNING = "POLICY_LEARNING"
    CONTROL = "CONTROL"
    OFFLINE_RL = "OFFLINE_RL"
    ONLINE_RL = "ONLINE_RL"


class DataModality(str, Enum):
    TABULAR = "TABULAR"
    TEXT = "TEXT"
    IMAGE = "IMAGE"
    AUDIO = "AUDIO"
    VIDEO = "VIDEO"
    TIME_SERIES = "TIME_SERIES"
    SEQUENCE = "SEQUENCE"
    GRAPH = "GRAPH"
    SPATIAL = "SPATIAL"
    MULTIMODAL = "MULTIMODAL"
    VECTOR = "VECTOR"
    UNKNOWN = "UNKNOWN"


class FeatureType(str, Enum):
    NUMERICAL = "NUMERICAL"
    CATEGORICAL = "CATEGORICAL"
    ORDINAL = "ORDINAL"
    BOOLEAN = "BOOLEAN"
    DATETIME = "DATETIME"
    TEXT = "TEXT"
    EMBEDDING = "EMBEDDING"
    COUNT = "COUNT"
    PROPORTION = "PROPORTION"
    SPATIAL = "SPATIAL"
    SEQUENCE = "SEQUENCE"
    UNKNOWN = "UNKNOWN"


class MissingValueBehavior(str, Enum):
    NATIVE_SUPPORT = "NATIVE_SUPPORT"
    REQUIRES_IMPUTATION = "REQUIRES_IMPUTATION"
    REQUIRES_REMOVAL = "REQUIRES_REMOVAL"
    IMPLEMENTATION_DEPENDENT = "IMPLEMENTATION_DEPENDENT"
    UNKNOWN = "UNKNOWN"


class ScalingRequirement(str, Enum):
    REQUIRED = "REQUIRED"
    MANDATORY = "REQUIRED"
    RECOMMENDED = "RECOMMENDED"
    NOT_REQUIRED = "NOT_REQUIRED"
    CONTEXT_DEPENDENT = "CONTEXT_DEPENDENT"
    UNKNOWN = "UNKNOWN"


class NormalizationRequirement(str, Enum):
    REQUIRED = "REQUIRED"
    RECOMMENDED = "RECOMMENDED"
    NOT_REQUIRED = "NOT_REQUIRED"
    CONTEXT_DEPENDENT = "CONTEXT_DEPENDENT"
    UNKNOWN = "UNKNOWN"


class ModalityCapabilities(BaseModel):
    model_config = ConfigDict(extra="forbid")
    native_modalities: List[DataModality] = Field(default_factory=list)
    derived_modalities: List[DataModality] = Field(default_factory=list)
    unsupported_modalities: List[DataModality] = Field(default_factory=list)
    notes: Optional[str] = Field(default=None, max_length=1000)


class FeatureTypeCapabilities(BaseModel):
    model_config = ConfigDict(extra="forbid")
    numerical_support: CapabilityState = Field(default=CapabilityState.SUPPORTED)
    categorical_support: CapabilityState = Field(default=CapabilityState.CONDITIONAL)
    categorical_requires_encoding: bool = Field(default=True)
    supported_encodings: List[str] = Field(default_factory=lambda: ["ONE_HOT", "ORDINAL", "TARGET"])
    ordinal_support: CapabilityState = Field(default=CapabilityState.SUPPORTED)
    boolean_support: CapabilityState = Field(default=CapabilityState.SUPPORTED)
    datetime_support: CapabilityState = Field(default=CapabilityState.CONDITIONAL)
    datetime_requires_feature_engineering: bool = Field(default=True)
    text_support: CapabilityState = Field(default=CapabilityState.CONDITIONAL)
    text_requires_vectorization: bool = Field(default=True)
    embedding_support: CapabilityState = Field(default=CapabilityState.SUPPORTED)
    sparse_feature_support: CapabilityState = Field(default=CapabilityState.UNKNOWN)
    high_dimensional_support: CapabilityState = Field(default=CapabilityState.UNKNOWN)
    temporal_native_support: CapabilityState = Field(default=CapabilityState.NOT_SUPPORTED)
    mixed_feature_support: CapabilityState = Field(default=CapabilityState.SUPPORTED)
    notes: Optional[str] = Field(default=None, max_length=1000)


class PreprocessingCharacteristics(BaseModel):
    model_config = ConfigDict(extra="forbid")
    missing_value_behavior: MissingValueBehavior = Field(default=MissingValueBehavior.REQUIRES_IMPUTATION)
    missing_value_notes: Optional[str] = Field(default=None, max_length=1000)
    scaling_requirement: ScalingRequirement = Field(default=ScalingRequirement.NOT_REQUIRED)
    normalization_requirement: NormalizationRequirement = Field(default=NormalizationRequirement.NOT_REQUIRED)
    scaling_notes: Optional[str] = Field(default=None, max_length=1000)


class OutputCharacteristics(BaseModel):
    model_config = ConfigDict(extra="forbid")
    probability_support: CapabilityState = Field(default=CapabilityState.SUPPORTED)
    decision_function_support: CapabilityState = Field(default=CapabilityState.UNKNOWN)
    confidence_estimation: CapabilityState = Field(default=CapabilityState.UNKNOWN)
    uncertainty_estimation: CapabilityState = Field(default=CapabilityState.UNKNOWN)
    uncertainty_estimation_native: bool = Field(default=False)
    uncertainty_estimation_notes: Optional[str] = Field(default=None, max_length=1000)
    calibrated_probability_native: bool = Field(default=False)
    calibration_required_for_reliable_probability: bool = Field(default=True)
    calibration_methods_compatible: List[str] = Field(
        default_factory=lambda: ["PLATT_SCALING", "ISOTONIC_REGRESSION", "TEMPERATURE_SCALING"]
    )
    calibration_notes: Optional[str] = Field(default=None, max_length=1000)


class MultiTargetCapabilities(BaseModel):
    model_config = ConfigDict(extra="forbid")
    binary_classification: CapabilityState = Field(default=CapabilityState.SUPPORTED)
    multiclass_classification: CapabilityState = Field(default=CapabilityState.SUPPORTED)
    multilabel_classification: CapabilityState = Field(default=CapabilityState.NOT_SUPPORTED)
    multioutput_classification: CapabilityState = Field(default=CapabilityState.NOT_SUPPORTED)
    regression: CapabilityState = Field(default=CapabilityState.NOT_SUPPORTED)
    multioutput_regression: CapabilityState = Field(default=CapabilityState.NOT_SUPPORTED)
    multiclass_strategy: Optional[str] = Field(default=None, max_length=200)


class ImbalanceCapabilities(BaseModel):
    model_config = ConfigDict(extra="forbid")
    class_weight_support: CapabilityState = Field(default=CapabilityState.UNKNOWN)
    sample_weight_support: CapabilityState = Field(default=CapabilityState.UNKNOWN)
    cost_sensitive_learning: CapabilityState = Field(default=CapabilityState.UNKNOWN)
    focal_loss_support: CapabilityState = Field(default=CapabilityState.UNKNOWN)
    notes: Optional[str] = Field(default=None, max_length=1000)


class InterpretabilityCharacteristics(BaseModel):
    model_config = ConfigDict(extra="forbid")
    inherently_interpretable: bool = Field(default=False)
    global_explanation_support: Union[CapabilityState, bool] = Field(default=CapabilityState.SUPPORTED)
    local_explanation_support: Union[CapabilityState, bool] = Field(default=CapabilityState.SUPPORTED)
    feature_importance_support: Union[CapabilityState, bool] = Field(default=CapabilityState.SUPPORTED)
    feature_importance_type: Optional[str] = Field(default=None, max_length=200)
    coefficient_based_explanation: bool = Field(default=False)
    tree_based_explanation: bool = Field(default=False)
    surrogate_explanation_compatibility: Union[CapabilityState, bool] = Field(default=CapabilityState.SUPPORTED)
    causality_disclaimer: str = Field(
        default="Explanation indicates statistical contribution or feature association, not causal mechanism."
    )


class ExplainabilityMethodsCompatibility(BaseModel):
    model_config = ConfigDict(extra="forbid")
    shap_compatibility: CapabilityState = Field(default=CapabilityState.SUPPORTED)
    lime_compatibility: CapabilityState = Field(default=CapabilityState.SUPPORTED)
    permutation_importance: CapabilityState = Field(default=CapabilityState.SUPPORTED)
    partial_dependence: CapabilityState = Field(default=CapabilityState.SUPPORTED)
    ice_curves: CapabilityState = Field(default=CapabilityState.SUPPORTED)
    tree_explainer: CapabilityState = Field(default=CapabilityState.UNKNOWN)
    linear_explainer: CapabilityState = Field(default=CapabilityState.UNKNOWN)
    kernel_explainer: CapabilityState = Field(default=CapabilityState.UNKNOWN)
    deep_explainer: CapabilityState = Field(default=CapabilityState.UNKNOWN)


class ComputationalCharacteristics(BaseModel):
    model_config = ConfigDict(extra="forbid")
    training_time_complexity: str = Field(default="UNKNOWN", max_length=100)
    inference_time_complexity: str = Field(default="UNKNOWN", max_length=100)
    memory_scaling: str = Field(default="UNKNOWN", max_length=100)
    parallelizable: CapabilityState = Field(default=CapabilityState.UNKNOWN)
    cpu_support: CapabilityState = Field(default=CapabilityState.SUPPORTED)
    gpu_support: CapabilityState = Field(default=CapabilityState.UNKNOWN)
    distributed_training: CapabilityState = Field(default=CapabilityState.UNKNOWN)
    incremental_training: CapabilityState = Field(default=CapabilityState.UNKNOWN)
    online_learning: CapabilityState = Field(default=CapabilityState.UNKNOWN)
    streaming_compatibility: CapabilityState = Field(default=CapabilityState.UNKNOWN)
    batch_training: CapabilityState = Field(default=CapabilityState.SUPPORTED)


class DeploymentCharacteristics(BaseModel):
    model_config = ConfigDict(extra="forbid")
    serialization_formats: List[str] = Field(default_factory=lambda: ["PICKLE", "JOBLIB", "ONNX"])
    deterministic_inference: bool = Field(default=True)
    batch_inference: CapabilityState = Field(default=CapabilityState.SUPPORTED)
    real_time_inference: CapabilityState = Field(default=CapabilityState.SUPPORTED)
    edge_device_compatible: CapabilityState = Field(default=CapabilityState.UNKNOWN)
    runtime_dependency_complexity: str = Field(default="LOW", max_length=50)


class RobustnessCharacteristics(BaseModel):
    model_config = ConfigDict(extra="forbid")
    outlier_sensitivity: str = Field(default="UNKNOWN", max_length=100)
    noise_sensitivity: str = Field(default="UNKNOWN", max_length=100)
    missing_value_sensitivity: str = Field(default="UNKNOWN", max_length=100)
    feature_scale_sensitivity: str = Field(default="UNKNOWN", max_length=100)
    high_dimension_sensitivity: str = Field(default="UNKNOWN", max_length=100)
    class_imbalance_sensitivity: str = Field(default="UNKNOWN", max_length=100)
    distribution_shift_sensitivity: str = Field(default="UNKNOWN", max_length=100)
    evidence_notes: Optional[str] = Field(default=None, max_length=1000)
