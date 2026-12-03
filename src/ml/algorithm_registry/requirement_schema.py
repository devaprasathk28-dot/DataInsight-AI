"""
Phase 25: Algorithm Requirement Schema.
Defines input, target, feature, sample, and dimensionality requirements for registered algorithms.
"""

from enum import Enum
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, ConfigDict


class RequirementCategory(str, Enum):
    DATA_TYPE = "DATA_TYPE"
    TARGET = "TARGET"
    SAMPLE_SIZE = "SAMPLE_SIZE"
    DIMENSIONALITY = "DIMENSIONALITY"
    PREPROCESSING = "PREPROCESSING"
    HARDWARE = "HARDWARE"
    SOFTWARE_DEPENDENCY = "SOFTWARE_DEPENDENCY"
    LICENSE = "LICENSE"
    TEMPORAL = "TEMPORAL"
    SPATIAL = "SPATIAL"
    HYPERPARAMETER = "HYPERPARAMETER"


class AlgorithmRequirement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requirement_id: str = Field(..., description="Unique requirement ID, e.g. REQ-NUMERICAL-INPUT")
    category: RequirementCategory = Field(..., description="Category of requirement")
    name: str = Field(..., max_length=100, description="Short name of requirement")
    description: str = Field(..., max_length=1000, description="Detailed requirement specification")
    is_mandatory: bool = Field(default=True, description="Whether requirement is strict prerequisite")
    validation_rule: Optional[str] = Field(default=None, max_length=500, description="Formal validation expression")
    evidence_ids: List[str] = Field(default_factory=list, description="Associated evidence IDs")


class InputRequirements(BaseModel):
    model_config = ConfigDict(extra="forbid")
    supported_data_modalities: List[str] = Field(default_factory=lambda: ["TABULAR"])
    accepts_dense_matrix: bool = Field(default=True)
    accepts_sparse_matrix: bool = Field(default=False)
    accepts_dataframes: bool = Field(default=True)
    min_feature_count: int = Field(default=1, ge=1)
    max_feature_count: Optional[int] = Field(default=None, ge=1)
    notes: Optional[str] = Field(default=None, max_length=1000)


class TargetRequirements(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requires_target: bool = Field(default=True)
    target_type: str = Field(default="CATEGORICAL", max_length=100)
    min_classes: Optional[int] = Field(default=2, ge=1)
    max_classes: Optional[int] = Field(default=None, ge=1)
    supports_continuous_target: bool = Field(default=False)
    supports_multilabel_target: bool = Field(default=False)
    supports_multivariate_target: bool = Field(default=False)
    notes: Optional[str] = Field(default=None, max_length=1000)


class SampleDimensionalityRequirements(BaseModel):
    model_config = ConfigDict(extra="forbid")
    min_samples_theoretical: int = Field(default=2, ge=1)
    sample_scaling_behavior: str = Field(default="LINEAR_TO_QUADRATIC", max_length=100)
    dimension_scaling_behavior: str = Field(default="SENSITIVE_TO_HIGH_DIMS", max_length=100)
    high_dimension_low_sample_risk: bool = Field(default=True)
    notes: Optional[str] = Field(default=None, max_length=1000)
