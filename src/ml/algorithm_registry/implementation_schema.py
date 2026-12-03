"""
Phase 25: Algorithm Implementation Schema.
Separates abstract algorithmic concepts from specific concrete library implementations.
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, ConfigDict
from src.ml.algorithm_registry.base_enums import RegistryStatus


class AlgorithmImplementationRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    implementation_id: str = Field(..., description="Unique implementation ID, e.g. IMPL-SKLEARN-RF")
    algorithm_id: str = Field(..., description="Parent canonical algorithm ID, e.g. ALG-SKLEARN-RANDOM-FOREST")
    provider: str = Field(default="scikit-learn", max_length=100)
    library: str = Field(default="sklearn.ensemble", max_length=100)
    library_version: str = Field(default="1.4.0", max_length=50)
    implementation_name: str = Field(..., max_length=150)
    documentation_url: Optional[str] = Field(default=None, max_length=500)
    capability_overrides: Dict[str, Any] = Field(default_factory=dict, description="Overrides specific to this library implementation")
    supported_parameters: List[str] = Field(default_factory=list, description="Supported hyperparameter names")
    hardware_acceleration: List[str] = Field(default_factory=lambda: ["CPU"])
    evidence_ids: List[str] = Field(default_factory=list)
    status: RegistryStatus = Field(default=RegistryStatus.ACTIVE)
