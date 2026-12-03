"""
Phase 25: Algorithm Capability Registry - Core Models and Root Record.
Defines registry snapshots, version records, and the canonical AlgorithmCapabilityRecord (v1.0).
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, ConfigDict
from datetime import datetime, timezone

from src.ml.algorithm_registry.base_enums import (
    AlgorithmFamily,
    MLParadigm,
    CapabilityState,
    RegistryStatus,
    EvidenceStrength,
    SourceType,
)
from src.ml.algorithm_registry.capability_schema import (
    TaskCapability,
    DataModality,
    FeatureType,
    MissingValueBehavior,
    ScalingRequirement,
    NormalizationRequirement,
    ModalityCapabilities,
    FeatureTypeCapabilities,
    PreprocessingCharacteristics,
    OutputCharacteristics,
    MultiTargetCapabilities,
    ImbalanceCapabilities,
    InterpretabilityCharacteristics,
    ExplainabilityMethodsCompatibility,
    ComputationalCharacteristics,
    DeploymentCharacteristics,
    RobustnessCharacteristics,
)
from src.ml.algorithm_registry.requirement_schema import (
    RequirementCategory,
    AlgorithmRequirement,
    InputRequirements,
    TargetRequirements,
    SampleDimensionalityRequirements,
)
from src.ml.algorithm_registry.constraint_schema import (
    ConstraintSeverity,
    ConstraintCategory,
    AlgorithmConstraint,
    AlgorithmContraindication,
)
from src.ml.algorithm_registry.limitation_schema import AlgorithmLimitation
from src.ml.algorithm_registry.implementation_schema import AlgorithmImplementationRecord
from src.ml.algorithm_registry.evidence_schema import AlgorithmEvidence
from src.ml.algorithm_registry.provenance_schema import (
    AlgorithmProvenance,
    AlgorithmConflict,
)


class AlgorithmVersion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    record_version: str = Field(default="1.0.0", description="Semantic version of capability record")
    registry_version: str = Field(default="1.0.0", description="Semantic version of algorithm registry")
    updated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Timestamp of version update"
    )
    change_summary: str = Field(default="Initial registration", max_length=500)


class AlgorithmRegistrySnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")
    snapshot_id: str = Field(..., description="Unique snapshot identifier, e.g. SNAP-2026-001")
    registry_version: str = Field(default="1.0.0", description="Registry version of snapshot")
    algorithm_count: int = Field(..., ge=0, description="Total algorithms in snapshot")
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Snapshot creation timestamp"
    )
    algorithm_ids: List[str] = Field(default_factory=list, description="IDs of registered algorithms")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Snapshot metadata")


class AlgorithmCapabilityRecord(BaseModel):
    """
    Canonical, schema-versioned root record for an algorithm in DataInsight AI (Phase 25).
    Descriptive knowledge layer only. Contains NO ranking, scoring, or selection fields.
    """
    model_config = ConfigDict(extra="forbid")

    algorithm_id: str = Field(..., description="Stable unique algorithm ID, e.g. ALG-SKLEARN-RANDOM-FOREST")
    canonical_name: str = Field(..., max_length=150, description="Canonical algorithm name")
    display_name: str = Field(..., max_length=150, description="Human-friendly display name")
    aliases: List[str] = Field(default_factory=list, description="Alternative names / acronyms")
    record_version: str = Field(default="1.0.0", description="Record schema version")
    registry_version: str = Field(default="1.0.0", description="Registry snapshot version")

    families: List[AlgorithmFamily] = Field(default_factory=list, description="Algorithm family taxonomy")
    subfamily: Optional[str] = Field(default=None, max_length=100)

    paradigms: List[MLParadigm] = Field(default_factory=list, description="Supported learning paradigms")
    supported_tasks: List[TaskCapability] = Field(default_factory=list, description="Supported ML task types")

    modality_capabilities: ModalityCapabilities = Field(default_factory=ModalityCapabilities)
    feature_capabilities: FeatureTypeCapabilities = Field(default_factory=FeatureTypeCapabilities)
    preprocessing: PreprocessingCharacteristics = Field(default_factory=PreprocessingCharacteristics)

    input_requirements: InputRequirements = Field(default_factory=InputRequirements)
    target_requirements: TargetRequirements = Field(default_factory=TargetRequirements)
    sample_dimensionality: SampleDimensionalityRequirements = Field(default_factory=SampleDimensionalityRequirements)

    output_characteristics: OutputCharacteristics = Field(default_factory=OutputCharacteristics)
    multi_target_capabilities: MultiTargetCapabilities = Field(default_factory=MultiTargetCapabilities)
    imbalance_capabilities: ImbalanceCapabilities = Field(default_factory=ImbalanceCapabilities)

    interpretability: InterpretabilityCharacteristics = Field(default_factory=InterpretabilityCharacteristics)
    explainability_compatibility: ExplainabilityMethodsCompatibility = Field(
        default_factory=ExplainabilityMethodsCompatibility
    )

    computational: ComputationalCharacteristics = Field(default_factory=ComputationalCharacteristics)
    deployment: DeploymentCharacteristics = Field(default_factory=DeploymentCharacteristics)
    robustness: RobustnessCharacteristics = Field(default_factory=RobustnessCharacteristics)

    requirements: List[AlgorithmRequirement] = Field(default_factory=list)
    constraints: List[AlgorithmConstraint] = Field(default_factory=list)
    contraindications: List[AlgorithmContraindication] = Field(default_factory=list)
    limitations: List[AlgorithmLimitation] = Field(default_factory=list)

    implementations: List[AlgorithmImplementationRecord] = Field(default_factory=list)
    evidence: List[AlgorithmEvidence] = Field(default_factory=list)
    provenance: List[AlgorithmProvenance] = Field(default_factory=list)
    conflicts: List[AlgorithmConflict] = Field(default_factory=list)

    registry_status: RegistryStatus = Field(default=RegistryStatus.ACTIVE)
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Registration timestamp"
    )
    updated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Last update timestamp"
    )
