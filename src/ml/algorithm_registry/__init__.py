"""
Phase 25: Algorithm Capability Registry Package.
"""

from src.ml.algorithm_registry.registry_schema import (
    AlgorithmCapabilityRecord,
    AlgorithmFamily,
    MLParadigm,
    CapabilityState,
    RegistryStatus,
    AlgorithmVersion,
    AlgorithmRegistrySnapshot,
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
from src.ml.algorithm_registry.evidence_schema import (
    EvidenceStrength,
    SourceType,
    AlgorithmEvidence,
)
from src.ml.algorithm_registry.provenance_schema import (
    AlgorithmProvenance,
    AlgorithmConflict,
)
from src.ml.algorithm_registry.registry_store import AlgorithmRegistryStore
from src.ml.algorithm_registry.registry_engine import AlgorithmRegistryEngine
from src.ml.algorithm_registry.registry_service import AlgorithmRegistryService
from src.ml.algorithm_registry.seed_registry import get_curated_seed_algorithms

__all__ = [
    "AlgorithmCapabilityRecord",
    "AlgorithmFamily",
    "MLParadigm",
    "CapabilityState",
    "RegistryStatus",
    "AlgorithmVersion",
    "AlgorithmRegistrySnapshot",
    "TaskCapability",
    "DataModality",
    "FeatureType",
    "MissingValueBehavior",
    "ScalingRequirement",
    "NormalizationRequirement",
    "ModalityCapabilities",
    "FeatureTypeCapabilities",
    "PreprocessingCharacteristics",
    "OutputCharacteristics",
    "MultiTargetCapabilities",
    "ImbalanceCapabilities",
    "InterpretabilityCharacteristics",
    "ExplainabilityMethodsCompatibility",
    "ComputationalCharacteristics",
    "DeploymentCharacteristics",
    "RobustnessCharacteristics",
    "RequirementCategory",
    "AlgorithmRequirement",
    "InputRequirements",
    "TargetRequirements",
    "SampleDimensionalityRequirements",
    "ConstraintSeverity",
    "ConstraintCategory",
    "AlgorithmConstraint",
    "AlgorithmContraindication",
    "AlgorithmLimitation",
    "AlgorithmImplementationRecord",
    "EvidenceStrength",
    "SourceType",
    "AlgorithmEvidence",
    "AlgorithmProvenance",
    "AlgorithmConflict",
    "AlgorithmRegistryStore",
    "AlgorithmRegistryEngine",
    "AlgorithmRegistryService",
    "get_curated_seed_algorithms",
]
