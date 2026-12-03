"""
Phase 20: Data Requirement Intelligence Engine.
Top-level exports for canonical schema models, analyzers, and formulation engines.
"""

from src.ml.data_requirements.requirement_schema import (
    RequirementReadiness,
    Requiredness,
    RequirementPriority,
    ExpectedRole,
    SemanticType,
    TargetCardinality,
    SampleSizeBasis,
    SeverityLevel,
    ConflictResolutionStatus,
    RequirementEvidence,
    EntityRequirement,
    FeatureRequirement,
    TargetRequirement,
    RLRequirement,
    LabelRequirementSpec,
    TemporalRequirementSpec,
    SpatialRequirementSpec,
    ModalityRequirementSpec,
    GranularityRequirementSpec,
    SampleSizeGuidance,
    QualityRequirementItem,
    DataQualityRequirements,
    DataFreshnessRequirement,
    ProvenanceRequirement,
    LicenseRequirement,
    CompatibilityRequirement,
    AcquisitionConstraints,
    DiscoveryConstraints,
    RequirementConflict,
    RefinementAuditStep,
    DatasetRequirementSpecification
)
from src.ml.data_requirements.task_requirement_extractor import TaskRequirementExtractor
from src.ml.data_requirements.entity_requirement_extractor import EntityRequirementExtractor
from src.ml.data_requirements.feature_requirement_extractor import FeatureRequirementExtractor
from src.ml.data_requirements.target_requirement_extractor import TargetRequirementExtractor
from src.ml.data_requirements.label_requirement_extractor import LabelRequirementExtractor
from src.ml.data_requirements.temporal_requirement_mapper import TemporalRequirementMapper
from src.ml.data_requirements.spatial_requirement_extractor import SpatialRequirementExtractor
from src.ml.data_requirements.modality_requirement_mapper import ModalityRequirementMapper
from src.ml.data_requirements.granularity_analyzer import GranularityAnalyzer
from src.ml.data_requirements.sample_size_analyzer import SampleSizeAnalyzer
from src.ml.data_requirements.quality_requirement_analyzer import QualityRequirementAnalyzer
from src.ml.data_requirements.freshness_analyzer import FreshnessAnalyzer
from src.ml.data_requirements.provenance_analyzer import GovernanceAnalyzer
from src.ml.data_requirements.compatibility_analyzer import CompatibilityAnalyzer
from src.ml.data_requirements.conflict_detector import ConflictDetector
from src.ml.data_requirements.readiness_analyzer import ReadinessAnalyzer
from src.ml.data_requirements.requirement_formulator import RequirementFormulator

__all__ = [
    "RequirementReadiness",
    "Requiredness",
    "RequirementPriority",
    "ExpectedRole",
    "SemanticType",
    "TargetCardinality",
    "SampleSizeBasis",
    "SeverityLevel",
    "ConflictResolutionStatus",
    "RequirementEvidence",
    "EntityRequirement",
    "FeatureRequirement",
    "TargetRequirement",
    "RLRequirement",
    "LabelRequirementSpec",
    "TemporalRequirementSpec",
    "SpatialRequirementSpec",
    "ModalityRequirementSpec",
    "GranularityRequirementSpec",
    "SampleSizeGuidance",
    "QualityRequirementItem",
    "DataQualityRequirements",
    "DataFreshnessRequirement",
    "ProvenanceRequirement",
    "LicenseRequirement",
    "CompatibilityRequirement",
    "AcquisitionConstraints",
    "DiscoveryConstraints",
    "RequirementConflict",
    "RefinementAuditStep",
    "DatasetRequirementSpecification",
    "TaskRequirementExtractor",
    "EntityRequirementExtractor",
    "FeatureRequirementExtractor",
    "TargetRequirementExtractor",
    "LabelRequirementExtractor",
    "TemporalRequirementMapper",
    "SpatialRequirementExtractor",
    "ModalityRequirementMapper",
    "GranularityAnalyzer",
    "SampleSizeAnalyzer",
    "QualityRequirementAnalyzer",
    "FreshnessAnalyzer",
    "GovernanceAnalyzer",
    "CompatibilityAnalyzer",
    "ConflictDetector",
    "ReadinessAnalyzer",
    "RequirementFormulator"
]
