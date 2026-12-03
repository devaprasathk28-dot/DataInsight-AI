"""
Phase 19: Problem Intelligence Package.
Translates unstructured natural-language problem descriptions into
rigorous, machine-readable, schema-validated ML problem specifications.
"""

from src.ml.problem_intelligence.problem_schema import (
    MLParadigm,
    TaskType,
    TargetStatus,
    TargetType,
    DataModality,
    LabelRequirement,
    LabelAvailability,
    TemporalType,
    SpatialLevel,
    DeploymentContext,
    RiskContext,
    InterpretationStatus,
    EvidenceLevel,
    SUPPORTED_DOMAINS,
    SCIENTIFIC_LIMITATIONS,
    EvidenceSpan,
    FieldConfidence,
    InputConcept,
    EntityConcept,
    TemporalRequirement,
    SpatialRequirement,
    ConstraintItem,
    SuccessCriterion,
    ClarificationQuestion,
    RefinementStep,
    ProblemSpecification
)
from src.ml.problem_intelligence.domain_analyzer import DomainAnalyzer
from src.ml.problem_intelligence.paradigm_detector import ParadigmDetector
from src.ml.problem_intelligence.task_type_detector import TaskTypeDetector
from src.ml.problem_intelligence.concept_extractor import ConceptExtractor
from src.ml.problem_intelligence.temporal_spatial_analyzer import TemporalSpatialAnalyzer
from src.ml.problem_intelligence.constraint_risk_analyzer import ConstraintRiskAnalyzer
from src.ml.problem_intelligence.ambiguity_clarification_engine import AmbiguityClarificationEngine
from src.ml.problem_intelligence.problem_formulator import ProblemFormulator

__all__ = [
    "MLParadigm",
    "TaskType",
    "TargetStatus",
    "TargetType",
    "DataModality",
    "LabelRequirement",
    "LabelAvailability",
    "TemporalType",
    "SpatialLevel",
    "DeploymentContext",
    "RiskContext",
    "InterpretationStatus",
    "EvidenceLevel",
    "SUPPORTED_DOMAINS",
    "SCIENTIFIC_LIMITATIONS",
    "EvidenceSpan",
    "FieldConfidence",
    "InputConcept",
    "EntityConcept",
    "TemporalRequirement",
    "SpatialRequirement",
    "ConstraintItem",
    "SuccessCriterion",
    "ClarificationQuestion",
    "RefinementStep",
    "ProblemSpecification",
    "DomainAnalyzer",
    "ParadigmDetector",
    "TaskTypeDetector",
    "ConceptExtractor",
    "TemporalSpatialAnalyzer",
    "ConstraintRiskAnalyzer",
    "AmbiguityClarificationEngine",
    "ProblemFormulator"
]
