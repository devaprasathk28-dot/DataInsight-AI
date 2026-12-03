"""
Phase 26: Problem–Dataset–Algorithm Intelligence.
Provides evidence-based, constraint-aware compatibility analysis across
Problem Intelligence, Data Requirements, Dataset Verification, Problem-Dataset Matching,
Dataset Bundles, and the Algorithm Capability Registry.
"""

from src.ml.problem_dataset_algorithm.pda_enums import (
    PDACompatibilityStatus,
    PDARequirementType,
    ConflictSeverity,
    ConflictResolutionStatus,
    STATUS_PRECEDENCE_ORDER,
    resolve_aggregate_status,
)
from src.ml.problem_dataset_algorithm.pda_schemas import (
    ProblemDatasetAlgorithmAnalysisInput,
    ProblemDatasetAlgorithmRequirementEvaluation,
    PDAFeatureEvaluation,
    PDATargetEvaluation,
    PDACapabilityEvaluation,
    PDAConflictRecord,
    PDAUnresolvedQuestion,
    PDAAnalysisSnapshot,
    ProblemDatasetAlgorithmAnalysisRecord,
)
from src.ml.problem_dataset_algorithm.pda_engine import ProblemDatasetAlgorithmEngine
from src.ml.problem_dataset_algorithm.pda_store import ProblemDatasetAlgorithmStore
from src.ml.problem_dataset_algorithm.requirement_extractor import RequirementExtractor
from src.ml.problem_dataset_algorithm.dataset_adapter import DatasetAdapter
from src.ml.problem_dataset_algorithm.algorithm_adapter import AlgorithmAdapter
from src.ml.problem_dataset_algorithm.status_engine import StatusEngine
from src.ml.problem_dataset_algorithm.explanation_engine import ExplanationEngine

__all__ = [
    "PDACompatibilityStatus",
    "PDARequirementType",
    "ConflictSeverity",
    "ConflictResolutionStatus",
    "STATUS_PRECEDENCE_ORDER",
    "resolve_aggregate_status",
    "ProblemDatasetAlgorithmAnalysisInput",
    "ProblemDatasetAlgorithmRequirementEvaluation",
    "PDAFeatureEvaluation",
    "PDATargetEvaluation",
    "PDACapabilityEvaluation",
    "PDAConflictRecord",
    "PDAUnresolvedQuestion",
    "PDAAnalysisSnapshot",
    "ProblemDatasetAlgorithmAnalysisRecord",
    "ProblemDatasetAlgorithmEngine",
    "ProblemDatasetAlgorithmStore",
    "RequirementExtractor",
    "DatasetAdapter",
    "AlgorithmAdapter",
    "StatusEngine",
    "ExplanationEngine",
]
