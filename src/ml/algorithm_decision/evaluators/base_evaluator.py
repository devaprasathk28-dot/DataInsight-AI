"""
Phase 27: Base Suitability Evaluator.
Defines common interface and shared helper logic for evaluating algorithms against explicit criteria.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
from src.ml.algorithm_decision.decision_enums import (
    CriterionAlignmentState,
    CriterionDirection,
    CriterionPriority,
)
from src.ml.algorithm_decision.decision_schemas import (
    DecisionCriterion,
    SuitabilityEvaluation,
)
from src.ml.problem_dataset_algorithm.pda_schemas import ProblemDatasetAlgorithmAnalysisRecord
from src.ml.problem_dataset_algorithm.pda_enums import PDACompatibilityStatus


def get_pda_algo_id(pda_analysis: ProblemDatasetAlgorithmAnalysisRecord) -> str:
    """Extracts algorithm ID robustly from PDA analysis record."""
    if hasattr(pda_analysis, "algorithm_id") and pda_analysis.algorithm_id:
        return pda_analysis.algorithm_id
    if hasattr(pda_analysis, "input_contract") and pda_analysis.input_contract:
        return getattr(pda_analysis.input_contract, "algorithm_id", "")
    return ""


def get_pda_status(pda_analysis: ProblemDatasetAlgorithmAnalysisRecord) -> PDACompatibilityStatus:
    """Extracts aggregate compatibility status robustly from PDA analysis record."""
    if hasattr(pda_analysis, "overall_status") and pda_analysis.overall_status:
        return pda_analysis.overall_status
    if hasattr(pda_analysis, "compatibility_status") and pda_analysis.compatibility_status:
        return pda_analysis.compatibility_status
    return PDACompatibilityStatus.UNKNOWN


def get_pda_evidence_ids(pda_analysis: ProblemDatasetAlgorithmAnalysisRecord) -> List[str]:
    """Extracts all evidence IDs robustly from PDA analysis record."""
    if hasattr(pda_analysis, "all_evidence_ids") and pda_analysis.all_evidence_ids:
        return list(pda_analysis.all_evidence_ids)
    if hasattr(pda_analysis, "evidence_ids") and pda_analysis.evidence_ids:
        return list(pda_analysis.evidence_ids)
    return []


def get_pda_provenance_ids(pda_analysis: ProblemDatasetAlgorithmAnalysisRecord) -> List[str]:
    """Extracts all provenance IDs robustly from PDA analysis record."""
    if hasattr(pda_analysis, "all_provenance_ids") and pda_analysis.all_provenance_ids:
        return list(pda_analysis.all_provenance_ids)
    if hasattr(pda_analysis, "provenance_ids") and pda_analysis.provenance_ids:
        return list(pda_analysis.provenance_ids)
    return []


class BaseSuitabilityEvaluator(ABC):
    """Abstract base class for modular criterion evaluators."""

    @abstractmethod
    def evaluate(
        self,
        criterion: DecisionCriterion,
        pda_analysis: ProblemDatasetAlgorithmAnalysisRecord,
        algorithm_record: Optional[Dict[str, Any]],
        evaluation_id: str,
        decision_id: str,
    ) -> SuitabilityEvaluation:
        """
        Executes deterministic evaluation of an algorithm against a criterion.
        """
        pass
