"""
Phase 27: Generic / Custom Suitability Evaluator.
Handles custom user-defined criteria and general attribute matching.
"""

from typing import Dict, Any, Optional
from src.ml.algorithm_decision.evaluators.base_evaluator import (
    BaseSuitabilityEvaluator,
    get_pda_algo_id,
    get_pda_status,
    get_pda_evidence_ids,
    get_pda_provenance_ids,
)
from src.ml.algorithm_decision.decision_enums import (
    CriterionAlignmentState,
    CriterionDirection,
)
from src.ml.algorithm_decision.decision_schemas import (
    DecisionCriterion,
    SuitabilityEvaluation,
)
from src.ml.problem_dataset_algorithm.pda_schemas import ProblemDatasetAlgorithmAnalysisRecord


class GenericSuitabilityEvaluator(BaseSuitabilityEvaluator):
    """Evaluates generic or custom user criteria against algorithm metadata dictionary."""

    def evaluate(
        self,
        criterion: DecisionCriterion,
        pda_analysis: ProblemDatasetAlgorithmAnalysisRecord,
        algorithm_record: Optional[Dict[str, Any]],
        evaluation_id: str,
        decision_id: str,
    ) -> SuitabilityEvaluation:
        crit_name = criterion.name.lower()
        algo_id = get_pda_algo_id(pda_analysis)
        compat_state = get_pda_status(pda_analysis)
        evidence_ids = get_pda_evidence_ids(pda_analysis)
        provenance_ids = get_pda_provenance_ids(pda_analysis)
        limitations = []
        unresolved = []

        # Look up directly in algorithm_record keys
        observed_val = None
        if algorithm_record:
            observed_val = algorithm_record.get(crit_name) or algorithm_record.get(criterion.name)

        if observed_val is None or str(observed_val).upper() in ["UNKNOWN", "NONE"]:
            alignment = CriterionAlignmentState.UNKNOWN
            observed = "UNKNOWN"
            explanation = f"Algorithm {algo_id} has undocumented status for custom criterion '{criterion.name}'."
            unresolved.append(f"Custom criterion '{criterion.name}' has unverified evidence.")
        else:
            observed = str(observed_val)
            target = str(criterion.target_value) if criterion.target_value else None
            
            if target and target.lower() == observed.lower():
                alignment = CriterionAlignmentState.SATISFIED
                explanation = f"Algorithm {algo_id} matches required target value '{target}'."
            elif observed.upper() in ["TRUE", "YES", "SUPPORTED", "SATISFIED"]:
                alignment = CriterionAlignmentState.SATISFIED
                explanation = f"Algorithm {algo_id} documents support for '{criterion.name}'."
            elif observed.upper() in ["FALSE", "NO", "UNSUPPORTED", "NOT_SATISFIED"]:
                alignment = CriterionAlignmentState.NOT_SATISFIED
                explanation = f"Algorithm {algo_id} does not support '{criterion.name}'."
                limitations.append(f"Criterion '{criterion.name}' is unsupported.")
            else:
                alignment = CriterionAlignmentState.PARTIALLY_SATISFIED
                explanation = f"Algorithm {algo_id} documents partial support ({observed}) for '{criterion.name}'."

        return SuitabilityEvaluation(
            evaluation_id=evaluation_id,
            decision_id=decision_id,
            analysis_id=pda_analysis.analysis_id,
            algorithm_id=algo_id,
            criterion_id=criterion.criterion_id,
            compatibility_state=compat_state,
            criterion_alignment=alignment,
            hard_constraint=criterion.hard_constraint,
            priority=criterion.priority,
            observed_value=observed,
            required_value=criterion.target_value or criterion.direction.value,
            evidence_ids=evidence_ids,
            provenance_ids=provenance_ids,
            explanation=explanation,
            limitations=limitations,
            unresolved_questions=unresolved,
        )
