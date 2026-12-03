"""
Phase 27: Interpretability & Explainability Suitability Evaluator.
Evaluates documented intrinsic interpretability and post-hoc explainability support.
Strict separation between intrinsic interpretability and SHAP/post-hoc availability.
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
    InterpretabilitySupportLevel,
)
from src.ml.algorithm_decision.decision_schemas import (
    DecisionCriterion,
    SuitabilityEvaluation,
)
from src.ml.problem_dataset_algorithm.pda_schemas import ProblemDatasetAlgorithmAnalysisRecord


class InterpretabilitySuitabilityEvaluator(BaseSuitabilityEvaluator):
    """Evaluates algorithms against interpretability and explainability criteria."""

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
        
        # Extract algorithm properties
        interpretability_level = None
        explainability_support = None
        
        if algorithm_record:
            interpretability_level = algorithm_record.get("interpretability_level")
            if interpretability_level is None:
                interpretability_level = algorithm_record.get("interpretability")
            explainability_support = algorithm_record.get("explainability_support")
            if explainability_support is None:
                explainability_support = algorithm_record.get("post_hoc_explainability")

        evidence_ids = get_pda_evidence_ids(pda_analysis)
        provenance_ids = get_pda_provenance_ids(pda_analysis)
        limitations = []
        unresolved = []

        if "explainability" in crit_name:
            # Post-hoc explainability check
            if explainability_support is None or explainability_support == "UNKNOWN":
                alignment = CriterionAlignmentState.UNKNOWN
                observed = "UNKNOWN"
                explanation = f"Algorithm {algo_id} has undocumented post-hoc explainability support."
                unresolved.append("Explainability framework support unverified.")
            elif explainability_support is True or str(explainability_support).upper() in ["SUPPORTED", "YES", "DIRECTLY_SUPPORTED"]:
                alignment = CriterionAlignmentState.SATISFIED
                observed = "SUPPORTED"
                explanation = f"Algorithm {algo_id} documents post-hoc explainability compatibility (e.g. SHAP/LIME)."
            else:
                alignment = CriterionAlignmentState.NOT_SATISFIED
                observed = str(explainability_support)
                explanation = f"Algorithm {algo_id} does not support post-hoc explainability."
        else:
            # Intrinsic interpretability check
            if interpretability_level is None or str(interpretability_level).upper() in ["UNKNOWN", "NONE"]:
                alignment = CriterionAlignmentState.UNKNOWN
                observed = "UNKNOWN"
                explanation = f"Algorithm {algo_id} has undocumented intrinsic interpretability characteristics."
                unresolved.append("Intrinsic interpretability characteristics unverified.")
            else:
                norm_level = str(interpretability_level).upper()
                observed = norm_level
                
                # Check user target value if provided
                target_val = str(criterion.target_value).upper() if criterion.target_value else None
                
                if target_val and target_val == "DIRECTLY_SUPPORTED":
                    if norm_level in ["HIGH", "DIRECTLY_SUPPORTED", "WHITE_BOX", "INTRINSIC"]:
                        alignment = CriterionAlignmentState.SATISFIED
                        explanation = f"Algorithm {algo_id} possesses directly supported intrinsic interpretability."
                    elif norm_level in ["MEDIUM", "PARTIALLY_SUPPORTED", "GREY_BOX"]:
                        alignment = CriterionAlignmentState.PARTIALLY_SATISFIED
                        explanation = f"Algorithm {algo_id} possesses moderate/partial intrinsic interpretability."
                        limitations.append("Interpretability requires shallow tree depth or linear constraints.")
                    else:
                        alignment = CriterionAlignmentState.NOT_SATISFIED
                        explanation = f"Algorithm {algo_id} ({norm_level}) does not satisfy required direct interpretability."
                else:
                    if norm_level in ["HIGH", "DIRECTLY_SUPPORTED", "WHITE_BOX", "INTRINSIC"]:
                        alignment = CriterionAlignmentState.SATISFIED
                        explanation = f"Algorithm {algo_id} provides intrinsic interpretability."
                    elif norm_level in ["MEDIUM", "PARTIALLY_SUPPORTED", "GREY_BOX"]:
                        alignment = CriterionAlignmentState.PARTIALLY_SATISFIED
                        explanation = f"Algorithm {algo_id} provides partial intrinsic interpretability."
                    else:
                        alignment = CriterionAlignmentState.NOT_SATISFIED if criterion.direction != CriterionDirection.AVOID else CriterionAlignmentState.SATISFIED
                        explanation = f"Algorithm {algo_id} is documented as low/black-box interpretability ({norm_level})."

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
