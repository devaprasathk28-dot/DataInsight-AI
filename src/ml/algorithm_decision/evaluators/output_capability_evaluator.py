"""
Phase 27: Output Capability Suitability Evaluator.
Evaluates probability output, verified probability calibration support, multiclass,
multilabel, and multioutput prediction capabilities.
CRITICAL: Never assume predict_proba == calibrated probability.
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


class OutputCapabilitySuitabilityEvaluator(BaseSuitabilityEvaluator):
    """Evaluates output format capabilities including probability and calibration."""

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

        if "calibration" in crit_name:
            # Explicit calibration support check
            calibration_support = algorithm_record.get("calibration_support") if algorithm_record else None
            calibrated_by_default = algorithm_record.get("calibrated_by_default") if algorithm_record else None
            
            if calibration_support is None and calibrated_by_default is None:
                alignment = CriterionAlignmentState.UNKNOWN
                observed = "UNKNOWN"
                explanation = f"Algorithm {algo_id} has undocumented probability calibration properties."
                unresolved.append("Empirical calibration curve or reliability diagram verification required.")
            elif calibrated_by_default is True:
                alignment = CriterionAlignmentState.SATISFIED
                observed = "INTRINSICALLY_CALIBRATED"
                explanation = f"Algorithm {algo_id} outputs intrinsically well-calibrated posterior probabilities (e.g. Logistic Regression)."
            elif calibration_support is True or str(calibration_support).upper() in ["SUPPORTED", "YES", "PLATT_OR_ISOTONIC"]:
                alignment = CriterionAlignmentState.SATISFIED
                observed = "POST_HOC_CALIBRATION_SUPPORTED"
                explanation = f"Algorithm {algo_id} supports verified post-hoc calibration methods (e.g. Platt scaling, isotonic regression)."
                limitations.append("Requires post-hoc CalibratedClassifierCV wrapper.")
            else:
                alignment = CriterionAlignmentState.NOT_SATISFIED
                observed = "UNRELIABLE_CALIBRATION"
                explanation = f"Algorithm {algo_id} does not support standard probability calibration."
                limitations.append("Raw score outputs are not reliable probabilities.")

        elif "probability" in crit_name:
            prob_support = algorithm_record.get("supports_probabilities") if algorithm_record else None
            if prob_support is None:
                alignment = CriterionAlignmentState.UNKNOWN
                observed = "UNKNOWN"
                explanation = f"Algorithm {algo_id} has undocumented probability output capability."
                unresolved.append("Probability score output verification required.")
            elif prob_support is True or str(prob_support).upper() in ["SUPPORTED", "YES", "TRUE"]:
                alignment = CriterionAlignmentState.SATISFIED
                observed = "PROBABILITY_OUTPUT_AVAILABLE"
                explanation = f"Algorithm {algo_id} provides predict_proba score generation."
            else:
                alignment = CriterionAlignmentState.NOT_SATISFIED
                observed = "NO_PROBABILITY_OUTPUT"
                explanation = f"Algorithm {algo_id} outputs hard decisions or unnormalized decision function values only."
                limitations.append("No predict_proba method available.")

        elif "multiclass" in crit_name:
            mc_support = algorithm_record.get("multiclass_support") if algorithm_record else None
            if mc_support is None:
                alignment = CriterionAlignmentState.UNKNOWN
                observed = "UNKNOWN"
                explanation = f"Multiclass support undocumented for {algo_id}."
            elif str(mc_support).upper() in ["NATIVE", "DIRECT", "TRUE"]:
                alignment = CriterionAlignmentState.SATISFIED
                observed = "NATIVE_MULTICLASS"
                explanation = f"Algorithm {algo_id} provides native multiclass formulation."
            elif str(mc_support).upper() in ["OVR", "OVO", "REDUCTION"]:
                alignment = CriterionAlignmentState.PARTIALLY_SATISFIED
                observed = "REDUCTION_BASED"
                explanation = f"Algorithm {algo_id} handles multiclass through One-vs-Rest or One-vs-One decomposition."
            else:
                alignment = CriterionAlignmentState.NOT_SATISFIED
                observed = "BINARY_ONLY"
                explanation = f"Algorithm {algo_id} is binary classification only."

        elif "multilabel" in crit_name:
            ml_support = algorithm_record.get("multilabel_support") if algorithm_record else None
            if ml_support is None:
                alignment = CriterionAlignmentState.UNKNOWN
                observed = "UNKNOWN"
                explanation = f"Multilabel support undocumented for {algo_id}."
            elif str(ml_support).upper() in ["NATIVE", "SUPPORTED", "TRUE"]:
                alignment = CriterionAlignmentState.SATISFIED
                observed = "NATIVE_MULTILABEL"
                explanation = f"Algorithm {algo_id} natively supports multilabel target matrices."
            elif str(ml_support).upper() in ["BINARY_RELEVANCE", "CLASSIFIER_CHAINS"]:
                alignment = CriterionAlignmentState.PARTIALLY_SATISFIED
                observed = "REDUCTION_BASED"
                explanation = f"Algorithm {algo_id} supports multilabel via Binary Relevance or Classifier Chains."
            else:
                alignment = CriterionAlignmentState.NOT_SATISFIED
                observed = "UNSUPPORTED"
                explanation = f"Algorithm {algo_id} does not support multilabel targets."

        elif "multioutput" in crit_name:
            mo_support = algorithm_record.get("multioutput_support") if algorithm_record else None
            if mo_support is None:
                alignment = CriterionAlignmentState.UNKNOWN
                observed = "UNKNOWN"
                explanation = f"Multioutput support undocumented for {algo_id}."
            elif mo_support is True or str(mo_support).upper() in ["SUPPORTED", "YES", "TRUE"]:
                alignment = CriterionAlignmentState.SATISFIED
                observed = "NATIVE_MULTIOUTPUT"
                explanation = f"Algorithm {algo_id} supports simultaneous multiple target outputs."
            else:
                alignment = CriterionAlignmentState.NOT_SATISFIED
                observed = "SINGLE_OUTPUT_ONLY"
                explanation = f"Algorithm {algo_id} supports single target prediction only."

        else:
            alignment = CriterionAlignmentState.UNKNOWN
            observed = "UNKNOWN"
            explanation = f"Output capability criterion '{crit_name}' could not be matched."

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
