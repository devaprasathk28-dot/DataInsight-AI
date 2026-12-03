"""
Phase 27: Robustness & Governance Suitability Evaluator.
Evaluates documented algorithm robustness and licensing constraints.
CRITICAL: Never infer robustness from popularity or benchmark reputation.
If unevidenced, MUST return UNKNOWN.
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


class RobustnessGovernanceSuitabilityEvaluator(BaseSuitabilityEvaluator):
    """Evaluates algorithms against robustness and open source/commercial licensing criteria."""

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

        if "license" in crit_name or "licensing" in crit_name:
            # Governance / licensing evaluation
            license_type = algorithm_record.get("license") if algorithm_record else None
            commercial_allowed = algorithm_record.get("commercial_use_allowed") if algorithm_record else None
            
            if license_type is None and commercial_allowed is None:
                alignment = CriterionAlignmentState.UNKNOWN
                observed = "UNKNOWN"
                explanation = f"License metadata for algorithm {algo_id} is unverified."
                unresolved.append("Legal license compliance verification required.")
            else:
                observed = str(license_type or "VERIFIED_LICENSE")
                target_val = str(criterion.target_value).upper() if criterion.target_value else "COMMERCIAL"
                
                if target_val in ["COMMERCIAL", "COMMERCIAL_FRIENDLY", "PERMISSIVE"]:
                    if commercial_allowed is True or observed in ["MIT", "APACHE-2.0", "BSD", "BSD-3-CLAUSE"]:
                        alignment = CriterionAlignmentState.SATISFIED
                        explanation = f"Algorithm {algo_id} ({observed}) allows commercial deployment."
                    elif observed in ["GPL", "GPL-3.0", "AGPL"]:
                        alignment = CriterionAlignmentState.PARTIALLY_SATISFIED
                        explanation = f"Algorithm {algo_id} has copyleft license ({observed}); restrictions apply."
                        limitations.append(f"Copyleft licensing restrictions ({observed}).")
                    else:
                        alignment = CriterionAlignmentState.NOT_SATISFIED
                        explanation = f"Algorithm {algo_id} has restrictive license ({observed})."
                        limitations.append("Commercial restriction.")
                else:
                    alignment = CriterionAlignmentState.SATISFIED
                    explanation = f"Algorithm {algo_id} license is documented as {observed}."

        elif "robustness" in crit_name:
            # Robustness evaluation
            robustness_level = algorithm_record.get("robustness_profile") or algorithm_record.get("outlier_robustness") if algorithm_record else None
            
            if robustness_level is None or str(robustness_level).upper() in ["UNKNOWN", "NONE"]:
                alignment = CriterionAlignmentState.UNKNOWN
                observed = "UNKNOWN"
                explanation = f"Algorithm {algo_id} has undocumented empirical robustness profile. Cannot infer robustness from popularity."
                unresolved.append("Documented sensitivity to outliers and adversarial perturbations unverified.")
            else:
                norm_rob = str(robustness_level).upper()
                observed = norm_rob
                if norm_rob in ["HIGH", "ROBUST_TO_OUTLIERS", "MEDIAN_SPLITS"]:
                    alignment = CriterionAlignmentState.SATISFIED
                    explanation = f"Algorithm {algo_id} documents high robustness to outliers and covariate shifts."
                elif norm_rob in ["MODERATE", "MEDIUM"]:
                    alignment = CriterionAlignmentState.PARTIALLY_SATISFIED
                    explanation = f"Algorithm {algo_id} documents moderate robustness; sensitive to extreme leverage points."
                    limitations.append("Moderate outlier sensitivity.")
                else:
                    alignment = CriterionAlignmentState.NOT_SATISFIED
                    explanation = f"Algorithm {algo_id} is sensitive to outliers and covariate shift ({norm_rob})."
                    limitations.append("High sensitivity to unscaled outliers and leverage points.")

        else:
            alignment = CriterionAlignmentState.UNKNOWN
            observed = "UNKNOWN"
            explanation = f"Governance/robustness criterion '{crit_name}' could not be matched."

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
