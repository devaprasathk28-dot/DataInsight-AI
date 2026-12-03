"""
Phase 27: Deployment Suitability Evaluator.
Evaluates framework availability, serialization capabilities, and production environment constraints.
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


class DeploymentSuitabilityEvaluator(BaseSuitabilityEvaluator):
    """Evaluates algorithms against deployment readiness and framework criteria."""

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

        deployment_support = None
        implementations = []
        
        if algorithm_record:
            deployment_support = algorithm_record.get("deployment_support")
            if deployment_support is None:
                deployment_support = algorithm_record.get("production_ready")
            implementations = algorithm_record.get("implementations") or []

        if "implementation" in crit_name:
            if not implementations:
                alignment = CriterionAlignmentState.NOT_SATISFIED
                observed = "NO_IMPLEMENTATIONS"
                explanation = f"Algorithm {algo_id} has no registered implementations in Algorithm Registry."
                limitations.append("Theoretical algorithm only; requires custom implementation.")
            else:
                alignment = CriterionAlignmentState.SATISFIED
                observed = f"{len(implementations)}_IMPLEMENTATIONS_AVAILABLE"
                explanation = f"Algorithm {algo_id} has {len(implementations)} verified implementation(s) available."
        else:
            if deployment_support is None or str(deployment_support).upper() in ["UNKNOWN", "NONE"]:
                alignment = CriterionAlignmentState.UNKNOWN
                observed = "UNKNOWN"
                explanation = f"Algorithm {algo_id} has unverified production deployment capabilities."
                unresolved.append("Production serialization and runtime compatibility unverified.")
            elif deployment_support is True or str(deployment_support).upper() in ["SUPPORTED", "YES", "PRODUCTION_READY"]:
                alignment = CriterionAlignmentState.SATISFIED
                observed = "PRODUCTION_READY"
                explanation = f"Algorithm {algo_id} is documented as production-ready with standard serialization."
            elif str(deployment_support).upper() in ["EXPERIMENTAL", "PARTIAL", "CONDITIONAL"]:
                alignment = CriterionAlignmentState.PARTIALLY_SATISFIED
                observed = "EXPERIMENTAL"
                explanation = f"Algorithm {algo_id} deployment is experimental or requires specialized container runtime."
                limitations.append("Experimental deployment tooling.")
            else:
                alignment = CriterionAlignmentState.NOT_SATISFIED
                observed = str(deployment_support)
                explanation = f"Algorithm {algo_id} is not suitable for standalone deployment ({observed})."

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
