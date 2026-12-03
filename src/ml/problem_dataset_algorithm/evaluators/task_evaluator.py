"""
Phase 26: Task & Paradigm Evaluator.
Compares problem task/paradigm requirements against dataset evidence and algorithm capabilities.
Evaluates binary, multiclass, multilabel, regression, clustering, anomaly detection, time series forecasting.
"""

from typing import List, Tuple
from src.ml.problem_dataset_algorithm.pda_enums import PDACompatibilityStatus, PDARequirementType
from src.ml.problem_dataset_algorithm.pda_schemas import ProblemDatasetAlgorithmRequirementEvaluation
from src.ml.problem_dataset_algorithm.requirement_extractor import ExtractedProblemRequirements
from src.ml.problem_dataset_algorithm.dataset_adapter import ExtractedDatasetFacts
from src.ml.problem_dataset_algorithm.algorithm_adapter import ExtractedAlgorithmCapabilities


class TaskEvaluator:
    """Evaluates task type, learning paradigm, and multi-class/multi-label compatibility."""

    @staticmethod
    def evaluate(
        analysis_id: str,
        problem_reqs: ExtractedProblemRequirements,
        dataset_facts: ExtractedDatasetFacts,
        algo_caps: ExtractedAlgorithmCapabilities,
    ) -> List[ProblemDatasetAlgorithmRequirementEvaluation]:
        evaluations: List[ProblemDatasetAlgorithmRequirementEvaluation] = []
        evidence_ids = list(set(dataset_facts.evidence_ids + algo_caps.evidence_ids))
        provenance_ids = list(set(dataset_facts.provenance_ids + algo_caps.provenance_ids))

        # 1. PARADIGM COMPATIBILITY
        p_paradigm = problem_reqs.paradigm
        a_paradigms = algo_caps.paradigms

        if not a_paradigms or "UNKNOWN" in a_paradigms or p_paradigm == "UNKNOWN":
            p_state = PDACompatibilityStatus.INSUFFICIENT_EVIDENCE
            p_expl = f"Learning paradigm support for problem '{p_paradigm}' is UNKNOWN or unverified for algorithm '{algo_caps.canonical_name}'."
        elif any(p_paradigm in ap or ap in p_paradigm for ap in a_paradigms):
            p_state = PDACompatibilityStatus.COMPATIBLE
            p_expl = f"Algorithm '{algo_caps.canonical_name}' supports required learning paradigm '{p_paradigm}'."
        else:
            p_state = PDACompatibilityStatus.INCOMPATIBLE
            p_expl = f"Algorithm '{algo_caps.canonical_name}' supports {a_paradigms}, which is incompatible with required problem paradigm '{p_paradigm}'."

        evaluations.append(
            ProblemDatasetAlgorithmRequirementEvaluation(
                evaluation_id=f"EVAL-PARADIGM-{problem_reqs.task_type}",
                analysis_id=analysis_id,
                requirement_type=PDARequirementType.PARADIGM_COMPATIBILITY,
                problem_value=p_paradigm,
                dataset_value=dataset_facts.match_status,
                algorithm_value=a_paradigms,
                compatibility_state=p_state,
                blocking=True,
                evidence_ids=evidence_ids,
                provenance_ids=provenance_ids,
                explanation=p_expl,
            )
        )

        # 2. TASK TYPE COMPATIBILITY
        p_task = problem_reqs.task_type
        a_tasks = algo_caps.supported_tasks

        if not a_tasks or "UNKNOWN" in a_tasks or p_task == "UNKNOWN":
            t_state = PDACompatibilityStatus.INSUFFICIENT_EVIDENCE
            t_expl = f"Algorithm capability for task '{p_task}' is UNKNOWN or unverified."
        elif p_task in a_tasks or any(p_task in at or at in p_task for at in a_tasks):
            t_state = PDACompatibilityStatus.COMPATIBLE
            t_expl = f"Algorithm '{algo_caps.canonical_name}' natively supports problem task '{p_task}'."
        else:
            t_state = PDACompatibilityStatus.INCOMPATIBLE
            t_expl = f"Algorithm '{algo_caps.canonical_name}' does NOT support required task '{p_task}'. Supported tasks: {a_tasks}."

        evaluations.append(
            ProblemDatasetAlgorithmRequirementEvaluation(
                evaluation_id=f"EVAL-TASK-{p_task}",
                analysis_id=analysis_id,
                requirement_type=PDARequirementType.TASK_COMPATIBILITY,
                problem_value=p_task,
                dataset_value=dataset_facts.target_type if dataset_facts.target_verified else "NO_VERIFIED_TARGET",
                algorithm_value=a_tasks,
                compatibility_state=t_state,
                blocking=True,
                evidence_ids=evidence_ids,
                provenance_ids=provenance_ids,
                explanation=t_expl,
            )
        )

        # 3. MULTICLASS / MULTILABEL / MULTIOUTPUT
        if problem_reqs.is_multilabel or dataset_facts.is_multilabel:
            ml_supp = algo_caps.multilabel_support
            if ml_supp == "SUPPORTED":
                ml_state = PDACompatibilityStatus.COMPATIBLE
                ml_expl = f"Algorithm '{algo_caps.canonical_name}' verified to support multilabel classification."
            elif ml_supp == "CONDITIONAL":
                ml_state = PDACompatibilityStatus.CONDITIONAL
                ml_expl = f"Algorithm '{algo_caps.canonical_name}' supports multilabel classification conditionally (e.g. via MultiOutputClassifier wrapper)."
            elif ml_supp == "UNKNOWN":
                ml_state = PDACompatibilityStatus.INSUFFICIENT_EVIDENCE
                ml_expl = f"Multilabel classification capability is UNKNOWN for algorithm '{algo_caps.canonical_name}'."
            else:
                ml_state = PDACompatibilityStatus.INCOMPATIBLE
                ml_expl = f"Problem/Dataset requires multilabel classification, but algorithm '{algo_caps.canonical_name}' states multilabel is NOT_SUPPORTED."

            evaluations.append(
                ProblemDatasetAlgorithmRequirementEvaluation(
                    evaluation_id="EVAL-MULTILABEL",
                    analysis_id=analysis_id,
                    requirement_type=PDARequirementType.MULTILABEL_COMPATIBILITY,
                    problem_value="MULTILABEL" if problem_reqs.is_multilabel else "NOT_MULTILABEL",
                    dataset_value="MULTILABEL_VERIFIED" if dataset_facts.is_multilabel else "SINGLE_LABEL",
                    algorithm_value=ml_supp,
                    compatibility_state=ml_state,
                    blocking=True,
                    evidence_ids=evidence_ids,
                    provenance_ids=provenance_ids,
                    explanation=ml_expl,
                )
            )

        if problem_reqs.is_multiclass or dataset_facts.is_multiclass:
            mc_supp = algo_caps.multiclass_support
            if mc_supp == "SUPPORTED":
                mc_state = PDACompatibilityStatus.COMPATIBLE
                mc_expl = f"Algorithm '{algo_caps.canonical_name}' verified to support multiclass classification."
            elif mc_supp == "CONDITIONAL":
                mc_state = PDACompatibilityStatus.CONDITIONAL
                mc_expl = f"Algorithm '{algo_caps.canonical_name}' supports multiclass conditionally (e.g. One-vs-Rest reduction)."
            elif mc_supp == "UNKNOWN":
                mc_state = PDACompatibilityStatus.INSUFFICIENT_EVIDENCE
                mc_expl = f"Multiclass capability is UNKNOWN for algorithm '{algo_caps.canonical_name}'."
            else:
                mc_state = PDACompatibilityStatus.INCOMPATIBLE
                mc_expl = f"Problem/Dataset requires multiclass classification, but algorithm '{algo_caps.canonical_name}' states multiclass is NOT_SUPPORTED."

            evaluations.append(
                ProblemDatasetAlgorithmRequirementEvaluation(
                    evaluation_id="EVAL-MULTICLASS",
                    analysis_id=analysis_id,
                    requirement_type=PDARequirementType.MULTICLASS_COMPATIBILITY,
                    problem_value="MULTICLASS" if problem_reqs.is_multiclass else "BINARY",
                    dataset_value="MULTICLASS_VERIFIED" if dataset_facts.is_multiclass else "BINARY_OR_UNKNOWN",
                    algorithm_value=mc_supp,
                    compatibility_state=mc_state,
                    blocking=True,
                    evidence_ids=evidence_ids,
                    provenance_ids=provenance_ids,
                    explanation=mc_expl,
                )
            )

        return evaluations
