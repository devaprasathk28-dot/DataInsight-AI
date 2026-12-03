"""
Phase 26: Target Evaluator.
Compares problem target requirements, verified dataset target evidence, and algorithm target constraints.
"""

from typing import List, Tuple, Optional
from src.ml.problem_dataset_algorithm.pda_enums import PDACompatibilityStatus, PDARequirementType
from src.ml.problem_dataset_algorithm.pda_schemas import (
    ProblemDatasetAlgorithmRequirementEvaluation,
    PDATargetEvaluation,
)
from src.ml.problem_dataset_algorithm.requirement_extractor import ExtractedProblemRequirements
from src.ml.problem_dataset_algorithm.dataset_adapter import ExtractedDatasetFacts
from src.ml.problem_dataset_algorithm.algorithm_adapter import ExtractedAlgorithmCapabilities


class TargetEvaluator:
    """Evaluates target column existence, verification, type compatibility, and multi-target support."""

    @staticmethod
    def evaluate(
        analysis_id: str,
        problem_reqs: ExtractedProblemRequirements,
        dataset_facts: ExtractedDatasetFacts,
        algo_caps: ExtractedAlgorithmCapabilities,
    ) -> Tuple[List[ProblemDatasetAlgorithmRequirementEvaluation], List[PDATargetEvaluation]]:
        req_evaluations: List[ProblemDatasetAlgorithmRequirementEvaluation] = []
        target_evaluations: List[PDATargetEvaluation] = []

        evidence_ids = list(set(dataset_facts.evidence_ids + algo_caps.evidence_ids))
        provenance_ids = list(set(dataset_facts.provenance_ids + algo_caps.provenance_ids))

        algo_requires_target = algo_caps.target_requirements.get("requires_target", True) if algo_caps.target_requirements else False
        target_req_str = "REQUIRED" if algo_requires_target else "NOT_REQUIRED"

        # Case 1: Unsupervised problem & algorithm
        if not problem_reqs.target_required:
            t_eval = PDATargetEvaluation(
                target_name=None,
                problem_target_type="NONE_REQUIRED",
                dataset_target_type="N/A",
                algorithm_target_requirement=target_req_str,
                target_present=False,
                compatibility_state=PDACompatibilityStatus.NOT_APPLICABLE,
                evidence_ids=evidence_ids,
                explanation="No target variable required for unsupervised problem or algorithm.",
            )
            target_evaluations.append(t_eval)

            req_evaluations.append(
                ProblemDatasetAlgorithmRequirementEvaluation(
                    evaluation_id="EVAL-TARGET-UNSUPERVISED",
                    analysis_id=analysis_id,
                    requirement_type=PDARequirementType.TARGET_COMPATIBILITY,
                    problem_value="NO_TARGET_REQUIRED",
                    dataset_value="N/A",
                    algorithm_value=target_req_str,
                    compatibility_state=PDACompatibilityStatus.NOT_APPLICABLE,
                    blocking=False,
                    evidence_ids=evidence_ids,
                    provenance_ids=provenance_ids,
                    explanation="Target evaluation is not applicable for unsupervised tasks.",
                )
            )
            return req_evaluations, target_evaluations

        # Case 2: Supervised problem requiring target
        if problem_reqs.target_required:
            if not dataset_facts.target_verified:
                t_eval = PDATargetEvaluation(
                    target_name=dataset_facts.target_column_name,
                    problem_target_type=problem_reqs.target_type,
                    dataset_target_type="UNVERIFIED_OR_MISSING",
                    algorithm_target_requirement=str(target_req_str),
                    target_present=False,
                    compatibility_state=PDACompatibilityStatus.INCOMPATIBLE,
                    evidence_ids=evidence_ids,
                    explanation=f"Problem '{problem_reqs.task_type}' requires a verified target, but no target column is verified in dataset evidence.",
                )
                target_evaluations.append(t_eval)

                req_evaluations.append(
                    ProblemDatasetAlgorithmRequirementEvaluation(
                        evaluation_id="EVAL-TARGET-MISSING",
                        analysis_id=analysis_id,
                        requirement_type=PDARequirementType.TARGET_COMPATIBILITY,
                        problem_value=f"TARGET_REQUIRED ({problem_reqs.target_name or 'unnamed'})",
                        dataset_value="TARGET_NOT_VERIFIED",
                        algorithm_value=target_req_str,
                        compatibility_state=PDACompatibilityStatus.INCOMPATIBLE,
                        blocking=True,
                        evidence_ids=evidence_ids,
                        provenance_ids=provenance_ids,
                        explanation="Supervised learning task requires a verified ground-truth target variable, which is absent or unverified in dataset evidence.",
                        unresolved_questions=["Does the dataset provide an annotated label/target column with verified provenance?"],
                    )
                )
                return req_evaluations, target_evaluations

            # Target is verified present in dataset
            t_name = dataset_facts.target_column_name
            t_type = dataset_facts.target_type
            p_type = problem_reqs.target_type

            # Check type compatibility
            type_compatible = True
            if "CLASSIFICATION" in problem_reqs.task_type and t_type in ["CONTINUOUS", "FLOAT"] and not dataset_facts.is_multiclass:
                type_compatible = False
            elif "REGRESSION" in problem_reqs.task_type and t_type in ["CATEGORICAL", "STRING", "TEXT"]:
                type_compatible = False

            if not type_compatible:
                t_eval = PDATargetEvaluation(
                    target_name=t_name,
                    problem_target_type=p_type,
                    dataset_target_type=t_type,
                    algorithm_target_requirement=str(target_req_str),
                    target_present=True,
                    compatibility_state=PDACompatibilityStatus.INCOMPATIBLE,
                    evidence_ids=evidence_ids,
                    explanation=f"Verified target '{t_name}' has type '{t_type}', which is incompatible with required task '{problem_reqs.task_type}'.",
                )
                target_evaluations.append(t_eval)

                req_evaluations.append(
                    ProblemDatasetAlgorithmRequirementEvaluation(
                        evaluation_id="EVAL-TARGET-TYPE-INCOMPATIBLE",
                        analysis_id=analysis_id,
                        requirement_type=PDARequirementType.TARGET_COMPATIBILITY,
                        problem_value=p_type,
                        dataset_value=t_type,
                        algorithm_value=target_req_str,
                        compatibility_state=PDACompatibilityStatus.INCOMPATIBLE,
                        blocking=True,
                        evidence_ids=evidence_ids,
                        provenance_ids=provenance_ids,
                        explanation=f"Target column data type '{t_type}' does not match requirements for task '{problem_reqs.task_type}'.",
                    )
                )
            else:
                t_eval = PDATargetEvaluation(
                    target_name=t_name,
                    problem_target_type=p_type,
                    dataset_target_type=t_type,
                    algorithm_target_requirement=str(target_req_str),
                    target_present=True,
                    compatibility_state=PDACompatibilityStatus.COMPATIBLE,
                    evidence_ids=evidence_ids,
                    explanation=f"Target column '{t_name}' verified with compatible type '{t_type}'.",
                )
                target_evaluations.append(t_eval)

                req_evaluations.append(
                    ProblemDatasetAlgorithmRequirementEvaluation(
                        evaluation_id="EVAL-TARGET-COMPATIBLE",
                        analysis_id=analysis_id,
                        requirement_type=PDARequirementType.TARGET_COMPATIBILITY,
                        problem_value=f"VERIFIED_TARGET ({t_name})",
                        dataset_value=t_type,
                        algorithm_value="REQUIRED",
                        compatibility_state=PDACompatibilityStatus.COMPATIBLE,
                        blocking=True,
                        evidence_ids=evidence_ids,
                        provenance_ids=provenance_ids,
                        explanation=f"Target variable '{t_name}' is verified and compatible with algorithm '{algo_caps.canonical_name}'.",
                    )
                )

        return req_evaluations, target_evaluations
