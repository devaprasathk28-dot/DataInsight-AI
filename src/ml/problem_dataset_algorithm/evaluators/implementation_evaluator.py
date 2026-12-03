"""
Phase 26: Implementation-Specific Evaluator.
Evaluates library-specific implementations (e.g., scikit-learn, statsmodels, PyTorch)
without overwriting canonical algorithm-level capability records.
"""

from typing import List, Optional
from src.ml.problem_dataset_algorithm.pda_enums import PDACompatibilityStatus, PDARequirementType
from src.ml.problem_dataset_algorithm.pda_schemas import ProblemDatasetAlgorithmRequirementEvaluation
from src.ml.problem_dataset_algorithm.requirement_extractor import ExtractedProblemRequirements
from src.ml.problem_dataset_algorithm.dataset_adapter import ExtractedDatasetFacts
from src.ml.problem_dataset_algorithm.algorithm_adapter import ExtractedAlgorithmCapabilities


class ImplementationEvaluator:
    """Evaluates library-specific implementation capabilities and limitations."""

    @staticmethod
    def evaluate(
        analysis_id: str,
        implementation_id: Optional[str],
        problem_reqs: ExtractedProblemRequirements,
        dataset_facts: ExtractedDatasetFacts,
        algo_caps: ExtractedAlgorithmCapabilities,
    ) -> List[ProblemDatasetAlgorithmRequirementEvaluation]:
        evaluations: List[ProblemDatasetAlgorithmRequirementEvaluation] = []
        evidence_ids = list(set(dataset_facts.evidence_ids + algo_caps.evidence_ids))
        provenance_ids = list(set(dataset_facts.provenance_ids + algo_caps.provenance_ids))

        if not implementation_id:
            return evaluations

        impl_record = algo_caps.implementations.get(implementation_id)
        if not impl_record:
            evaluations.append(
                ProblemDatasetAlgorithmRequirementEvaluation(
                    evaluation_id="EVAL-IMPL-NOT-FOUND",
                    analysis_id=analysis_id,
                    requirement_type=PDARequirementType.IMPLEMENTATION_COMPATIBILITY,
                    problem_value=implementation_id,
                    dataset_value="N/A",
                    algorithm_value=list(algo_caps.implementations.keys()),
                    compatibility_state=PDACompatibilityStatus.INSUFFICIENT_EVIDENCE,
                    blocking=False,
                    evidence_ids=evidence_ids,
                    provenance_ids=provenance_ids,
                    explanation=f"Implementation ID '{implementation_id}' is not registered under algorithm '{algo_caps.canonical_name}'. Registered implementations: {list(algo_caps.implementations.keys())}.",
                    unresolved_questions=[f"Is implementation '{implementation_id}' compatible with current environment?"],
                )
            )
            return evaluations

        lib_name = impl_record.get("library_name", "UNKNOWN_LIB")
        min_ver = impl_record.get("minimum_version", "0.0.0")

        evaluations.append(
            ProblemDatasetAlgorithmRequirementEvaluation(
                evaluation_id=f"EVAL-IMPL-{implementation_id}",
                analysis_id=analysis_id,
                requirement_type=PDARequirementType.IMPLEMENTATION_COMPATIBILITY,
                problem_value=f"IMPLEMENTATION: {implementation_id}",
                dataset_value="N/A",
                algorithm_value=f"{lib_name} (>={min_ver})",
                compatibility_state=PDACompatibilityStatus.COMPATIBLE,
                blocking=False,
                evidence_ids=evidence_ids,
                provenance_ids=provenance_ids,
                explanation=f"Implementation '{implementation_id}' provided by '{lib_name}' verified for algorithm '{algo_caps.canonical_name}'.",
            )
        )

        return evaluations
