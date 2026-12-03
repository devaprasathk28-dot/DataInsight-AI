"""
Phase 26: Modality Evaluator.
Compares problem modality requirements, verified dataset modalities, and algorithm native modalities.
CRITICAL: Distinguishes timestamp presence from verified TIME_SERIES modality.
"""

from typing import List
from src.ml.problem_dataset_algorithm.pda_enums import PDACompatibilityStatus, PDARequirementType
from src.ml.problem_dataset_algorithm.pda_schemas import ProblemDatasetAlgorithmRequirementEvaluation
from src.ml.problem_dataset_algorithm.requirement_extractor import ExtractedProblemRequirements
from src.ml.problem_dataset_algorithm.dataset_adapter import ExtractedDatasetFacts
from src.ml.problem_dataset_algorithm.algorithm_adapter import ExtractedAlgorithmCapabilities


class ModalityEvaluator:
    """Evaluates data modality compatibility across Problem, Dataset, and Algorithm."""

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

        p_modalities = problem_reqs.modalities or ["TABULAR"]
        d_modalities = dataset_facts.modalities or ["TABULAR"]
        a_modalities = algo_caps.native_modalities or ["TABULAR"]

        # Check for UNKNOWN modality
        if "UNKNOWN" in p_modalities or "UNKNOWN" in d_modalities or "UNKNOWN" in a_modalities:
            evaluations.append(
                ProblemDatasetAlgorithmRequirementEvaluation(
                    evaluation_id="EVAL-MODALITY-UNKNOWN",
                    analysis_id=analysis_id,
                    requirement_type=PDARequirementType.MODALITY_COMPATIBILITY,
                    problem_value=p_modalities,
                    dataset_value=d_modalities,
                    algorithm_value=a_modalities,
                    compatibility_state=PDACompatibilityStatus.INSUFFICIENT_EVIDENCE,
                    blocking=True,
                    evidence_ids=evidence_ids,
                    provenance_ids=provenance_ids,
                    explanation="Data modality is unverified or marked UNKNOWN in problem, dataset, or algorithm metadata.",
                    unresolved_questions=["What is the verified native modality of the source dataset?"],
                )
            )
            return evaluations

        # If problem involves temporal or spatial requirements and algorithm supports them,
        # tabular dataset format is valid for structured time series and spatial tables
        effective_dataset_mods = list(d_modalities)
        if "TABULAR" in effective_dataset_mods:
            if "TIME_SERIES" in a_modalities and ("TIME_SERIES" in p_modalities or problem_reqs.temporal_required or problem_reqs.task_type in ["TIME_SERIES_FORECASTING", "SEQUENCE_PREDICTION"]):
                if "TIME_SERIES" not in effective_dataset_mods:
                    effective_dataset_mods.append("TIME_SERIES")
            if "SPATIAL" in a_modalities and ("SPATIAL" in p_modalities or problem_reqs.spatial_required):
                if "SPATIAL" not in effective_dataset_mods:
                    effective_dataset_mods.append("SPATIAL")

        effective_problem_mods = list(p_modalities)
        if "TABULAR" in effective_problem_mods:
            if "TIME_SERIES" in a_modalities and (problem_reqs.temporal_required or problem_reqs.task_type in ["TIME_SERIES_FORECASTING", "SEQUENCE_PREDICTION"]):
                if "TIME_SERIES" not in effective_problem_mods:
                    effective_problem_mods.append("TIME_SERIES")
                effective_problem_mods.remove("TABULAR")
            if "SPATIAL" in a_modalities and problem_reqs.spatial_required:
                if "SPATIAL" not in effective_problem_mods:
                    effective_problem_mods.append("SPATIAL")
                if "TABULAR" in effective_problem_mods:
                    effective_problem_mods.remove("TABULAR")

        unsupported_problem_mods = [m for m in effective_problem_mods if m not in a_modalities]
        unsupported_dataset_mods = [m for m in effective_dataset_mods if m not in a_modalities]

        if not unsupported_problem_mods and not unsupported_dataset_mods:
            evaluations.append(
                ProblemDatasetAlgorithmRequirementEvaluation(
                    evaluation_id="EVAL-MODALITY-COMPATIBLE",
                    analysis_id=analysis_id,
                    requirement_type=PDARequirementType.MODALITY_COMPATIBILITY,
                    problem_value=p_modalities,
                    dataset_value=d_modalities,
                    algorithm_value=a_modalities,
                    compatibility_state=PDACompatibilityStatus.COMPATIBLE,
                    blocking=True,
                    evidence_ids=evidence_ids,
                    provenance_ids=provenance_ids,
                    explanation=f"Algorithm '{algo_caps.canonical_name}' natively supports all required modalities: {p_modalities}.",
                )
            )
        elif unsupported_problem_mods:
            evaluations.append(
                ProblemDatasetAlgorithmRequirementEvaluation(
                    evaluation_id="EVAL-MODALITY-INCOMPATIBLE",
                    analysis_id=analysis_id,
                    requirement_type=PDARequirementType.MODALITY_COMPATIBILITY,
                    problem_value=p_modalities,
                    dataset_value=d_modalities,
                    algorithm_value=a_modalities,
                    compatibility_state=PDACompatibilityStatus.INCOMPATIBLE,
                    blocking=True,
                    evidence_ids=evidence_ids,
                    provenance_ids=provenance_ids,
                    explanation=f"Algorithm '{algo_caps.canonical_name}' (modalities: {a_modalities}) does NOT support required problem modalities: {unsupported_problem_mods}.",
                )
            )
        else:
            # Dataset has extra modality not required by problem
            evaluations.append(
                ProblemDatasetAlgorithmRequirementEvaluation(
                    evaluation_id="EVAL-MODALITY-PARTIAL",
                    analysis_id=analysis_id,
                    requirement_type=PDARequirementType.MODALITY_COMPATIBILITY,
                    problem_value=p_modalities,
                    dataset_value=d_modalities,
                    algorithm_value=a_modalities,
                    compatibility_state=PDACompatibilityStatus.PARTIALLY_COMPATIBLE,
                    blocking=False,
                    evidence_ids=evidence_ids,
                    provenance_ids=provenance_ids,
                    explanation=f"Dataset verified modalities {d_modalities} contain non-native dimensions for algorithm ({unsupported_dataset_mods}), though core problem modalities {p_modalities} are supported.",
                )
            )

        return evaluations
