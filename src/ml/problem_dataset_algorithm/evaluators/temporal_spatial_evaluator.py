"""
Phase 26: Temporal & Spatial Evaluator.
Evaluates temporal and spatial compatibility.
Enforces critical invariants:
- Timestamp existence != verified TIME_SERIES modality.
- Forecasting task requires verified repeated temporal sequence.
- Latitude/Longitude columns alone do not establish complete spatial alignment.
"""

from typing import List
from src.ml.problem_dataset_algorithm.pda_enums import PDACompatibilityStatus, PDARequirementType
from src.ml.problem_dataset_algorithm.pda_schemas import ProblemDatasetAlgorithmRequirementEvaluation
from src.ml.problem_dataset_algorithm.requirement_extractor import ExtractedProblemRequirements
from src.ml.problem_dataset_algorithm.dataset_adapter import ExtractedDatasetFacts
from src.ml.problem_dataset_algorithm.algorithm_adapter import ExtractedAlgorithmCapabilities


class TemporalSpatialEvaluator:
    """Evaluates temporal sequence, forecasting, and spatial compatibility."""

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

        # 1. TEMPORAL EVALUATION
        if problem_reqs.temporal_required or problem_reqs.task_type in ["TIME_SERIES_FORECASTING", "SEQUENCE_PREDICTION"]:
            # Check dataset temporal evidence
            if not dataset_facts.temporal_verified and not dataset_facts.temporal_column:
                evaluations.append(
                    ProblemDatasetAlgorithmRequirementEvaluation(
                        evaluation_id="EVAL-TEMPORAL-MISSING",
                        analysis_id=analysis_id,
                        requirement_type=PDARequirementType.TEMPORAL_COMPATIBILITY,
                        problem_value="TEMPORAL_SEQUENCE_REQUIRED",
                        dataset_value="NO_TEMPORAL_EVIDENCE",
                        algorithm_value=algo_caps.temporal_support,
                        compatibility_state=PDACompatibilityStatus.INCOMPATIBLE,
                        blocking=True,
                        evidence_ids=evidence_ids,
                        provenance_ids=provenance_ids,
                        explanation="Problem requires temporal sequence or time-series forecasting, but dataset lacks verified temporal evidence.",
                    )
                )
            elif dataset_facts.temporal_column and not dataset_facts.is_sequential_verified:
                # Timestamp exists, but repeated sequential observations are not verified
                evaluations.append(
                    ProblemDatasetAlgorithmRequirementEvaluation(
                        evaluation_id="EVAL-TEMPORAL-UNVERIFIED-SEQUENCE",
                        analysis_id=analysis_id,
                        requirement_type=PDARequirementType.TEMPORAL_COMPATIBILITY,
                        problem_value="TEMPORAL_SEQUENCE_REQUIRED",
                        dataset_value=f"TIMESTAMP_PRESENT ({dataset_facts.temporal_column})_BUT_SEQUENCE_UNVERIFIED",
                        algorithm_value=algo_caps.temporal_support,
                        compatibility_state=PDACompatibilityStatus.INSUFFICIENT_EVIDENCE,
                        blocking=True,
                        evidence_ids=evidence_ids,
                        provenance_ids=provenance_ids,
                        explanation="A timestamp column is present in the dataset, but repeated sequential observations, uniform frequency, and temporal ordering are UNKNOWN or unverified.",
                        unresolved_questions=[
                            "Is the dataset strictly ordered and sampled at regular time intervals?",
                            "Are observations guaranteed free from lookahead leakage across temporal splits?"
                        ],
                    )
                )
            elif algo_caps.temporal_support == "NOT_SUPPORTED" and problem_reqs.task_type in ["TIME_SERIES_FORECASTING", "SEQUENCE_PREDICTION"]:
                evaluations.append(
                    ProblemDatasetAlgorithmRequirementEvaluation(
                        evaluation_id="EVAL-TEMPORAL-ALGO-INCOMPATIBLE",
                        analysis_id=analysis_id,
                        requirement_type=PDARequirementType.TEMPORAL_COMPATIBILITY,
                        problem_value="TIME_SERIES_FORECASTING",
                        dataset_value="SEQUENTIAL_VERIFIED",
                        algorithm_value=algo_caps.temporal_support,
                        compatibility_state=PDACompatibilityStatus.INCOMPATIBLE,
                        blocking=True,
                        evidence_ids=evidence_ids,
                        provenance_ids=provenance_ids,
                        explanation=f"Algorithm '{algo_caps.canonical_name}' does not support native temporal sequences or time-series forecasting.",
                    )
                )
            elif algo_caps.temporal_support == "UNKNOWN":
                evaluations.append(
                    ProblemDatasetAlgorithmRequirementEvaluation(
                        evaluation_id="EVAL-TEMPORAL-ALGO-UNKNOWN",
                        analysis_id=analysis_id,
                        requirement_type=PDARequirementType.TEMPORAL_COMPATIBILITY,
                        problem_value="TEMPORAL_SUPPORT_REQUIRED",
                        dataset_value="SEQUENTIAL_VERIFIED",
                        algorithm_value="UNKNOWN",
                        compatibility_state=PDACompatibilityStatus.INSUFFICIENT_EVIDENCE,
                        blocking=True,
                        evidence_ids=evidence_ids,
                        provenance_ids=provenance_ids,
                        explanation=f"Temporal sequence handling capability is UNKNOWN for algorithm '{algo_caps.canonical_name}'.",
                    )
                )
            else:
                evaluations.append(
                    ProblemDatasetAlgorithmRequirementEvaluation(
                        evaluation_id="EVAL-TEMPORAL-COMPATIBLE",
                        analysis_id=analysis_id,
                        requirement_type=PDARequirementType.TEMPORAL_COMPATIBILITY,
                        problem_value="TEMPORAL_VERIFIED",
                        dataset_value="SEQUENTIAL_VERIFIED",
                        algorithm_value=algo_caps.temporal_support,
                        compatibility_state=PDACompatibilityStatus.COMPATIBLE,
                        blocking=True,
                        evidence_ids=evidence_ids,
                        provenance_ids=provenance_ids,
                        explanation=f"Temporal sequence requirements and algorithm capabilities are verified compatible.",
                    )
                )

        # 2. SPATIAL EVALUATION
        if problem_reqs.spatial_required:
            if not dataset_facts.spatial_verified and not dataset_facts.spatial_column:
                evaluations.append(
                    ProblemDatasetAlgorithmRequirementEvaluation(
                        evaluation_id="EVAL-SPATIAL-MISSING",
                        analysis_id=analysis_id,
                        requirement_type=PDARequirementType.SPATIAL_COMPATIBILITY,
                        problem_value="SPATIAL_PROFILE_REQUIRED",
                        dataset_value="NO_SPATIAL_EVIDENCE",
                        algorithm_value=algo_caps.spatial_support,
                        compatibility_state=PDACompatibilityStatus.INCOMPATIBLE,
                        blocking=True,
                        evidence_ids=evidence_ids,
                        provenance_ids=provenance_ids,
                        explanation="Problem requires spatial features/geometry, but dataset lacks verified spatial evidence.",
                    )
                )
            elif dataset_facts.spatial_column and not dataset_facts.spatial_verified:
                evaluations.append(
                    ProblemDatasetAlgorithmRequirementEvaluation(
                        evaluation_id="EVAL-SPATIAL-UNVERIFIED",
                        analysis_id=analysis_id,
                        requirement_type=PDARequirementType.SPATIAL_COMPATIBILITY,
                        problem_value="SPATIAL_PROFILE_REQUIRED",
                        dataset_value=f"COORDINATES_PRESENT ({dataset_facts.spatial_column})_CRS_UNVERIFIED",
                        algorithm_value=algo_caps.spatial_support,
                        compatibility_state=PDACompatibilityStatus.INSUFFICIENT_EVIDENCE,
                        blocking=True,
                        evidence_ids=evidence_ids,
                        provenance_ids=provenance_ids,
                        explanation="Coordinate columns detected, but coordinate reference system (CRS) and spatial topology alignment are unverified.",
                    )
                )
            else:
                evaluations.append(
                    ProblemDatasetAlgorithmRequirementEvaluation(
                        evaluation_id="EVAL-SPATIAL-COMPATIBLE",
                        analysis_id=analysis_id,
                        requirement_type=PDARequirementType.SPATIAL_COMPATIBILITY,
                        problem_value="SPATIAL_VERIFIED",
                        dataset_value="SPATIAL_VERIFIED",
                        algorithm_value=algo_caps.spatial_support,
                        compatibility_state=PDACompatibilityStatus.COMPATIBLE,
                        blocking=True,
                        evidence_ids=evidence_ids,
                        provenance_ids=provenance_ids,
                        explanation="Spatial requirements verified compatible.",
                    )
                )

        return evaluations
