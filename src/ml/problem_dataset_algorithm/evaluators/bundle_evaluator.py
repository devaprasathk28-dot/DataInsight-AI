"""
Phase 26: Dataset Bundle Evaluator.
Evaluates multi-dataset bundle relationships, join key evidence, cardinality risks,
granularity, and governance compatibility against algorithm capabilities.
Does NOT perform dataset joins or automated transformations.
"""

from typing import List
from src.ml.problem_dataset_algorithm.pda_enums import PDACompatibilityStatus, PDARequirementType
from src.ml.problem_dataset_algorithm.pda_schemas import ProblemDatasetAlgorithmRequirementEvaluation
from src.ml.problem_dataset_algorithm.requirement_extractor import ExtractedProblemRequirements
from src.ml.problem_dataset_algorithm.dataset_adapter import ExtractedDatasetFacts
from src.ml.problem_dataset_algorithm.algorithm_adapter import ExtractedAlgorithmCapabilities


class BundleEvaluator:
    """Evaluates multi-dataset bundle compatibility dimensions."""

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

        # If no bundle is present, bundle evaluation is NOT_APPLICABLE
        if not dataset_facts.bundle_id or not dataset_facts.bundle_status:
            return evaluations

        # 1. BUNDLE OVERALL STATUS EVALUATION
        b_status = dataset_facts.bundle_status
        if b_status == "BUNDLE_COMPATIBLE":
            evaluations.append(
                ProblemDatasetAlgorithmRequirementEvaluation(
                    evaluation_id="EVAL-BUNDLE-STATUS",
                    analysis_id=analysis_id,
                    requirement_type=PDARequirementType.BUNDLE_RELATIONSHIP_COMPATIBILITY,
                    problem_value="MULTI_DATASET_BUNDLE",
                    dataset_value=b_status,
                    algorithm_value="N/A",
                    compatibility_state=PDACompatibilityStatus.COMPATIBLE,
                    blocking=True,
                    evidence_ids=evidence_ids,
                    provenance_ids=provenance_ids,
                    explanation=f"Dataset bundle '{dataset_facts.bundle_id}' is verified compatible across member roles and join keys.",
                )
            )
        elif b_status == "BUNDLE_CONDITIONAL":
            evaluations.append(
                ProblemDatasetAlgorithmRequirementEvaluation(
                    evaluation_id="EVAL-BUNDLE-STATUS",
                    analysis_id=analysis_id,
                    requirement_type=PDARequirementType.BUNDLE_RELATIONSHIP_COMPATIBILITY,
                    problem_value="MULTI_DATASET_BUNDLE",
                    dataset_value=b_status,
                    algorithm_value="N/A",
                    compatibility_state=PDACompatibilityStatus.CONDITIONAL,
                    blocking=False,
                    evidence_ids=evidence_ids,
                    provenance_ids=provenance_ids,
                    explanation=f"Dataset bundle '{dataset_facts.bundle_id}' has conditional compatibility (e.g. required deduplication or lookup join steps).",
                    prerequisites=["Execute non-executing bundle alignment plan before feature extraction."],
                )
            )
        elif b_status == "BUNDLE_INSUFFICIENT_EVIDENCE":
            evaluations.append(
                ProblemDatasetAlgorithmRequirementEvaluation(
                    evaluation_id="EVAL-BUNDLE-STATUS",
                    analysis_id=analysis_id,
                    requirement_type=PDARequirementType.BUNDLE_RELATIONSHIP_COMPATIBILITY,
                    problem_value="MULTI_DATASET_BUNDLE",
                    dataset_value=b_status,
                    algorithm_value="N/A",
                    compatibility_state=PDACompatibilityStatus.INSUFFICIENT_EVIDENCE,
                    blocking=True,
                    evidence_ids=evidence_ids,
                    provenance_ids=provenance_ids,
                    explanation=f"Dataset bundle '{dataset_facts.bundle_id}' contains unverified join relationships or unknown schema linkages.",
                    unresolved_questions=["Are join keys between primary and supplementary members verified with 1:1 or N:1 cardinality?"],
                )
            )
        elif b_status == "BUNDLE_INCOMPATIBLE":
            evaluations.append(
                ProblemDatasetAlgorithmRequirementEvaluation(
                    evaluation_id="EVAL-BUNDLE-STATUS",
                    analysis_id=analysis_id,
                    requirement_type=PDARequirementType.BUNDLE_RELATIONSHIP_COMPATIBILITY,
                    problem_value="MULTI_DATASET_BUNDLE",
                    dataset_value=b_status,
                    algorithm_value="N/A",
                    compatibility_state=PDACompatibilityStatus.INCOMPATIBLE,
                    blocking=True,
                    evidence_ids=evidence_ids,
                    provenance_ids=provenance_ids,
                    explanation=f"Dataset bundle '{dataset_facts.bundle_id}' is marked INCOMPATIBLE due to broken joins, conflicting granularity, or license incompatibilities.",
                )
            )
        else:
            evaluations.append(
                ProblemDatasetAlgorithmRequirementEvaluation(
                    evaluation_id="EVAL-BUNDLE-STATUS",
                    analysis_id=analysis_id,
                    requirement_type=PDARequirementType.BUNDLE_RELATIONSHIP_COMPATIBILITY,
                    problem_value="MULTI_DATASET_BUNDLE",
                    dataset_value=b_status,
                    algorithm_value="N/A",
                    compatibility_state=PDACompatibilityStatus.PARTIALLY_COMPATIBLE,
                    blocking=False,
                    evidence_ids=evidence_ids,
                    provenance_ids=provenance_ids,
                    explanation=f"Dataset bundle '{dataset_facts.bundle_id}' has partial member alignment.",
                )
            )

        # 2. JOIN CARDINALITY & RISK CHECK
        has_m2m = (
            any("MANY_TO_MANY" in str(r) for r in dataset_facts.bundle_risks)
            or dataset_facts.bundle_join_cardinality == "MANY_TO_MANY"
            or any("MANY_TO_MANY" in str(getattr(r, "value", str(r))) for r in dataset_facts.bundle_risks)
        )
        if has_m2m:
            evaluations.append(
                ProblemDatasetAlgorithmRequirementEvaluation(
                    evaluation_id="EVAL-BUNDLE-CARDINALITY-RISK",
                    analysis_id=analysis_id,
                    requirement_type=PDARequirementType.BUNDLE_GRANULARITY_COMPATIBILITY,
                    problem_value="MANY_TO_MANY_RELATIONSHIP",
                    dataset_value="MANY_TO_MANY_RISK",
                    algorithm_value="N/A",
                    compatibility_state=PDACompatibilityStatus.CONDITIONAL,
                    blocking=False,
                    evidence_ids=evidence_ids,
                    provenance_ids=provenance_ids,
                    explanation="Bundle join evaluation identified MANY_TO_MANY risk, which can create row duplication and target distortion if joined directly without aggregation.",
                    prerequisites=["Aggregate supplementary candidate on primary key prior to joining."],
                )
            )

        return evaluations
