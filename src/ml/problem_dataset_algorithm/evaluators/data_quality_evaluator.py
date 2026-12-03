"""
Phase 26: Data Quality & Preprocessing Prerequisite Evaluator.
Evaluates missing value handling, feature scaling prerequisites, sample size requirements,
and interpretability constraints.
"""

from typing import List, Tuple
from src.ml.problem_dataset_algorithm.pda_enums import PDACompatibilityStatus, PDARequirementType
from src.ml.problem_dataset_algorithm.pda_schemas import (
    ProblemDatasetAlgorithmRequirementEvaluation,
    PDACapabilityEvaluation,
)
from src.ml.problem_dataset_algorithm.requirement_extractor import ExtractedProblemRequirements
from src.ml.problem_dataset_algorithm.dataset_adapter import ExtractedDatasetFacts
from src.ml.problem_dataset_algorithm.algorithm_adapter import ExtractedAlgorithmCapabilities


class DataQualityEvaluator:
    """Evaluates missing values, scaling, sample size, and interpretability requirements."""

    @staticmethod
    def evaluate(
        analysis_id: str,
        problem_reqs: ExtractedProblemRequirements,
        dataset_facts: ExtractedDatasetFacts,
        algo_caps: ExtractedAlgorithmCapabilities,
    ) -> Tuple[List[ProblemDatasetAlgorithmRequirementEvaluation], List[PDACapabilityEvaluation]]:
        req_evaluations: List[ProblemDatasetAlgorithmRequirementEvaluation] = []
        cap_evaluations: List[PDACapabilityEvaluation] = []

        evidence_ids = list(set(dataset_facts.evidence_ids + algo_caps.evidence_ids))
        provenance_ids = list(set(dataset_facts.provenance_ids + algo_caps.provenance_ids))

        # 1. MISSING VALUES COMPATIBILITY
        missing_behavior = algo_caps.missing_value_behavior
        has_missing = dataset_facts.has_missing_values or dataset_facts.missing_percentage > 0.0

        if has_missing:
            if missing_behavior in ["NATIVE_SUPPORT", "HANDLED_NATIVELY"]:
                mv_state = PDACompatibilityStatus.COMPATIBLE
                mv_expl = f"Dataset contains missing values ({dataset_facts.missing_percentage:.1f}%), which algorithm '{algo_caps.canonical_name}' supports natively."
                prereqs = []
            elif missing_behavior in ["NOT_SUPPORTED", "ERROR", "REQUIRES_IMPUTATION"]:
                mv_state = PDACompatibilityStatus.CONDITIONAL
                mv_expl = f"Dataset contains missing values ({dataset_facts.missing_percentage:.1f}%), but algorithm '{algo_caps.canonical_name}' does NOT support missing values natively. Requires explicit imputation."
                prereqs = ["Missing value imputation (mean/median/iterative) is required before model fitting."]
            elif missing_behavior == "UNKNOWN":
                mv_state = PDACompatibilityStatus.INSUFFICIENT_EVIDENCE
                mv_expl = f"Missing value handling behavior is UNKNOWN for algorithm '{algo_caps.canonical_name}'."
                prereqs = []
            else:
                mv_state = PDACompatibilityStatus.CONDITIONAL
                mv_expl = f"Algorithm '{algo_caps.canonical_name}' missing value handling is '{missing_behavior}'. Preprocessing required."
                prereqs = ["Verify missing value preprocessing pipeline."]

            req_evaluations.append(
                ProblemDatasetAlgorithmRequirementEvaluation(
                    evaluation_id="EVAL-MISSING-VALUES",
                    analysis_id=analysis_id,
                    requirement_type=PDARequirementType.MISSING_VALUES_COMPATIBILITY,
                    problem_value="MISSING_VALUES_ALLOWED" if problem_reqs.missing_values_allowed else "MINIMIZE_MISSING",
                    dataset_value=f"MISSING_OBSERVED ({dataset_facts.missing_percentage:.1f}%)",
                    algorithm_value=missing_behavior,
                    compatibility_state=mv_state,
                    blocking=False,
                    evidence_ids=evidence_ids,
                    provenance_ids=provenance_ids,
                    explanation=mv_expl,
                    prerequisites=prereqs,
                )
            )

            cap_evaluations.append(
                PDACapabilityEvaluation(
                    dimension="MISSING_VALUES",
                    required_capability="MISSING_VALUE_HANDLING",
                    observed_dataset_property=f"{dataset_facts.missing_percentage:.1f}% missing values",
                    algorithm_capability_state=missing_behavior,
                    compatibility_state=mv_state,
                    evidence_ids=evidence_ids,
                    explanation=mv_expl,
                )
            )
        else:
            req_evaluations.append(
                ProblemDatasetAlgorithmRequirementEvaluation(
                    evaluation_id="EVAL-MISSING-VALUES-CLEAN",
                    analysis_id=analysis_id,
                    requirement_type=PDARequirementType.MISSING_VALUES_COMPATIBILITY,
                    problem_value="N/A",
                    dataset_value="NO_MISSING_VALUES",
                    algorithm_value=missing_behavior,
                    compatibility_state=PDACompatibilityStatus.COMPATIBLE,
                    blocking=False,
                    evidence_ids=evidence_ids,
                    provenance_ids=provenance_ids,
                    explanation="No missing values observed in dataset evidence.",
                )
            )

        # 2. SCALING & NORMALIZATION COMPATIBILITY
        scaling_req = algo_caps.scaling_required
        if scaling_req in ["REQUIRED", "MANDATORY", "HIGHLY_RECOMMENDED", "SENSITIVE"]:
            req_evaluations.append(
                ProblemDatasetAlgorithmRequirementEvaluation(
                    evaluation_id="EVAL-SCALING-PREREQUISITE",
                    analysis_id=analysis_id,
                    requirement_type=PDARequirementType.SCALING_COMPATIBILITY,
                    problem_value="NUMERICAL_FEATURES",
                    dataset_value="RAW_SCALES",
                    algorithm_value=scaling_req,
                    compatibility_state=PDACompatibilityStatus.CONDITIONAL,
                    blocking=False,
                    evidence_ids=evidence_ids,
                    provenance_ids=provenance_ids,
                    explanation=f"Algorithm '{algo_caps.canonical_name}' is sensitive to feature scales ({scaling_req}). Feature standardization (StandardScaler / RobustScaler) is an operational prerequisite.",
                    prerequisites=["Feature normalization and scaling (StandardScaler / RobustScaler) required prior to model training."],
                )
            )
            cap_evaluations.append(
                PDACapabilityEvaluation(
                    dimension="FEATURE_SCALING",
                    required_capability="SCALE_INVARIANCE",
                    observed_dataset_property="Unscaled numeric features",
                    algorithm_capability_state=scaling_req,
                    compatibility_state=PDACompatibilityStatus.CONDITIONAL,
                    evidence_ids=evidence_ids,
                    explanation=f"Scaling requirement '{scaling_req}' establishes a conditional preprocessing dependency.",
                )
            )
        else:
            req_evaluations.append(
                ProblemDatasetAlgorithmRequirementEvaluation(
                    evaluation_id="EVAL-SCALING-INVARIANT",
                    analysis_id=analysis_id,
                    requirement_type=PDARequirementType.SCALING_COMPATIBILITY,
                    problem_value="NUMERICAL_FEATURES",
                    dataset_value="RAW_SCALES",
                    algorithm_value=scaling_req,
                    compatibility_state=PDACompatibilityStatus.COMPATIBLE,
                    blocking=False,
                    evidence_ids=evidence_ids,
                    provenance_ids=provenance_ids,
                    explanation=f"Algorithm '{algo_caps.canonical_name}' is invariant to monotonic feature scaling ({scaling_req}).",
                )
            )

        # 3. SAMPLE SIZE COMPATIBILITY
        if dataset_facts.sample_count is not None:
            if dataset_facts.sample_count < 50 or (problem_reqs.sample_size_min and dataset_facts.sample_count < problem_reqs.sample_size_min):
                sz_state = PDACompatibilityStatus.INSUFFICIENT_EVIDENCE
                sz_expl = f"Observed sample count ({dataset_facts.sample_count}) is insufficient for statistically robust training."
            else:
                sz_state = PDACompatibilityStatus.COMPATIBLE
                sz_expl = f"Sample count ({dataset_facts.sample_count}) satisfies dataset requirements."

            req_evaluations.append(
                ProblemDatasetAlgorithmRequirementEvaluation(
                    evaluation_id="EVAL-SAMPLE-SIZE",
                    analysis_id=analysis_id,
                    requirement_type=PDARequirementType.DATA_QUALITY_COMPATIBILITY,
                    problem_value=f"MIN_SAMPLES: {problem_reqs.sample_size_min or 50}",
                    dataset_value=f"OBSERVED: {dataset_facts.sample_count}",
                    algorithm_value="N/A",
                    compatibility_state=sz_state,
                    blocking=(sz_state != PDACompatibilityStatus.COMPATIBLE),
                    evidence_ids=evidence_ids,
                    provenance_ids=provenance_ids,
                    explanation=sz_expl,
                )
            )

        # 4. INTERPRETABILITY COMPATIBILITY
        if problem_reqs.interpretability_required:
            if algo_caps.inherently_interpretable:
                req_evaluations.append(
                    ProblemDatasetAlgorithmRequirementEvaluation(
                        evaluation_id="EVAL-INTERPRETABILITY-SATISFIED",
                        analysis_id=analysis_id,
                        requirement_type=PDARequirementType.EXPLAINABILITY_COMPATIBILITY,
                        problem_value="HIGH_INTERPRETABILITY_REQUIRED",
                        dataset_value="N/A",
                        algorithm_value="INHERENTLY_INTERPRETABLE",
                        compatibility_state=PDACompatibilityStatus.COMPATIBLE,
                        blocking=False,
                        evidence_ids=evidence_ids,
                        provenance_ids=provenance_ids,
                        explanation=f"Algorithm '{algo_caps.canonical_name}' is inherently interpretable, satisfying problem transparency constraint.",
                    )
                )
            else:
                req_evaluations.append(
                    ProblemDatasetAlgorithmRequirementEvaluation(
                        evaluation_id="EVAL-INTERPRETABILITY-POSTHOC",
                        analysis_id=analysis_id,
                        requirement_type=PDARequirementType.EXPLAINABILITY_COMPATIBILITY,
                        problem_value="HIGH_INTERPRETABILITY_REQUIRED",
                        dataset_value="N/A",
                        algorithm_value="OPAQUE_OR_ENSEMBLE",
                        compatibility_state=PDACompatibilityStatus.CONDITIONAL,
                        blocking=False,
                        evidence_ids=evidence_ids,
                        provenance_ids=provenance_ids,
                        explanation=f"Algorithm '{algo_caps.canonical_name}' is not inherently interpretable; requires post-hoc explainability methods ({algo_caps.local_explainability_methods}).",
                        prerequisites=["Post-hoc explainability (SHAP/TreeSHAP/LIME) required to satisfy interpretability constraint."],
                    )
                )

        return req_evaluations, cap_evaluations
