"""
Phase 26: Feature Evaluator.
Evaluates individual feature compatibility, feature types, encoding requirements,
and enforces strict protections against identifier confusion.
"""

from typing import List, Tuple, Dict, Any
from src.ml.problem_dataset_algorithm.pda_enums import PDACompatibilityStatus, PDARequirementType
from src.ml.problem_dataset_algorithm.pda_schemas import (
    ProblemDatasetAlgorithmRequirementEvaluation,
    PDAFeatureEvaluation,
)
from src.ml.problem_dataset_algorithm.requirement_extractor import ExtractedProblemRequirements
from src.ml.problem_dataset_algorithm.dataset_adapter import ExtractedDatasetFacts
from src.ml.problem_dataset_algorithm.algorithm_adapter import ExtractedAlgorithmCapabilities

# Identifier tokens that must NOT masquerade as conceptual features
IDENTIFIER_TOKENS = ["_id", "_identifier", "_key", "_guid", "_hash", "_code", "id", "guid", "uuid", "hash"]
PROHIBITED_FEATURE_SURROGATES = {
    "customer": ["customer_id", "cust_id", "user_id", "client_id"],
    "transaction_amount": ["transaction_id", "txn_id"],
    "location": ["location_id", "loc_id", "zip_id", "geo_id"],
    "target": ["prediction", "probability", "predicted_label", "score"],
    "usage_history": ["usage_count", "call_count"],
}


class FeatureEvaluator:
    """Evaluates feature-level compatibility and categorical encoding prerequisites."""

    @staticmethod
    def evaluate(
        analysis_id: str,
        problem_reqs: ExtractedProblemRequirements,
        dataset_facts: ExtractedDatasetFacts,
        algo_caps: ExtractedAlgorithmCapabilities,
    ) -> Tuple[List[ProblemDatasetAlgorithmRequirementEvaluation], List[PDAFeatureEvaluation]]:
        req_evaluations: List[ProblemDatasetAlgorithmRequirementEvaluation] = []
        feat_evaluations: List[PDAFeatureEvaluation] = []

        evidence_ids = list(set(dataset_facts.evidence_ids + algo_caps.evidence_ids))
        provenance_ids = list(set(dataset_facts.provenance_ids + algo_caps.provenance_ids))

        has_categorical_dataset = False
        has_identifier_risk = False
        unmatched_features = []
        partial_features = []

        # Evaluate individual required features
        for rf in problem_reqs.features_required:
            fname = rf.get("feature_name") or rf.get("name", "UNNAMED_FEATURE")
            ftype = rf.get("expected_data_type") or rf.get("data_type", "NUMERICAL")
            fconcept = (rf.get("concept") or rf.get("semantic_role") or fname).lower()

            # Find in dataset feature columns
            matched_col = None
            is_surrogate_risk = False

            # Check if any candidate column in dataset is an identifier trying to satisfy this concept
            for cname, cinfo in dataset_facts.feature_columns.items():
                cname_lower = cname.lower()
                # Check for surrogate risk
                for concept_key, surrogates in PROHIBITED_FEATURE_SURROGATES.items():
                    if concept_key in fconcept and any(s in cname_lower for s in surrogates):
                        if cname_lower not in fconcept:  # e.g., customer_id attempting to satisfy customer
                            is_surrogate_risk = True
                            has_identifier_risk = True

                if cname_lower == fname.lower() or cname_lower in fname.lower():
                    matched_col = cinfo
                    break

            if is_surrogate_risk:
                feat_evaluations.append(
                    PDAFeatureEvaluation(
                        feature_name=fname,
                        problem_feature_type=ftype,
                        dataset_feature_type="IDENTIFIER",
                        algorithm_feature_support="NOT_APPLICABLE",
                        feature_match_type="NO_MATCH",
                        compatibility_state=PDACompatibilityStatus.INCOMPATIBLE,
                        is_identifier_risk=True,
                        evidence_ids=evidence_ids,
                        explanation=f"Identifier column '{fname}' rejected as surrogate for conceptual feature '{fconcept}'. Identifiers cannot satisfy domain features.",
                    )
                )
                continue

            if matched_col:
                col_type = matched_col.get("inferred_type", ftype)
                if col_type in ["CATEGORICAL", "STRING", "TEXT"]:
                    has_categorical_dataset = True

                if (ftype == "NUMERICAL" or col_type == "NUMERICAL") and ("UNKNOWN" in str(algo_caps.numerical_support)):
                    f_compat = PDACompatibilityStatus.INSUFFICIENT_EVIDENCE
                    f_supp = "UNKNOWN"
                elif col_type in algo_caps.supported_feature_types:
                    f_compat = PDACompatibilityStatus.COMPATIBLE
                    f_supp = "SUPPORTED"
                else:
                    f_compat = PDACompatibilityStatus.CONDITIONAL
                    f_supp = "CONDITIONAL"

                feat_evaluations.append(
                    PDAFeatureEvaluation(
                        feature_name=fname,
                        problem_feature_type=ftype,
                        dataset_feature_type=col_type,
                        algorithm_feature_support=f_supp,
                        feature_match_type="EXACT_MATCH",
                        compatibility_state=f_compat,
                        is_identifier_risk=False,
                        evidence_ids=evidence_ids,
                        explanation=f"Feature '{fname}' verified in dataset with inferred type '{col_type}'.",
                    )
                )
            else:
                # Check match status from Phase 23
                if dataset_facts.match_status == "PARTIALLY_COMPATIBLE":
                    partial_features.append(fname)
                    feat_evaluations.append(
                        PDAFeatureEvaluation(
                            feature_name=fname,
                            problem_feature_type=ftype,
                            dataset_feature_type="UNVERIFIED",
                            algorithm_feature_support="UNKNOWN",
                            feature_match_type="PARTIAL_MATCH",
                            compatibility_state=PDACompatibilityStatus.PARTIALLY_COMPATIBLE,
                            is_identifier_risk=False,
                            evidence_ids=evidence_ids,
                            explanation=f"Feature '{fname}' is only partially matched in dataset match record.",
                        )
                    )
                else:
                    unmatched_features.append(fname)
                    feat_evaluations.append(
                        PDAFeatureEvaluation(
                            feature_name=fname,
                            problem_feature_type=ftype,
                            dataset_feature_type="MISSING",
                            algorithm_feature_support="UNKNOWN",
                            feature_match_type="NO_MATCH",
                            compatibility_state=PDACompatibilityStatus.INCOMPATIBLE,
                            is_identifier_risk=False,
                            evidence_ids=evidence_ids,
                            explanation=f"Required feature '{fname}' was not found or verified in dataset evidence.",
                        )
                    )

        # Check if algorithm requires numerical input while dataset contains categorical features
        if has_categorical_dataset and (algo_caps.categorical_requires_encoding or "CATEGORICAL" not in algo_caps.supported_feature_types or algo_caps.categorical_support == "CONDITIONAL"):
            req_evaluations.append(
                ProblemDatasetAlgorithmRequirementEvaluation(
                    evaluation_id="EVAL-ENCODING-PREREQUISITE",
                    analysis_id=analysis_id,
                    requirement_type=PDARequirementType.ENCODING_COMPATIBILITY,
                    problem_value="CATEGORICAL_FEATURES_PRESENT",
                    dataset_value="CATEGORICAL_VERIFIED",
                    algorithm_value=algo_caps.supported_feature_types,
                    compatibility_state=PDACompatibilityStatus.CONDITIONAL,
                    blocking=False,
                    evidence_ids=evidence_ids,
                    provenance_ids=provenance_ids,
                    explanation=f"Algorithm '{algo_caps.canonical_name}' requires categorical encoding. Categorical features in dataset require explicit one-hot or target encoding prior to fitting.",
                    prerequisites=["Explicit categorical encoding (One-Hot / Target / Ordinal) required before training."],
                )
            )

        # Feature type compatibility summary evaluation
        if has_identifier_risk:
            req_evaluations.append(
                ProblemDatasetAlgorithmRequirementEvaluation(
                    evaluation_id="EVAL-FEATURE-IDENTIFIER-RISK",
                    analysis_id=analysis_id,
                    requirement_type=PDARequirementType.FEATURE_TYPE_COMPATIBILITY,
                    problem_value="CONCEPTUAL_FEATURES",
                    dataset_value="IDENTIFIER_SURROGATE_DETECTED",
                    algorithm_value="N/A",
                    compatibility_state=PDACompatibilityStatus.INCOMPATIBLE,
                    blocking=True,
                    evidence_ids=evidence_ids,
                    provenance_ids=provenance_ids,
                    explanation="Identifier columns detected attempting to satisfy conceptual problem features. Rejecting surrogate mapping.",
                )
            )
        elif unmatched_features:
            req_evaluations.append(
                ProblemDatasetAlgorithmRequirementEvaluation(
                    evaluation_id="EVAL-FEATURE-UNMATCHED",
                    analysis_id=analysis_id,
                    requirement_type=PDARequirementType.FEATURE_TYPE_COMPATIBILITY,
                    problem_value=f"REQUIRED: {unmatched_features}",
                    dataset_value="MISSING_IN_DATASET",
                    algorithm_value=algo_caps.supported_feature_types,
                    compatibility_state=PDACompatibilityStatus.INCOMPATIBLE,
                    blocking=True,
                    evidence_ids=evidence_ids,
                    provenance_ids=provenance_ids,
                    explanation=f"Required features {unmatched_features} are missing in dataset evidence.",
                )
            )
        elif partial_features:
            req_evaluations.append(
                ProblemDatasetAlgorithmRequirementEvaluation(
                    evaluation_id="EVAL-FEATURE-PARTIAL",
                    analysis_id=analysis_id,
                    requirement_type=PDARequirementType.FEATURE_TYPE_COMPATIBILITY,
                    problem_value=f"PARTIAL: {partial_features}",
                    dataset_value="PARTIALLY_MATCHED",
                    algorithm_value=algo_caps.supported_feature_types,
                    compatibility_state=PDACompatibilityStatus.PARTIALLY_COMPATIBLE,
                    blocking=False,
                    evidence_ids=evidence_ids,
                    provenance_ids=provenance_ids,
                    explanation=f"Features {partial_features} are only partially matched in dataset.",
                )
            )
        elif any(f.compatibility_state == PDACompatibilityStatus.INSUFFICIENT_EVIDENCE for f in feat_evaluations) or "UNKNOWN" in str(algo_caps.numerical_support):
            req_evaluations.append(
                ProblemDatasetAlgorithmRequirementEvaluation(
                    evaluation_id="EVAL-FEATURE-INSUFFICIENT",
                    analysis_id=analysis_id,
                    requirement_type=PDARequirementType.FEATURE_TYPE_COMPATIBILITY,
                    problem_value=problem_reqs.feature_types,
                    dataset_value="FEATURE_TYPE_CAPABILITY_UNKNOWN",
                    algorithm_value=algo_caps.supported_feature_types,
                    compatibility_state=PDACompatibilityStatus.INSUFFICIENT_EVIDENCE,
                    blocking=True,
                    evidence_ids=evidence_ids,
                    provenance_ids=provenance_ids,
                    explanation=f"Algorithm capability for required feature data types is UNKNOWN or unverified.",
                    unresolved_questions=["Are numerical or categorical feature types supported natively by this algorithm?"],
                )
            )
        else:
            req_evaluations.append(
                ProblemDatasetAlgorithmRequirementEvaluation(
                    evaluation_id="EVAL-FEATURE-COMPATIBLE",
                    analysis_id=analysis_id,
                    requirement_type=PDARequirementType.FEATURE_TYPE_COMPATIBILITY,
                    problem_value=problem_reqs.feature_types,
                    dataset_value="VERIFIED_COMPATIBLE",
                    algorithm_value=algo_caps.supported_feature_types,
                    compatibility_state=PDACompatibilityStatus.COMPATIBLE,
                    blocking=True,
                    evidence_ids=evidence_ids,
                    provenance_ids=provenance_ids,
                    explanation=f"Feature requirements are satisfied and compatible with algorithm '{algo_caps.canonical_name}'.",
                )
            )

        return req_evaluations, feat_evaluations
