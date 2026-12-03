"""
Phase 27: Data Handling Suitability Evaluator.
Evaluates missing value handling, categorical feature processing, feature scaling,
and temporal/spatial domain support.
Distinguishes native support from mandatory preprocessing transformations.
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
from src.ml.problem_dataset_algorithm.pda_enums import PDACompatibilityStatus


class DataHandlingSuitabilityEvaluator(BaseSuitabilityEvaluator):
    """Evaluates algorithms against data handling criteria."""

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

        target_val = str(criterion.target_value).lower() if criterion.target_value else None

        if "missing" in crit_name:
            # Missing value handling
            native_missing = algorithm_record.get("supports_missing_values") if algorithm_record else None
            requires_imputation = algorithm_record.get("requires_imputation") if algorithm_record else None

            if native_missing is None and requires_imputation is None:
                alignment = CriterionAlignmentState.UNKNOWN
                observed = "UNKNOWN"
                explanation = f"Algorithm {algo_id} has undocumented missing value behavior."
                unresolved.append("Missing value handling capabilities unverified.")
            elif target_val in ["no_imputation", "native", "native_only", "no_mandatory_imputation"]:
                if native_missing is True:
                    alignment = CriterionAlignmentState.SATISFIED
                    observed = "NATIVE_MISSING_VALUE_SUPPORT"
                    explanation = f"Algorithm {algo_id} natively handles missing values without imputation."
                else:
                    alignment = CriterionAlignmentState.NOT_SATISFIED
                    observed = "REQUIRES_IMPUTATION"
                    explanation = f"Algorithm {algo_id} requires mandatory imputation preprocessing; does not satisfy 'no_mandatory_imputation'."
                    limitations.append("Mandatory imputation preprocessing required.")
            else:
                if native_missing is True:
                    alignment = CriterionAlignmentState.SATISFIED
                    observed = "NATIVE_MISSING_VALUE_SUPPORT"
                    explanation = f"Algorithm {algo_id} supports missing values natively."
                elif requires_imputation is True or native_missing is False:
                    alignment = CriterionAlignmentState.PARTIALLY_SATISFIED
                    observed = "REQUIRES_IMPUTATION"
                    explanation = f"Algorithm {algo_id} handles missing values via standard imputation preprocessing."
                    limitations.append("Requires data imputation pipeline step.")
                else:
                    alignment = CriterionAlignmentState.UNKNOWN
                    observed = "UNKNOWN"
                    explanation = f"Missing value handling behavior unverified for {algo_id}."

        elif "categorical" in crit_name:
            # Categorical feature handling
            native_cat = algorithm_record.get("supports_categorical_features") if algorithm_record else None
            
            if native_cat is None:
                alignment = CriterionAlignmentState.UNKNOWN
                observed = "UNKNOWN"
                explanation = f"Algorithm {algo_id} has undocumented categorical feature handling."
                unresolved.append("Categorical feature handling support unverified.")
            elif target_val in ["native", "native_only", "native_categorical_support"]:
                if native_cat is True or str(native_cat).upper() in ["NATIVE", "YES", "TRUE"]:
                    alignment = CriterionAlignmentState.SATISFIED
                    observed = "NATIVE_CATEGORICAL_SUPPORT"
                    explanation = f"Algorithm {algo_id} natively supports categorical features without prior encoding."
                else:
                    alignment = CriterionAlignmentState.NOT_SATISFIED
                    observed = "ENCODING_REQUIRED"
                    explanation = f"Algorithm {algo_id} requires encoding (e.g. one-hot, target encoding); native support unavailable."
                    limitations.append("Categorical encoding pipeline required.")
            else:
                if native_cat is True or str(native_cat).upper() in ["NATIVE", "YES", "TRUE"]:
                    alignment = CriterionAlignmentState.SATISFIED
                    observed = "NATIVE_CATEGORICAL_SUPPORT"
                    explanation = f"Algorithm {algo_id} supports categorical features natively."
                else:
                    alignment = CriterionAlignmentState.PARTIALLY_SATISFIED
                    observed = "ENCODING_REQUIRED"
                    explanation = f"Algorithm {algo_id} handles categorical features through standard preprocessing encoding."
                    limitations.append("Requires one-hot or target encoding transformation.")

        elif "scaling" in crit_name:
            # Scaling requirements
            scaling_req = algorithm_record.get("scaling_requirement") if algorithm_record else None
            if scaling_req is None:
                alignment = CriterionAlignmentState.UNKNOWN
                observed = "UNKNOWN"
                explanation = f"Algorithm {algo_id} has undocumented scaling sensitivity."
                unresolved.append("Feature scaling requirements unverified.")
            else:
                norm_scale = str(scaling_req).upper()
                observed = norm_scale
                if target_val in ["invariant", "no_scaling", "scale_invariant"]:
                    if norm_scale in ["INVARIANT", "NONE", "NOT_REQUIRED"]:
                        alignment = CriterionAlignmentState.SATISFIED
                        explanation = f"Algorithm {algo_id} is invariant to monotonic feature scaling."
                    else:
                        alignment = CriterionAlignmentState.NOT_SATISFIED
                        explanation = f"Algorithm {algo_id} requires feature scaling ({norm_scale}); does not satisfy scale invariance."
                        limitations.append("Requires StandardScaler or RobustScaler preprocessing.")
                else:
                    if norm_scale in ["INVARIANT", "NONE", "NOT_REQUIRED"]:
                        alignment = CriterionAlignmentState.SATISFIED
                        explanation = f"Algorithm {algo_id} does not require feature scaling."
                    else:
                        alignment = CriterionAlignmentState.PARTIALLY_SATISFIED
                        explanation = f"Algorithm {algo_id} requires feature scaling preprocessing ({norm_scale})."
                        limitations.append("Requires feature normalization or standardization.")

        elif "temporal" in crit_name:
            # Temporal support
            temporal_support = algorithm_record.get("supports_time_series") if algorithm_record else None
            if temporal_support is None:
                alignment = CriterionAlignmentState.UNKNOWN
                observed = "UNKNOWN"
                explanation = f"Algorithm {algo_id} has undocumented temporal auto-correlation support."
                unresolved.append("Temporal sequence capability unverified.")
            elif temporal_support is True or str(temporal_support).upper() in ["SUPPORTED", "YES", "TRUE"]:
                alignment = CriterionAlignmentState.SATISFIED
                observed = "TEMPORAL_AWARE"
                explanation = f"Algorithm {algo_id} provides native temporal sequence modeling."
            else:
                alignment = CriterionAlignmentState.NOT_SATISFIED
                observed = "STATIC_ONLY"
                explanation = f"Algorithm {algo_id} assumes IID tabular data; no native temporal sequence awareness."
                limitations.append("Static tabular assumption; requires lag feature engineering for time series.")

        elif "spatial" in crit_name:
            # Spatial support
            spatial_support = algorithm_record.get("supports_spatial") if algorithm_record else None
            if spatial_support is None:
                alignment = CriterionAlignmentState.UNKNOWN
                observed = "UNKNOWN"
                explanation = f"Algorithm {algo_id} has undocumented spatial coordinate support."
                unresolved.append("Spatial capability unverified.")
            elif spatial_support is True or str(spatial_support).upper() in ["SUPPORTED", "YES", "TRUE"]:
                alignment = CriterionAlignmentState.SATISFIED
                observed = "SPATIAL_AWARE"
                explanation = f"Algorithm {algo_id} provides native spatial modeling."
            else:
                alignment = CriterionAlignmentState.NOT_SATISFIED
                observed = "STATIC_ONLY"
                explanation = f"Algorithm {algo_id} has no native spatial awareness."

        else:
            alignment = CriterionAlignmentState.UNKNOWN
            observed = "UNKNOWN"
            explanation = f"Data handling criterion '{crit_name}' could not be matched."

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
