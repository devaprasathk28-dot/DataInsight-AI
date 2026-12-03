"""
Phase 27: Computational Suitability Evaluator.
Evaluates training and inference complexity, memory ceilings, and SLA latency requirements.
CRITICAL: If a numerical threshold (e.g. latency <= 100ms) is requested but unmeasured,
MUST yield UNKNOWN rather than inferring from algorithm class.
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
    ComputationalLevel,
)
from src.ml.algorithm_decision.decision_schemas import (
    DecisionCriterion,
    SuitabilityEvaluation,
)
from src.ml.problem_dataset_algorithm.pda_schemas import ProblemDatasetAlgorithmAnalysisRecord


class ComputationalSuitabilityEvaluator(BaseSuitabilityEvaluator):
    """Evaluates algorithms against computational and operational latency/memory criteria."""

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

        # Check for explicit SLA latency/memory thresholds
        if "latency" in crit_name or criterion.unit == "ms":
            # Strict SLA check - requires empirical latency benchmark
            measured_latency = algorithm_record.get("measured_latency_ms") if algorithm_record else None
            if measured_latency is None:
                alignment = CriterionAlignmentState.UNKNOWN
                observed = "UNKNOWN"
                explanation = f"Empirical latency for {algo_id} is unmeasured on current architecture; cannot verify threshold '{criterion.target_value}'."
                unresolved.append(f"Empirical latency benchmark required for target {criterion.target_value}.")
            else:
                target_val = float(criterion.target_value) if criterion.target_value is not None else 100.0
                observed = f"{measured_latency}ms"
                if float(measured_latency) <= target_val:
                    alignment = CriterionAlignmentState.SATISFIED
                    explanation = f"Measured latency ({measured_latency}ms) meets SLA threshold (<= {target_val}ms)."
                else:
                    alignment = CriterionAlignmentState.NOT_SATISFIED
                    explanation = f"Measured latency ({measured_latency}ms) exceeds SLA threshold (<= {target_val}ms)."
                    limitations.append(f"Latency exceeds user threshold: {observed} > {target_val}ms")

        elif "memory" in crit_name or criterion.unit == "MB":
            measured_memory = algorithm_record.get("measured_memory_mb") if algorithm_record else None
            if measured_memory is None:
                alignment = CriterionAlignmentState.UNKNOWN
                observed = "UNKNOWN"
                explanation = f"Empirical memory footprint for {algo_id} is unmeasured; cannot verify threshold '{criterion.target_value}'."
                unresolved.append("Empirical memory profiling required.")
            else:
                target_val = float(criterion.target_value) if criterion.target_value is not None else 1024.0
                observed = f"{measured_memory}MB"
                if float(measured_memory) <= target_val:
                    alignment = CriterionAlignmentState.SATISFIED
                    explanation = f"Measured memory footprint ({measured_memory}MB) satisfies ceiling (<= {target_val}MB)."
                else:
                    alignment = CriterionAlignmentState.NOT_SATISFIED
                    explanation = f"Measured memory footprint ({measured_memory}MB) exceeds ceiling (<= {target_val}MB)."
        else:
            # Qualitative complexity (LOW, MODERATE, HIGH)
            complexity = None
            if algorithm_record:
                if "training" in crit_name:
                    complexity = algorithm_record.get("training_complexity") or algorithm_record.get("computational_cost")
                elif "inference" in crit_name:
                    complexity = algorithm_record.get("inference_complexity") or algorithm_record.get("computational_cost")
                else:
                    complexity = algorithm_record.get("computational_cost") or algorithm_record.get("training_complexity")

            if complexity is None or str(complexity).upper() in ["UNKNOWN", "NONE"]:
                alignment = CriterionAlignmentState.UNKNOWN
                observed = "UNKNOWN"
                explanation = f"Algorithm {algo_id} has undocumented computational complexity."
                unresolved.append("Documented asymptotic complexity profile required.")
            else:
                norm_comp = str(complexity).upper()
                observed = norm_comp
                target_val = str(criterion.target_value).upper() if criterion.target_value else "LOW"
                
                if norm_comp == "LOW" or norm_comp == "O(N)":
                    alignment = CriterionAlignmentState.SATISFIED
                    explanation = f"Algorithm {algo_id} documents low computational overhead ({norm_comp})."
                elif norm_comp in ["MODERATE", "MEDIUM", "O(N LOG N)"]:
                    alignment = CriterionAlignmentState.PARTIALLY_SATISFIED
                    explanation = f"Algorithm {algo_id} documents moderate computational overhead ({norm_comp})."
                    limitations.append("Moderate computational cost may scale with dataset volume.")
                else:
                    alignment = CriterionAlignmentState.NOT_SATISFIED if criterion.direction != CriterionDirection.AVOID else CriterionAlignmentState.SATISFIED
                    explanation = f"Algorithm {algo_id} documents high computational complexity ({norm_comp})."
                    limitations.append("High resource overhead requires dedicated compute.")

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
