"""
Phase 26: Explanation Engine.
Generates structured, factual explanations of compatibility evaluations.
Strictly avoids opinionated or recommendation phrasing ("best", "recommended", "should choose").
"""

from typing import List
from src.ml.problem_dataset_algorithm.pda_enums import PDACompatibilityStatus
from src.ml.problem_dataset_algorithm.pda_schemas import ProblemDatasetAlgorithmRequirementEvaluation


class ExplanationEngine:
    """Produces structured explanations for requirement evaluations and aggregate compatibility."""

    @staticmethod
    def generate_evaluation_explanation(
        dimension: str,
        problem_val: str,
        dataset_val: str,
        algo_val: str,
        status: PDACompatibilityStatus,
        unresolved: List[str],
        prereqs: List[str],
    ) -> str:
        base = f"Evaluated {dimension}: Problem requires [{problem_val}], dataset evidence observes [{dataset_val}], and algorithm documents [{algo_val}]. Result: {status.value}."
        if prereqs:
            base += f" Prerequisite: {' '.join(prereqs)}"
        if unresolved:
            base += f" Unknown: {' '.join(unresolved)}"
        return base

    @staticmethod
    def generate_analysis_summary(
        algorithm_name: str,
        overall_status: PDACompatibilityStatus,
        evaluations: List[ProblemDatasetAlgorithmRequirementEvaluation],
        conflicts_count: int,
        unresolved_count: int,
        prereqs_count: int,
    ) -> str:
        blocking_evals = [e for e in evaluations if e.blocking and e.compatibility_state in [PDACompatibilityStatus.INCOMPATIBLE, PDACompatibilityStatus.INSUFFICIENT_EVIDENCE]]
        
        summary_lines = [
            f"Compatibility Analysis for algorithm '{algorithm_name}': Overall status is {overall_status.value}."
        ]

        if overall_status == PDACompatibilityStatus.COMPATIBLE:
            summary_lines.append(
                "All evaluated problem requirements, verified dataset characteristics, and algorithm capabilities have direct positive evidence."
            )
        elif overall_status == PDACompatibilityStatus.INCOMPATIBLE:
            reasons = [f"{e.requirement_type.value}: {e.explanation}" for e in blocking_evals[:2]]
            summary_lines.append(
                f"Analysis identified {len(blocking_evals)} blocking incompatibility(ies). Key blocker: {'; '.join(reasons)}"
            )
        elif overall_status == PDACompatibilityStatus.INSUFFICIENT_EVIDENCE:
            summary_lines.append(
                f"Analysis contains {unresolved_count} unresolved question(s) or unverified properties that prevent establishing full compatibility."
            )
        elif overall_status == PDACompatibilityStatus.CONDITIONAL:
            summary_lines.append(
                f"Compatibility is established conditionally subject to {prereqs_count} explicit operational/preprocessing prerequisite(s)."
            )
        elif overall_status == PDACompatibilityStatus.CONFLICTING:
            summary_lines.append(
                f"Analysis identified {conflicts_count} unresolved contradictory evidence claim(s) across upstream sources."
            )
        elif overall_status == PDACompatibilityStatus.PARTIALLY_COMPATIBLE:
            summary_lines.append(
                "Core requirements are satisfied, but partial coverage or non-blocking limitations were observed."
            )

        return " ".join(summary_lines)
