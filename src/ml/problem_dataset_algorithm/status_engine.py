"""
Phase 26: Status & Evidence State Engine.
Resolves aggregate compatibility status using strict, deterministic precedence.
"""

from typing import List
from src.ml.problem_dataset_algorithm.pda_enums import (
    PDACompatibilityStatus,
    STATUS_PRECEDENCE_ORDER,
    resolve_aggregate_status,
)
from src.ml.problem_dataset_algorithm.pda_schemas import ProblemDatasetAlgorithmRequirementEvaluation


class StatusEngine:
    """Computes overall compatibility status and descriptive evidence state."""

    @staticmethod
    def compute_aggregate_status(
        evaluations: List[ProblemDatasetAlgorithmRequirementEvaluation],
        has_conflicts: bool = False,
    ) -> PDACompatibilityStatus:
        if has_conflicts:
            return PDACompatibilityStatus.CONFLICTING

        if not evaluations:
            return PDACompatibilityStatus.INSUFFICIENT_EVIDENCE

        # Collect blocking statuses
        blocking_evals = [e for e in evaluations if e.blocking and e.compatibility_state != PDACompatibilityStatus.NOT_APPLICABLE]
        non_blocking_evals = [e for e in evaluations if not e.blocking and e.compatibility_state != PDACompatibilityStatus.NOT_APPLICABLE]

        all_applicable = [e.compatibility_state for e in (blocking_evals + non_blocking_evals)]
        if not all_applicable:
            return PDACompatibilityStatus.NOT_APPLICABLE

        # Strict precedence over all evaluated states
        return resolve_aggregate_status(all_applicable)

    @staticmethod
    def derive_evidence_state(
        overall_status: PDACompatibilityStatus,
        evidence_count: int,
        conflicts_count: int,
        unresolved_count: int,
    ) -> str:
        if conflicts_count > 0 or overall_status == PDACompatibilityStatus.CONFLICTING:
            return "CONFLICTING_EVIDENCE"
        if overall_status == PDACompatibilityStatus.INSUFFICIENT_EVIDENCE or unresolved_count > 0:
            return "INSUFFICIENT_EVIDENCE"
        if overall_status == PDACompatibilityStatus.INCOMPATIBLE:
            return "BLOCKING_INCOMPATIBILITY_VERIFIED"
        if overall_status == PDACompatibilityStatus.CONDITIONAL:
            return "CONDITIONAL_PREPROCESSING_REQUIRED"
        if overall_status == PDACompatibilityStatus.PARTIALLY_COMPATIBLE:
            return "PARTIAL_COVERAGE_VERIFIED"
        if overall_status == PDACompatibilityStatus.COMPATIBLE and evidence_count > 0:
            return "DIRECT_POSITIVE_EVIDENCE"
        return "BASELINE_COMPATIBILITY_VERIFIED"
