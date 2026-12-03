"""Phase 32: Retraining Eligibility Engine.

Evaluates whether evidence justifies initiating a model retraining plan for review.
Enforces the invariant: JUSTIFIED_FOR_REVIEW != RETRAIN_NOW.
"""

from typing import List, Optional
import uuid

from src.ml.model_change.change_enums import RetrainingEligibilityStatus
from src.ml.model_change.change_schemas import (
    RetrainingEligibilityEvaluation,
    ChangeEvidenceLink,
    ChangeTrigger,
)


class RetrainingEligibilityEngine:
    """Evaluates readiness and justification for initiating an improvement cycle."""

    @staticmethod
    def evaluate_eligibility(
        triggers: List[ChangeTrigger],
        evidence_links: List[ChangeEvidenceLink],
        ground_truth_available: bool,
        is_frozen: bool = False,
        has_conflicts: bool = False,
        blockers: Optional[List[str]] = None,
    ) -> RetrainingEligibilityEvaluation:
        """Determines if a retraining investigation is justified."""
        active_blockers = list(blockers or [])

        if is_frozen:
            active_blockers.append("Change freeze is currently active.")
            return RetrainingEligibilityEvaluation(
                evaluation_id=str(uuid.uuid4()),
                status=RetrainingEligibilityStatus.BLOCKED,
                justification="Evaluation blocked due to active operational or governance freeze.",
                ground_truth_available=ground_truth_available,
                evidence_ids=[e.evidence_id for e in evidence_links],
                blockers=active_blockers,
            )

        if has_conflicts:
            return RetrainingEligibilityEvaluation(
                evaluation_id=str(uuid.uuid4()),
                status=RetrainingEligibilityStatus.CONFLICTING,
                justification="Conflicting evidence signals detected; human arbitration required.",
                ground_truth_available=ground_truth_available,
                evidence_ids=[e.evidence_id for e in evidence_links],
                blockers=active_blockers,
            )

        if len(triggers) == 0 or len(evidence_links) == 0:
            return RetrainingEligibilityEvaluation(
                evaluation_id=str(uuid.uuid4()),
                status=RetrainingEligibilityStatus.INSUFFICIENT_EVIDENCE,
                justification="No actionable triggers or empirical evidence links compiled.",
                ground_truth_available=ground_truth_available,
                evidence_ids=[],
                blockers=active_blockers,
            )

        if not ground_truth_available:
            active_blockers.append("Fresh verified ground-truth labels are currently unavailable.")
            return RetrainingEligibilityEvaluation(
                evaluation_id=str(uuid.uuid4()),
                status=RetrainingEligibilityStatus.POSSIBLE,
                justification="Drift or preliminary degradation detected, but absence of verified ground truth limits immediate validation.",
                ground_truth_available=False,
                evidence_ids=[e.evidence_id for e in evidence_links],
                blockers=active_blockers,
            )

        # Sufficient evidence and ground truth available
        return RetrainingEligibilityEvaluation(
            evaluation_id=str(uuid.uuid4()),
            status=RetrainingEligibilityStatus.JUSTIFIED_FOR_REVIEW,
            justification="Empirical degradation/drift observed and ground truth available; proposal justified for formal review and P28 experimentation.",
            ground_truth_available=True,
            evidence_ids=[e.evidence_id for e in evidence_links],
            blockers=[],
        )
