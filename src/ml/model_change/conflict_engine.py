"""Phase 32: Change Conflict Engine.

Preserves contradictory evidence signals (e.g. drift up vs metric up) without forcing a false winner.
"""

from typing import List, Optional
import uuid

from src.ml.model_change.change_schemas import ChangeConflictRecord


class ChangeConflictEngine:
    """Detects and documents contradictory signals across telemetry streams."""

    @staticmethod
    def evaluate_conflicts(
        drift_detected: bool,
        performance_improved: bool,
        policy_blocks_change: bool = False,
        p31_recommends_review: bool = False,
    ) -> ChangeConflictRecord:
        """Evaluates whether contradictory evidence exists."""
        if drift_detected and performance_improved:
            return ChangeConflictRecord(
                conflict_id=str(uuid.uuid4()),
                has_conflicts=True,
                description="Distribution drift detected while model performance simultaneously improved.",
                conflicting_signal_a="P31 Feature Drift DETECTED",
                conflicting_signal_b="P31 Empirical Performance IMPROVED",
                resolution_path="HUMAN_DOMAIN_REVIEW_REQUIRED",
            )

        if p31_recommends_review and policy_blocks_change:
            return ChangeConflictRecord(
                conflict_id=str(uuid.uuid4()),
                has_conflicts=True,
                description="P31 monitoring signals review, but governance policy imposes a freeze.",
                conflicting_signal_a="P31 Review Recommendation",
                conflicting_signal_b="P30/P32 Governance Policy Block",
                resolution_path="EXECUTIVE_GOVERNANCE_ARBITRATION",
            )

        return ChangeConflictRecord(
            conflict_id=str(uuid.uuid4()),
            has_conflicts=False,
            description="No contradictory telemetry or governance signals detected.",
            conflicting_signal_a="",
            conflicting_signal_b="",
            resolution_path="NONE",
        )
