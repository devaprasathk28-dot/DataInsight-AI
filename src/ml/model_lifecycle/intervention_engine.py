"""Intervention Engine.

Tracks human intervention recommendations and logs governance intervention history.
Enforces the invariant: P31 recommends and logs, NEVER automatically acts.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from src.ml.model_lifecycle.lifecycle_enums import InterventionType
from src.ml.model_lifecycle.lifecycle_schemas import InterventionRecord


class InterventionEngine:
    """Manages intervention recommendations and human execution audit logs."""

    @staticmethod
    def recommend_intervention(
        lifecycle_id: str,
        action_type: InterventionType,
        trigger: str,
        reason: str,
        evidence_links: Optional[List[str]] = None,
    ) -> InterventionRecord:
        """Constructs an advisory intervention recommendation."""
        return InterventionRecord(
            lifecycle_id=lifecycle_id,
            action_type=action_type,
            trigger=trigger,
            reason=reason,
            evidence_links=evidence_links or [],
            outcome="RECOMMENDED",
        )

    @staticmethod
    def record_human_outcome(
        intervention: InterventionRecord,
        actor: str,
        outcome: str,
        notes: str = "",
    ) -> InterventionRecord:
        """Records human governance decision regarding the recommendation."""
        intervention.actor = actor
        intervention.outcome = outcome
        intervention.timestamp = datetime.now(timezone.utc).isoformat()
        if notes:
            intervention.reason = f"{intervention.reason} | Resolution notes: {notes}"
        return intervention
