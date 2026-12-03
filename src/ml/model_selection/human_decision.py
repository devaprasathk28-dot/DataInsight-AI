"""
Phase 30: Human Decision Engine.

Validates and records explicit human model selection decisions.
CRITICAL INVARIANTS:
- Selection reason cannot be empty.
- Decision maker cannot be empty.
- Selected candidate must be in candidate pool.
- Acknowledged risks and unknowns are explicitly recorded.
- Human decision is required to transition from ELIGIBLE to SELECTED.
"""

from typing import Dict, Any, List, Optional
import uuid
from datetime import datetime, timezone

from src.ml.model_selection.selection_schemas import HumanSelectionDecision


class HumanDecisionEngine:
    """
    Validates and constructs human selection decisions.
    """

    @staticmethod
    def record_decision(
        selection_id: str,
        selected_algorithm_id: str,
        selected_implementation_id: str,
        decision_maker: str,
        selection_reason: str,
        candidate_ids: List[str],
        selection_basis: Optional[List[str]] = None,
        acknowledged_risks: Optional[List[str]] = None,
        acknowledged_unknowns: Optional[List[str]] = None,
        policy_version: str = "1.0.0",
        evidence_snapshot_id: str = "",
    ) -> HumanSelectionDecision:
        """
        Validates and records an explicit human selection decision.
        """
        if not selection_id:
            raise ValueError("Selection ID is required.")
        if not selected_algorithm_id:
            raise ValueError("Selected algorithm ID cannot be empty.")
        if not decision_maker or not decision_maker.strip():
            raise ValueError("Decision maker cannot be empty.")
        if not selection_reason or not selection_reason.strip():
            raise ValueError("Selection reason cannot be empty.")
        if candidate_ids and selected_algorithm_id not in candidate_ids:
            raise ValueError(
                f"Selected algorithm '{selected_algorithm_id}' is not among candidate alternatives: {candidate_ids}"
            )

        return HumanSelectionDecision(
            selection_id=selection_id,
            selected_algorithm_id=selected_algorithm_id,
            selected_implementation_id=selected_implementation_id or "default",
            decision_maker=decision_maker.strip(),
            decision_timestamp=datetime.now(timezone.utc).isoformat(),
            selection_reason=selection_reason.strip(),
            selection_basis=selection_basis or ["EXPLICIT_HUMAN_SELECTION"],
            acknowledged_risks=acknowledged_risks or [],
            acknowledged_unknowns=acknowledged_unknowns or [],
            policy_version=policy_version,
            evidence_snapshot_id=evidence_snapshot_id,
        )
