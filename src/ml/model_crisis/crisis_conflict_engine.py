"""Phase 39: Crisis Conflict Engine - Contradiction & Dissonance Preservation."""

import uuid
from typing import List, Optional
from src.ml.model_crisis.crisis_schemas import CrisisConflictRecord


class CrisisConflictEngine:
    """Explicitly detects and preserves contradictions between signals, assessments, options, and decisions."""

    @staticmethod
    def detect_conflict(
        crisis_id: str,
        topic: str,
        evidence_a_id: str,
        evidence_a_summary: str,
        evidence_b_id: str,
        evidence_b_summary: str,
        conflict_type: str = "CONTRADICTORY_EVIDENCE",
        notes: Optional[str] = None,
    ) -> CrisisConflictRecord:
        """Records an explicit contradiction without silent resolution."""
        conflict_id = f"conf-cr-{uuid.uuid4().hex[:8]}"
        return CrisisConflictRecord(
            conflict_id=conflict_id,
            crisis_id=crisis_id,
            topic=topic,
            evidence_a_id=evidence_a_id,
            evidence_a_summary=evidence_a_summary,
            evidence_b_id=evidence_b_id,
            evidence_b_summary=evidence_b_summary,
            conflict_type=conflict_type,
            resolution_status="UNRESOLVED",
            notes=notes,
        )

    @staticmethod
    def check_decision_execution_conflict(
        crisis_id: str,
        decision_id: str,
        decision_state: str,
        execution_id: str,
        execution_state: str,
    ) -> Optional[CrisisConflictRecord]:
        """Flags dissonance if decision is marked APPROVED/EXECUTED but execution record shows FAILED/NOT_EXECUTED."""
        if decision_state in ("APPROVED", "EXECUTED") and execution_state in ("NOT_EXECUTED", "FAILED", "CANCELLED"):
            return CrisisConflictEngine.detect_conflict(
                crisis_id=crisis_id,
                topic="DECISION_EXECUTION_DISSONANCE",
                evidence_a_id=decision_id,
                evidence_a_summary=f"Decision state is {decision_state}",
                evidence_b_id=execution_id,
                evidence_b_summary=f"Execution state is {execution_state}",
                conflict_type="DECISION_VS_EXECUTION_MISMATCH",
                notes="Decision status does not match physical execution evidence",
            )
        return None
