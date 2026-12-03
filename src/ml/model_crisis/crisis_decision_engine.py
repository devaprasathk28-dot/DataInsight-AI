"""Phase 39: Human Decision Authority & Crisis Decision Engines."""

import uuid
from typing import List, Optional
from src.ml.model_crisis.crisis_enums import (
    AuthorityRole,
    AuthorityStatus,
    DecisionState,
    DecisionEvidenceType,
    EvidenceStrength,
)
from src.ml.model_crisis.crisis_schemas import (
    CrisisDecisionAuthorityRecord,
    CrisisDecisionEvidenceRecord,
    CrisisDecisionRecord,
)


class DecisionAuthorityEngine:
    """Explicit human authority recording. Authority must never be automatically inferred."""

    @staticmethod
    def register_authority(
        crisis_id: str,
        authority_role: AuthorityRole,
        name: str,
        email: str,
        jurisdiction: str,
        status: AuthorityStatus = AuthorityStatus.CONFIRMED,
        delegated_by: Optional[str] = None,
    ) -> CrisisDecisionAuthorityRecord:
        """Registers verified human decision authority."""
        auth_id = f"ath-cr-{uuid.uuid4().hex[:8]}"
        return CrisisDecisionAuthorityRecord(
            authority_id=auth_id,
            crisis_id=crisis_id,
            authority_role=authority_role,
            name=name,
            email=email,
            status=status,
            jurisdiction=jurisdiction,
            delegated_by=delegated_by,
        )


class CrisisDecisionEvidenceEngine:
    """Attaches concrete evidence to crisis decisions."""

    @staticmethod
    def attach_evidence(
        crisis_id: str,
        decision_id: str,
        evidence_type: DecisionEvidenceType,
        source_id: str,
        summary: str,
        strength: EvidenceStrength = EvidenceStrength.CORROBORATED,
    ) -> CrisisDecisionEvidenceRecord:
        """Attaches decision evidence."""
        dev_id = f"dev-cr-{uuid.uuid4().hex[:8]}"
        return CrisisDecisionEvidenceRecord(
            decision_evidence_id=dev_id,
            crisis_id=crisis_id,
            decision_id=decision_id,
            evidence_type=evidence_type,
            source_id=source_id,
            strength=strength,
            summary=summary,
        )


class CrisisDecisionEngine:
    """Records explicit human decisions. Never automatically chooses, approves, or executes."""

    @staticmethod
    def record_decision(
        crisis_id: str,
        decision_authority_id: str,
        rationale: str,
        selected_option_id: Optional[str] = None,
        state: DecisionState = DecisionState.SELECTED,
        alternatives_considered: Optional[List[str]] = None,
        conditions: Optional[List[str]] = None,
        evidence_ids: Optional[List[str]] = None,
    ) -> CrisisDecisionRecord:
        """Records a human decision."""
        dec_id = f"dec-cr-{uuid.uuid4().hex[:8]}"
        return CrisisDecisionRecord(
            decision_id=dec_id,
            crisis_id=crisis_id,
            state=state,
            selected_option_id=selected_option_id,
            decision_authority_id=decision_authority_id,
            rationale=rationale,
            alternatives_considered=alternatives_considered or [],
            conditions=conditions or [],
            evidence_ids=evidence_ids or [],
        )
