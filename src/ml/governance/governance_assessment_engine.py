"""Phase 35: Governance Assessment Engine.

Evaluates evidence against explicit governance requirements and controls.
Enforces the mandatory rule:
  no evidence -> UNKNOWN / INSUFFICIENT_EVIDENCE
  (NEVER automatically NOT_SATISFIED or non-compliant).
"""

from typing import Dict, List, Optional, Any
from datetime import datetime, timezone
import uuid

from src.ml.governance.governance_enums import (
    AssessmentStatus,
    ControlImplementationStatus,
    EvidenceStrength,
)
from src.ml.governance.governance_schemas import (
    GovernanceRequirementRecord,
    GovernanceControlRecord,
    GovernanceEvidenceRecord,
    GovernanceAssessmentRecord,
)


class GovernanceAssessmentEngine:
    """Evaluates evidence-based governance satisfaction without biased assumptions."""

    @staticmethod
    def assess_requirement(
        subject_id: str,
        requirement: GovernanceRequirementRecord,
        controls: Optional[List[GovernanceControlRecord]] = None,
        evidence_records: Optional[List[GovernanceEvidenceRecord]] = None,
        assessed_by: str = "GOVERNANCE_ENGINE",
    ) -> GovernanceAssessmentRecord:
        """Evaluates a subject against a requirement strictly preserving UNKNOWN/INSUFFICIENT_EVIDENCE."""
        if not subject_id or not str(subject_id).strip():
            raise ValueError("subject_id must be provided.")

        active_controls = controls or []
        active_evidence = evidence_records or []

        # Find matching controls and evidence
        matching_controls = [
            c for c in active_controls
            if c.requirement_id == requirement.requirement_id or c.control_id in requirement.required_controls
        ]
        matching_evidence = [
            e for e in active_evidence
            if e.evidence_id in requirement.evidence_ids or e.subject_id == subject_id
        ]

        rationales: List[str] = []
        evidence_ids_used: List[str] = [e.evidence_id for e in matching_evidence]

        # Critical Rule: If no evidence and no controls exist, status is INSUFFICIENT_EVIDENCE / UNKNOWN
        if not matching_controls and not matching_evidence:
            return GovernanceAssessmentRecord(
                subject_id=subject_id.strip(),
                requirement_id=requirement.requirement_id,
                status=AssessmentStatus.INSUFFICIENT_EVIDENCE,
                evidence_ids=[],
                rationales=["No supporting controls or evidence found for requirement evaluation."],
                assessed_by=assessed_by,
                assessed_at=datetime.now(timezone.utc).isoformat(),
                conflicts_detected=False,
            )

        # Check for control implementation
        implemented_controls = [
            c for c in matching_controls
            if c.implementation_status == ControlImplementationStatus.IMPLEMENTED
        ]
        partial_controls = [
            c for c in matching_controls
            if c.implementation_status == ControlImplementationStatus.PARTIALLY_IMPLEMENTED
        ]

        has_direct_evidence = any(
            e.strength in (EvidenceStrength.DIRECT, EvidenceStrength.CORROBORATED)
            for e in matching_evidence
        )

        if implemented_controls and (has_direct_evidence or not requirement.required_evidence_types):
            status = AssessmentStatus.SATISFIED
            rationales.append(f"Satisfied via {len(implemented_controls)} implemented controls and verified evidence.")
        elif partial_controls or (implemented_controls and not has_direct_evidence):
            status = AssessmentStatus.PARTIALLY_SATISFIED
            rationales.append("Partially satisfied: controls implemented in part or awaiting verified direct evidence.")
        elif matching_evidence and not implemented_controls:
            status = AssessmentStatus.PARTIALLY_SATISFIED
            rationales.append("Evidence observed but formal control implementation record is missing.")
        else:
            status = AssessmentStatus.UNKNOWN
            rationales.append("Evidence status cannot be conclusively established from available records.")

        return GovernanceAssessmentRecord(
            subject_id=subject_id.strip(),
            requirement_id=requirement.requirement_id,
            status=status,
            evidence_ids=evidence_ids_used,
            rationales=rationales,
            assessed_by=assessed_by,
            assessed_at=datetime.now(timezone.utc).isoformat(),
            conflicts_detected=False,
        )
