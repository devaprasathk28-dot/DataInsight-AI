"""Phase 35: Compliance Obligation Intelligence Engine.

Manages regulatory and compliance obligation mapping against evidence.
Strict Architectural Boundary:
  This engine is NOT a legal decision-maker and NEVER claims legal compliance.
  It reports only whether available evidence supports stated requirements.
"""

from typing import Dict, List, Optional, Any
import uuid

from src.ml.governance.governance_enums import (
    ObligationApplicability,
    ObligationAssessmentStatus,
    RequirementScope,
    ControlImplementationStatus,
)
from src.ml.governance.governance_schemas import (
    ComplianceObligationRecord,
    GovernanceControlRecord,
    GovernanceEvidenceRecord,
)


class ComplianceEngine:
    """Evaluates compliance obligation coverage without making legal determinations."""

    @staticmethod
    def create_obligation(
        name: str,
        description: str,
        source: str,
        source_reference: Optional[str] = None,
        jurisdiction: Optional[str] = None,
        version: str = "1.0.0",
        effective_date: Optional[str] = None,
        applicable_scope: RequirementScope = RequirementScope.ORGANIZATIONAL,
        applicability_status: ObligationApplicability = ObligationApplicability.UNKNOWN,
        required_controls: Optional[List[str]] = None,
        required_evidence: Optional[List[str]] = None,
        provenance: Optional[Dict[str, Any]] = None,
    ) -> ComplianceObligationRecord:
        """Constructs a compliance obligation record."""
        if not name or not str(name).strip():
            raise ValueError("name must be provided.")
        if not description or not str(description).strip():
            raise ValueError("description must be provided.")

        return ComplianceObligationRecord(
            name=name.strip(),
            description=description.strip(),
            source=source.strip() if source else "REGULATORY_FRAMEWORK",
            source_reference=source_reference.strip() if source_reference else None,
            jurisdiction=jurisdiction.strip() if jurisdiction else None,
            version=version.strip() if version else "1.0.0",
            effective_date=effective_date,
            applicable_scope=applicable_scope,
            applicability_status=applicability_status,
            required_controls=required_controls or [],
            required_evidence=required_evidence or [],
            assessment_status=ObligationAssessmentStatus.UNKNOWN,
            evidence_ids=[],
            conflicts=[],
            provenance=provenance or {},
        )

    @staticmethod
    def assess_obligation(
        obligation: ComplianceObligationRecord,
        controls: Optional[List[GovernanceControlRecord]] = None,
        evidence_records: Optional[List[GovernanceEvidenceRecord]] = None,
    ) -> ObligationAssessmentStatus:
        """Evaluates whether available evidence supports the obligation.
        
        Strictly conveys evidence status, NEVER an authoritative legal guarantee.
        """
        active_controls = controls or []
        active_evidence = evidence_records or []

        matching_controls = [c for c in active_controls if c.control_id in obligation.required_controls]
        matching_evidence = [e for e in active_evidence if e.evidence_id in obligation.evidence_ids]

        if not matching_controls and not matching_evidence:
            return ObligationAssessmentStatus.INSUFFICIENT_EVIDENCE

        implemented = [c for c in matching_controls if c.implementation_status == ControlImplementationStatus.IMPLEMENTED]

        if len(implemented) == len(obligation.required_controls) and len(obligation.required_controls) > 0:
            return ObligationAssessmentStatus.SATISFIED
        elif len(implemented) > 0:
            return ObligationAssessmentStatus.PARTIALLY_SATISFIED

        return ObligationAssessmentStatus.UNKNOWN
