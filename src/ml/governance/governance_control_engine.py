"""Phase 35: Governance Control Engine.

Manages governance controls, implementation tracking, and shared control intelligence.
Enforces the fundamental architectural boundary:
  shared control != model-level compliance
Each model requires independent model-specific evidence.
"""

from typing import Dict, List, Optional, Any
from datetime import datetime, timezone
import uuid

from src.ml.governance.governance_enums import (
    ControlType,
    ControlImplementationStatus,
    ControlVerificationStatus,
    RequirementScope,
)
from src.ml.governance.governance_schemas import (
    GovernanceControlRecord,
    GovernanceEvidenceRecord,
)


class GovernanceControlEngine:
    """Manages concrete governance controls and verification."""

    @staticmethod
    def create_control(
        control_name: str,
        description: str,
        requirement_id: Optional[str] = None,
        control_type: ControlType = ControlType.TECHNICAL,
        implementation_status: ControlImplementationStatus = ControlImplementationStatus.UNKNOWN,
        owner: Optional[str] = None,
        scope: RequirementScope = RequirementScope.MODEL_SPECIFIC,
        is_shared: bool = False,
        applicable_model_ids: Optional[List[str]] = None,
        evidence_ids: Optional[List[str]] = None,
        verification_status: ControlVerificationStatus = ControlVerificationStatus.UNKNOWN,
        last_verified_at: Optional[str] = None,
        next_review_at: Optional[str] = None,
        source: Optional[str] = None,
        provenance: Optional[Dict[str, Any]] = None,
    ) -> GovernanceControlRecord:
        """Constructs a validated governance control record."""
        if not control_name or not str(control_name).strip():
            raise ValueError("control_name must be provided.")
        if not description or not str(description).strip():
            raise ValueError("description must be provided.")

        return GovernanceControlRecord(
            control_name=control_name.strip(),
            description=description.strip(),
            requirement_id=requirement_id,
            control_type=control_type,
            implementation_status=implementation_status,
            owner=owner.strip() if owner else None,
            scope=scope,
            is_shared=is_shared,
            applicable_model_ids=applicable_model_ids or [],
            evidence_ids=evidence_ids or [],
            verification_status=verification_status,
            last_verified_at=last_verified_at,
            next_review_at=next_review_at,
            source=source,
            provenance=provenance or {},
            conflicts=[],
        )

    @staticmethod
    def evaluate_control_status(
        control: GovernanceControlRecord,
        evidence_records: List[GovernanceEvidenceRecord],
    ) -> ControlImplementationStatus:
        """Determines implementation status backed by explicit evidence."""
        if not evidence_records:
            return ControlImplementationStatus.UNKNOWN

        matching_evidence = [
            e for e in evidence_records
            if e.evidence_id in control.evidence_ids or e.subject_id == control.control_id
        ]

        if not matching_evidence:
            return ControlImplementationStatus.UNKNOWN

        # If evidence verifies implementation
        has_direct = any(e.strength.value in ("DIRECT", "CORROBORATED") for e in matching_evidence)
        if has_direct:
            return ControlImplementationStatus.IMPLEMENTED

        return ControlImplementationStatus.PARTIALLY_IMPLEMENTED

    @staticmethod
    def evaluate_shared_control_for_model(
        control: GovernanceControlRecord,
        model_id: str,
        model_specific_evidence: Optional[GovernanceEvidenceRecord] = None,
    ) -> ControlImplementationStatus:
        """Enforces that a shared control alone NEVER implies model-level satisfaction.
        
        Even if a central platform control is IMPLEMENTED, the model's status
        remains UNKNOWN or NOT_IMPLEMENTED unless model-specific evidence is verified.
        """
        if not control.is_shared:
            return control.implementation_status

        if model_id not in control.applicable_model_ids:
            return ControlImplementationStatus.NOT_APPLICABLE

        # Shared control exists, but without model-specific integration evidence:
        if not model_specific_evidence:
            return ControlImplementationStatus.UNKNOWN

        if model_specific_evidence.strength.value in ("DIRECT", "CORROBORATED"):
            return ControlImplementationStatus.IMPLEMENTED

        return ControlImplementationStatus.PARTIALLY_IMPLEMENTED
