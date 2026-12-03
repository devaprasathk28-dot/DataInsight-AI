"""Phase 35: Evidence Engine.

Ingests, normalizes, and validates governance evidence records with
first-class provenance and strength verification.
"""

from typing import Dict, List, Optional, Any
from datetime import datetime, timezone
import uuid

from src.ml.governance.governance_enums import (
    EvidenceType,
    EvidenceStrength,
    EvidenceFreshness,
)
from src.ml.governance.governance_schemas import GovernanceEvidenceRecord


class EvidenceEngine:
    """Manages first-class governance evidence artifacts."""

    @staticmethod
    def create_evidence(
        subject_id: str,
        source: str,
        source_type: EvidenceType = EvidenceType.UNKNOWN,
        source_reference: Optional[str] = None,
        observed_value: Any = None,
        normalized_value: Optional[str] = None,
        retrieved_at: Optional[str] = None,
        effective_at: Optional[str] = None,
        expiration_at: Optional[str] = None,
        verification_method: Optional[str] = None,
        strength: Optional[EvidenceStrength] = None,
        provenance: Optional[Dict[str, Any]] = None,
        notes: Optional[str] = None,
    ) -> GovernanceEvidenceRecord:
        """Constructs a validated governance evidence record."""
        if not subject_id or not str(subject_id).strip():
            raise ValueError("subject_id must be provided.")
        if not source or not str(source).strip():
            raise ValueError("source must be provided.")

        eval_strength = strength or EvidenceEngine.evaluate_evidence_strength(
            source_type=source_type,
            verification_method=verification_method,
            is_corroborated=False,
        )

        return GovernanceEvidenceRecord(
            subject_id=subject_id.strip(),
            source=source.strip(),
            source_type=source_type,
            source_reference=source_reference.strip() if source_reference else None,
            observed_value=observed_value,
            normalized_value=normalized_value.strip() if normalized_value else str(observed_value) if observed_value is not None else None,
            retrieved_at=retrieved_at or datetime.now(timezone.utc).isoformat(),
            effective_at=effective_at,
            expiration_at=expiration_at,
            verification_method=verification_method,
            strength=eval_strength,
            freshness=EvidenceFreshness.CURRENT if effective_at or retrieved_at else EvidenceFreshness.UNKNOWN,
            provenance=provenance or {},
            notes=notes,
        )

    @staticmethod
    def evaluate_evidence_strength(
        source_type: EvidenceType,
        verification_method: Optional[str] = None,
        is_corroborated: bool = False,
        is_unverified: bool = False,
    ) -> EvidenceStrength:
        """Determines evidence strength without arbitrary score inflation."""
        if is_unverified:
            return EvidenceStrength.UNVERIFIED

        if is_corroborated:
            return EvidenceStrength.CORROBORATED

        if source_type in (
            EvidenceType.AUDIT_LOG,
            EvidenceType.TELEMETRY_RECORD,
            EvidenceType.VALIDATION_REPORT,
            EvidenceType.APPROVAL_SIGN_OFF,
            EvidenceType.CHANGE_RECORD,
        ):
            if verification_method:
                return EvidenceStrength.DIRECT
            return EvidenceStrength.CORROBORATED

        if source_type in (
            EvidenceType.POLICY_DOCUMENT,
            EvidenceType.ARCHITECTURE_DIAGRAM,
            EvidenceType.CODE_ARTIFACT,
            EvidenceType.DATASET_METADATA,
        ):
            return EvidenceStrength.INDIRECT

        if source_type == EvidenceType.HUMAN_ATTESTATION:
            return EvidenceStrength.INDIRECT

        return EvidenceStrength.UNKNOWN
