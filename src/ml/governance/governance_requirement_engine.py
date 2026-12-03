"""Phase 35: Governance Requirement Engine.

Defines, normalizes, and evaluates applicability of AI governance requirements.
"""

from typing import Dict, List, Optional, Any
from datetime import datetime, timezone
import uuid

from src.ml.governance.governance_enums import (
    RequirementCategory,
    RequirementScope,
    RequirementApplicability,
    EvidenceType,
    GovernanceStatus,
)
from src.ml.governance.governance_schemas import GovernanceRequirementRecord


class GovernanceRequirementEngine:
    """Manages governance requirements and their context-dependent applicability."""

    @staticmethod
    def create_requirement(
        requirement_name: str,
        description: str,
        category: RequirementCategory = RequirementCategory.UNKNOWN,
        scope: RequirementScope = RequirementScope.MODEL_SPECIFIC,
        applicability: RequirementApplicability = RequirementApplicability.UNKNOWN,
        mandatory: bool = True,
        source: str = "ORGANIZATIONAL_POLICY",
        source_reference: Optional[str] = None,
        version: str = "1.0.0",
        effective_from: Optional[str] = None,
        effective_until: Optional[str] = None,
        jurisdiction: Optional[str] = None,
        business_context: Optional[str] = None,
        required_evidence_types: Optional[List[EvidenceType]] = None,
        required_controls: Optional[List[str]] = None,
        owner: Optional[str] = None,
        status: GovernanceStatus = GovernanceStatus.ACTIVE,
        evidence_ids: Optional[List[str]] = None,
        provenance: Optional[Dict[str, Any]] = None,
    ) -> GovernanceRequirementRecord:
        """Constructs a validated governance requirement record."""
        if not requirement_name or not str(requirement_name).strip():
            raise ValueError("requirement_name must be provided.")
        if not description or not str(description).strip():
            raise ValueError("description must be provided.")

        return GovernanceRequirementRecord(
            requirement_name=requirement_name.strip(),
            description=description.strip(),
            category=category,
            scope=scope,
            applicability=applicability,
            mandatory=mandatory,
            source=source.strip() if source else "ORGANIZATIONAL_POLICY",
            source_reference=source_reference.strip() if source_reference else None,
            version=version.strip() if version else "1.0.0",
            effective_from=effective_from,
            effective_until=effective_until,
            jurisdiction=jurisdiction.strip() if jurisdiction else None,
            business_context=business_context.strip() if business_context else None,
            required_evidence_types=required_evidence_types or [],
            required_controls=required_controls or [],
            owner=owner.strip() if owner else None,
            status=status,
            evidence_ids=evidence_ids or [],
            provenance=provenance or {},
            created_at=datetime.now(timezone.utc).isoformat(),
            updated_at=datetime.now(timezone.utc).isoformat(),
        )

    @staticmethod
    def evaluate_applicability(
        requirement: GovernanceRequirementRecord,
        environment: Optional[str] = None,
        criticality: Optional[str] = None,
        jurisdiction: Optional[str] = None,
    ) -> RequirementApplicability:
        """Evaluates applicability based on explicit context without naming inference."""
        # If explicitly assigned, return that
        if requirement.applicability in (RequirementApplicability.APPLICABLE, RequirementApplicability.NOT_APPLICABLE):
            return requirement.applicability

        # Check jurisdiction match if requirement specifies jurisdiction
        if requirement.jurisdiction and jurisdiction:
            if requirement.jurisdiction.upper() != jurisdiction.upper():
                return RequirementApplicability.NOT_APPLICABLE

        # If model is experimental/dev, production-only requirements might be potentially applicable or not applicable
        if environment and "PROD" in environment.upper() and requirement.scope == RequirementScope.ENVIRONMENT_SPECIFIC:
            return RequirementApplicability.APPLICABLE

        if criticality:
            crit_upper = criticality.upper()
            if crit_upper in ("CRITICAL", "HIGH") and requirement.mandatory:
                return RequirementApplicability.APPLICABLE

        return RequirementApplicability.UNKNOWN
