"""Phase 35: Governance Registry.

High-level manager orchestrating requirements, controls, evidence,
assessments, findings, reviews, conflicts, audit packages, and snapshots.
"""

from typing import Dict, List, Optional, Any
from datetime import datetime, timezone

from src.ml.governance.governance_enums import (
    GovernanceStatus,
    RequirementCategory,
    RequirementScope,
    RequirementApplicability,
    ControlType,
    ControlImplementationStatus,
    ControlVerificationStatus,
    EvidenceType,
    EvidenceStrength,
    EvidenceFreshness,
    FindingCategory,
    FindingSeverity,
    FindingStatus,
    ReviewDecision,
)
from src.ml.governance.governance_schemas import (
    GovernanceRegistryRecord,
    GovernanceRequirementRecord,
    GovernanceControlRecord,
    GovernanceEvidenceRecord,
    GovernanceAssessmentRecord,
    ComplianceObligationRecord,
    AuditFindingRecord,
    GovernanceReviewRecord,
    GovernanceConflictRecord,
    GovernancePolicyRecord,
    GovernanceCoverageRecord,
    AuditPackageRecord,
    GovernanceSnapshotRecord,
)
from src.ml.governance.governance_requirement_engine import GovernanceRequirementEngine
from src.ml.governance.governance_control_engine import GovernanceControlEngine
from src.ml.governance.governance_assessment_engine import GovernanceAssessmentEngine
from src.ml.governance.evidence_engine import EvidenceEngine
from src.ml.governance.evidence_freshness import EvidenceFreshnessEngine
from src.ml.governance.governance_finding_engine import GovernanceFindingEngine
from src.ml.governance.governance_review_engine import GovernanceReviewEngine
from src.ml.governance.governance_conflict_engine import GovernanceConflictEngine
from src.ml.governance.governance_coverage import GovernanceCoverageEngine
from src.ml.governance.governance_snapshot import GovernanceSnapshotEngine
from src.ml.governance.audit_package import AuditPackageEngine


class GovernanceRegistry:
    """Orchestrates model and fleet AI governance intelligence."""

    def __init__(
        self,
        governance_name: str = "Standard Governance Registry",
        description: Optional[str] = None,
        scope: RequirementScope = RequirementScope.MODEL_SPECIFIC,
        model_id: Optional[str] = None,
        fleet_id: Optional[str] = None,
        policy: Optional[GovernancePolicyRecord] = None,
        governance_id: Optional[str] = None,
    ):
        self.record = GovernanceRegistryRecord(
            governance_id=governance_id or f"gov-{uuid_hex()}",
            governance_name=governance_name,
            description=description,
            scope=scope,
            model_id=model_id,
            fleet_id=fleet_id,
            policy=policy or GovernancePolicyRecord(policy_name="Standard Governance Policy"),
        )

    def add_requirement(
        self,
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
        evidence_ids: Optional[List[str]] = None,
        provenance: Optional[Dict[str, Any]] = None,
    ) -> GovernanceRequirementRecord:
        """Adds an explicit governance requirement."""
        req = GovernanceRequirementEngine.create_requirement(
            requirement_name=requirement_name,
            description=description,
            category=category,
            scope=scope,
            applicability=applicability,
            mandatory=mandatory,
            source=source,
            source_reference=source_reference,
            version=version,
            effective_from=effective_from,
            effective_until=effective_until,
            jurisdiction=jurisdiction,
            business_context=business_context,
            required_evidence_types=required_evidence_types,
            required_controls=required_controls,
            owner=owner,
            evidence_ids=evidence_ids,
            provenance=provenance,
        )
        self.record.requirements.append(req)
        self.record.updated_at = datetime.now(timezone.utc).isoformat()
        return req

    def add_control(
        self,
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
        """Adds a governance control record."""
        ctrl = GovernanceControlEngine.create_control(
            control_name=control_name,
            description=description,
            requirement_id=requirement_id,
            control_type=control_type,
            implementation_status=implementation_status,
            owner=owner,
            scope=scope,
            is_shared=is_shared,
            applicable_model_ids=applicable_model_ids,
            evidence_ids=evidence_ids,
            verification_status=verification_status,
            last_verified_at=last_verified_at,
            next_review_at=next_review_at,
            source=source,
            provenance=provenance,
        )
        self.record.controls.append(ctrl)
        self.record.updated_at = datetime.now(timezone.utc).isoformat()
        return ctrl

    def add_evidence(
        self,
        source: str,
        source_type: EvidenceType = EvidenceType.UNKNOWN,
        subject_id: Optional[str] = None,
        source_reference: Optional[str] = None,
        observed_value: Any = None,
        normalized_value: Optional[str] = None,
        effective_at: Optional[str] = None,
        expiration_at: Optional[str] = None,
        verification_method: Optional[str] = None,
        strength: Optional[EvidenceStrength] = None,
        provenance: Optional[Dict[str, Any]] = None,
        notes: Optional[str] = None,
    ) -> GovernanceEvidenceRecord:
        """Adds a supporting evidence record."""
        subj_id = subject_id or self.record.model_id or self.record.fleet_id or self.record.governance_id
        evi = EvidenceEngine.create_evidence(
            subject_id=subj_id,
            source=source,
            source_type=source_type,
            source_reference=source_reference,
            observed_value=observed_value,
            normalized_value=normalized_value,
            effective_at=effective_at,
            expiration_at=expiration_at,
            verification_method=verification_method,
            strength=strength,
            provenance=provenance,
            notes=notes,
        )
        # Evaluate freshness using policy
        evi.freshness = EvidenceFreshnessEngine.evaluate_freshness(evi, self.record.policy)
        self.record.evidence_records.append(evi)
        self.record.updated_at = datetime.now(timezone.utc).isoformat()
        return evi

    def add_conflict(
        self,
        field_name: str,
        source_a: str,
        value_a: Any,
        source_b: str,
        value_b: Any,
        subject_id: Optional[str] = None,
    ) -> GovernanceConflictRecord:
        """Adds a preserved contradictory evidence conflict."""
        subj_id = subject_id or self.record.model_id or self.record.fleet_id or self.record.governance_id
        cnf = GovernanceConflictEngine.create_conflict(
            subject_id=subj_id,
            field_name=field_name,
            source_a=source_a,
            value_a=value_a,
            source_b=source_b,
            value_b=value_b,
        )
        self.record.conflicts.append(cnf)
        self.record.updated_at = datetime.now(timezone.utc).isoformat()
        return cnf

    def assess_all(self) -> List[GovernanceAssessmentRecord]:
        """Evaluates assessments across all registered requirements."""
        subject_id = self.record.model_id or self.record.fleet_id or self.record.governance_id
        assessments: List[GovernanceAssessmentRecord] = []

        for req in self.record.requirements:
            asmt = GovernanceAssessmentEngine.assess_requirement(
                subject_id=subject_id,
                requirement=req,
                controls=self.record.controls,
                evidence_records=self.record.evidence_records,
            )
            assessments.append(asmt)

        self.record.assessments = assessments
        self.record.updated_at = datetime.now(timezone.utc).isoformat()
        return assessments

    def scan_findings(self) -> List[AuditFindingRecord]:
        """Synthesizes advisory audit findings."""
        subject_id = self.record.model_id or self.record.fleet_id or self.record.governance_id
        findings = GovernanceFindingEngine.identify_findings(
            subject_id=subject_id,
            requirements=self.record.requirements,
            controls=self.record.controls,
            assessments=self.record.assessments,
            evidence_records=self.record.evidence_records,
            conflicts=self.record.conflicts,
        )
        self.record.findings = findings
        self.record.updated_at = datetime.now(timezone.utc).isoformat()
        return findings

    def record_review(
        self,
        reviewer: str,
        decision: ReviewDecision,
        reason: str,
        reviewer_role: str = "GOVERNANCE_OFFICER",
        review_type: str = "PERIODIC_GOVERNANCE_REVIEW",
        evidence_acknowledged: Optional[List[str]] = None,
        unknowns_acknowledged: Optional[List[str]] = None,
        conflicts_acknowledged: Optional[List[str]] = None,
        conditions: Optional[List[str]] = None,
        follow_up_required: bool = False,
        next_review_due: Optional[str] = None,
    ) -> GovernanceReviewRecord:
        """Records an attested human governance review decision."""
        subject_id = self.record.model_id or self.record.fleet_id or self.record.governance_id
        rev = GovernanceReviewEngine.record_review(
            subject_id=subject_id,
            reviewer=reviewer,
            decision=decision,
            reason=reason,
            reviewer_role=reviewer_role,
            review_type=review_type,
            evidence_acknowledged=evidence_acknowledged,
            unknowns_acknowledged=unknowns_acknowledged,
            conflicts_acknowledged=conflicts_acknowledged,
            conditions=conditions,
            follow_up_required=follow_up_required,
            next_review_due=next_review_due,
        )
        self.record.reviews.append(rev)
        self.record.updated_at = datetime.now(timezone.utc).isoformat()
        return rev

    def calculate_coverage(self) -> GovernanceCoverageRecord:
        """Calculates independent multidimensional coverage indicators."""
        subject_id = self.record.model_id or self.record.fleet_id or self.record.governance_id
        return GovernanceCoverageEngine.calculate_coverage(
            subject_id=subject_id,
            requirements=self.record.requirements,
            controls=self.record.controls,
            assessments=self.record.assessments,
            evidence_records=self.record.evidence_records,
        )

    def create_snapshot(self) -> GovernanceSnapshotRecord:
        """Creates an immutable content-hashed snapshot of current governance state."""
        return GovernanceSnapshotEngine.create_snapshot(self.record)

    def generate_audit_package(self, package_name: Optional[str] = None) -> AuditPackageRecord:
        """Generates a reproducible, evidence-linked audit package."""
        return AuditPackageEngine.generate_audit_package(self.record, package_name)


def uuid_hex() -> str:
    import uuid
    return uuid.uuid4().hex[:8]
