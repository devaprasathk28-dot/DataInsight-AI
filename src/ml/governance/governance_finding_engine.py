"""Phase 35: Governance Finding Engine.

Identifies advisory governance findings, accountability gaps, documentation gaps,
and evidence conflicts.
Strict Architectural Boundary:
  Findings are advisory review records for human officers.
  P35 findings NEVER trigger automatic blocking, remediation, or model mutation.
"""

from typing import Dict, List, Optional, Any
from datetime import datetime, timezone
import uuid

from src.ml.governance.governance_enums import (
    FindingCategory,
    FindingSeverity,
    FindingStatus,
    AssessmentStatus,
    ControlImplementationStatus,
    EvidenceFreshness,
)
from src.ml.governance.governance_schemas import (
    AuditFindingRecord,
    GovernanceRequirementRecord,
    GovernanceControlRecord,
    GovernanceAssessmentRecord,
    GovernanceEvidenceRecord,
    GovernanceConflictRecord,
)


class GovernanceFindingEngine:
    """Detects governance gaps and synthesizes advisory audit findings."""

    @staticmethod
    def create_finding(
        subject_id: str,
        finding_category: FindingCategory,
        title: str,
        description: str,
        severity: FindingSeverity = FindingSeverity.MEDIUM,
        requirement_id: Optional[str] = None,
        control_id: Optional[str] = None,
        evidence_ids: Optional[List[str]] = None,
        recommended_review_action: str = "HUMAN_GOVERNANCE_REVIEW_REQUIRED",
    ) -> AuditFindingRecord:
        """Constructs an advisory audit finding record."""
        if not subject_id or not str(subject_id).strip():
            raise ValueError("subject_id must be provided.")
        if not title or not str(title).strip():
            raise ValueError("title must be provided.")
        if not description or not str(description).strip():
            raise ValueError("description must be provided.")

        return AuditFindingRecord(
            subject_id=subject_id.strip(),
            finding_category=finding_category,
            severity=severity,
            title=title.strip(),
            description=description.strip(),
            requirement_id=requirement_id,
            control_id=control_id,
            evidence_ids=evidence_ids or [],
            status=FindingStatus.OPEN,
            recommended_review_action=recommended_review_action,
            identified_at=datetime.now(timezone.utc).isoformat(),
        )

    @staticmethod
    def identify_findings(
        subject_id: str,
        requirements: List[GovernanceRequirementRecord],
        controls: List[GovernanceControlRecord],
        assessments: List[GovernanceAssessmentRecord],
        evidence_records: List[GovernanceEvidenceRecord],
        conflicts: List[GovernanceConflictRecord],
    ) -> List[AuditFindingRecord]:
        """Scans governance state and produces advisory findings."""
        findings: List[AuditFindingRecord] = []

        # 1. Check for missing ownership on requirements
        for req in requirements:
            if not req.owner:
                findings.append(
                    GovernanceFindingEngine.create_finding(
                        subject_id=subject_id,
                        finding_category=FindingCategory.OWNERSHIP_GAP,
                        severity=FindingSeverity.HIGH if req.mandatory else FindingSeverity.MEDIUM,
                        title=f"Unassigned Ownership for Requirement {req.requirement_name}",
                        description=f"Requirement '{req.requirement_name}' ({req.requirement_id}) has no assigned owner.",
                        requirement_id=req.requirement_id,
                        recommended_review_action="ASSIGN_GOVERNANCE_OWNER",
                    )
                )

        # 2. Check for unimplemented mandatory controls
        for ctrl in controls:
            if ctrl.implementation_status in (
                ControlImplementationStatus.NOT_IMPLEMENTED,
                ControlImplementationStatus.UNKNOWN,
            ):
                findings.append(
                    GovernanceFindingEngine.create_finding(
                        subject_id=subject_id,
                        finding_category=FindingCategory.MODEL_GOVERNANCE_GAP,
                        severity=FindingSeverity.HIGH,
                        title=f"Unimplemented or Unverified Control {ctrl.control_name}",
                        description=f"Control '{ctrl.control_name}' is in status {ctrl.implementation_status.value}.",
                        control_id=ctrl.control_id,
                        recommended_review_action="VERIFY_CONTROL_IMPLEMENTATION",
                    )
                )

        # 3. Check for stale or expired evidence
        for evi in evidence_records:
            if evi.freshness == EvidenceFreshness.EXPIRED:
                findings.append(
                    GovernanceFindingEngine.create_finding(
                        subject_id=subject_id,
                        finding_category=FindingCategory.STALE_EVIDENCE,
                        severity=FindingSeverity.HIGH,
                        title=f"Expired Evidence {evi.evidence_id}",
                        description=f"Evidence from source '{evi.source}' has expired validity ({evi.expiration_at}).",
                        evidence_ids=[evi.evidence_id],
                        recommended_review_action="REFRESH_EVIDENCE_ARTIFACT",
                    )
                )
            elif evi.freshness == EvidenceFreshness.STALE:
                findings.append(
                    GovernanceFindingEngine.create_finding(
                        subject_id=subject_id,
                        finding_category=FindingCategory.STALE_EVIDENCE,
                        severity=FindingSeverity.MEDIUM,
                        title=f"Stale Evidence {evi.evidence_id}",
                        description=f"Evidence from source '{evi.source}' exceeds maximum policy age.",
                        evidence_ids=[evi.evidence_id],
                        recommended_review_action="REVIEW_EVIDENCE_RECENCY",
                    )
                )

        # 4. Check for unresolved conflicts
        for cnf in conflicts:
            findings.append(
                GovernanceFindingEngine.create_finding(
                    subject_id=subject_id,
                    finding_category=FindingCategory.CONFLICTING_EVIDENCE,
                    severity=FindingSeverity.HIGH,
                    title=f"Conflicting Evidence on {cnf.field_name}",
                    description=f"Contradictory values detected between '{cnf.source_a}' ({cnf.value_a}) and '{cnf.source_b}' ({cnf.value_b}).",
                    recommended_review_action="RESOLVE_GOVERNANCE_CONFLICT",
                )
            )

        return findings
