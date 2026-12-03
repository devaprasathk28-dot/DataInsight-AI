"""Phase 35: Governance Service.

Provides high-level service layer for governance APIs, CLI commands,
and fleet/model intelligence integration.
"""

from typing import Dict, List, Optional, Any

from src.ml.governance.governance_enums import (
    RequirementCategory,
    RequirementScope,
    RequirementApplicability,
    ControlType,
    ControlImplementationStatus,
    EvidenceType,
    EvidenceStrength,
    ReviewDecision,
    FindingCategory,
    FindingSeverity,
)
from src.ml.governance.governance_schemas import (
    GovernanceRegistryRecord,
    GovernanceRequirementRecord,
    GovernanceControlRecord,
    GovernanceEvidenceRecord,
    GovernanceAssessmentRecord,
    AuditFindingRecord,
    GovernanceReviewRecord,
    GovernanceConflictRecord,
    GovernanceCoverageRecord,
    AuditPackageRecord,
    GovernanceSnapshotRecord,
)
from src.ml.governance.governance_registry import GovernanceRegistry
from src.ml.governance.governance_engine import GovernanceEngine
from src.ml.governance.governance_store import GovernanceStore


class GovernanceService:
    """Service layer exposing AI governance, compliance, and audit intelligence operations."""

    def __init__(self, store: Optional[GovernanceStore] = None):
        self.store = store or GovernanceStore()
        self.engine = GovernanceEngine(store=self.store)

    def list_governance_registries(self) -> List[GovernanceRegistryRecord]:
        """Lists all governance registries."""
        return self.engine.list_registries()

    def get_governance_registry(self, governance_id: str) -> Optional[GovernanceRegistryRecord]:
        """Retrieves a single governance registry by ID."""
        reg = self.engine.get_registry(governance_id)
        return reg.record if reg else None

    def create_governance_registry(
        self,
        governance_name: str,
        description: Optional[str] = None,
        scope: RequirementScope = RequirementScope.MODEL_SPECIFIC,
        model_id: Optional[str] = None,
        fleet_id: Optional[str] = None,
    ) -> GovernanceRegistryRecord:
        """Creates a new governance registry."""
        reg = self.engine.create_registry(
            governance_name=governance_name,
            description=description,
            scope=scope,
            model_id=model_id,
            fleet_id=fleet_id,
        )
        return reg.record

    def get_requirements(self, governance_id: str) -> Optional[List[GovernanceRequirementRecord]]:
        """Retrieves requirements for a governance registry."""
        reg = self.engine.get_registry(governance_id)
        return reg.record.requirements if reg else None

    def get_controls(self, governance_id: str) -> Optional[List[GovernanceControlRecord]]:
        """Retrieves controls for a governance registry."""
        reg = self.engine.get_registry(governance_id)
        return reg.record.controls if reg else None

    def get_assessments(self, governance_id: str) -> Optional[List[GovernanceAssessmentRecord]]:
        """Retrieves or executes assessments for a governance registry."""
        reg = self.engine.get_registry(governance_id)
        if not reg:
            return None
        if not reg.record.assessments:
            reg.assess_all()
            self.engine.save_registry(reg)
        return reg.record.assessments

    def get_compliance_obligations(self, governance_id: str) -> Optional[List[Any]]:
        """Retrieves compliance obligations for a governance registry."""
        reg = self.engine.get_registry(governance_id)
        return reg.record.obligations if reg else None

    def get_evidence(self, governance_id: str) -> Optional[List[GovernanceEvidenceRecord]]:
        """Retrieves evidence records for a governance registry."""
        reg = self.engine.get_registry(governance_id)
        return reg.record.evidence_records if reg else None

    def get_findings(self, governance_id: str) -> Optional[List[AuditFindingRecord]]:
        """Retrieves or scans advisory audit findings."""
        reg = self.engine.get_registry(governance_id)
        if not reg:
            return None
        if not reg.record.findings:
            reg.scan_findings()
            self.engine.save_registry(reg)
        return reg.record.findings

    def get_ownership_view(self, governance_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves ownership and accountability coverage."""
        reg = self.engine.get_registry(governance_id)
        if not reg:
            return None
        cov = reg.calculate_coverage()
        return {
            "governance_id": governance_id,
            "subject_id": reg.record.model_id or reg.record.fleet_id or governance_id,
            "ownership_coverage": cov.ownership_coverage,
            "requirements_with_owner": [r.model_dump() for r in reg.record.requirements if r.owner],
            "requirements_missing_owner": [r.model_dump() for r in reg.record.requirements if not r.owner],
        }

    def get_documentation_view(self, governance_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves documentation governance coverage."""
        reg = self.engine.get_registry(governance_id)
        if not reg:
            return None
        cov = reg.calculate_coverage()
        doc_reqs = [r for r in reg.record.requirements if r.category == RequirementCategory.DOCUMENTATION]
        return {
            "governance_id": governance_id,
            "documentation_coverage": cov.documentation_coverage,
            "documentation_requirements": [r.model_dump() for r in doc_reqs],
            "documentation_evidence": [e.model_dump() for e in reg.record.evidence_records if e.source_type == EvidenceType.POLICY_DOCUMENT],
        }

    def get_reviews(self, governance_id: str) -> Optional[List[GovernanceReviewRecord]]:
        """Retrieves human review records."""
        reg = self.engine.get_registry(governance_id)
        return reg.record.reviews if reg else None

    def get_conflicts(self, governance_id: str) -> Optional[List[GovernanceConflictRecord]]:
        """Retrieves preserved evidence conflicts."""
        reg = self.engine.get_registry(governance_id)
        return reg.record.conflicts if reg else None

    def get_audit_view(self, governance_id: str) -> Optional[AuditPackageRecord]:
        """Generates or retrieves an audit package."""
        reg = self.engine.get_registry(governance_id)
        if not reg:
            return None
        pkg = reg.generate_audit_package()
        self.store.save_audit_package(pkg.audit_package_id, pkg.model_dump())
        return pkg

    def get_lineage(self, governance_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves audit lineage trace."""
        reg = self.engine.get_registry(governance_id)
        if not reg:
            return None
        subject_id = reg.record.model_id or reg.record.fleet_id or governance_id
        return {
            "governance_id": governance_id,
            "subject_id": subject_id,
            "requirements_count": len(reg.record.requirements),
            "controls_count": len(reg.record.controls),
            "evidence_count": len(reg.record.evidence_records),
            "assessments_count": len(reg.record.assessments),
            "findings_count": len(reg.record.findings),
            "reviews_count": len(reg.record.reviews),
        }

    def get_snapshot(self, governance_id: str) -> Optional[GovernanceSnapshotRecord]:
        """Generates an immutable snapshot."""
        reg = self.engine.get_registry(governance_id)
        if not reg:
            return None
        snap = reg.create_snapshot()
        self.store.save_snapshot(snap.snapshot_id, snap.model_dump())
        return snap
