"""Phase 35: Governance Engine (Main Facade).

Provides unified access to governance operations, registry management,
fleet-level governance aggregation, and audit package creation.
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
    GovernancePolicyRecord,
    GovernanceCoverageRecord,
    AuditPackageRecord,
    GovernanceSnapshotRecord,
)
from src.ml.governance.governance_registry import GovernanceRegistry
from src.ml.governance.governance_store import GovernanceStore


class GovernanceEngine:
    """Central facade coordinating AI governance intelligence across models and fleets."""

    def __init__(self, store: Optional[GovernanceStore] = None):
        self.store = store or GovernanceStore()

    def create_registry(
        self,
        governance_name: str,
        description: Optional[str] = None,
        scope: RequirementScope = RequirementScope.MODEL_SPECIFIC,
        model_id: Optional[str] = None,
        fleet_id: Optional[str] = None,
        policy: Optional[GovernancePolicyRecord] = None,
    ) -> GovernanceRegistry:
        """Creates and stores a new governance registry."""
        reg = GovernanceRegistry(
            governance_name=governance_name,
            description=description,
            scope=scope,
            model_id=model_id,
            fleet_id=fleet_id,
            policy=policy,
        )
        self.store.save_registry(reg.record)
        return reg

    def get_registry(self, governance_id: str) -> Optional[GovernanceRegistry]:
        """Loads a stored governance registry."""
        record = self.store.load_registry(governance_id)
        if not record:
            return None
        reg = GovernanceRegistry(governance_id=record.governance_id)
        reg.record = record
        return reg

    def save_registry(self, registry: GovernanceRegistry) -> str:
        """Persists a governance registry."""
        return self.store.save_registry(registry.record)

    def list_registries(self) -> List[GovernanceRegistryRecord]:
        """Lists all registered governance records."""
        return self.store.list_registries()
