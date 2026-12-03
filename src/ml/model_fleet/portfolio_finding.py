"""Phase 34: Portfolio Finding Engine.

Generates actionable governance findings (orphaned models, stale assets,
governance gaps, concentration risks) with explicit review actions.
"""

from typing import Dict, List, Optional
import uuid

from src.ml.model_fleet.fleet_enums import (
    FindingSeverity,
    FindingType,
    OwnershipStatus,
    ReviewActionType,
)
from src.ml.model_fleet.fleet_schemas import (
    LifecycleCoverageMatrix,
    ModelAssetRecord,
    PortfolioGovernanceFinding,
    SharedResourceRecord,
)


class PortfolioFindingEngine:
    """Detects and formulates structured portfolio governance findings."""

    @staticmethod
    def generate_findings(
        fleet_id: str,
        models: List[ModelAssetRecord],
        shared_resources: List[SharedResourceRecord],
        coverage_matrices: List[LifecycleCoverageMatrix],
    ) -> List[PortfolioGovernanceFinding]:
        """Generates evidence-backed portfolio findings."""
        findings: List[PortfolioGovernanceFinding] = []

        # 1. Orphaned Models
        for m in models:
            if m.is_orphaned:
                findings.append(
                    PortfolioGovernanceFinding(
                        fleet_id=fleet_id,
                        model_id=m.model_id,
                        finding_type=FindingType.ORPHANED_MODEL,
                        severity=FindingSeverity.HIGH,
                        claim=f"Model '{m.model_id}' ({m.model_name}) is orphaned without confirmed ownership or business domain.",
                        evidence=f"Owners: {[o.model_dump() for o in m.owners]}, BusinessContext: {m.business_context}",
                        recommended_review_action=ReviewActionType.OWNER_CONFIRMATION_REQUIRED,
                    )
                )

        # 2. Stale Models
        for m in models:
            if m.is_stale:
                findings.append(
                    PortfolioGovernanceFinding(
                        fleet_id=fleet_id,
                        model_id=m.model_id,
                        finding_type=FindingType.POTENTIALLY_STALE,
                        severity=FindingSeverity.MEDIUM,
                        claim=f"Model '{m.model_id}' is potentially stale (lifecycle state: {m.lifecycle_state.value}).",
                        evidence=f"Lifecycle: {m.lifecycle_state.value}, ValidationRef: {m.validation_reference}",
                        recommended_review_action=ReviewActionType.REVIEW_REQUIRED,
                    )
                )

        # 3. Governance Gaps
        for cov in coverage_matrices:
            if cov.has_governance_gaps:
                findings.append(
                    PortfolioGovernanceFinding(
                        fleet_id=fleet_id,
                        model_id=cov.model_id,
                        finding_type=FindingType.GOVERNANCE_GAP,
                        severity=FindingSeverity.MEDIUM,
                        claim=f"Model '{cov.model_id}' has unfulfilled governance layers: {', '.join(cov.missing_layers)}",
                        evidence=f"Missing layers: {cov.missing_layers}",
                        recommended_review_action=ReviewActionType.EVIDENCE_REQUIRED,
                    )
                )

        # 4. Shared Dependency Concentration
        for res in shared_resources:
            if len(res.dependent_model_ids) >= 3:
                findings.append(
                    PortfolioGovernanceFinding(
                        fleet_id=fleet_id,
                        model_id=None,
                        finding_type=FindingType.SHARED_DEPENDENCY_CONCENTRATION,
                        severity=res.concentration_severity,
                        claim=f"Shared resource '{res.resource_name}' ({res.resource_type}) is used by {len(res.dependent_model_ids)} models.",
                        evidence=f"Resource ID: {res.resource_id}, Dependent Models: {res.dependent_model_ids}",
                        affected_dependencies=[res.resource_id],
                        recommended_review_action=ReviewActionType.DEPENDENCY_REVIEW_REQUIRED,
                    )
                )

        # 5. Ownership Gaps
        for m in models:
            has_confirmed = any(
                o.status in (OwnershipStatus.CONFIRMED, OwnershipStatus.CORROBORATED)
                for o in m.owners
            )
            if not has_confirmed and not m.is_orphaned:
                findings.append(
                    PortfolioGovernanceFinding(
                        fleet_id=fleet_id,
                        model_id=m.model_id,
                        finding_type=FindingType.OWNERSHIP_GAP,
                        severity=FindingSeverity.MEDIUM,
                        claim=f"Model '{m.model_id}' lacks verified or corroborated technical ownership.",
                        evidence=f"Current owners: {[o.owner_id for o in m.owners]}",
                        recommended_review_action=ReviewActionType.OWNER_CONFIRMATION_REQUIRED,
                    )
                )

        return findings
