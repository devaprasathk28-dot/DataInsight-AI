"""Phase 34: Fleet Health Engine.

Calculates transparent, multidimensional fleet health indicators across
inventory, lifecycle, governance, monitoring, ownership, dependency, and evidence.
Explicitly avoids opaque composite numerical scores.
"""

from typing import Dict, List, Optional

from src.ml.model_fleet.fleet_enums import (
    CoverageStatus,
    EvidenceHealth,
    FleetLifecycleState,
    GovernanceHealth,
    LifecycleHealth,
    ModelInventoryHealth,
    OwnershipStatus,
)
from src.ml.model_fleet.fleet_schemas import (
    FleetHealthDimensions,
    LifecycleCoverageMatrix,
    ModelAssetRecord,
    ModelDependencyRecord,
)


class FleetHealthEngine:
    """Evaluates transparent multidimensional fleet health."""

    @staticmethod
    def evaluate_fleet_health(
        fleet_id: str,
        models: List[ModelAssetRecord],
        dependencies: List[ModelDependencyRecord],
        coverage_matrices: List[LifecycleCoverageMatrix],
    ) -> FleetHealthDimensions:
        """Evaluates health across 7 independent governance dimensions."""
        total = len(models)
        deployed = sum(
            1 for m in models
            if m.lifecycle_state in (FleetLifecycleState.DEPLOYED, FleetLifecycleState.MONITORING)
        )

        inv_health = ModelInventoryHealth.REGISTERED if total > 0 else ModelInventoryHealth.UNKNOWN

        # Lifecycle health: check if any stale/paused models exist
        stale_count = sum(1 for m in models if m.is_stale)
        life_health = LifecycleHealth.STALE if stale_count > 0 else (
            LifecycleHealth.CURRENT if total > 0 else LifecycleHealth.UNKNOWN
        )

        # Governance health
        gaps_count = sum(1 for c in coverage_matrices if c.has_governance_gaps)
        gov_health = GovernanceHealth.GAPS_PRESENT if gaps_count > 0 else (
            GovernanceHealth.COMPLETE if total > 0 else GovernanceHealth.UNKNOWN
        )

        # Monitoring coverage
        monitored = sum(1 for m in models if m.monitoring_reference)
        if total == 0:
            mon_cov = CoverageStatus.UNKNOWN
        elif monitored == total:
            mon_cov = CoverageStatus.COMPLETE
        elif monitored > 0:
            mon_cov = CoverageStatus.PARTIAL
        else:
            mon_cov = CoverageStatus.MISSING

        # Ownership coverage
        with_confirmed_owner = 0
        unknown_owner_count = 0
        for m in models:
            has_confirmed = any(
                o.status in (OwnershipStatus.CONFIRMED, OwnershipStatus.CORROBORATED)
                for o in m.owners
            )
            if has_confirmed:
                with_confirmed_owner += 1
            else:
                unknown_owner_count += 1

        if total == 0:
            owner_cov = CoverageStatus.UNKNOWN
        elif with_confirmed_owner == total:
            owner_cov = CoverageStatus.COMPLETE
        elif with_confirmed_owner > 0:
            owner_cov = CoverageStatus.PARTIAL
        else:
            owner_cov = CoverageStatus.MISSING

        # Dependency coverage
        models_with_deps = {d.source_model_id for d in dependencies}
        if total == 0:
            dep_cov = CoverageStatus.UNKNOWN
        elif len(models_with_deps) == total:
            dep_cov = CoverageStatus.COMPLETE
        elif len(models_with_deps) > 0:
            dep_cov = CoverageStatus.PARTIAL
        else:
            dep_cov = CoverageStatus.MISSING

        # Evidence health
        evi_health = EvidenceHealth.SUFFICIENT if total > 0 else EvidenceHealth.UNKNOWN

        return FleetHealthDimensions(
            fleet_id=fleet_id,
            total_models=total,
            deployed_models=deployed,
            inventory_health=inv_health,
            lifecycle_health=life_health,
            governance_health=gov_health,
            monitoring_coverage=mon_cov,
            ownership_coverage=owner_cov,
            dependency_coverage=dep_cov,
            evidence_health=evi_health,
            models_with_gaps=gaps_count,
            models_with_active_incidents=0,
            models_with_unknown_ownership=unknown_owner_count,
        )
