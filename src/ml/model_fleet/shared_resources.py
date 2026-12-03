"""Phase 34: Shared Resource Engine.

Identifies and analyzes shared datasets, feature pipelines, and infrastructure
across multiple models. Strictly separates shared dependency from common cause.
"""

from typing import Dict, List, Optional
from collections import defaultdict

from src.ml.model_fleet.fleet_enums import (
    DependencyImpactStatus,
    DependencyType,
    FindingSeverity,
)
from src.ml.model_fleet.fleet_schemas import (
    ModelDependencyRecord,
    SharedResourceRecord,
)


class SharedResourceEngine:
    """Detects and monitors shared resource concentrations across the fleet."""

    @staticmethod
    def identify_shared_resources(
        dependencies: List[ModelDependencyRecord],
    ) -> List[SharedResourceRecord]:
        """Groups dependencies to identify shared resources across multiple models."""
        grouped = defaultdict(list)
        type_map = {}
        name_map = {}

        for dep in dependencies:
            grouped[dep.target_asset_id].append(dep.source_model_id)
            type_map[dep.target_asset_id] = dep.dependency_type.value
            name_map[dep.target_asset_id] = dep.target_asset_name

        shared_list: List[SharedResourceRecord] = []
        for asset_id, model_ids in grouped.items():
            unique_models = sorted(list(set(model_ids)))
            count = len(unique_models)
            severity = FindingSeverity.LOW
            if count >= 10:
                severity = FindingSeverity.HIGH
            elif count >= 3:
                severity = FindingSeverity.MEDIUM

            shared_list.append(
                SharedResourceRecord(
                    resource_id=asset_id,
                    resource_name=name_map.get(asset_id, asset_id),
                    resource_type=type_map.get(asset_id, "RESOURCE"),
                    dependent_model_ids=unique_models,
                    concentration_severity=severity,
                    has_reported_issue=False,
                    impact_status=DependencyImpactStatus.UNAFFECTED,
                )
            )

        return sorted(shared_list, key=lambda r: len(r.dependent_model_ids), reverse=True)

    @staticmethod
    def evaluate_dependency_impact(
        resource: SharedResourceRecord,
        has_verified_anomaly: bool,
        independent_model_evidence: Optional[Dict[str, bool]] = None,
    ) -> DependencyImpactStatus:
        """Strict non-causal impact assessment:
        If a shared resource has an anomaly, models are POTENTIALLY_AFFECTED.
        They only become CONFIRMED_AFFECTED if explicit independent evidence is provided.
        Shared dependency alone NEVER equals CONFIRMED_AFFECTED.
        """
        if not has_verified_anomaly:
            return DependencyImpactStatus.UNAFFECTED

        if independent_model_evidence and any(independent_model_evidence.values()):
            return DependencyImpactStatus.CONFIRMED_AFFECTED

        return DependencyImpactStatus.POTENTIALLY_AFFECTED

    @staticmethod
    def evaluate_model_impact(
        model_id: str,
        resource: SharedResourceRecord,
        has_verified_anomaly: bool,
        model_specific_evidence: Optional[bool] = None,
    ) -> DependencyImpactStatus:
        """Evaluates impact for a specific model without assuming common cause."""
        if not has_verified_anomaly or model_id not in resource.dependent_model_ids:
            return DependencyImpactStatus.UNAFFECTED

        if model_specific_evidence is True:
            return DependencyImpactStatus.CONFIRMED_AFFECTED

        if model_specific_evidence is False:
            return DependencyImpactStatus.UNAFFECTED

        # When evidence is missing or unverified, impact is ONLY POTENTIALLY_AFFECTED
        return DependencyImpactStatus.POTENTIALLY_AFFECTED

