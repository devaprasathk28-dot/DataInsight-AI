"""Phase 34: Dependency Graph Engine.

Constructs explicit directed dependency graphs mapping models to datasets,
features, upstream models, services, APIs, and infrastructure.
"""

from typing import Dict, List, Optional
import uuid

from src.ml.model_fleet.fleet_enums import DependencyType, RelationshipStatus
from src.ml.model_fleet.fleet_schemas import ModelDependencyRecord


class DependencyGraphEngine:
    """Manages cross-model and asset dependency graphs."""

    @staticmethod
    def create_dependency(
        source_model_id: str,
        target_asset_id: str,
        target_asset_name: str,
        dependency_type: DependencyType,
        relationship_status: RelationshipStatus = RelationshipStatus.POSSIBLE,
        evidence_source: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> ModelDependencyRecord:
        """Constructs an explicit dependency record."""
        if not source_model_id or not source_model_id.strip():
            raise ValueError("source_model_id must be provided.")
        if not target_asset_id or not target_asset_id.strip():
            raise ValueError("target_asset_id must be provided.")

        return ModelDependencyRecord(
            source_model_id=source_model_id.strip(),
            target_asset_id=target_asset_id.strip(),
            target_asset_name=target_asset_name.strip(),
            dependency_type=dependency_type,
            relationship_status=relationship_status,
            evidence_source=evidence_source.strip() if evidence_source else None,
            notes=notes.strip() if notes else None,
        )

    @staticmethod
    def build_adjacency_list(dependencies: List[ModelDependencyRecord]) -> Dict[str, List[Dict[str, str]]]:
        """Builds directed adjacency list mapping source models to dependent targets."""
        adj: Dict[str, List[Dict[str, str]]] = {}
        for dep in dependencies:
            if dep.source_model_id not in adj:
                adj[dep.source_model_id] = []
            adj[dep.source_model_id].append({
                "target_id": dep.target_asset_id,
                "target_name": dep.target_asset_name,
                "dependency_type": dep.dependency_type.value,
                "status": dep.relationship_status.value,
            })
        return adj
