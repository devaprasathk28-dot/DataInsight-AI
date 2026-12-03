"""Model Version Engine.

Manages model version graph, lineage (e.g. v1 -> v2 -> v3), and version lifecycle states.
"""

from typing import Any, Dict, List, Optional
from src.ml.model_lifecycle.lifecycle_schemas import ModelVersionRecord


class ModelVersionEngine:
    """Maintains model version graph and lineage."""

    @staticmethod
    def register_version(
        lifecycle_id: str,
        model_id: str,
        algorithm_id: str,
        selection_id: str,
        approval_id: str,
        algorithm_version: str = "1.0.0",
        baseline_id: Optional[str] = None,
        parent_version_id: Optional[str] = None,
    ) -> ModelVersionRecord:
        """Registers a new model version node in the version graph."""
        return ModelVersionRecord(
            lifecycle_id=lifecycle_id,
            model_id=model_id,
            algorithm_id=algorithm_id,
            algorithm_version=algorithm_version,
            selection_id=selection_id,
            approval_id=approval_id,
            baseline_id=baseline_id,
            parent_version_id=parent_version_id,
            status="ACTIVE",
        )

    @staticmethod
    def supersede_version(
        version_record: ModelVersionRecord,
    ) -> ModelVersionRecord:
        """Marks a version as superseded by a newer model version."""
        version_record.status = "SUPERSEDED"
        return version_record

    @staticmethod
    def retire_version(
        version_record: ModelVersionRecord,
    ) -> ModelVersionRecord:
        """Marks a version as retired."""
        version_record.status = "RETIRED"
        return version_record
