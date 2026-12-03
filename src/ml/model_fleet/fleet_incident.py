"""Phase 34: Fleet Incident Engine.

Tracks cross-model incidents and correlates timing/dependencies without
jumping from correlation to causality.
"""

from typing import Dict, List, Optional
import uuid

from src.ml.model_fleet.fleet_schemas import CrossModelIncidentRecord


class FleetIncidentEngine:
    """Manages cross-model incident correlation and investigation."""

    @staticmethod
    def record_cross_model_incident(
        fleet_id: str,
        affected_model_ids: List[str],
        title: str,
        description: str,
        shared_resource_ids: Optional[List[str]] = None,
        is_temporally_correlated: bool = True,
        is_shared_dependency_correlated: bool = False,
    ) -> CrossModelIncidentRecord:
        """Records an incident observed across multiple models."""
        if not title or not title.strip():
            raise ValueError("title must be provided.")
        if not affected_model_ids:
            raise ValueError("affected_model_ids cannot be empty.")

        return CrossModelIncidentRecord(
            fleet_id=fleet_id,
            affected_model_ids=affected_model_ids,
            shared_resource_ids=shared_resource_ids or [],
            title=title.strip(),
            description=description.strip(),
            is_temporally_correlated=is_temporally_correlated,
            is_shared_dependency_correlated=is_shared_dependency_correlated,
            cause_confirmed=False,  # Strict boundary: correlation is not causation
        )
