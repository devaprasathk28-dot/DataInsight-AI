"""Phase 34: Lifecycle Aggregation Engine.

Aggregates and summarizes lifecycle states across the fleet portfolio
without mutating or overriding P31's authoritative lifecycle tracking.
"""

from typing import Dict, List, Optional
from collections import Counter

from src.ml.model_fleet.fleet_enums import FleetLifecycleState
from src.ml.model_fleet.fleet_schemas import ModelAssetRecord


class LifecycleAggregationEngine:
    """Aggregates normalized model lifecycle distributions."""

    @staticmethod
    def aggregate_lifecycle_states(models: List[ModelAssetRecord]) -> Dict[str, int]:
        """Returns a breakdown of models by their normalized lifecycle state."""
        counts = {state.value: 0 for state in FleetLifecycleState}
        for m in models:
            counts[m.lifecycle_state.value] = counts.get(m.lifecycle_state.value, 0) + 1
        return counts

    @staticmethod
    def get_deployed_models(models: List[ModelAssetRecord]) -> List[ModelAssetRecord]:
        """Filters models that are currently deployed or in production monitoring."""
        return [
            m for m in models
            if m.lifecycle_state in (FleetLifecycleState.DEPLOYED, FleetLifecycleState.MONITORING)
        ]
