"""Phase 34: Fleet Registry Engine.

Manages the registration, updating, and indexing of model fleets across
business units, products, and technical domains.
"""

from typing import Dict, List, Optional
import uuid

from src.ml.model_fleet.fleet_enums import FleetStatus
from src.ml.model_fleet.fleet_schemas import ModelFleetRecord, PortfolioGovernancePolicy


class FleetRegistryEngine:
    """Manages the creation and configuration of enterprise Model Fleets."""

    @staticmethod
    def create_fleet(
        fleet_name: str,
        description: Optional[str] = None,
        fleet_id: Optional[str] = None,
        policy: Optional[PortfolioGovernancePolicy] = None,
    ) -> ModelFleetRecord:
        """Creates a new canonical Model Fleet container."""
        if not fleet_name or not fleet_name.strip():
            raise ValueError("fleet_name must be a non-empty string.")

        f_id = fleet_id or f"fleet-{uuid.uuid4().hex[:8]}"
        pol = policy or PortfolioGovernancePolicy()

        return ModelFleetRecord(
            fleet_id=f_id,
            fleet_name=fleet_name.strip(),
            description=description.strip() if description else None,
            status=FleetStatus.ACTIVE,
            policy=pol,
        )
