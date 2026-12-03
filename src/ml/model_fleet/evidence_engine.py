"""Phase 34: Fleet Evidence Engine.

Attaches structured, traceable evidence links across models, dependencies,
risks, findings, and incidents.
"""

from typing import Dict, List, Optional, Any
import uuid

from src.ml.model_fleet.fleet_schemas import FleetEvidenceLink


class EvidenceEngine:
    """Manages the creation and retrieval of fleet-level evidence links."""

    @staticmethod
    def create_evidence_link(
        fleet_id: str,
        target_entity_type: str,
        target_entity_id: str,
        source_phase: str,
        measurement_claim: str,
        observed_data: Optional[Dict[str, Any]] = None,
        strength: str = "CORROBORATED",
    ) -> FleetEvidenceLink:
        """Constructs an evidence link."""
        if not target_entity_id or not target_entity_id.strip():
            raise ValueError("target_entity_id must be provided.")
        if not measurement_claim or not measurement_claim.strip():
            raise ValueError("measurement_claim must be provided.")

        return FleetEvidenceLink(
            fleet_id=fleet_id,
            target_entity_type=target_entity_type.upper(),
            target_entity_id=target_entity_id.strip(),
            source_phase=source_phase.upper(),
            measurement_claim=measurement_claim.strip(),
            observed_data=observed_data or {},
            strength=strength.upper(),
        )
