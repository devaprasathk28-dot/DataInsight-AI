"""Phase 34: Conflict Engine.

Preserves contradictory portfolio evidence, conflicting ownership claims,
and contradictory deployment states without silent resolution.
"""

from typing import Dict, List, Optional

from src.ml.model_fleet.fleet_enums import OwnershipStatus


class ConflictEngine:
    """Detects and preserves conflicting fleet-level evidence."""

    @staticmethod
    def evaluate_ownership_conflict(owners: List[str]) -> bool:
        """Flags if multiple mutually exclusive claims exist for the same owner role."""
        unique_owners = set(owners)
        return len(unique_owners) > 1

    @staticmethod
    def evaluate_deployment_state_conflict(state_source_a: str, state_source_b: str) -> bool:
        """Flags if two sources report contradictory deployment states (e.g. DEPLOYED vs RETIRED)."""
        if not state_source_a or not state_source_b:
            return False
        return state_source_a.upper() != state_source_b.upper()

    @staticmethod
    def evaluate_criticality_conflict(tier_source_a: str, tier_source_b: str) -> bool:
        """Flags contradictory criticality tiers (e.g. CRITICAL vs LOW)."""
        if not tier_source_a or not tier_source_b:
            return False
        return tier_source_a.upper() != tier_source_b.upper()

    @staticmethod
    def evaluate_business_context_conflict(domain_a: str, domain_b: str) -> bool:
        """Flags contradictory business domain claims."""
        if not domain_a or not domain_b:
            return False
        return domain_a.strip().lower() != domain_b.strip().lower()

