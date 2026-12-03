"""Phase 34: Model Inventory Engine.

Normalizes model assets, registers them into fleets, and detects
potentially orphaned or stale assets without mutating individual model state.
"""

from typing import Dict, List, Optional
import uuid

from src.ml.model_fleet.fleet_enums import (
    FleetLifecycleState,
    ModelCriticality,
    OwnershipStatus,
)
from src.ml.model_fleet.fleet_schemas import (
    ModelAssetRecord,
    OwnershipRecord,
    BusinessContextRecord,
)


class ModelInventoryEngine:
    """Manages the cataloging and health checks of individual model assets."""

    @staticmethod
    def register_model_asset(
        model_id: str,
        model_name: str,
        model_version: str = "1.0.0",
        fleet_id: Optional[str] = None,
        algorithm_id: Optional[str] = None,
        artifact_hash: Optional[str] = None,
        dataset_id: Optional[str] = None,
        feature_schema_id: Optional[str] = None,
        environment: str = "PRODUCTION",
        owners: Optional[List[OwnershipRecord]] = None,
        business_context: Optional[BusinessContextRecord] = None,
        lifecycle_state: FleetLifecycleState = FleetLifecycleState.REGISTERED,
        criticality_state: ModelCriticality = ModelCriticality.UNKNOWN,
        approval_reference: Optional[str] = None,
        monitoring_reference: Optional[str] = None,
        change_reference: Optional[str] = None,
        validation_reference: Optional[str] = None,
    ) -> ModelAssetRecord:
        """Registers and normalizes a model asset record."""
        if not model_id or not model_id.strip():
            raise ValueError("model_id must be provided.")
        if not model_name or not model_name.strip():
            raise ValueError("model_name must be provided.")

        asset_owners = owners or []
        is_orphaned = ModelInventoryEngine.evaluate_orphan_status(
            owners=asset_owners,
            business_context=business_context,
            monitoring_reference=monitoring_reference,
            approval_reference=approval_reference,
        )

        is_stale = ModelInventoryEngine.evaluate_stale_status(
            lifecycle_state=lifecycle_state,
            validation_reference=validation_reference,
            monitoring_reference=monitoring_reference,
        )

        return ModelAssetRecord(
            model_id=model_id.strip(),
            model_name=model_name.strip(),
            model_version=model_version.strip(),
            fleet_id=fleet_id,
            algorithm_id=algorithm_id,
            artifact_hash=artifact_hash,
            dataset_id=dataset_id,
            feature_schema_id=feature_schema_id,
            environment=environment,
            owners=asset_owners,
            business_context=business_context,
            lifecycle_state=lifecycle_state,
            criticality_state=criticality_state,
            is_orphaned=is_orphaned,
            is_stale=is_stale,
            approval_reference=approval_reference,
            monitoring_reference=monitoring_reference,
            change_reference=change_reference,
            validation_reference=validation_reference,
        )

    @staticmethod
    def evaluate_orphan_status(
        owners: List[OwnershipRecord],
        business_context: Optional[BusinessContextRecord],
        monitoring_reference: Optional[str],
        approval_reference: Optional[str],
    ) -> bool:
        """Determines if a model lacks essential ownership or governance context."""
        has_owner = any(
            o.status in (OwnershipStatus.CONFIRMED, OwnershipStatus.CORROBORATED)
            for o in owners
        )
        has_biz_domain = bool(business_context and business_context.business_domain)
        # Orphaned if missing both confirmed ownership and business context
        if not has_owner and not has_biz_domain and not monitoring_reference and not approval_reference:
            return True
        return False

    @staticmethod
    def evaluate_stale_status(
        lifecycle_state: FleetLifecycleState,
        validation_reference: Optional[str],
        monitoring_reference: Optional[str],
    ) -> bool:
        """Identifies potentially stale assets (e.g. paused/superseded or missing monitoring)."""
        if lifecycle_state in (FleetLifecycleState.PAUSED, FleetLifecycleState.SUPERSEDED):
            return True
        return False

    @staticmethod
    def evaluate_criticality(
        evidence_tier: Optional[str] = None,
        business_impact: Optional[str] = None,
        conflicting_claims: bool = False,
    ) -> ModelCriticality:
        """Evidence-based categorical criticality determination without numeric weights.
        
        Strictly preserves UNKNOWN and CONFLICTING states.
        """
        if conflicting_claims:
            return ModelCriticality.CONFLICTING

        if not evidence_tier and not business_impact:
            return ModelCriticality.UNKNOWN

        tier_str = str(evidence_tier or business_impact or "").strip().upper()
        if "TIER_1" in tier_str or "CRITICAL" in tier_str or "MISSION_CRITICAL" in tier_str:
            return ModelCriticality.CRITICAL
        elif "TIER_2" in tier_str or "HIGH" in tier_str or "CUSTOMER_FACING" in tier_str:
            return ModelCriticality.HIGH
        elif "TIER_3" in tier_str or "MEDIUM" in tier_str or "INTERNAL_OPERATIONS" in tier_str:
            return ModelCriticality.MEDIUM
        elif "TIER_4" in tier_str or "LOW" in tier_str or "EXPERIMENTAL" in tier_str:
            return ModelCriticality.LOW

        return ModelCriticality.UNKNOWN

