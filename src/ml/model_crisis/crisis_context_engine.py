"""Phase 39: Crisis Context & Scope Engines."""

import uuid
from typing import Dict, List, Optional, Any
from src.ml.model_crisis.crisis_enums import ScopeType, ScopeState
from src.ml.model_crisis.crisis_schemas import CrisisContextRecord, CrisisScopeRecord


class CrisisContextEngine:
    """Captures operational, environmental, and infrastructure state at crisis time."""

    @staticmethod
    def capture_context(
        crisis_id: str,
        environment: str = "production",
        geography: str = "GLOBAL",
        business_unit: str = "DEFAULT",
        active_deployments: Optional[List[str]] = None,
        operating_conditions: Optional[Dict[str, Any]] = None,
        known_external_factors: Optional[List[str]] = None,
    ) -> CrisisContextRecord:
        """Captures context record."""
        context_id = f"ctx-cr-{uuid.uuid4().hex[:8]}"
        return CrisisContextRecord(
            context_id=context_id,
            crisis_id=crisis_id,
            environment=environment,
            geography=geography,
            business_unit=business_unit,
            active_deployments=active_deployments or [],
            operating_conditions=operating_conditions or {},
            known_external_factors=known_external_factors or [],
        )


class CrisisScopeEngine:
    """Evaluates boundaries and reach of crisis without conflating infrastructure with human impact."""

    @staticmethod
    def record_scope(
        crisis_id: str,
        scope_type: ScopeType,
        scope_identifier: str,
        scope_state: ScopeState = ScopeState.POSSIBLE,
        evidence_ids: Optional[List[str]] = None,
        description: str = "",
    ) -> CrisisScopeRecord:
        """Records a scope evaluation."""
        scope_id = f"scp-cr-{uuid.uuid4().hex[:8]}"
        return CrisisScopeRecord(
            scope_id=scope_id,
            crisis_id=crisis_id,
            scope_type=scope_type,
            scope_identifier=scope_identifier,
            scope_state=scope_state,
            evidence_ids=evidence_ids or [],
            description=description,
        )
