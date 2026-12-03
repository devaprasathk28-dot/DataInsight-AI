"""
Phase 36: Risk Definition Engine.

Instantiates, validates, and scopes core RiskDefinitionRecord objects.
CRITICAL INVARIANTS:
- Explicit category selection across 33 canonical categories (no assumptions).
- Preserves UNKNOWN category when unclassified.
"""

import uuid
from typing import Dict, Any, Optional
from datetime import datetime, timezone

from src.ml.model_risk.risk_enums import RiskCategory, RiskState, RiskScope
from src.ml.model_risk.risk_schemas import RiskDefinitionRecord


class RiskDefinitionEngine:
    """
    Creates and validates canonical risk definitions.
    """

    @classmethod
    def define_risk(
        cls,
        name: str,
        category: RiskCategory = RiskCategory.UNKNOWN,
        description: str = "",
        scope: RiskScope = RiskScope.MODEL_SPECIFIC,
        model_id: Optional[str] = None,
        fleet_id: Optional[str] = None,
        status: RiskState = RiskState.IDENTIFIED,
        provenance: Optional[Dict[str, Any]] = None
    ) -> RiskDefinitionRecord:
        """
        Creates an explicit RiskDefinitionRecord.
        """
        risk_id = f"RSK-{uuid.uuid4().hex[:8].upper()}"
        return RiskDefinitionRecord(
            risk_id=risk_id,
            name=name,
            category=category,
            description=description,
            scope=scope,
            model_id=model_id,
            fleet_id=fleet_id,
            status=status,
            created_at=datetime.now(timezone.utc).isoformat(),
            provenance=provenance
        )
