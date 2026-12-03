"""
Phase 36: Risk Control Intelligence Engine.

Registers, categorizes, and tracks implementation and effectiveness of risk safeguards.
CRITICAL INVARIANTS:
- Control existence != Control effectiveness (existence of a control does not prove it mitigates risk).
- Governance control != Risk eliminated.
- Control status options: IMPLEMENTED, PARTIALLY_IMPLEMENTED, PLANNED, NOT_IMPLEMENTED, UNKNOWN, CONFLICTING.
"""

import uuid
from typing import List, Optional
from datetime import datetime, timezone

from src.ml.model_risk.risk_enums import ControlState
from src.ml.model_risk.risk_schemas import RiskControlRecord


class RiskControlEngine:
    """
    Manages risk control records and their empirical verification.
    """

    @classmethod
    def register_control(
        cls,
        risk_id: str,
        name: str,
        control_type: str,
        description: str,
        status: ControlState = ControlState.UNKNOWN,
        effectiveness_evaluated: bool = False,
        effectiveness_evidence_ids: Optional[List[str]] = None,
        owner: str = "UNASSIGNED"
    ) -> RiskControlRecord:
        """
        Registers a new risk control record.
        """
        eff_ev = effectiveness_evidence_ids or []
        # Invariant: If effectiveness is claimed True, evidence must be attached
        if effectiveness_evaluated and not eff_ev:
            effectiveness_evaluated = False

        control_id = f"CTRL-{uuid.uuid4().hex[:8].upper()}"
        return RiskControlRecord(
            control_id=control_id,
            risk_id=risk_id,
            name=name,
            control_type=control_type,
            description=description,
            status=status,
            effectiveness_evaluated=effectiveness_evaluated,
            effectiveness_evidence_ids=eff_ev,
            owner=owner,
            created_at=datetime.now(timezone.utc).isoformat()
        )

    @classmethod
    def filter_active_controls(
        cls,
        controls: List[RiskControlRecord]
    ) -> List[RiskControlRecord]:
        """
        Filters controls that are currently IMPLEMENTED.
        """
        return [c for c in controls if c.status == ControlState.IMPLEMENTED]
