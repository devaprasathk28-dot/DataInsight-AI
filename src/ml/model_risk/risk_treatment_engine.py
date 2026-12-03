"""
Phase 36: Risk Treatment Engine.

Records human-directed risk treatment strategies: MITIGATE, AVOID, TRANSFER, ACCEPT, MONITOR, DEFER, UNKNOWN.
CRITICAL INVARIANTS:
- P36 records treatment strategies; it NEVER automatically executes or enforces them.
- Risk treatment != Risk approval or automatic mitigation.
"""

import uuid
from typing import List, Optional
from datetime import datetime, timezone

from src.ml.model_risk.risk_enums import RiskTreatmentOption
from src.ml.model_risk.risk_schemas import RiskTreatmentRecord


class RiskTreatmentEngine:
    """
    Constructs, validates, and manages risk treatment records.
    """

    @classmethod
    def record_treatment(
        cls,
        risk_id: str,
        treatment_option: RiskTreatmentOption,
        rationale: str,
        assigned_owner: str = "UNASSIGNED",
        target_date: Optional[str] = None,
        linked_control_ids: Optional[List[str]] = None,
        status: str = "PENDING"
    ) -> RiskTreatmentRecord:
        """
        Records a strategic treatment decision.
        """
        treatment_id = f"TRT-{uuid.uuid4().hex[:8].upper()}"
        return RiskTreatmentRecord(
            treatment_id=treatment_id,
            risk_id=risk_id,
            treatment_option=treatment_option,
            rationale=rationale,
            assigned_owner=assigned_owner,
            target_date=target_date,
            status=status,
            linked_control_ids=linked_control_ids or [],
            created_at=datetime.now(timezone.utc).isoformat()
        )
