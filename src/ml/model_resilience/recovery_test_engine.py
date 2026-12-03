"""
Phase 38: Recovery Testing, Drills & Chaos Experiments Engine.

CRITICAL INVARIANTS:
- Recovery test != Successful real-world recovery.
- Successful test != Guaranteed future recovery.
- Tabletop exercise != Technical recovery.
- Simulation != Production recovery.
- A PASSED recovery test proves only that tested acceptance criteria were met under the tested conditions.
"""

import uuid
from typing import Dict, Any, List, Optional

from src.ml.model_resilience.resilience_enums import (
    RecoveryTestType,
    RecoveryTestOutcome,
)
from src.ml.model_resilience.resilience_schemas import RecoveryTestRecord


class RecoveryTestEngine:
    """Manages empirical recovery drills, tabletop exercises, failover tests, and chaos simulations."""

    def __init__(self):
        self._tests: Dict[str, RecoveryTestRecord] = {}

    def record_test(
        self,
        resilience_id: str,
        test_type: RecoveryTestType,
        title: str,
        tested_scenario_id: Optional[str] = None,
        tested_plan_id: Optional[str] = None,
        outcome: RecoveryTestOutcome = RecoveryTestOutcome.COMPLETED,
        conditions: Optional[List[str]] = None,
        observed_recovery_time_seconds: Optional[float] = None,
        observed_data_loss_seconds: Optional[float] = None,
        evidence_ids: Optional[List[str]] = None,
        findings: Optional[List[str]] = None,
        executed_by: str = "drill_coordinator",
    ) -> RecoveryTestRecord:
        tid = f"TEST-REC-{uuid.uuid4().hex[:10]}"
        record = RecoveryTestRecord(
            test_id=tid,
            resilience_id=resilience_id,
            test_type=test_type,
            title=title,
            tested_scenario_id=tested_scenario_id,
            tested_plan_id=tested_plan_id,
            outcome=outcome,
            conditions=conditions or [],
            observed_recovery_time_seconds=observed_recovery_time_seconds,
            observed_data_loss_seconds=observed_data_loss_seconds,
            evidence_ids=evidence_ids or [],
            findings=findings or [],
            executed_by=executed_by,
        )
        self._tests[tid] = record
        return record

    def get_test(self, test_id: str) -> Optional[RecoveryTestRecord]:
        return self._tests.get(test_id)

    def list_tests(self, resilience_id: Optional[str] = None) -> List[RecoveryTestRecord]:
        if resilience_id:
            return [t for t in self._tests.values() if t.resilience_id == resilience_id]
        return list(self._tests.values())
