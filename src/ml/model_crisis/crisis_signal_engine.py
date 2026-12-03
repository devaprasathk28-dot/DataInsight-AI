"""Phase 39: Crisis Signal Ingestion & Triage Engine."""

import uuid
from typing import Dict, Any, Optional
from src.ml.model_crisis.crisis_schemas import CrisisSignalRecord


class CrisisSignalEngine:
    """Ingests early-warning indicators and alerts without automatic crisis declaration."""

    @staticmethod
    def record_signal(
        crisis_id: str,
        signal_type: str,
        source_system: str,
        description: str,
        severity_indicator: str = "UNKNOWN",
        raw_payload: Optional[Dict[str, Any]] = None,
    ) -> CrisisSignalRecord:
        """Records a crisis signal. Note: A signal is NOT proof of an active crisis."""
        signal_id = f"sig-cr-{uuid.uuid4().hex[:8]}"
        return CrisisSignalRecord(
            signal_id=signal_id,
            crisis_id=crisis_id,
            signal_type=signal_type,
            source_system=source_system,
            description=description,
            severity_indicator=severity_indicator,
            raw_payload=raw_payload or {},
        )
