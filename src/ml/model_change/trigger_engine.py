"""Phase 32: Trigger Engine & Change Evidence.

Ingests upstream observations from P31 and creates immutable evidence links.
"""

from typing import Any, Dict, List, Optional
import uuid

from src.ml.model_change.change_enums import (
    TriggerType,
    TriggerSeverity,
)
from src.ml.model_change.change_schemas import (
    ChangeTrigger,
    ChangeEvidenceLink,
)


class TriggerEngine:
    """Classifies monitoring observations into structured change triggers."""

    @staticmethod
    def create_trigger(
        trigger_type: TriggerType,
        observation: str,
        severity: TriggerSeverity = TriggerSeverity.INFORMATIONAL,
        source_phase: str = "P31",
        source_record_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> ChangeTrigger:
        """Instantiates an immutable change trigger record."""
        return ChangeTrigger(
            trigger_id=str(uuid.uuid4()),
            trigger_type=trigger_type,
            severity=severity,
            source_phase=source_phase,
            source_record_id=source_record_id,
            observation=observation,
            details=details or {},
        )


class ChangeEvidenceEngine:
    """Manages immutable evidence references linking change proposals to telemetry."""

    @staticmethod
    def create_evidence_link(
        source_record_id: str,
        metric_or_dimension: str,
        observation: str,
        source_phase: str = "P31",
        baseline_value: Optional[float] = None,
        current_value: Optional[float] = None,
        measurement_window: Optional[str] = None,
        method: str = "EMPIRICAL_MEASUREMENT",
        evidence_strength: str = "MODERATE",
    ) -> ChangeEvidenceLink:
        """Creates a traceable, non-destructive reference to upstream evidence."""
        difference = None
        if baseline_value is not None and current_value is not None:
            difference = current_value - baseline_value

        return ChangeEvidenceLink(
            evidence_id=str(uuid.uuid4()),
            source_phase=source_phase,
            source_record_id=source_record_id,
            metric_or_dimension=metric_or_dimension,
            observation=observation,
            baseline_value=baseline_value,
            current_value=current_value,
            difference=difference,
            measurement_window=measurement_window,
            method=method,
            evidence_strength=evidence_strength,
        )
