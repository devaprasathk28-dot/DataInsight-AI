"""Rollback Signal Engine.

Synthesizes operational alerts, critical incidents, and severe degradation into
human-reviewable rollback signals.
Enforces the invariant: ROLLBACK_SIGNAL != AUTOMATIC_ROLLBACK_ACTION.
Phase 31 NEVER automatically rolls back a deployment.
"""

from typing import Any, Dict, List, Optional
from src.ml.model_lifecycle.lifecycle_enums import (
    RollbackSignal,
    OperationalHealthStatus,
    PerformanceDegradationStatus,
    DataQualityStatus,
)
from src.ml.model_lifecycle.lifecycle_schemas import RollbackSignalRecord


class RollbackSignalEngine:
    """Computes evidence-backed advisory signals for model rollback."""

    @classmethod
    def evaluate_rollback_signal(
        cls,
        lifecycle_id: str,
        current_model_version: str,
        previous_approved_version: Optional[str] = None,
        previous_snapshot_id: Optional[str] = None,
        operational_status: OperationalHealthStatus = OperationalHealthStatus.UNKNOWN,
        performance_status: PerformanceDegradationStatus = PerformanceDegradationStatus.UNKNOWN,
        open_critical_incidents: int = 0,
    ) -> RollbackSignalRecord:
        """Determines if deployment rollback is recommended for human authorization."""
        findings: List[str] = []

        is_critical = (
            operational_status == OperationalHealthStatus.CRITICAL or
            open_critical_incidents > 0
        )

        is_degraded = (
            performance_status == PerformanceDegradationStatus.DETECTED or
            operational_status == OperationalHealthStatus.DEGRADED
        )

        if is_critical and previous_approved_version:
            signal = RollbackSignal.STRONG_ROLLBACK_SIGNAL
            summary = (
                f"Critical operational degradation or severe open incidents on version {current_model_version}. "
                f"Immediate rollback to previous approved version {previous_approved_version} recommended."
            )
            findings.append("Critical operational alerts or unresolved high-severity incidents.")
            findings.append(f"Fallback candidate {previous_approved_version} is available and verified.")

        elif is_degraded and previous_approved_version:
            signal = RollbackSignal.REVIEW_ROLLBACK
            summary = (
                f"Performance or operational degradation detected on version {current_model_version}. "
                f"Human governance review for rollback to {previous_approved_version} recommended."
            )
            findings.append("Degradation exceeds tolerance thresholds.")

        elif not previous_approved_version and (is_critical or is_degraded):
            signal = RollbackSignal.REVIEW_ROLLBACK
            summary = (
                f"Degradation observed on version {current_model_version}, but no prior approved version is registered."
            )
            findings.append("No previous version artifact found in version lineage graph.")

        elif (
            operational_status == OperationalHealthStatus.UNKNOWN and
            performance_status == PerformanceDegradationStatus.UNKNOWN
        ):
            signal = RollbackSignal.UNKNOWN
            summary = "Insufficient telemetry to evaluate rollback recommendation."

        else:
            signal = RollbackSignal.NO_SIGNAL
            summary = "Operational and performance metrics are stable; no rollback indicated."

        return RollbackSignalRecord(
            lifecycle_id=lifecycle_id,
            signal=signal,
            evidence_summary=summary,
            supporting_findings=findings,
            current_model_version=current_model_version,
            previous_approved_version=previous_approved_version,
            previous_snapshot_id=previous_snapshot_id,
        )
