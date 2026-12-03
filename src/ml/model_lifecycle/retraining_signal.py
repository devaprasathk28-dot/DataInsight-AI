"""Retraining Signal Engine.

Synthesizes monitoring evidence into human-reviewable retraining signals.
Enforces the invariant: RETRAINING_SIGNAL != AUTOMATIC_RETRAINING_ACTION.
Phase 31 NEVER executes model training.
"""

from typing import Any, Dict, List, Optional
from src.ml.model_lifecycle.lifecycle_enums import (
    RetrainingSignal,
    DriftDetectionResult,
    PerformanceDegradationStatus,
    DataQualityStatus,
)
from src.ml.model_lifecycle.lifecycle_schemas import RetrainingSignalRecord


class RetrainingSignalEngine:
    """Computes evidence-backed advisory signals for model retraining."""

    @classmethod
    def evaluate_retraining_signal(
        cls,
        lifecycle_id: str,
        drift_status: DriftDetectionResult = DriftDetectionResult.UNKNOWN,
        performance_status: PerformanceDegradationStatus = PerformanceDegradationStatus.UNKNOWN,
        data_quality_status: DataQualityStatus = DataQualityStatus.UNKNOWN,
        incident_count: int = 0,
    ) -> RetrainingSignalRecord:
        """Determines if retraining is recommended for human review."""
        findings: List[str] = []

        # Strong signal: both distribution drift and ground-truth degradation confirmed
        if performance_status == PerformanceDegradationStatus.DETECTED and drift_status == DriftDetectionResult.DETECTED:
            signal = RetrainingSignal.STRONG_RETRAINING_SIGNAL
            summary = "Persistent distribution drift coinciding with empirical performance degradation."
            findings.append("Feature drift confirmed across critical input columns.")
            findings.append("Statistically significant drop in ground-truth performance metrics.")

        # Review signal: performance degradation alone or high drift
        elif performance_status == PerformanceDegradationStatus.DETECTED:
            signal = RetrainingSignal.REVIEW_RETRAINING
            summary = "Performance degradation detected without isolated distribution drift."
            findings.append("Degradation in primary evaluation metric requires retraining feasibility analysis.")

        elif drift_status == DriftDetectionResult.DETECTED:
            signal = RetrainingSignal.REVIEW_RETRAINING
            summary = "Significant distribution drift detected; monitor closely for performance impact."
            findings.append("Input feature distribution shifted relative to baseline reference.")

        elif (
            drift_status == DriftDetectionResult.UNKNOWN and
            performance_status == PerformanceDegradationStatus.UNKNOWN
        ):
            signal = RetrainingSignal.UNKNOWN
            summary = "Insufficient monitoring telemetry to compute retraining recommendation."
            findings.append("Awaiting current observation window or ground-truth evaluations.")

        else:
            signal = RetrainingSignal.NO_SIGNAL
            summary = "Model behavior is within normal parameters; no retraining indicated."
            findings.append("Drift not detected and performance remains stable.")

        return RetrainingSignalRecord(
            lifecycle_id=lifecycle_id,
            signal=signal,
            evidence_summary=summary,
            supporting_findings=findings,
            confidence="HIGH" if signal != RetrainingSignal.UNKNOWN else "LOW",
        )
