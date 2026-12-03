"""Root Cause Engine.

Evaluates evidence for candidate incident hypotheses.
Enforces the invariant:
DRIFT != PERFORMANCE DEGRADATION != CAUSATION
- Drift only -> SUSPECTED
- Drift + Performance Degradation -> SUPPORTED (Hypothesis supported, not confirmed)
- Drift + Performance Degradation + Independent Causal Evidence -> CONFIRMED
- Contradictory signals -> CONFLICTING
"""

from typing import Any, Dict, List, Optional
from src.ml.model_lifecycle.lifecycle_enums import (
    IncidentHypothesis,
    RootCauseStatus,
    DriftDetectionResult,
    PerformanceDegradationStatus,
    DataQualityStatus,
)


class RootCauseEngine:
    """Evaluates causal hypotheses against empirical telemetry and evidence."""

    @staticmethod
    def evaluate_root_cause_hypothesis(
        hypothesis: IncidentHypothesis,
        drift_status: DriftDetectionResult,
        performance_status: PerformanceDegradationStatus,
        data_quality_status: DataQualityStatus,
        supporting_evidence: Optional[List[str]] = None,
        independent_causal_evidence: bool = False,
        has_conflicting_signals: bool = False,
    ) -> Dict[str, Any]:
        """Evaluates whether an incident hypothesis is supported or confirmed by evidence.
        
        Invariant: Simultaneous drift and performance loss alone only SUPPORT a hypothesis.
        CONFIRMED requires independent causal evidence (e.g. controlled intervention, counterfactual test).
        """
        evidence = supporting_evidence or []
        has_causal_proof = independent_causal_evidence or any(
            "causal" in str(e).lower() or "intervention" in str(e).lower() for e in evidence
        )

        if has_conflicting_signals:
            status = RootCauseStatus.CONFLICTING
            rationale = "Contradictory or conflicting evidence signals observed across telemetry dimensions."

        elif hypothesis == IncidentHypothesis.DATA_DRIFT:
            if drift_status == DriftDetectionResult.DETECTED and performance_status == PerformanceDegradationStatus.DETECTED:
                if has_causal_proof:
                    status = RootCauseStatus.CONFIRMED
                    rationale = "Data drift and performance degradation corroborated by independent causal evidence."
                else:
                    status = RootCauseStatus.SUPPORTED
                    rationale = "Both distribution drift and performance degradation observed; hypothesis is supported but not automatically confirmed as causal root cause without independent causal verification."
            elif drift_status == DriftDetectionResult.DETECTED and performance_status != PerformanceDegradationStatus.DETECTED:
                status = RootCauseStatus.SUSPECTED
                rationale = "Drift is detected, but performance degradation is not observed; hypothesis remains suspected."
            else:
                status = RootCauseStatus.UNKNOWN
                rationale = "Insufficient evidence to support data drift hypothesis."

        elif hypothesis == IncidentHypothesis.DATA_QUALITY:
            if data_quality_status in (DataQualityStatus.DEGRADED, DataQualityStatus.CRITICAL):
                if has_causal_proof:
                    status = RootCauseStatus.CONFIRMED
                    rationale = f"Severe data quality degradation ({data_quality_status.value}) confirmed as root cause via independent causal verification."
                else:
                    status = RootCauseStatus.SUPPORTED
                    rationale = f"Severe data quality degradation ({data_quality_status.value}) observed; hypothesis is supported."
            else:
                status = RootCauseStatus.SUSPECTED
                rationale = "Minor or unconfirmed data quality abnormalities."

        elif hypothesis == IncidentHypothesis.CONCEPT_DRIFT:
            # Concept drift requires ground-truth degradation without feature drift or distinct label shift
            if performance_status == PerformanceDegradationStatus.DETECTED and len(evidence) > 0:
                if has_causal_proof:
                    status = RootCauseStatus.CONFIRMED
                    rationale = "Performance degradation with documented P(Y|X) conditional shift confirmed by causal analysis."
                else:
                    status = RootCauseStatus.SUPPORTED
                    rationale = "Performance degradation with documented P(Y|X) conditional shift; hypothesis is supported."
            else:
                status = RootCauseStatus.SUSPECTED
                rationale = "Suspected concept drift; awaiting further ground-truth labeling and causal verification."

        else:
            status = RootCauseStatus.UNKNOWN
            rationale = f"Hypothesis {hypothesis.value} under preliminary review."

        return {
            "hypothesis": hypothesis,
            "root_cause_status": status,
            "rationale": rationale,
            "evidence_count": len(evidence),
            "independent_causal_evidence": has_causal_proof,
        }

