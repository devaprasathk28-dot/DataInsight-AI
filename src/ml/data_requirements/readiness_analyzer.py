"""
Phase 20: Data Requirement Readiness Analyzer.
Evaluates the readiness state of the DatasetRequirementSpecification.
Readiness is NOT a model quality score or dataset suitability certification;
it indicates whether requirements are sufficiently specified for downstream discovery.
States: COMPLETE, PARTIALLY_SPECIFIED, NEEDS_CLARIFICATION, INSUFFICIENT_INFORMATION.
"""

from typing import List, Dict, Any, Tuple
from src.ml.data_requirements.requirement_schema import RequirementReadiness


class ReadinessAnalyzer:
    """Computes requirement readiness state, unknown catalog, and composite confidence."""

    @classmethod
    def analyze_readiness(
        cls,
        spec_obj: Any,
        features: list,
        target_req: Any,
        temporal_req: Any,
        conflicts: list
    ) -> Tuple[str, List[str], float]:
        """
        Returns (readiness_state, unknowns_list, overall_confidence).
        """
        unknowns: List[str] = []
        ml_paradigm = (getattr(spec_obj, "ml_paradigm", "") or "").upper()
        p19_status = (getattr(spec_obj, "interpretation_status", "") or "").upper()

        # Check critical conflicts
        if any(getattr(c, "severity", "") == "CRITICAL" for c in conflicts):
            return RequirementReadiness.NEEDS_CLARIFICATION.value, ["Critical requirement conflict detected"], 0.4

        # Check unknown target in supervised
        if ml_paradigm == "SUPERVISED_LEARNING":
            if getattr(target_req, "target_required", "") == "UNKNOWN" or not getattr(target_req, "target_name", None):
                unknowns.append("Target concept / ground truth outcome is unspecified")

        # Check unknown features
        if not features:
            unknowns.append("Predictive feature concepts are unspecified or empty")

        # Check temporal unknowns
        if getattr(temporal_req, "has_temporal_component", False):
            if not getattr(temporal_req, "prediction_horizon", None):
                unknowns.append("Temporal prediction horizon / observation boundary is unspecified")
            if not getattr(temporal_req, "historical_window", None):
                unknowns.append("Historical lookback window is unspecified")

        # Carry forward p19 unknowns
        p19_unknowns = getattr(spec_obj, "unknowns", []) or []
        for u in p19_unknowns:
            if u not in unknowns:
                unknowns.append(u)

        # Determine readiness
        if p19_status == "INSUFFICIENT_INFORMATION":
            readiness = RequirementReadiness.INSUFFICIENT_INFORMATION.value
        elif conflicts:
            readiness = RequirementReadiness.NEEDS_CLARIFICATION.value
        elif unknowns:
            readiness = RequirementReadiness.PARTIALLY_SPECIFIED.value
        else:
            readiness = RequirementReadiness.COMPLETE.value

        # Calculate overall confidence
        p19_conf = float(getattr(spec_obj, "overall_confidence", 0.7))
        penalty = min(0.4, len(unknowns) * 0.05 + len(conflicts) * 0.1)
        conf = max(0.1, round(p19_conf - penalty, 2))

        return readiness, unknowns, conf
