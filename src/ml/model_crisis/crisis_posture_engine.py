"""Phase 39: Crisis Posture Engine - 16 Independent Evaluated Dimensions."""

from typing import Dict, List, Optional
from src.ml.model_crisis.crisis_enums import CrisisPostureState


class CrisisPostureEngine:
    """Evaluates 16 independent crisis posture dimensions without composite scoring or hidden weights."""

    DIMENSIONS = [
        "incident_activity",
        "service_impact",
        "data_impact",
        "model_impact",
        "safety_impact",
        "security_impact",
        "privacy_impact",
        "dependency_impact",
        "operational_impact",
        "business_continuity_impact",
        "affected_party_evidence",
        "recovery_capability",
        "recovery_evidence",
        "governance_constraints",
        "decision_urgency",
        "evidence_completeness",
    ]

    @staticmethod
    def evaluate_posture(
        custom_dimensions: Optional[Dict[str, CrisisPostureState]] = None,
        has_incidents: bool = False,
        has_impacts: bool = False,
        has_recovery_evidence: bool = False,
        has_governance_constraints: bool = False,
    ) -> Dict[str, CrisisPostureState]:
        """Returns the status across all 16 distinct dimensions."""
        posture: Dict[str, CrisisPostureState] = {}
        defaults = custom_dimensions or {}

        for dim in CrisisPostureEngine.DIMENSIONS:
            if dim in defaults:
                posture[dim] = defaults[dim]
            else:
                # Default heuristics based on evidence presence, preserving UNKNOWN where not assessed
                if dim == "incident_activity":
                    posture[dim] = CrisisPostureState.SUPPORTED if has_incidents else CrisisPostureState.UNKNOWN
                elif dim in ("service_impact", "data_impact", "model_impact", "safety_impact", "security_impact", "privacy_impact"):
                    posture[dim] = CrisisPostureState.SUPPORTED if has_impacts else CrisisPostureState.INSUFFICIENT_EVIDENCE
                elif dim == "recovery_evidence":
                    posture[dim] = CrisisPostureState.SUPPORTED if has_recovery_evidence else CrisisPostureState.INSUFFICIENT_EVIDENCE
                elif dim == "governance_constraints":
                    posture[dim] = CrisisPostureState.SUPPORTED if has_governance_constraints else CrisisPostureState.UNKNOWN
                else:
                    posture[dim] = CrisisPostureState.UNKNOWN

        return posture
