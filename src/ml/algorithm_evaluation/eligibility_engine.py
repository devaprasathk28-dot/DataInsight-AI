"""Phase 28 — Experiment Eligibility Engine.

Integrates Phase 26 compatibility and Phase 27 suitability into pre-experiment eligibility checks.
Adversarial Invariant:
- INCOMPATIBLE candidates can NEVER silently run.
- Suitability informs planning without acting as a hidden performance filter.
"""

from typing import Any, Dict, List, Optional
import uuid

from src.ml.algorithm_evaluation.evaluation_enums import ExperimentEligibilityStatus
from src.ml.algorithm_evaluation.evaluation_schemas import ExperimentEligibilityRecord


class EligibilityEngine:
    """Evaluates whether candidate algorithms can enter empirical experiments."""

    @staticmethod
    def evaluate_eligibility(
        algorithm_id: str,
        compatibility_status: Optional[str] = None,
        suitability_status: Optional[str] = None,
        phase_26_record: Optional[Dict[str, Any]] = None,
        phase_27_record: Optional[Dict[str, Any]] = None,
    ) -> ExperimentEligibilityRecord:
        """Determines experiment eligibility status from Phase 26 and Phase 27 evaluations."""
        comp_status = compatibility_status or (
            phase_26_record.get("overall_compatibility") if phase_26_record else "UNKNOWN"
        )
        suit_status = suitability_status or (
            phase_27_record.get("decision_status") if phase_27_record else "UNKNOWN"
        )

        blocking_reasons: List[str] = []
        warnings: List[str] = []
        evidence_ids: List[str] = []

        if phase_26_record and "analysis_id" in phase_26_record:
            evidence_ids.append(f"P26-{phase_26_record['analysis_id']}")
        if phase_27_record and "decision_id" in phase_27_record:
            evidence_ids.append(f"P27-{phase_27_record['decision_id']}")

        # Rule: INCOMPATIBLE is BLOCKED from running
        if comp_status.upper() in ["INCOMPATIBLE", "BLOCKED", "FAIL"]:
            eligibility = ExperimentEligibilityStatus.BLOCKED
            blocking_reasons.append(
                f"Algorithm '{algorithm_id}' is marked INCOMPATIBLE in Phase 26 compatibility evaluation."
            )
        elif comp_status.upper() in ["CONDITIONAL", "PARTIAL"]:
            eligibility = ExperimentEligibilityStatus.CONDITIONAL
            warnings.append(
                f"Algorithm '{algorithm_id}' has conditional compatibility in Phase 26. Preprocessing or parameter adjustments required."
            )
        elif comp_status.upper() in ["UNKNOWN", "INSUFFICIENT_EVIDENCE"]:
            eligibility = ExperimentEligibilityStatus.INSUFFICIENT_EVIDENCE
            warnings.append("No definitive compatibility record found; requires validation.")
        else:
            # COMPATIBLE
            if suit_status.upper() in ["REJECTED", "UNSUITABLE"]:
                eligibility = ExperimentEligibilityStatus.CONDITIONAL
                warnings.append(
                    f"Algorithm '{algorithm_id}' has low Phase 27 suitability alignment. Evaluation permitted for empirical comparison."
                )
            else:
                eligibility = ExperimentEligibilityStatus.ELIGIBLE

        return ExperimentEligibilityRecord(
            eligibility_id=f"ELIG-{uuid.uuid4().hex[:8].upper()}",
            algorithm_id=algorithm_id,
            compatibility_status=str(comp_status),
            suitability_status=str(suit_status),
            eligibility_status=eligibility,
            blocking_reasons=blocking_reasons,
            warnings=warnings,
            evidence_ids=evidence_ids,
        )
