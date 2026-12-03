"""
Phase 30: Selection Validation Engine.

Validates that candidate alternatives and decision analyses are complete, compatible,
and ready for explicit human selection workflows.
"""

from typing import Dict, Any, List, Optional


class SelectionValidationEngine:
    """
    Validates input candidate models, P29 decision analysis integrity, and problem consistency.
    """

    @staticmethod
    def validate_selection_inputs(
        decision_analysis: Dict[str, Any],
        candidate_alternatives: List[Dict[str, Any]],
        selection_policy: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Validates the integrity of inputs prior to selection evaluation.
        """
        errors = []
        warnings = []

        if not decision_analysis:
            errors.append("Decision analysis record is required.")
        elif not decision_analysis.get("analysis_id"):
            errors.append("Decision analysis must have a valid analysis_id.")

        if not candidate_alternatives or len(candidate_alternatives) == 0:
            errors.append("At least one candidate alternative must be provided for selection.")

        for idx, cand in enumerate(candidate_alternatives):
            if not cand.get("algorithm_id"):
                errors.append(f"Candidate at index {idx} missing algorithm_id.")

        if not selection_policy:
            errors.append("Selection policy must be provided.")
        elif not selection_policy.get("policy_id"):
            errors.append("Selection policy must have a valid policy_id.")

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
            "candidate_count": len(candidate_alternatives) if candidate_alternatives else 0,
        }
