"""
Phase 30: Selection Policy Engine.

Creates and validates explicit selection policies.
CRITICAL INVARIANTS:
- No hidden weights, no hidden preferences.
- Policy must be explicitly specified and immutable.
- Explicit unknown and conflict policies.
"""

from typing import Dict, Any, List, Optional
import uuid

from src.ml.model_selection.selection_enums import (
    CriterionPriority,
    CriterionPolicyType,
    TiePolicy,
    UnknownPolicy,
    ConflictPolicy,
)
from src.ml.model_selection.selection_schemas import (
    SelectionPolicy,
    PolicyCriterionItem,
    ConstraintItem,
)


class SelectionPolicyEngine:
    """
    Manages creation, validation, and immutability of explicit selection policies.
    """

    @staticmethod
    def create_default_policy(
        name: str = "Standard Explicit Selection Policy",
        unknown_policy: UnknownPolicy = UnknownPolicy.BLOCK_ON_UNKNOWN,
        conflict_policy: ConflictPolicy = ConflictPolicy.BLOCK_ON_CONFLICT,
        tie_policy: TiePolicy = TiePolicy.HUMAN_SELECTION_REQUIRED,
    ) -> SelectionPolicy:
        """Create a default explicit policy with conservative unknown and conflict handling."""
        return SelectionPolicy(
            policy_id=str(uuid.uuid4()),
            name=name,
            version="1.0.0",
            description="Explicit selection policy with conservative governance defaults",
            required_criteria=[],
            preferred_criteria=[],
            forbidden_conditions=[],
            metric_constraints=[],
            resource_constraints=[],
            operational_constraints=[],
            risk_constraints=[],
            tie_policy=tie_policy,
            unknown_policy=unknown_policy,
            conflict_policy=conflict_policy,
            immutable=True,
        )

    @staticmethod
    def validate_policy(policy: SelectionPolicy) -> Dict[str, Any]:
        """
        Validates that policy is well-formed, has explicit fields, and contains no invalid constraints.
        """
        errors = []
        warnings = []

        if not policy.policy_id:
            errors.append("Policy ID must not be empty.")
        if not policy.name:
            errors.append("Policy name must not be empty.")

        # Validate required criteria
        for idx, crit in enumerate(policy.required_criteria):
            if not crit.criterion_id:
                errors.append(f"Required criterion at index {idx} missing criterion_id.")
            if crit.target_value is not None and not crit.metric_name:
                errors.append(f"Required criterion {crit.criterion_id} has target_value but no metric_name.")

        # Validate constraints
        for idx, con in enumerate(policy.metric_constraints + policy.resource_constraints + policy.operational_constraints):
            if not con.dimension:
                errors.append(f"Constraint at index {idx} missing dimension.")
            if con.target_value is None:
                warnings.append(f"Constraint on {con.dimension} has null target_value.")

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
            "policy_id": policy.policy_id,
            "immutable": policy.immutable,
        }
