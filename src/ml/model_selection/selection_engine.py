"""
Phase 30: Selection Engine.

Performs machine evaluation of candidate models against explicit selection policies.
CRITICAL INVARIANTS:
- AUTOMATIC_SELECTION = NO (machine evaluation != human selection).
- Highest metric does NOT automatically select.
- Pareto-efficient does NOT automatically select.
- First candidate does NOT win ties.
- Missing evidence / UNKNOWN respects explicit UnknownPolicy.
- Active conflicts respect explicit ConflictPolicy.
"""

from typing import Dict, Any, List, Optional
import uuid

from src.ml.model_selection.selection_enums import (
    SelectionEvaluationResult,
    TiePolicy,
    UnknownPolicy,
    ConflictPolicy,
    CriterionPolicyType,
)
from src.ml.model_selection.selection_schemas import (
    SelectionPolicy,
    CandidateSelectionEvaluation,
    SelectionEvaluation,
)


class SelectionEngine:
    """
    Evaluates candidate alternatives against an explicit SelectionPolicy.
    """

    @classmethod
    def evaluate_candidates(
        cls,
        candidate_alternatives: List[Dict[str, Any]],
        selection_policy: SelectionPolicy,
        decision_analysis: Optional[Dict[str, Any]] = None,
        evidence_graph: Optional[Dict[str, Any]] = None,
    ) -> SelectionEvaluation:
        """
        Evaluates each candidate alternative against the selection policy without making a selection.
        """
        evaluated_candidates: List[CandidateSelectionEvaluation] = []
        selectable_candidates: List[str] = []

        for cand in candidate_alternatives:
            cand_id = cand.get("algorithm_id", "")
            cand_name = cand.get("algorithm_name", cand_id)
            impl_id = cand.get("implementation_id", "default")
            metrics = cand.get("metrics", {})
            resources = cand.get("resources", {})
            pareto_optimal = cand.get("pareto_optimal", False)
            active_unknowns = cand.get("unknowns", [])
            active_conflicts = cand.get("conflicts", [])
            evidence_ids = cand.get("evidence_ids", [])

            satisfied_required: List[str] = []
            violated_required: List[str] = []
            satisfied_preferred: List[str] = []
            violated_preferred: List[str] = []

            # 1. Evaluate Required Criteria
            for crit in selection_policy.required_criteria:
                m_name = crit.metric_name
                t_val = crit.target_value
                op = crit.operator or ">="
                
                if m_name and m_name in metrics:
                    actual_val = metrics[m_name]
                    if actual_val is None:
                        active_unknowns.append(f"Metric {m_name} is UNKNOWN")
                    elif cls._evaluate_operator(actual_val, op, t_val):
                        satisfied_required.append(crit.criterion_id)
                    else:
                        violated_required.append(crit.criterion_id)
                elif m_name:
                    active_unknowns.append(f"Required metric {m_name} missing from candidate")

            # 2. Evaluate Preferred Criteria
            for crit in selection_policy.preferred_criteria:
                m_name = crit.metric_name
                t_val = crit.target_value
                op = crit.operator or ">="
                
                if m_name and m_name in metrics:
                    actual_val = metrics[m_name]
                    if actual_val is not None and cls._evaluate_operator(actual_val, op, t_val):
                        satisfied_preferred.append(crit.criterion_id)
                    else:
                        violated_preferred.append(crit.criterion_id)

            # 3. Evaluate Resource & Operational Constraints
            for con in selection_policy.resource_constraints + selection_policy.operational_constraints:
                dim = con.dimension.lower()
                t_val = con.target_value
                op = con.operator or "<="
                
                if dim in resources:
                    actual_res = resources[dim]
                    if actual_res is None:
                        active_unknowns.append(f"Resource {con.dimension} is UNKNOWN")
                    elif cls._evaluate_operator(actual_res, op, t_val):
                        satisfied_required.append(con.constraint_id)
                    else:
                        violated_required.append(con.constraint_id)
                else:
                    active_unknowns.append(f"Constraint dimension {con.dimension} missing from telemetry")

            # 4. Determine Candidate Result based on Policies
            has_violated_required = len(violated_required) > 0
            has_unknowns = len(active_unknowns) > 0
            has_conflicts = len(active_conflicts) > 0

            if has_violated_required:
                result = SelectionEvaluationResult.NOT_SELECTABLE
                summary = f"Violated {len(violated_required)} required criteria: {violated_required}"
            elif has_conflicts and selection_policy.conflict_policy == ConflictPolicy.BLOCK_ON_CONFLICT:
                result = SelectionEvaluationResult.CONFLICTING
                summary = f"Blocked due to active conflicts: {active_conflicts}"
            elif has_unknowns and selection_policy.unknown_policy == UnknownPolicy.BLOCK_ON_UNKNOWN:
                result = SelectionEvaluationResult.INSUFFICIENT_EVIDENCE
                summary = f"Blocked due to active unknowns: {active_unknowns}"
            elif has_unknowns or has_conflicts:
                result = SelectionEvaluationResult.CONDITIONALLY_SELECTABLE
                summary = "Satisfies requirements with acknowledged unknowns or non-blocking conflicts"
            else:
                result = SelectionEvaluationResult.SELECTABLE
                summary = "Satisfies all explicit required criteria and constraints"

            if result in (SelectionEvaluationResult.SELECTABLE, SelectionEvaluationResult.CONDITIONALLY_SELECTABLE):
                selectable_candidates.append(cand_id)

            evaluated_candidates.append(
                CandidateSelectionEvaluation(
                    algorithm_id=cand_id,
                    algorithm_name=cand_name,
                    implementation_id=impl_id,
                    result=result,
                    satisfied_required=satisfied_required,
                    violated_required=violated_required,
                    satisfied_preferred=satisfied_preferred,
                    violated_preferred=violated_preferred,
                    active_unknowns=list(set(active_unknowns)),
                    active_conflicts=list(set(active_conflicts)),
                    pareto_optimal=pareto_optimal,
                    evidence_ids=evidence_ids,
                    evaluation_summary=summary,
                )
            )

        # 5. Tie Detection
        tie_detected = len(selectable_candidates) > 1
        tie_candidates = selectable_candidates if tie_detected else []
        tie_outcome = selection_policy.tie_policy if tie_detected else None

        return SelectionEvaluation(
            evaluation_id=str(uuid.uuid4()),
            policy_id=selection_policy.policy_id,
            policy_version=selection_policy.version,
            evaluated_candidates=evaluated_candidates,
            tie_detected=tie_detected,
            tie_candidates=tie_candidates,
            tie_outcome=tie_outcome,
        )

    @staticmethod
    def _evaluate_operator(actual: Any, op: str, target: Any) -> bool:
        """Helper to evaluate relational operators safely."""
        if actual is None or target is None:
            return False
        try:
            if op == ">=":
                return float(actual) >= float(target)
            elif op == "<=":
                return float(actual) <= float(target)
            elif op == ">":
                return float(actual) > float(target)
            elif op == "<":
                return float(actual) < float(target)
            elif op == "==":
                return actual == target
            elif op == "!=":
                return actual != target
            elif op == "IN":
                return actual in target
        except (ValueError, TypeError):
            return False
        return False
