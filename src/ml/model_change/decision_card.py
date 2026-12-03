"""Phase 32: Model Change Decision Card.

Generates the canonical governance summary card for human decision makers.
"""

from typing import List, Optional
import uuid

from src.ml.model_change.change_enums import (
    ImprovementPriority,
    PrioritySource,
    ChangeApprovalStatus,
)
from src.ml.model_change.change_schemas import (
    ModelChangeDecisionCard,
    ModelChangeRequest,
)


class ChangeDecisionCardEngine:
    """Renders the comprehensive Model Change Decision Card."""

    @staticmethod
    def generate_decision_card(
        change_request: ModelChangeRequest,
    ) -> ModelChangeDecisionCard:
        """Constructs a consolidated decision review card from a change request."""
        trigger_summaries = [f"[{t.trigger_type.value}] {t.observation}" for t in change_request.triggers]
        evidence_summaries = [
            f"[{e.source_phase}] {e.metric_or_dimension}: {e.observation} (delta: {e.difference})"
            for e in change_request.evidence_links
        ]
        hypo_summaries = [
            f"[{h.hypothesis_type.value}] {h.status.value}: {h.rationale}"
            for h in change_request.hypotheses
        ]
        risk_summaries = [f"[{r.category.value}] {r.risk_level.value}: {r.description}" for r in change_request.risks]
        
        conflict_list: List[str] = []
        if change_request.conflicts and change_request.conflicts.has_conflicts:
            conflict_list.append(change_request.conflicts.description)

        is_frozen = change_request.freeze.is_frozen if change_request.freeze else False
        app_status = change_request.approval.status if change_request.approval else ChangeApprovalStatus.PENDING

        proposed_summary = (
            f"Change Type: {change_request.change_type.value}, Scope: {change_request.change_scope.value}. "
            f"Requested: {', '.join(change_request.requested_changes) if change_request.requested_changes else 'None'}"
        )

        return ModelChangeDecisionCard(
            card_id=str(uuid.uuid4()),
            change_request_id=change_request.change_request_id,
            current_model_version=change_request.current_model_version,
            current_deployment_id=change_request.deployment_id,
            priority=change_request.priority,
            priority_source=change_request.priority_source,
            problem_statement=change_request.problem_statement,
            trigger_summary=trigger_summaries,
            evidence_summary=evidence_summaries,
            hypotheses_summary=hypo_summaries,
            proposed_change_summary=proposed_summary,
            risks=risk_summaries,
            unknowns=change_request.unresolved_questions,
            conflicts=conflict_list,
            success_criteria=change_request.success_criteria,
            rollback_requirements=change_request.validation_requirements,
            approval_status=app_status,
            is_frozen=is_frozen,
        )
