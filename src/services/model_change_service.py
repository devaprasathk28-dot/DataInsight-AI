"""Phase 32: Model Change Service.

High-level application service layer coordinating Model Change Intelligence operations.
"""

from typing import Any, Dict, List, Optional
from src.ml.model_change import (
    ModelChangeEngine,
    ModelChangeRequest,
    ModelChangeSnapshot,
    ModelChangeDecisionCard,
    ChangeRequestStatus,
    TriggerType,
    TriggerSeverity,
    ImprovementPriority,
    PrioritySource,
    ModelChangeType,
    ChangeScope,
    ChangeApprovalStatus,
    get_model_change_store,
)


class ModelChangeService:
    """Service layer exposing Continuous Improvement & Model Change capabilities."""

    def __init__(self, engine: Optional[ModelChangeEngine] = None):
        self.engine = engine or ModelChangeEngine()
        self.store = self.engine.store

    def create_change_request(
        self,
        lifecycle_id: str,
        deployment_id: str,
        current_model_version: str,
        trigger_type: str,
        observation: str,
        problem_statement: str,
        severity: str = "MEDIUM",
        priority: str = "MEDIUM",
        priority_source: str = "POLICY",
        change_type: str = "RETRAIN_MODEL",
        change_scope: str = "MODEL_AND_DATA",
        evidence_items: Optional[List[Dict[str, Any]]] = None,
        ground_truth_available: bool = True,
        is_target_modified: bool = False,
        proposed_target_definition: Optional[str] = None,
        proposed_feature_changes: Optional[List[Dict[str, Any]]] = None,
        candidate_datasets: Optional[List[str]] = None,
        candidate_algorithms: Optional[List[str]] = None,
        is_frozen: bool = False,
        has_conflicts: bool = False,
    ) -> ModelChangeRequest:
        """Creates and evaluates a new Model Change Request."""
        t_type = TriggerType(trigger_type)
        t_sev = TriggerSeverity(severity)
        p_lvl = ImprovementPriority(priority)
        p_src = PrioritySource(priority_source)
        c_type = ModelChangeType(change_type)
        c_scope = ChangeScope(change_scope)

        return self.engine.initiate_change_assessment(
            lifecycle_id=lifecycle_id,
            deployment_id=deployment_id,
            current_model_version=current_model_version,
            trigger_type=t_type,
            observation=observation,
            problem_statement=problem_statement,
            severity=t_sev,
            priority=p_lvl,
            priority_source=p_src,
            change_type=c_type,
            change_scope=c_scope,
            evidence_items=evidence_items,
            ground_truth_available=ground_truth_available,
            is_target_modified=is_target_modified,
            proposed_target_definition=proposed_target_definition,
            proposed_feature_changes=proposed_feature_changes,
            candidate_datasets=candidate_datasets,
            candidate_algorithms=candidate_algorithms,
            is_frozen=is_frozen,
            has_conflicts=has_conflicts,
        )

    def get_change_request(self, change_request_id: str) -> Optional[ModelChangeRequest]:
        """Fetches a change request by ID."""
        return self.store.get_change_request(change_request_id)

    def list_change_requests(
        self,
        status: Optional[str] = None,
        lifecycle_id: Optional[str] = None,
        priority: Optional[str] = None,
    ) -> List[ModelChangeRequest]:
        """Lists change requests with optional filters."""
        st = ChangeRequestStatus(status) if status else None
        pr = ImprovementPriority(priority) if priority else None
        return self.store.list_change_requests(status=st, lifecycle_id=lifecycle_id, priority=pr)

    def approve_change_request(
        self,
        change_request_id: str,
        decision_maker: str,
        rationale: str,
        decision: str = "APPROVED",
    ) -> ModelChangeRequest:
        """Records a human approval or rejection decision."""
        dec = ChangeApprovalStatus(decision)
        return self.engine.approve_change_request(
            change_request_id=change_request_id,
            decision_maker=decision_maker,
            rationale=rationale,
            decision=dec,
        )

    def get_decision_card(self, change_request_id: str) -> Optional[ModelChangeDecisionCard]:
        """Retrieves the decision card for a change request."""
        return self.store.get_decision_card(change_request_id)

    def create_snapshot(self, change_request_id: str) -> ModelChangeSnapshot:
        """Creates an immutable snapshot of a change request."""
        return self.engine.create_snapshot(change_request_id)

    def get_snapshot(self, snapshot_id: str) -> Optional[ModelChangeSnapshot]:
        """Retrieves an immutable snapshot."""
        return self.store.get_snapshot(snapshot_id)
