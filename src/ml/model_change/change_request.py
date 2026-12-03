"""Phase 32: Model Change Request State Machine & Assembly.

Enforces state transitions for ModelChangeRequest:
DRAFT -> VALIDATING -> EVIDENCE_REQUIRED / ELIGIBLE_FOR_REVIEW -> PENDING_APPROVAL -> APPROVED / REJECTED / DEFERRED.
"""

from typing import List, Optional
from datetime import datetime, timezone
import uuid

from src.ml.model_change.change_enums import (
    ChangeRequestStatus,
    TriggerType,
    ImprovementPriority,
    PrioritySource,
    ModelChangeType,
    ChangeScope,
    ChangeApprovalStatus,
)
from src.ml.model_change.change_schemas import (
    ModelChangeRequest,
    ChangeTrigger,
    ChangeEvidenceLink,
    ChangeHypothesis,
    ChangeRiskEvaluation,
    ChangeImpactEvaluation,
    BaselineCompatibilityEvaluation,
    ChangeFreezeRecord,
    ChangeConflictRecord,
    RetrainingPlan,
    RetrainingEligibilityStatus,
    ChangeApprovalDecision,
)


class ModelChangeRequestEngine:
    """Manages the creation and validated state progression of ModelChangeRequests."""

    # Valid state transition matrix
    VALID_TRANSITIONS = {
        ChangeRequestStatus.DRAFT: {
            ChangeRequestStatus.VALIDATING,
            ChangeRequestStatus.CANCELLED,
            ChangeRequestStatus.INVALID,
        },
        ChangeRequestStatus.VALIDATING: {
            ChangeRequestStatus.EVIDENCE_REQUIRED,
            ChangeRequestStatus.ELIGIBLE_FOR_REVIEW,
            ChangeRequestStatus.INVALID,
            ChangeRequestStatus.CANCELLED,
        },
        ChangeRequestStatus.EVIDENCE_REQUIRED: {
            ChangeRequestStatus.VALIDATING,
            ChangeRequestStatus.DEFERRED,
            ChangeRequestStatus.CANCELLED,
        },
        ChangeRequestStatus.ELIGIBLE_FOR_REVIEW: {
            ChangeRequestStatus.PENDING_APPROVAL,
            ChangeRequestStatus.DEFERRED,
            ChangeRequestStatus.REJECTED,
            ChangeRequestStatus.CANCELLED,
        },
        ChangeRequestStatus.PENDING_APPROVAL: {
            ChangeRequestStatus.APPROVED,
            ChangeRequestStatus.REJECTED,
            ChangeRequestStatus.DEFERRED,
            ChangeRequestStatus.CANCELLED,
        },
        ChangeRequestStatus.APPROVED: {
            ChangeRequestStatus.IN_PROGRESS,
            ChangeRequestStatus.SUPERSEDED,
            ChangeRequestStatus.CANCELLED,
        },
        ChangeRequestStatus.IN_PROGRESS: {
            ChangeRequestStatus.COMPLETED,
            ChangeRequestStatus.DEFERRED,
            ChangeRequestStatus.CANCELLED,
        },
        ChangeRequestStatus.COMPLETED: {
            ChangeRequestStatus.SUPERSEDED,
        },
        ChangeRequestStatus.REJECTED: {
            ChangeRequestStatus.SUPERSEDED,
        },
        ChangeRequestStatus.DEFERRED: {
            ChangeRequestStatus.DRAFT,
            ChangeRequestStatus.VALIDATING,
            ChangeRequestStatus.CANCELLED,
        },
        ChangeRequestStatus.CANCELLED: set(),
        ChangeRequestStatus.SUPERSEDED: set(),
        ChangeRequestStatus.INVALID: set(),
        ChangeRequestStatus.UNKNOWN: set(),
    }

    @staticmethod
    def create_change_request(
        lifecycle_id: str,
        deployment_id: str,
        current_model_version: str,
        trigger_type: TriggerType,
        problem_statement: str,
        priority: ImprovementPriority = ImprovementPriority.MEDIUM,
        priority_source: PrioritySource = PrioritySource.POLICY,
        change_type: ModelChangeType = ModelChangeType.NO_CHANGE,
        change_scope: ChangeScope = ChangeScope.MODEL_ONLY,
        triggers: Optional[List[ChangeTrigger]] = None,
        evidence_links: Optional[List[ChangeEvidenceLink]] = None,
        hypotheses: Optional[List[ChangeHypothesis]] = None,
        requested_changes: Optional[List[str]] = None,
    ) -> ModelChangeRequest:
        """Initializes a new ModelChangeRequest in DRAFT state."""
        return ModelChangeRequest(
            change_request_id=f"cr-{uuid.uuid4().hex[:8]}",
            lifecycle_id=lifecycle_id,
            deployment_id=deployment_id,
            current_model_version=current_model_version,
            trigger_type=trigger_type,
            priority=priority,
            priority_source=priority_source,
            change_status=ChangeRequestStatus.DRAFT,
            problem_statement=problem_statement,
            change_type=change_type,
            change_scope=change_scope,
            triggers=triggers or [],
            evidence_links=evidence_links or [],
            hypotheses=hypotheses or [],
            requested_changes=requested_changes or [],
            constraints=[
                "Zero automated retraining side effects",
                "Full P28/P29/P30 qualification required for candidate models",
            ],
            success_criteria=[
                "Macro F1 improvement without slice degradation",
                "Verified absence of data leakage",
            ],
            validation_requirements=[
                "Cross-validation against historical reference splits",
                "Inference latency verification",
            ],
            approval_requirements=[
                "Formal human approval by ML Engineer",
            ],
        )

    @classmethod
    def transition_status(
        cls,
        change_request: ModelChangeRequest,
        target_status: ChangeRequestStatus,
        rationale: str = "",
    ) -> ModelChangeRequest:
        """Transitions request state respecting the valid state matrix."""
        current = change_request.change_status
        allowed = cls.VALID_TRANSITIONS.get(current, set())

        if target_status not in allowed:
            raise ValueError(
                f"Invalid state transition: Cannot transition ModelChangeRequest from {current.value} to {target_status.value}."
            )

        change_request.change_status = target_status
        change_request.updated_at = datetime.now(timezone.utc).isoformat()
        return change_request
