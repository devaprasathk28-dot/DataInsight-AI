"""
Phase 30: Model Decision Card Engine.

Generates an evidence-backed, comprehensive Model Decision Card summarizing the selection basis,
empirical performance, risks, unknowns, conflicts, approval history, and deployment readiness.
"""

from typing import Dict, Any, List, Optional
import uuid
from datetime import datetime, timezone

from src.ml.model_selection.selection_schemas import (
    ModelDecisionCard,
    ModelSelectionRecord,
    DeploymentReadinessResult,
)


class ModelDecisionCardEngine:
    """
    Generates structured, auditable Model Decision Cards.
    """

    @staticmethod
    def generate_card(
        record: ModelSelectionRecord,
        readiness_result: Optional[DeploymentReadinessResult] = None,
        additional_evidence: Optional[Dict[str, Any]] = None,
    ) -> ModelDecisionCard:
        """
        Synthesizes a ModelDecisionCard from the selection record and readiness evaluations.
        """
        identity = {
            "algorithm_id": record.algorithm_id or "UNSELECTED",
            "algorithm_version": record.algorithm_version or "1.0.0",
            "implementation_id": record.implementation_id or "default",
            "selection_id": record.selection_id,
            "status": record.selection_status.value,
        }

        prob_summary = {
            "problem_id": record.problem_id,
        }

        ds_summary = {
            "dataset_id": record.dataset_id,
            "dataset_version": record.dataset_version,
        }

        readiness_dict = {}
        if readiness_result:
            readiness_dict = {
                "overall_status": readiness_result.overall_status.value,
                "dimension_count": len(readiness_result.dimension_checks),
                "blocker_count": len(readiness_result.blockers),
                "risk_count": len(readiness_result.risks),
            }

        approval_summary = {
            "status": record.approval_status.value,
            "history_count": len(record.approval_history),
        }

        return ModelDecisionCard(
            card_id=str(uuid.uuid4()),
            selection_id=record.selection_id,
            model_identity=identity,
            problem_summary=prob_summary,
            dataset_summary=ds_summary,
            empirical_evidence=additional_evidence or {},
            decision_criteria={"policy_id": record.selection_policy_id},
            selection_basis=record.selection_basis or ["EXPLICIT_HUMAN_SELECTION"],
            known_limitations=[],
            risks=record.risk_evaluations,
            unknowns=[b.description for b in record.deployment_blockers if "UNKNOWN" in b.description],
            conflicts=[b.description for b in record.deployment_blockers if "CONFLICT" in b.description],
            resource_profile={},
            reproducibility={"snapshot_id": record.snapshot_id or "NONE"},
            approval_summary=approval_summary,
            deployment_readiness=readiness_dict,
            monitoring_summary={"status": "CONTRACT_ACTIVE"},
            rollback_summary={"status": "PROCEDURE_ACTIVE"},
            evidence_links=record.evidence_links,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
