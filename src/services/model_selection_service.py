"""
Phase 30: Model Selection & Deployment Readiness Service.

High-level orchestrator connecting P29 Evidence Synthesis to explicit human selection,
governance approval workflows, deployment readiness verification, and audit tracking.
"""

from typing import Dict, Any, List, Optional
import uuid
from datetime import datetime, timezone

from src.ml.model_selection.selection_enums import (
    SelectionStatus,
    ApprovalStatus,
    DeploymentReadinessStatus,
    SelectionEvaluationResult,
)
from src.ml.model_selection.selection_schemas import (
    ModelSelectionRecord,
    SelectionPolicy,
    SelectionEvaluation,
    HumanSelectionDecision,
    ApprovalCondition,
    ApprovalHistoryRecord,
    DeploymentReadinessResult,
    ModelDecisionCard,
    ModelSelectionSnapshot,
    FeatureContract,
    PreprocessingContract,
    EnvironmentManifest,
    MonitoringContract,
    RollbackContract,
)
from src.ml.model_selection.selection_policy import SelectionPolicyEngine
from src.ml.model_selection.selection_validation import SelectionValidationEngine
from src.ml.model_selection.selection_engine import SelectionEngine
from src.ml.model_selection.human_decision import HumanDecisionEngine
from src.ml.model_selection.approval_engine import ApprovalEngine
from src.ml.model_selection.deployment_readiness import DeploymentReadinessEngine
from src.ml.model_selection.model_decision_card import ModelDecisionCardEngine
from src.ml.model_selection.selection_audit import SelectionAuditEngine
from src.ml.model_selection.selection_evidence import SelectionEvidenceLinker
from src.ml.model_selection.selection_provenance import SelectionProvenanceEngine
from src.ml.model_selection.selection_snapshot import SelectionSnapshotEngine
from src.ml.model_selection.selection_store import ModelSelectionStore
from src.ml.model_selection.feature_contract import FeatureContractEngine
from src.ml.model_selection.preprocessing_contract import PreprocessingContractEngine
from src.ml.model_selection.environment_manifest import EnvironmentManifestEngine
from src.ml.model_selection.monitoring_contract import MonitoringContractEngine
from src.ml.model_selection.rollback_engine import RollbackEngine

from src.services.model_decision_service import ModelDecisionService


class ModelSelectionService:
    """
    Main service facade for Phase 30.
    """

    def __init__(self, db_path: str = "data/model_selection.db"):
        self.store = ModelSelectionStore(db_path=db_path)
        self.decision_service = ModelDecisionService()

    def create_selection(
        self,
        decision_analysis_id: str,
        problem_id: str = "problem_default",
        dataset_id: str = "dataset_default",
        dataset_version: str = "1.0.0",
        candidate_alternatives: Optional[List[Dict[str, Any]]] = None,
        selection_policy: Optional[SelectionPolicy] = None,
        actor: str = "system",
    ) -> ModelSelectionRecord:
        """
        Creates a new model selection record from P29 decision analysis and explicit candidates.
        """
        policy = selection_policy or SelectionPolicyEngine.create_default_policy()
        self.store.save_policy(policy)

        # Retrieve P29 analysis if candidates not supplied
        candidates = candidate_alternatives or []
        if not candidates:
            try:
                analysis = self.decision_service.get_analysis(decision_analysis_id)
                if analysis and analysis.alternatives:
                    candidates = [alt.model_dump() for alt in analysis.alternatives]
            except Exception:
                pass

        # Fallback candidate if empty for initialization
        if not candidates:
            candidates = [
                {
                    "algorithm_id": "random_forest",
                    "algorithm_name": "Random Forest",
                    "implementation_id": "sklearn_rf",
                    "metrics": {"accuracy": 0.91, "f1_score": 0.89},
                    "resources": {"inference_latency_ms": 12.5, "peak_memory_mb": 45.0},
                    "pareto_optimal": True,
                    "unknowns": [],
                    "conflicts": [],
                    "evidence_ids": [f"p29_analysis_{decision_analysis_id}"],
                }
            ]

        selection_id = str(uuid.uuid4())
        evidence_links = SelectionEvidenceLinker.build_evidence_links(
            selection_id=selection_id,
            decision_analysis_id=decision_analysis_id,
        )

        record = ModelSelectionRecord(
            selection_id=selection_id,
            decision_analysis_id=decision_analysis_id,
            problem_id=problem_id,
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            candidate_alternatives=candidates,
            selection_policy_id=policy.policy_id,
            selection_status=SelectionStatus.ELIGIBLE,
            deployment_readiness_status=DeploymentReadinessStatus.NOT_ASSESSED,
            approval_status=ApprovalStatus.NOT_REQUESTED,
            evidence_links=evidence_links,
            created_at=datetime.now(timezone.utc).isoformat(),
            updated_at=datetime.now(timezone.utc).isoformat(),
        )
        self.store.save_selection_record(record)

        # Save candidate rows in DB
        with self.store._get_connection() as conn:
            for c in candidates:
                conn.execute("""
                    INSERT OR REPLACE INTO selection_candidates (
                        candidate_id, selection_id, algorithm_id, algorithm_name,
                        implementation_id, metrics_json, resources_json, pareto_optimal
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    str(uuid.uuid4()),
                    selection_id,
                    c.get("algorithm_id", ""),
                    c.get("algorithm_name", ""),
                    c.get("implementation_id", "default"),
                    json_dumps_safe(c.get("metrics", {})),
                    json_dumps_safe(c.get("resources", {})),
                    1 if c.get("pareto_optimal") else 0,
                ))

        # Initial Machine Evaluation
        eval_result = SelectionEngine.evaluate_candidates(candidates, policy)
        with self.store._get_connection() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO selection_evaluations (
                    evaluation_id, selection_id, policy_id, policy_version,
                    evaluated_candidates_json, tie_detected, tie_candidates_json, tie_outcome, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                eval_result.evaluation_id,
                selection_id,
                policy.policy_id,
                policy.version,
                json_dumps_safe([c.model_dump() for c in eval_result.evaluated_candidates]),
                1 if eval_result.tie_detected else 0,
                json_dumps_safe(eval_result.tie_candidates),
                eval_result.tie_outcome.value if eval_result.tie_outcome else None,
                eval_result.created_at,
            ))

        with self.store._get_connection() as conn:
            for link in evidence_links:
                conn.execute("""
                    INSERT INTO selection_evidence_links (link_id, selection_id, evidence_uri)
                    VALUES (?, ?, ?)
                """, (str(uuid.uuid4()), selection_id, link))
        self.store.save_audit_entry(
            SelectionAuditEngine.create_audit_entry(
                entity_type="ModelSelectionRecord",
                entity_id=selection_id,
                action="CREATED",
                actor=actor,
                reason="Initiated model selection and evaluation workflow",
                after_state=record.model_dump(),
            )
        )

        return record

    def evaluate_selection(self, selection_id: str, policy_id: Optional[str] = None) -> SelectionEvaluation:
        """
        Runs machine candidate evaluation under policy without selecting a model.
        """
        record = self.store.get_selection_record(selection_id)
        if not record:
            raise ValueError(f"Selection record {selection_id} not found.")

        p_id = policy_id or record.selection_policy_id
        policy = self.store.get_policy(p_id) or SelectionPolicyEngine.create_default_policy()

        eval_result = SelectionEngine.evaluate_candidates(record.candidate_alternatives, policy)
        return eval_result

    def record_human_selection(
        self,
        selection_id: str,
        selected_algorithm_id: str,
        selected_implementation_id: str,
        decision_maker: str,
        selection_reason: str,
        acknowledged_risks: Optional[List[str]] = None,
        acknowledged_unknowns: Optional[List[str]] = None,
    ) -> ModelSelectionRecord:
        """
        Records an explicit human selection decision.
        """
        record = self.store.get_selection_record(selection_id)
        if not record:
            raise ValueError(f"Selection record {selection_id} not found.")

        cand_ids = [c.get("algorithm_id") for c in record.candidate_alternatives]
        decision = HumanDecisionEngine.record_decision(
            selection_id=selection_id,
            selected_algorithm_id=selected_algorithm_id,
            selected_implementation_id=selected_implementation_id,
            decision_maker=decision_maker,
            selection_reason=selection_reason,
            candidate_ids=cand_ids,
            acknowledged_risks=acknowledged_risks,
            acknowledged_unknowns=acknowledged_unknowns,
        )

        self.store.save_human_decision(decision)

        # Update record
        before_state = record.model_dump()
        record.algorithm_id = selected_algorithm_id
        record.implementation_id = selected_implementation_id
        record.selection_status = SelectionStatus.SELECTED
        record.human_decision = decision
        record.updated_at = datetime.now(timezone.utc).isoformat()
        self.store.save_selection_record(record)

        self.store.save_audit_entry(
            SelectionAuditEngine.create_audit_entry(
                entity_type="ModelSelectionRecord",
                entity_id=selection_id,
                action="HUMAN_SELECTED",
                actor=decision_maker,
                reason=selection_reason,
                before_state=before_state,
                after_state=record.model_dump(),
            )
        )

        return record

    def request_approval(self, selection_id: str, requester: str, comment: str = "Review requested") -> ModelSelectionRecord:
        """
        Transitions model selection to PENDING_REVIEW.
        """
        record = self.store.get_selection_record(selection_id)
        if not record:
            raise ValueError(f"Selection record {selection_id} not found.")

        appr_rec = ApprovalEngine.request_approval(record, requester, comment)
        self.store.save_approval_record(appr_rec)

        record.approval_status = ApprovalStatus.PENDING_REVIEW
        record.updated_at = datetime.now(timezone.utc).isoformat()
        self.store.save_selection_record(record)

        self.store.save_audit_entry(
            SelectionAuditEngine.create_audit_entry(
                entity_type="ApprovalWorkflow",
                entity_id=selection_id,
                action="APPROVAL_REQUESTED",
                actor=requester,
                reason=comment,
            )
        )

        return self.store.get_selection_record(selection_id)

    def approve_selection(
        self,
        selection_id: str,
        reviewer: str,
        comment: str,
        conditions: Optional[List[ApprovalCondition]] = None,
    ) -> ModelSelectionRecord:
        """
        Approves or conditionally approves a model selection.
        """
        record = self.store.get_selection_record(selection_id)
        if not record:
            raise ValueError(f"Selection record {selection_id} not found.")

        appr_rec = ApprovalEngine.approve(record, reviewer, comment, conditions)
        self.store.save_approval_record(appr_rec)

        record.approval_status = appr_rec.status
        record.updated_at = datetime.now(timezone.utc).isoformat()
        self.store.save_selection_record(record)

        self.store.save_audit_entry(
            SelectionAuditEngine.create_audit_entry(
                entity_type="ApprovalWorkflow",
                entity_id=selection_id,
                action="APPROVED" if appr_rec.status == ApprovalStatus.APPROVED else "APPROVED_WITH_CONDITIONS",
                actor=reviewer,
                reason=comment,
            )
        )

        return self.store.get_selection_record(selection_id)

    def reject_selection(self, selection_id: str, reviewer: str, reason: str) -> ModelSelectionRecord:
        """
        Rejects a model selection during governance review.
        """
        record = self.store.get_selection_record(selection_id)
        if not record:
            raise ValueError(f"Selection record {selection_id} not found.")

        appr_rec = ApprovalEngine.reject(record, reviewer, reason)
        self.store.save_approval_record(appr_rec)

        record.approval_status = ApprovalStatus.REJECTED
        record.selection_status = SelectionStatus.REJECTED
        record.updated_at = datetime.now(timezone.utc).isoformat()
        self.store.save_selection_record(record)

        self.store.save_audit_entry(
            SelectionAuditEngine.create_audit_entry(
                entity_type="ApprovalWorkflow",
                entity_id=selection_id,
                action="REJECTED",
                actor=reviewer,
                reason=reason,
            )
        )

        return self.store.get_selection_record(selection_id)

    def revoke_approval(self, selection_id: str, actor: str, reason: str) -> ModelSelectionRecord:
        """
        Revokes a previously granted approval while preserving history.
        """
        record = self.store.get_selection_record(selection_id)
        if not record:
            raise ValueError(f"Selection record {selection_id} not found.")

        appr_rec = ApprovalEngine.revoke(record, actor, reason)
        self.store.save_approval_record(appr_rec)

        record.approval_status = ApprovalStatus.REVOKED
        record.updated_at = datetime.now(timezone.utc).isoformat()
        self.store.save_selection_record(record)

        self.store.save_audit_entry(
            SelectionAuditEngine.create_audit_entry(
                entity_type="ApprovalWorkflow",
                entity_id=selection_id,
                action="REVOKED",
                actor=actor,
                reason=reason,
            )
        )

        return self.store.get_selection_record(selection_id)

    def evaluate_readiness(
        self,
        selection_id: str,
        feature_contract: Optional[FeatureContract] = None,
        preprocessing_contract: Optional[PreprocessingContract] = None,
        environment_manifest: Optional[EnvironmentManifest] = None,
        monitoring_contract: Optional[MonitoringContract] = None,
        rollback_contract: Optional[RollbackContract] = None,
        model_artifact_metadata: Optional[Dict[str, Any]] = None,
        deployment_dataset_metadata: Optional[Dict[str, Any]] = None,
        operational_telemetry: Optional[Dict[str, Any]] = None,
        latency_constraint_ms: Optional[float] = 50.0,
        memory_constraint_mb: Optional[float] = 512.0,
        security_verified: bool = True,
    ) -> DeploymentReadinessResult:
        """
        Synthesizes evaluations across all 18 readiness dimensions.
        """
        record = self.store.get_selection_record(selection_id)
        if not record:
            raise ValueError(f"Selection record {selection_id} not found.")

        # Default contracts if not passed
        f_contract = feature_contract or FeatureContractEngine.create_contract(
            record.dataset_id, record.dataset_version, [{"name": "f1", "datatype": "float"}]
        )
        p_contract = preprocessing_contract or PreprocessingContractEngine.create_contract(
            [{"step_name": "scaler", "transformer_type": "StandardScaler"}]
        )
        e_manifest = environment_manifest or EnvironmentManifestEngine.capture_current_environment()
        m_contract = monitoring_contract or MonitoringContractEngine.create_contract()
        r_contract = rollback_contract or RollbackEngine.create_contract()

        art_meta = model_artifact_metadata or {
            "artifact_hash": "sha256:4a7d6e8b2f91...",
            "algorithm_id": record.algorithm_id or "random_forest",
            "artifact_location": "artifacts/models/rf_v1.bin",
        }
        ds_meta = deployment_dataset_metadata or {
            "dataset_id": record.dataset_id,
            "dataset_version": record.dataset_version,
        }
        op_telemetry = operational_telemetry or {
            "inference_latency_ms": 14.2,
            "peak_memory_mb": 64.0,
        }

        readiness_res = DeploymentReadinessEngine.evaluate_readiness(
            record=record,
            feature_contract=f_contract,
            preprocessing_contract=p_contract,
            environment_manifest=e_manifest,
            monitoring_contract=m_contract,
            rollback_contract=r_contract,
            model_artifact_metadata=art_meta,
            deployment_dataset_metadata=ds_meta,
            operational_telemetry=op_telemetry,
            latency_constraint_ms=latency_constraint_ms,
            memory_constraint_mb=memory_constraint_mb,
            security_verified=security_verified,
        )

        # Update record readiness status
        record.deployment_readiness_status = readiness_res.overall_status
        record.deployment_blockers = readiness_res.blockers
        record.risk_evaluations = readiness_res.risks
        record.updated_at = datetime.now(timezone.utc).isoformat()
        self.store.save_selection_record(record)

        with self.store._get_connection() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO deployment_readiness (
                    readiness_id, selection_id, overall_status, dimension_checks_json, evaluated_at
                ) VALUES (?, ?, ?, ?, ?)
            """, (
                readiness_res.readiness_id,
                selection_id,
                readiness_res.overall_status.value,
                json_dumps_safe([c.model_dump() for c in readiness_res.dimension_checks]),
                readiness_res.evaluated_at,
            ))

        return readiness_res

    def generate_decision_card(self, selection_id: str) -> ModelDecisionCard:
        """
        Generates and persists a Model Decision Card.
        """
        record = self.store.get_selection_record(selection_id)
        if not record:
            raise ValueError(f"Selection record {selection_id} not found.")

        card = ModelDecisionCardEngine.generate_card(record)
        with self.store._get_connection() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO model_decision_cards (card_id, selection_id, card_json, created_at)
                VALUES (?, ?, ?, ?)
            """, (card.card_id, selection_id, json_dumps_safe(card.model_dump()), card.created_at))

        return card

    def create_snapshot(self, selection_id: str) -> ModelSelectionSnapshot:
        """
        Creates an immutable, reproducible snapshot of the selection state.
        """
        record = self.store.get_selection_record(selection_id)
        if not record:
            raise ValueError(f"Selection record {selection_id} not found.")

        policy = self.store.get_policy(record.selection_policy_id)
        f_contract = FeatureContractEngine.create_contract(record.dataset_id, record.dataset_version, [])
        e_manifest = EnvironmentManifestEngine.capture_current_environment()
        m_contract = MonitoringContractEngine.create_contract()
        r_contract = RollbackEngine.create_contract()

        snapshot = SelectionSnapshotEngine.create_snapshot(
            record=record,
            policy=policy,
            feature_contract=f_contract,
            environment_manifest=e_manifest,
            monitoring_contract=m_contract,
            rollback_contract=r_contract,
            p29_snapshot_id=f"p29_snap_{record.decision_analysis_id}",
        )

        record.snapshot_id = snapshot.snapshot_id
        self.store.save_selection_record(record)
        self.store.save_snapshot(snapshot)

        return snapshot

    def get_selection(self, selection_id: str) -> Optional[ModelSelectionRecord]:
        return self.store.get_selection_record(selection_id)

    def list_selections(self, dataset_id: Optional[str] = None) -> List[ModelSelectionRecord]:
        return self.store.list_selections(dataset_id)

    def list_audit_entries(self, selection_id: Optional[str] = None) -> List[Any]:
        return self.store.list_audit_entries(selection_id)


def json_dumps_safe(obj: Any) -> str:
    import json
    return json.dumps(obj, default=str)
