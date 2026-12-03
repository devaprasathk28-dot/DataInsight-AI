"""Phase 32: Model Change Intelligence Master Engine.

Orchestrates end-to-end evaluation: Trigger ingestion, evidence assembly,
hypothesis evaluation, retraining eligibility, impact/risk assessment,
decision card synthesis, and snapshot generation without automated execution.
"""

from typing import Any, Dict, List, Optional
import uuid

from src.ml.model_change.change_enums import (
    ChangeRequestStatus,
    TriggerType,
    TriggerSeverity,
    ChangeHypothesisType,
    ModelChangeType,
    ChangeScope,
    ImprovementPriority,
    PrioritySource,
    ChangeApprovalStatus,
    DataChangeOperation,
    FeatureChangeOperation,
    RetrainingEligibilityStatus,
)
from src.ml.model_change.change_schemas import (
    ModelChangeRequest,
    ChangeTrigger,
    ChangeEvidenceLink,
    ModelChangeSnapshot,
    ModelChangeDecisionCard,
    ChangeApprovalDecision,
)
from src.ml.model_change.trigger_engine import TriggerEngine, ChangeEvidenceEngine
from src.ml.model_change.hypothesis_engine import ChangeHypothesisEngine
from src.ml.model_change.retraining_eligibility import RetrainingEligibilityEngine
from src.ml.model_change.data_change_plan import DataChangePlanEngine
from src.ml.model_change.feature_change_plan import FeatureChangePlanEngine
from src.ml.model_change.label_change_plan import LabelChangePlanEngine
from src.ml.model_change.experiment_specification import ExperimentSpecificationEngine
from src.ml.model_change.retraining_plan import RetrainingPlanEngine
from src.ml.model_change.risk_engine import ChangeRiskEngine
from src.ml.model_change.impact_engine import ChangeImpactEngine
from src.ml.model_change.baseline_compatibility import BaselineCompatibilityEngine
from src.ml.model_change.freeze_engine import ChangeFreezeEngine
from src.ml.model_change.conflict_engine import ChangeConflictEngine
from src.ml.model_change.change_lineage import ChangeLineageEngine
from src.ml.model_change.approval_engine import ChangeApprovalEngine
from src.ml.model_change.decision_card import ChangeDecisionCardEngine
from src.ml.model_change.snapshot import ChangeSnapshotEngine
from src.ml.model_change.change_request import ModelChangeRequestEngine
from src.ml.model_change.change_store import get_model_change_store, ModelChangeStore


class ModelChangeEngine:
    """Master orchestrator for Continuous Improvement & Model Change Intelligence."""

    def __init__(self, store: Optional[ModelChangeStore] = None):
        self.store = store or get_model_change_store()

    def initiate_change_assessment(
        self,
        lifecycle_id: str,
        deployment_id: str,
        current_model_version: str,
        trigger_type: TriggerType,
        observation: str,
        problem_statement: str,
        severity: TriggerSeverity = TriggerSeverity.MEDIUM,
        priority: ImprovementPriority = ImprovementPriority.MEDIUM,
        priority_source: PrioritySource = PrioritySource.POLICY,
        change_type: ModelChangeType = ModelChangeType.RETRAIN_MODEL,
        change_scope: ChangeScope = ChangeScope.MODEL_AND_DATA,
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
        """Constructs and evaluates a complete ModelChangeRequest with all sub-assessments."""
        # 1. Ingest Trigger
        trigger = TriggerEngine.create_trigger(
            trigger_type=trigger_type,
            observation=observation,
            severity=severity,
            source_phase="P31",
            source_record_id=lifecycle_id,
        )

        # 2. Compile Evidence Links
        evidence_links: List[ChangeEvidenceLink] = []
        for item in (evidence_items or []):
            evidence_links.append(ChangeEvidenceEngine.create_evidence_link(
                source_record_id=item.get("source_record_id", lifecycle_id),
                metric_or_dimension=item.get("metric_or_dimension", "UNKNOWN"),
                observation=item.get("observation", ""),
                source_phase=item.get("source_phase", "P31"),
                baseline_value=item.get("baseline_value"),
                current_value=item.get("current_value"),
                measurement_window=item.get("measurement_window"),
                method=item.get("method", "EMPIRICAL_MEASUREMENT"),
                evidence_strength=item.get("evidence_strength", "MODERATE"),
            ))

        # 3. Formulate Hypotheses
        hypotheses = []
        if trigger_type == TriggerType.PERFORMANCE_DEGRADATION:
            hypotheses.append(ChangeHypothesisEngine.evaluate_hypothesis(
                hypothesis_type=ChangeHypothesisType.MODEL_DECAY,
                rationale="Observed performance metric degradation across recent evaluation windows.",
                supporting_evidence=evidence_links,
            ))
        elif trigger_type in (TriggerType.PERSISTENT_DRIFT, TriggerType.DATA_DISTRIBUTION_CHANGE):
            hypotheses.append(ChangeHypothesisEngine.evaluate_hypothesis(
                hypothesis_type=ChangeHypothesisType.DATA_DRIFT,
                rationale="Persistent statistical feature distribution drift detected.",
                supporting_evidence=evidence_links,
            ))
        else:
            hypotheses.append(ChangeHypothesisEngine.evaluate_hypothesis(
                hypothesis_type=ChangeHypothesisType.UNKNOWN,
                rationale=observation,
                supporting_evidence=evidence_links,
            ))

        # 4. Check Freezes & Conflicts
        freeze_rec = ChangeFreezeEngine.evaluate_freeze(is_governance_freeze_active=is_frozen)
        conflict_rec = ChangeConflictEngine.evaluate_conflicts(
            drift_detected=(trigger_type == TriggerType.PERSISTENT_DRIFT),
            performance_improved=False,
        ) if not has_conflicts else ChangeConflictRecord(
            conflict_id=str(uuid.uuid4()),
            has_conflicts=True,
            description="Conflicting operational and telemetry signals observed.",
            conflicting_signal_a="Telemetry Review",
            conflicting_signal_b="Governance Policy",
            resolution_path="HUMAN_ARBITRATION",
        )

        # 5. Evaluate Retraining Eligibility
        eligibility = RetrainingEligibilityEngine.evaluate_eligibility(
            triggers=[trigger],
            evidence_links=evidence_links,
            ground_truth_available=ground_truth_available,
            is_frozen=freeze_rec.is_frozen,
            has_conflicts=conflict_rec.has_conflicts,
        )

        # 6. Evaluate Risks, Impacts, and Baseline Compatibility
        risks = ChangeRiskEngine.evaluate_risks(
            change_type=change_type,
            is_target_modified=is_target_modified,
            is_feature_space_modified=bool(proposed_feature_changes),
        )

        impact = ChangeImpactEngine.evaluate_impact(
            model_version=current_model_version,
            deployment_id=deployment_id,
            affected_features=[f.get("feature_name", "") for f in (proposed_feature_changes or [])],
            affected_datasets=candidate_datasets or ["dataset_v2.0"],
            is_target_modified=is_target_modified,
        )

        baseline_comp = BaselineCompatibilityEngine.evaluate_baseline_compatibility(
            is_target_modified=is_target_modified,
            is_feature_schema_modified=bool(proposed_feature_changes),
            is_population_shifted=False,
            existing_baseline_ids=[f"base-{lifecycle_id}"],
        )

        # 7. Assemble Component Change Plans
        data_plan = DataChangePlanEngine.create_data_plan(
            operation=DataChangeOperation.REFRESH_DATA if candidate_datasets else DataChangeOperation.NO_DATA_CHANGE,
            candidate_datasets=candidate_datasets or ["dataset_v2.0"],
            rationale="Refresh training partition with recently verified ground-truth observations.",
        )

        feature_items = []
        for fc in (proposed_feature_changes or []):
            feature_items.append(FeatureChangePlanEngine.create_feature_item(
                feature_name=fc.get("feature_name", "unknown_feat"),
                operation=FeatureChangeOperation(fc.get("operation", "ADD_FEATURE")),
                reason=fc.get("reason", "Feature adaptation"),
            ))
        feature_plan = FeatureChangePlanEngine.create_feature_plan(
            proposed_features=feature_items,
            rationale="Feature engineering update for prospective candidate model.",
        )

        label_plan = LabelChangePlanEngine.create_label_plan(
            current_target_definition="binary_quality_readiness",
            proposed_target_definition=proposed_target_definition,
            reason="Refine target semantics if required." if is_target_modified else "Preserve standard target semantics.",
        )

        # 8. Assemble P28 Experiment Specification (Handoff Contract)
        experiment_spec = ExperimentSpecificationEngine.create_experiment_specification(
            problem_statement=problem_statement,
            candidate_dataset_version=candidate_datasets[0] if candidate_datasets else "dataset_v2.0",
            candidate_target_definition=proposed_target_definition or "binary_quality_readiness",
            candidate_features=[f.feature_name for f in feature_items] or ["feature_1", "feature_2"],
            candidate_algorithms=candidate_algorithms or ["RandomForestClassifier", "XGBoostClassifier", "LogisticRegression"],
        )

        # 9. Assemble Retraining Plan
        retraining_plan = RetrainingPlanEngine.create_retraining_plan(
            change_request_id="temp",
            objective=f"Evaluate candidate models to resolve {problem_statement}",
            current_model_reference=current_model_version,
            change_type=change_type,
            change_scope=change_scope,
            data_plan=data_plan,
            feature_plan=feature_plan,
            label_plan=label_plan,
            experiment_spec=experiment_spec,
        )

        # 10. Assemble Initial ModelChangeRequest
        req = ModelChangeRequestEngine.create_change_request(
            lifecycle_id=lifecycle_id,
            deployment_id=deployment_id,
            current_model_version=current_model_version,
            trigger_type=trigger_type,
            problem_statement=problem_statement,
            priority=priority,
            priority_source=priority_source,
            change_type=change_type,
            change_scope=change_scope,
            triggers=[trigger],
            evidence_links=evidence_links,
            hypotheses=hypotheses,
            requested_changes=["Retrain model on refreshed data partition", "Re-evaluate calibration curve"],
        )

        # Update IDs
        retraining_plan.change_request_id = req.change_request_id
        req.retraining_eligibility = eligibility.status
        req.retraining_plan = retraining_plan
        req.risks = risks
        req.impact = impact
        req.baseline_compatibility = baseline_comp
        req.freeze = freeze_rec
        req.conflicts = conflict_rec

        # Set Lineage
        req.lineage = ChangeLineageEngine.create_lineage(
            source_model_version=current_model_version,
            source_deployment_id=deployment_id,
            change_request_id=req.change_request_id,
            trigger_ids=[trigger.trigger_id],
            retraining_plan_id=retraining_plan.plan_id,
            experiment_spec_id=experiment_spec.spec_id,
        )

        # Approval Placeholder
        req.approval = ChangeApprovalEngine.create_pending_approval_request()

        # Advance state to VALIDATING then ELIGIBLE_FOR_REVIEW if eligible
        ModelChangeRequestEngine.transition_status(req, ChangeRequestStatus.VALIDATING)
        if eligibility.status == RetrainingEligibilityStatus.JUSTIFIED_FOR_REVIEW:
            ModelChangeRequestEngine.transition_status(req, ChangeRequestStatus.ELIGIBLE_FOR_REVIEW)
        elif eligibility.status == RetrainingEligibilityStatus.INSUFFICIENT_EVIDENCE:
            ModelChangeRequestEngine.transition_status(req, ChangeRequestStatus.EVIDENCE_REQUIRED)

        # Generate Decision Card
        card = ChangeDecisionCardEngine.generate_decision_card(req)
        req.decision_card = card

        # Save to Store
        self.store.save_change_request(req)
        self.store.save_decision_card(card)

        return req

    def approve_change_request(
        self,
        change_request_id: str,
        decision_maker: str,
        rationale: str,
        decision: ChangeApprovalStatus = ChangeApprovalStatus.APPROVED,
    ) -> ModelChangeRequest:
        """Applies human approval to a change request."""
        req = self.store.get_change_request(change_request_id)
        if req is None:
            raise ValueError(f"Change request {change_request_id} not found.")

        if req.freeze and req.freeze.is_frozen:
            raise ValueError("Cannot approve change request while a change freeze is active.")

        approval_dec = ChangeApprovalEngine.record_human_decision(
            decision=decision,
            decision_maker=decision_maker,
            rationale=rationale,
            acknowledged_risks=[r.description for r in req.risks],
            acknowledged_unknowns=req.unresolved_questions,
        )
        req.approval = approval_dec

        # Transition status
        if decision == ChangeApprovalStatus.APPROVED:
            if req.change_status == ChangeRequestStatus.ELIGIBLE_FOR_REVIEW:
                ModelChangeRequestEngine.transition_status(req, ChangeRequestStatus.PENDING_APPROVAL)
            ModelChangeRequestEngine.transition_status(req, ChangeRequestStatus.APPROVED)
        elif decision == ChangeApprovalStatus.REJECTED:
            ModelChangeRequestEngine.transition_status(req, ChangeRequestStatus.REJECTED)
        elif decision == ChangeApprovalStatus.DEFERRED:
            ModelChangeRequestEngine.transition_status(req, ChangeRequestStatus.DEFERRED)

        # Update decision card
        req.decision_card = ChangeDecisionCardEngine.generate_decision_card(req)
        self.store.save_change_request(req)
        self.store.save_decision_card(req.decision_card)
        return req

    def create_snapshot(self, change_request_id: str) -> ModelChangeSnapshot:
        """Creates an immutable snapshot of an evaluated change request."""
        req = self.store.get_change_request(change_request_id)
        if req is None:
            raise ValueError(f"Change request {change_request_id} not found.")

        snap = ChangeSnapshotEngine.create_snapshot(req)
        self.store.save_snapshot(snap)
        self.store.save_change_request(req)
        return snap
