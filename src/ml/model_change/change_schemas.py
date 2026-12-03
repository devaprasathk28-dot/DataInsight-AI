"""Phase 32: Continuous Improvement & Model Change Intelligence Schemas.

Pydantic data schemas representing immutable evidence, change proposals,
retraining plans, impact analyses, risk assessments, and P28 experiment specs.
"""

from typing import Any, Dict, List, Optional
from datetime import datetime, timezone
import uuid
from pydantic import BaseModel, Field

from src.ml.model_change.change_enums import (
    ChangeRequestStatus,
    TriggerType,
    TriggerSeverity,
    ChangeHypothesisType,
    HypothesisStatus,
    ModelChangeType,
    ChangeScope,
    RetrainingEligibilityStatus,
    DataChangeOperation,
    FeatureChangeOperation,
    ChangeRiskCategory,
    ChangeRiskLevel,
    BaselineCompatibilityStatus,
    ChangeApprovalStatus,
    ChangeFreezeReason,
    ImprovementPriority,
    PrioritySource,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# 1. Change Trigger & Immutable Evidence
# ---------------------------------------------------------------------------

class ChangeTrigger(BaseModel):
    """Observation initiating a model change review."""
    trigger_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    trigger_type: TriggerType = TriggerType.UNKNOWN
    severity: TriggerSeverity = TriggerSeverity.INFORMATIONAL
    source_phase: str = "P31"
    source_record_id: Optional[str] = None
    observation: str
    details: Dict[str, Any] = Field(default_factory=dict)
    observed_at: str = Field(default_factory=_utc_now_iso)


class ChangeEvidenceLink(BaseModel):
    """Traceable, immutable reference to upstream empirical telemetry."""
    evidence_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    source_phase: str = "P31"  # e.g., P31, P30, P29, P28
    source_record_id: str
    metric_or_dimension: str
    observation: str
    baseline_value: Optional[float] = None
    current_value: Optional[float] = None
    difference: Optional[float] = None
    measurement_window: Optional[str] = None
    method: str = "EMPIRICAL_MEASUREMENT"
    evidence_strength: str = "MODERATE"
    retrieved_at: str = Field(default_factory=_utc_now_iso)


# ---------------------------------------------------------------------------
# 2. Hypotheses & Retraining Eligibility
# ---------------------------------------------------------------------------

class ChangeHypothesis(BaseModel):
    """Working hypothesis explaining model inadequacy."""
    hypothesis_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    hypothesis_type: ChangeHypothesisType = ChangeHypothesisType.UNKNOWN
    status: HypothesisStatus = HypothesisStatus.UNKNOWN
    rationale: str
    supporting_evidence_ids: List[str] = Field(default_factory=list)
    contradicting_evidence_ids: List[str] = Field(default_factory=list)
    unresolved_questions: List[str] = Field(default_factory=list)
    evaluated_at: str = Field(default_factory=_utc_now_iso)


class RetrainingEligibilityEvaluation(BaseModel):
    """Evaluation of whether retraining work is justified for evaluation."""
    evaluation_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    status: RetrainingEligibilityStatus = RetrainingEligibilityStatus.INSUFFICIENT_EVIDENCE
    justification: str
    ground_truth_available: bool = False
    evidence_ids: List[str] = Field(default_factory=list)
    blockers: List[str] = Field(default_factory=list)
    evaluated_at: str = Field(default_factory=_utc_now_iso)


# ---------------------------------------------------------------------------
# 3. Component Change Plans (Data, Feature, Label, Model)
# ---------------------------------------------------------------------------

class DataChangePlan(BaseModel):
    """Plan for candidate data layer adjustments."""
    plan_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    operation: DataChangeOperation = DataChangeOperation.NO_DATA_CHANGE
    candidate_datasets: List[str] = Field(default_factory=list)
    target_window: Optional[str] = None
    sampling_policy: Optional[str] = None
    rebalancing_strategy: Optional[str] = None
    validation_requirements: List[str] = Field(default_factory=list)
    rationale: str = ""
    is_executed: bool = False  # Always False in P32 (planning only)


class FeatureChangeItem(BaseModel):
    """Single proposed feature adjustment."""
    feature_name: str
    operation: FeatureChangeOperation = FeatureChangeOperation.NO_FEATURE_CHANGE
    reason: str
    evidence_id: Optional[str] = None
    expected_effect: str = "UNKNOWN"
    validation_requirement: str = "Verify non-negative permutation importance"
    risk_level: ChangeRiskLevel = ChangeRiskLevel.LOW


class FeatureChangePlan(BaseModel):
    """Collection of proposed feature adjustments."""
    plan_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    proposed_features: List[FeatureChangeItem] = Field(default_factory=list)
    rationale: str = ""
    is_executed: bool = False


class LabelChangePlan(BaseModel):
    """Proposed target definition or label semantics change."""
    plan_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    current_target_definition: str
    proposed_target_definition: Optional[str] = None
    is_target_definition_modified: bool = False
    reason: str = ""
    business_impact: str = "UNKNOWN"
    compatibility_impact: str = "UNKNOWN"
    validation_requirements: List[str] = Field(default_factory=list)
    is_executed: bool = False


# ---------------------------------------------------------------------------
# 4. P28 Experiment Specification (Handoff Contract)
# ---------------------------------------------------------------------------

class ExperimentSpecification(BaseModel):
    """Governed specification produced by P32 for P28 empirical evaluation."""
    spec_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    problem_statement: str
    candidate_dataset_version: str
    candidate_target_definition: str
    candidate_features: List[str] = Field(default_factory=list)
    candidate_algorithms: List[str] = Field(default_factory=list)
    split_strategy: str = "STRATIFIED_K_FOLD"
    evaluation_metrics: List[str] = Field(default_factory=lambda: ["macro_f1", "brier_score"])
    resource_constraints: Dict[str, float] = Field(default_factory=dict)
    leakage_checks: List[str] = Field(default_factory=lambda: ["temporal_check", "overlap_check"])
    success_criteria: List[str] = Field(default_factory=list)
    failure_criteria: List[str] = Field(default_factory=list)
    rollback_requirements: List[str] = Field(default_factory=list)
    is_executed_by_p32: bool = False  # Invariant: P32 plans, P28 evaluates


class RetrainingPlan(BaseModel):
    """Complete multi-component improvement plan."""
    plan_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    change_request_id: str
    objective: str
    change_type: ModelChangeType = ModelChangeType.NO_CHANGE
    change_scope: ChangeScope = ChangeScope.MODEL_ONLY
    current_model_reference: str
    
    data_plan: Optional[DataChangePlan] = None
    feature_plan: Optional[FeatureChangePlan] = None
    label_plan: Optional[LabelChangePlan] = None
    experiment_spec: Optional[ExperimentSpecification] = None
    
    expected_improvement_statement: str = "Expected improvement is UNKNOWN pending empirical P28 evaluation."
    approval_requirements: List[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=_utc_now_iso)


# ---------------------------------------------------------------------------
# 5. Risk, Impact, Baseline Compatibility, Conflicts & Freezes
# ---------------------------------------------------------------------------

class ChangeRiskEvaluation(BaseModel):
    """Multi-dimensional risk evaluation (no opaque score)."""
    risk_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    category: ChangeRiskCategory = ChangeRiskCategory.UNKNOWN
    risk_level: ChangeRiskLevel = ChangeRiskLevel.LOW
    description: str
    mitigation_strategy: str
    unresolved_uncertainty: str = "NONE"


class ChangeImpactEvaluation(BaseModel):
    """Impact analysis across affected models, datasets, metrics, and deployments."""
    impact_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    affected_models: List[str] = Field(default_factory=list)
    affected_features: List[str] = Field(default_factory=list)
    affected_datasets: List[str] = Field(default_factory=list)
    affected_metrics: List[str] = Field(default_factory=list)
    affected_deployments: List[str] = Field(default_factory=list)
    governance_impact: str = "REQUIRES_FORMAL_P30_SELECTION"
    details: Dict[str, Any] = Field(default_factory=dict)


class BaselineCompatibilityEvaluation(BaseModel):
    """Assessment of whether existing monitoring baselines remain valid."""
    evaluation_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    status: BaselineCompatibilityStatus = BaselineCompatibilityStatus.UNKNOWN
    rationale: str
    requires_baseline_recalibration: bool = False
    affected_baseline_ids: List[str] = Field(default_factory=list)


class ChangeFreezeRecord(BaseModel):
    """Freeze condition locking change progression."""
    freeze_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    is_frozen: bool = False
    freeze_reason: ChangeFreezeReason = ChangeFreezeReason.UNKNOWN
    rationale: str = ""
    imposed_by: str = "SYSTEM_GOVERNANCE"
    frozen_at: Optional[str] = None


class ChangeConflictRecord(BaseModel):
    """Contradictory evidence or policy conflict record."""
    conflict_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    has_conflicts: bool = False
    description: str = ""
    conflicting_signal_a: str = ""
    conflicting_signal_b: str = ""
    resolution_path: str = "HUMAN_ARBITRATION_REQUIRED"


class ModelChangeLineage(BaseModel):
    """Traceability chain linking current production to change request and future experiments."""
    lineage_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    source_model_version: str
    source_deployment_id: str
    change_request_id: str
    trigger_ids: List[str] = Field(default_factory=list)
    retraining_plan_id: Optional[str] = None
    experiment_spec_id: Optional[str] = None
    target_candidate_version: Optional[str] = None


class ChangeApprovalDecision(BaseModel):
    """Human decision record for model change approval."""
    decision_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    status: ChangeApprovalStatus = ChangeApprovalStatus.NOT_REQUESTED
    decision_maker: Optional[str] = None
    decision_timestamp: Optional[str] = None
    rationale: str = ""
    acknowledged_risks: List[str] = Field(default_factory=list)
    acknowledged_unknowns: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 6. Model Change Request, Decision Card & Snapshot
# ---------------------------------------------------------------------------

class ModelChangeDecisionCard(BaseModel):
    """Canonical governance review card for human engineers."""
    card_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    change_request_id: str
    current_model_version: str
    current_deployment_id: str
    priority: ImprovementPriority = ImprovementPriority.MEDIUM
    priority_source: PrioritySource = PrioritySource.POLICY
    
    problem_statement: str
    trigger_summary: List[str] = Field(default_factory=list)
    evidence_summary: List[str] = Field(default_factory=list)
    hypotheses_summary: List[str] = Field(default_factory=list)
    proposed_change_summary: str
    
    risks: List[str] = Field(default_factory=list)
    unknowns: List[str] = Field(default_factory=list)
    conflicts: List[str] = Field(default_factory=list)
    success_criteria: List[str] = Field(default_factory=list)
    rollback_requirements: List[str] = Field(default_factory=list)
    
    approval_status: ChangeApprovalStatus = ChangeApprovalStatus.PENDING
    is_frozen: bool = False
    generated_at: str = Field(default_factory=_utc_now_iso)


class ModelChangeRequest(BaseModel):
    """Canonical Model Change Request record."""
    change_request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    lifecycle_id: str
    deployment_id: str
    current_model_version: str
    
    trigger_source: str = "P31_MONITORING"
    trigger_type: TriggerType = TriggerType.UNKNOWN
    
    change_status: ChangeRequestStatus = ChangeRequestStatus.DRAFT
    priority: ImprovementPriority = ImprovementPriority.MEDIUM
    priority_source: PrioritySource = PrioritySource.POLICY
    
    problem_statement: str = ""
    observed_impact: str = ""
    
    triggers: List[ChangeTrigger] = Field(default_factory=list)
    evidence_links: List[ChangeEvidenceLink] = Field(default_factory=list)
    incident_links: List[str] = Field(default_factory=list)
    monitoring_links: List[str] = Field(default_factory=list)
    hypotheses: List[ChangeHypothesis] = Field(default_factory=list)
    
    requested_changes: List[str] = Field(default_factory=list)
    change_type: ModelChangeType = ModelChangeType.NO_CHANGE
    change_scope: ChangeScope = ChangeScope.MODEL_ONLY
    
    retraining_eligibility: Optional[RetrainingEligibilityStatus] = None
    retraining_plan: Optional[RetrainingPlan] = None
    
    risks: List[ChangeRiskEvaluation] = Field(default_factory=list)
    impact: Optional[ChangeImpactEvaluation] = None
    baseline_compatibility: Optional[BaselineCompatibilityEvaluation] = None
    freeze: Optional[ChangeFreezeRecord] = None
    conflicts: Optional[ChangeConflictRecord] = None
    
    constraints: List[str] = Field(default_factory=list)
    success_criteria: List[str] = Field(default_factory=list)
    validation_requirements: List[str] = Field(default_factory=list)
    approval_requirements: List[str] = Field(default_factory=list)
    unresolved_questions: List[str] = Field(default_factory=list)
    
    approval: Optional[ChangeApprovalDecision] = None
    decision_card: Optional[ModelChangeDecisionCard] = None
    lineage: Optional[ModelChangeLineage] = None
    
    snapshot_id: Optional[str] = None
    provenance_links: List[str] = Field(default_factory=list)
    
    created_at: str = Field(default_factory=_utc_now_iso)
    updated_at: str = Field(default_factory=_utc_now_iso)


class ModelChangeSnapshot(BaseModel):
    """Cryptographically verifiable snapshot of an evaluated change request."""
    snapshot_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    change_request_id: str
    change_request: ModelChangeRequest
    digest_sha256: str
    created_at: str = Field(default_factory=_utc_now_iso)
    is_immutable: bool = True
