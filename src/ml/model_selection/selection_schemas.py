"""
Phase 30: Model Selection, Approval & Deployment Readiness Schemas.

All schemas are strictly typed, serializable, and enforce data provenance.
"""

from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
from datetime import datetime, timezone
import uuid

from pydantic import BaseModel, Field

from src.ml.model_selection.selection_enums import (
    SelectionStatus,
    ApprovalStatus,
    DeploymentReadinessStatus,
    SelectionEvaluationResult,
    CriterionPriority,
    CriterionPolicyType,
    TiePolicy,
    UnknownPolicy,
    ConflictPolicy,
    ReadinessDimension,
    ReadinessEvaluation,
    RiskSeverity,
    RiskLikelihood,
    BlockerCategory,
    ExplainabilityReadinessStatus,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Selection Policy Schemas
# ---------------------------------------------------------------------------

class PolicyCriterionItem(BaseModel):
    """Specific criterion inside a selection policy."""
    criterion_id: str
    criterion_type: CriterionPolicyType = CriterionPolicyType.REQUIRED
    priority: CriterionPriority = CriterionPriority.HIGH
    metric_name: Optional[str] = None
    target_value: Optional[float] = None
    operator: Optional[str] = ">="  # >=, <=, ==, !=, in
    description: str = ""
    provenance: str = "EXPLICIT_SPECIFICATION"


class ConstraintItem(BaseModel):
    """Explicit constraint item (metric, resource, operational, risk)."""
    constraint_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    dimension: str
    target_value: Any
    operator: str = "<="  # <=, >=, ==, IN
    priority: CriterionPriority = CriterionPriority.HIGH
    description: str = ""


class SelectionPolicy(BaseModel):
    """Explicit selection policy applied to evaluate candidate models."""
    policy_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str = "Default Explicit Selection Policy"
    version: str = "1.0.0"
    description: str = "Explicit constraints and priority rules for candidate selection"
    
    required_criteria: List[PolicyCriterionItem] = Field(default_factory=list)
    preferred_criteria: List[PolicyCriterionItem] = Field(default_factory=list)
    forbidden_conditions: List[str] = Field(default_factory=list)
    
    metric_constraints: List[ConstraintItem] = Field(default_factory=list)
    resource_constraints: List[ConstraintItem] = Field(default_factory=list)
    operational_constraints: List[ConstraintItem] = Field(default_factory=list)
    risk_constraints: List[ConstraintItem] = Field(default_factory=list)
    
    tie_policy: TiePolicy = TiePolicy.HUMAN_SELECTION_REQUIRED
    unknown_policy: UnknownPolicy = UnknownPolicy.BLOCK_ON_UNKNOWN
    conflict_policy: ConflictPolicy = ConflictPolicy.BLOCK_ON_CONFLICT
    
    created_at: str = Field(default_factory=_utc_now_iso)
    immutable: bool = True


# ---------------------------------------------------------------------------
# Machine Selection Evaluation Schemas
# ---------------------------------------------------------------------------

class CandidateSelectionEvaluation(BaseModel):
    """Machine evaluation of a single candidate alternative against policy."""
    algorithm_id: str
    algorithm_name: str
    implementation_id: str
    result: SelectionEvaluationResult
    satisfied_required: List[str] = Field(default_factory=list)
    violated_required: List[str] = Field(default_factory=list)
    satisfied_preferred: List[str] = Field(default_factory=list)
    violated_preferred: List[str] = Field(default_factory=list)
    active_unknowns: List[str] = Field(default_factory=list)
    active_conflicts: List[str] = Field(default_factory=list)
    pareto_optimal: bool = False
    evidence_ids: List[str] = Field(default_factory=list)
    evaluation_summary: str = ""


class SelectionEvaluation(BaseModel):
    """Overall machine evaluation of candidate alternatives under an explicit policy."""
    evaluation_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    policy_id: str
    policy_version: str
    evaluated_candidates: List[CandidateSelectionEvaluation] = Field(default_factory=list)
    tie_detected: bool = False
    tie_candidates: List[str] = Field(default_factory=list)
    tie_outcome: Optional[TiePolicy] = None
    created_at: str = Field(default_factory=_utc_now_iso)


# ---------------------------------------------------------------------------
# Human Decision & Selection Records
# ---------------------------------------------------------------------------

class HumanSelectionDecision(BaseModel):
    """Explicit human selection action."""
    selection_id: str
    selected_algorithm_id: str
    selected_implementation_id: str
    decision_maker: str
    decision_timestamp: str = Field(default_factory=_utc_now_iso)
    selection_reason: str
    selection_basis: List[str] = Field(default_factory=list)
    acknowledged_risks: List[str] = Field(default_factory=list)
    acknowledged_unknowns: List[str] = Field(default_factory=list)
    policy_version: str = "1.0.0"
    evidence_snapshot_id: str = ""


class SelectionHistoryRecord(BaseModel):
    """Immutable audit record of a selection state change."""
    history_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    selection_id: str
    version: int
    previous_status: SelectionStatus
    new_status: SelectionStatus
    selected_algorithm_id: Optional[str] = None
    actor: str
    reason: str
    timestamp: str = Field(default_factory=_utc_now_iso)
    state_hash: str = ""


# ---------------------------------------------------------------------------
# Approval Workflow Schemas
# ---------------------------------------------------------------------------

class ApprovalCondition(BaseModel):
    """Condition attached to an approval decision."""
    condition_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    description: str
    required_before_deployment: bool = True
    owner: str = ""
    status: str = "PENDING"  # PENDING, SATISFIED, WAIVED
    evidence: str = ""


class ApprovalHistoryRecord(BaseModel):
    """Immutable record in the approval lifecycle."""
    record_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    selection_id: str
    action: str  # REQUESTED, REVIEWED, APPROVED, CONDITIONAL_APPROVED, REJECTED, REVOKED, EXPIRED
    reviewer: str
    status: ApprovalStatus
    comment: str
    conditions: List[ApprovalCondition] = Field(default_factory=list)
    timestamp: str = Field(default_factory=_utc_now_iso)
    evidence_snapshot_id: str = ""


# ---------------------------------------------------------------------------
# Contracts & Manifests
# ---------------------------------------------------------------------------

class FeatureContractItem(BaseModel):
    """Contract item for a single feature."""
    feature_name: str
    datatype: str
    required: bool = True
    nullable: bool = False
    encoding: str = "RAW"  # RAW, ONE_HOT, ORDINAL, EMBEDDING
    ordering: Optional[int] = None
    units: Optional[str] = None
    allowed_range: Optional[List[Any]] = None
    source: str = "DATASET_SCHEMA"
    version: str = "1.0.0"


class FeatureContract(BaseModel):
    """Explicit feature contract for model inference."""
    contract_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    dataset_id: str
    dataset_version: str
    features: List[FeatureContractItem] = Field(default_factory=list)
    target_column: Optional[str] = None
    target_datatype: Optional[str] = None
    created_at: str = Field(default_factory=_utc_now_iso)


class PreprocessingContractItem(BaseModel):
    """Step in the preprocessing pipeline."""
    step_name: str
    transformer_type: str
    parameters: Dict[str, Any] = Field(default_factory=dict)
    fitted_artifact_hash: str = ""
    order: int = 0


class PreprocessingContract(BaseModel):
    """Explicit preprocessing contract for reproducibility."""
    contract_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    pipeline_version: str = "1.0.0"
    steps: List[PreprocessingContractItem] = Field(default_factory=list)
    fitted_artifact_hash: str = ""
    created_at: str = Field(default_factory=_utc_now_iso)


class EnvironmentManifest(BaseModel):
    """Manifest of runtime and dependency environment."""
    manifest_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    python_version: str
    os_name: str
    cpu_architecture: str
    gpu_available: bool = False
    cuda_version: Optional[str] = None
    framework_versions: Dict[str, str] = Field(default_factory=dict)
    dependency_lock_hash: str = ""
    environment_hash: str = ""
    created_at: str = Field(default_factory=_utc_now_iso)


class OperationalReadinessItem(BaseModel):
    """Operational metric measurement and evaluation."""
    dimension: str  # LATENCY, THROUGHPUT, MEMORY, CPU, GPU, STORAGE, STARTUP_TIME
    measured_value: Optional[float] = None
    required_value: Optional[float] = None
    unit: str
    evaluation: ReadinessEvaluation = ReadinessEvaluation.UNKNOWN
    evidence_id: Optional[str] = None


class OperationalReadiness(BaseModel):
    """Operational readiness profile."""
    items: List[OperationalReadinessItem] = Field(default_factory=list)
    overall_status: ReadinessEvaluation = ReadinessEvaluation.UNKNOWN


class MonitoringContract(BaseModel):
    """Explicit monitoring agreement for deployed model."""
    contract_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    performance_monitoring: bool = True
    data_drift: bool = True
    feature_drift: bool = True
    prediction_drift: bool = True
    error_rate: bool = True
    latency_monitoring: bool = True
    resource_monitoring: bool = True
    alert_thresholds: Dict[str, float] = Field(default_factory=dict)
    alert_destination: str = "logging"
    monitoring_frequency: str = "HOURLY"
    status: ReadinessEvaluation = ReadinessEvaluation.UNKNOWN


class RollbackContract(BaseModel):
    """Explicit rollback contract."""
    contract_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    previous_model_version: Optional[str] = None
    rollback_artifact_hash: Optional[str] = None
    rollback_trigger: List[str] = Field(default_factory=list)
    rollback_procedure: str = ""
    rollback_validation: str = ""
    status: ReadinessEvaluation = ReadinessEvaluation.UNKNOWN


class SecurityReadiness(BaseModel):
    """Security readiness evaluation."""
    readiness_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    artifact_integrity_verified: bool = False
    dependency_audit_passed: bool = False
    secret_handling_verified: bool = False
    input_validation_verified: bool = False
    access_control_verified: bool = False
    data_protection_verified: bool = False
    overall_evaluation: ReadinessEvaluation = ReadinessEvaluation.UNKNOWN


# ---------------------------------------------------------------------------
# Risks & Blockers
# ---------------------------------------------------------------------------

class DeploymentRiskRecord(BaseModel):
    """Individual risk record in the deployment risk register."""
    risk_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    category: str  # MODEL_PERFORMANCE, LATENCY, DATA_DRIFT, SECURITY, REPRODUCIBILITY
    description: str
    severity: RiskSeverity = RiskSeverity.MEDIUM
    likelihood: RiskLikelihood = RiskLikelihood.MEDIUM
    evidence: str = ""
    mitigation: str = ""
    owner: str = ""
    status: str = "OPEN"  # OPEN, MITIGATED, ACCEPTED, CLOSED


class DeploymentBlocker(BaseModel):
    """Explicit blocker preventing deployment readiness."""
    blocker_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    category: BlockerCategory
    description: str
    severity: RiskSeverity = RiskSeverity.CRITICAL
    evidence_id: Optional[str] = None
    resolution_required: str = ""
    is_resolved: bool = False


# ---------------------------------------------------------------------------
# Deployment Readiness Result
# ---------------------------------------------------------------------------

class DeploymentReadinessCheck(BaseModel):
    """Single dimension check result."""
    dimension: ReadinessDimension
    evaluation: ReadinessEvaluation
    details: str
    blockers: List[str] = Field(default_factory=list)
    evidence_id: Optional[str] = None


class DeploymentReadinessResult(BaseModel):
    """Comprehensive deployment readiness evaluation."""
    readiness_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    selection_id: str
    overall_status: DeploymentReadinessStatus
    dimension_checks: List[DeploymentReadinessCheck] = Field(default_factory=list)
    blockers: List[DeploymentBlocker] = Field(default_factory=list)
    risks: List[DeploymentRiskRecord] = Field(default_factory=list)
    evaluated_at: str = Field(default_factory=_utc_now_iso)


# ---------------------------------------------------------------------------
# Model Decision Card
# ---------------------------------------------------------------------------

class ModelDecisionCard(BaseModel):
    """Comprehensive, evidence-backed Model Decision Card."""
    card_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    selection_id: str
    model_identity: Dict[str, Any] = Field(default_factory=dict)
    problem_summary: Dict[str, Any] = Field(default_factory=dict)
    dataset_summary: Dict[str, Any] = Field(default_factory=dict)
    empirical_evidence: Dict[str, Any] = Field(default_factory=dict)
    decision_criteria: Dict[str, Any] = Field(default_factory=dict)
    selection_basis: List[str] = Field(default_factory=list)
    known_limitations: List[str] = Field(default_factory=list)
    risks: List[DeploymentRiskRecord] = Field(default_factory=list)
    unknowns: List[str] = Field(default_factory=list)
    conflicts: List[str] = Field(default_factory=list)
    resource_profile: Dict[str, Any] = Field(default_factory=dict)
    reproducibility: Dict[str, Any] = Field(default_factory=dict)
    approval_summary: Dict[str, Any] = Field(default_factory=dict)
    deployment_readiness: Dict[str, Any] = Field(default_factory=dict)
    monitoring_summary: Dict[str, Any] = Field(default_factory=dict)
    rollback_summary: Dict[str, Any] = Field(default_factory=dict)
    evidence_links: List[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=_utc_now_iso)


# ---------------------------------------------------------------------------
# Audit, Snapshot & Canonical Record
# ---------------------------------------------------------------------------

class SelectionAuditRecord(BaseModel):
    """Append-only audit log entry."""
    audit_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    entity_type: str
    entity_id: str
    action: str
    actor: str
    timestamp: str = Field(default_factory=_utc_now_iso)
    before_hash: str = ""
    after_hash: str = ""
    reason: str = ""


class ModelSelectionRecord(BaseModel):
    """Canonical Phase 30 Model Selection Record."""
    selection_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    decision_analysis_id: str
    
    problem_id: str
    dataset_id: str
    dataset_version: str
    
    algorithm_id: Optional[str] = None
    algorithm_version: Optional[str] = None
    implementation_id: Optional[str] = None
    
    candidate_alternatives: List[Dict[str, Any]] = Field(default_factory=list)
    selection_policy_id: str
    
    selection_status: SelectionStatus = SelectionStatus.DRAFT
    
    selection_basis: List[str] = Field(default_factory=list)
    constraint_evaluations: List[Dict[str, Any]] = Field(default_factory=list)
    risk_evaluations: List[DeploymentRiskRecord] = Field(default_factory=list)
    
    deployment_readiness_status: DeploymentReadinessStatus = DeploymentReadinessStatus.NOT_ASSESSED
    deployment_blockers: List[DeploymentBlocker] = Field(default_factory=list)
    
    approval_status: ApprovalStatus = ApprovalStatus.NOT_REQUESTED
    approval_history: List[ApprovalHistoryRecord] = Field(default_factory=list)
    
    human_decision: Optional[HumanSelectionDecision] = None
    
    evidence_links: List[str] = Field(default_factory=list)
    provenance_links: List[str] = Field(default_factory=list)
    
    snapshot_id: Optional[str] = None
    
    created_at: str = Field(default_factory=_utc_now_iso)
    updated_at: str = Field(default_factory=_utc_now_iso)


class ModelSelectionSnapshot(BaseModel):
    """Immutable, reproducible point-in-time snapshot of the selection state."""
    snapshot_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    selection_id: str
    decision_analysis_id: str
    p25_snapshot_id: Optional[str] = None
    p26_snapshot_id: Optional[str] = None
    p27_snapshot_id: Optional[str] = None
    p28_snapshot_id: Optional[str] = None
    p29_snapshot_id: Optional[str] = None
    
    selection_policy: Dict[str, Any] = Field(default_factory=dict)
    selection_evaluation: Dict[str, Any] = Field(default_factory=dict)
    human_decision: Optional[Dict[str, Any]] = None
    approval_state: Dict[str, Any] = Field(default_factory=dict)
    deployment_readiness: Dict[str, Any] = Field(default_factory=dict)
    risk_register: List[Dict[str, Any]] = Field(default_factory=list)
    feature_contract: Dict[str, Any] = Field(default_factory=dict)
    environment_manifest: Dict[str, Any] = Field(default_factory=dict)
    monitoring_contract: Dict[str, Any] = Field(default_factory=dict)
    rollback_contract: Dict[str, Any] = Field(default_factory=dict)
    
    snapshot_hash: str = ""
    created_at: str = Field(default_factory=_utc_now_iso)
