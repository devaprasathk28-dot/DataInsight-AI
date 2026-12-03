"""Phase 33: Change Validation & Release Intelligence Schemas.

Pydantic schemas for release contracts, identity verifications, objective evaluations,
acceptance criteria, regression findings, operational benchmarks, human decisions,
monitoring handoffs, and cryptographic snapshots.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
import uuid
import datetime

from src.ml.model_validation.validation_enums import (
    ValidationStatus,
    ValidationScope,
    BaselineType,
    IdentityMatchStatus,
    ValidationObjectiveType,
    CriterionStatus,
    EvidenceStrength,
    CausalityStatus,
    RegressionStatus,
    RegressionCategory,
    SegmentType,
    OperationalMetricType,
    DataQualityValidationStatus,
    SecurityValidationStatus,
    RollbackPrerequisiteStatus,
    HumanDecisionOutcome,
)


class ReleaseIdentityCheck(BaseModel):
    """Component identity check against approved specification."""
    check_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    component: str  # MODEL_ARTIFACT, DATASET_VERSION, FEATURE_SCHEMA, ENVIRONMENT, etc.
    approved_value: str
    actual_value: str
    match_status: IdentityMatchStatus
    notes: Optional[str] = None


class ReleaseContract(BaseModel):
    """Canonical release contract linking P32 change request and P30 approved selection."""
    contract_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    change_request_id: str
    selection_id: str
    approval_id: str
    approved_model_id: str
    approved_model_version: str
    approved_dataset_version: str
    approved_feature_schema: List[str]
    approved_preprocessing_spec: Dict[str, Any] = Field(default_factory=dict)
    environment_requirements: Dict[str, str] = Field(default_factory=dict)
    dependency_constraints: Dict[str, str] = Field(default_factory=dict)
    intended_objective: str
    target_metric: str
    acceptance_criteria_ids: List[str] = Field(default_factory=list)
    risk_constraints: List[str] = Field(default_factory=list)
    operational_constraints: Dict[str, float] = Field(default_factory=dict)
    rollback_prerequisites: List[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat())


class AcceptanceCriterion(BaseModel):
    """Explicit individual acceptance criterion with observed vs required boundaries."""
    criterion_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    description: str
    metric_name: str
    operator: str  # ">=", "<=", "==", "BETWEEN", "CONTAINED_IN"
    threshold_value: Any
    tolerance: Optional[float] = None
    is_blocking: bool = True
    status: CriterionStatus = CriterionStatus.UNKNOWN
    observed_value: Optional[Any] = None
    evaluation_rationale: Optional[str] = None


class ValidationEvidenceLink(BaseModel):
    """Verifiable evidence item supporting a validation finding."""
    evidence_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    claim: str
    source_phase: str = "P31"  # P31, P28, P29, P30, etc.
    source_record_id: str
    measurement_type: str
    observed_value: Any
    baseline_value: Optional[Any] = None
    delta: Optional[float] = None
    strength: EvidenceStrength = EvidenceStrength.DIRECT
    measurement_window: Optional[str] = None
    timestamp: str = Field(default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat())
    provenance_hash: Optional[str] = None


class ValidationObjectiveResult(BaseModel):
    """Objective achievement evaluation against approved target."""
    objective_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    objective_type: ValidationObjectiveType
    description: str
    target_metric: str
    expected_direction: str  # HIGHER_IS_BETTER, LOWER_IS_BETTER, WITHIN_RANGE
    baseline_value: Optional[float] = None
    observed_value: Optional[float] = None
    delta: Optional[float] = None
    uncertainty_ci_lower: Optional[float] = None
    uncertainty_ci_upper: Optional[float] = None
    sample_size: Optional[int] = None
    is_statistically_significant: Optional[bool] = None
    is_practically_significant: Optional[bool] = None
    criterion_status: CriterionStatus = CriterionStatus.UNKNOWN
    causality_status: CausalityStatus = CausalityStatus.NOT_ASSESSED
    evidence_ids: List[str] = Field(default_factory=list)


class RegressionFinding(BaseModel):
    """Detailed finding of detected or suspected metric/operational regression."""
    finding_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    category: RegressionCategory
    metric_or_dimension: str
    status: RegressionStatus
    baseline_value: Optional[float] = None
    post_change_value: Optional[float] = None
    delta: Optional[float] = None
    regression_severity: str = "MEDIUM"  # LOW, MEDIUM, HIGH, CRITICAL
    segment: Optional[str] = None
    segment_type: SegmentType = SegmentType.OVERALL
    description: str
    is_blocking: bool = True
    mitigation_required: bool = True


class OperationalValidationResult(BaseModel):
    """Telemetry benchmark validation for runtime, memory, and throughput."""
    metric_type: OperationalMetricType
    baseline_value: Optional[float] = None
    observed_value: Optional[float] = None
    threshold: Optional[float] = None
    status: CriterionStatus = CriterionStatus.UNKNOWN
    unit: str = "ms"
    measurement_count: Optional[int] = None
    notes: Optional[str] = None


class DataQualityValidationResult(BaseModel):
    """Data quality and schema consistency finding."""
    check_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    dimension: str
    status: DataQualityValidationStatus
    details: str
    is_blocking: bool = False


class SecurityValidationResult(BaseModel):
    """Security and compliance posture evaluation."""
    check_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    check_name: str
    status: SecurityValidationStatus
    details: str
    is_blocking: bool = True


class ValidationConflictRecord(BaseModel):
    """Explicit preservation of contradictory telemetry or validation signals."""
    conflict_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    has_conflicts: bool = False
    description: str = "No conflicts detected."
    source_a: Optional[str] = None
    finding_a: Optional[str] = None
    source_b: Optional[str] = None
    finding_b: Optional[str] = None
    recommended_arbitration: str = "HUMAN_GOVERNANCE_REVIEW"


class PostChangeMonitoringContract(BaseModel):
    """Declarative specification for post-validation production monitoring by P31."""
    contract_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    validation_id: str
    target_model_version: str
    metrics_to_monitor: List[str]
    established_baseline_values: Dict[str, float]
    monitoring_window: str = "30d"
    alert_conditions: List[str]
    known_unknowns: List[str]
    regression_watchlist: List[str]
    created_at: str = Field(default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat())


class ValidationLineage(BaseModel):
    """Full traceability lineage across the ML continuous improvement lifecycle."""
    lineage_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    p31_evidence_ids: List[str] = Field(default_factory=list)
    p32_change_request_id: str
    p28_experiment_spec_id: Optional[str] = None
    p29_evidence_synthesis_id: Optional[str] = None
    p30_selection_id: str
    p30_approval_id: str
    actual_release_id: str
    validation_id: str
    p31_monitoring_contract_id: Optional[str] = None


class HumanValidationDecision(BaseModel):
    """Explicit auditable human governance decision."""
    decision_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    decision_maker: str
    decision: HumanDecisionOutcome = HumanDecisionOutcome.NOT_DECIDED
    reason: str
    acknowledged_findings: List[str] = Field(default_factory=list)
    acknowledged_unknowns: List[str] = Field(default_factory=list)
    acknowledged_risks: List[str] = Field(default_factory=list)
    timestamp: str = Field(default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat())
    is_valid: bool = False


class ChangeValidationSnapshot(BaseModel):
    """Cryptographic point-in-time snapshot of validation record."""
    snapshot_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    validation_id: str
    digest_sha256: str
    serialized_payload: str
    created_at: str = Field(default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat())
    is_immutable: bool = True


class ChangeValidationRecord(BaseModel):
    """Canonical Master Entity for Phase 33 Change Validation & Release Intelligence."""
    validation_id: str = Field(default_factory=lambda: f"val-{uuid.uuid4().hex[:8]}")
    change_request_id: str
    selection_id: str
    approval_id: str
    actual_release_id: str
    actual_model_version: str

    status: ValidationStatus = ValidationStatus.DRAFT
    validation_scope: ValidationScope = ValidationScope.FULL_RELEASE
    baseline_type: BaselineType = BaselineType.PREVIOUS_PRODUCTION_VERSION
    baseline_version: Optional[str] = None

    release_contract: Optional[ReleaseContract] = None
    identity_checks: List[ReleaseIdentityCheck] = Field(default_factory=list)
    acceptance_criteria: List[AcceptanceCriterion] = Field(default_factory=list)
    objective_results: List[ValidationObjectiveResult] = Field(default_factory=list)
    regression_findings: List[RegressionFinding] = Field(default_factory=list)
    operational_results: List[OperationalValidationResult] = Field(default_factory=list)
    data_quality_results: List[DataQualityValidationResult] = Field(default_factory=list)
    security_results: List[SecurityValidationResult] = Field(default_factory=list)
    conflicts: ValidationConflictRecord = Field(default_factory=ValidationConflictRecord)
    rollback_prerequisite_status: RollbackPrerequisiteStatus = RollbackPrerequisiteStatus.ROLLBACK_PREREQUISITE_UNKNOWN

    evidence_links: List[ValidationEvidenceLink] = Field(default_factory=list)
    lineage: Optional[ValidationLineage] = None
    human_decision: Optional[HumanValidationDecision] = None
    monitoring_contract: Optional[PostChangeMonitoringContract] = None
    snapshot: Optional[ChangeValidationSnapshot] = None

    created_at: str = Field(default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat())
