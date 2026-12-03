"""Phase 31 — Model Lifecycle, Monitoring & Post-Deployment Intelligence Schemas.

Pydantic schemas for monitoring policies, baselines, drift measurements,
data quality observations, prediction stats, performance degradation,
operational telemetry, multi-dimensional health, alerts, incidents,
retraining/rollback signals, version lineage, and immutable snapshots.
"""

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field

from src.ml.model_lifecycle.lifecycle_enums import (
    LifecycleStatus,
    ModelHealthStatus,
    DriftDetectionResult,
    DriftMethod,
    DataQualityStatus,
    PerformanceDegradationStatus,
    OperationalHealthStatus,
    AlertStatus,
    AlertSeverity,
    IncidentSeverity,
    IncidentStatus,
    RootCauseStatus,
    IncidentHypothesis,
    RetrainingSignal,
    RollbackSignal,
    DeploymentStatus,
    InterventionType,
    BaselineSource,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# 1. Monitoring Policy & Baselines
# ---------------------------------------------------------------------------

class MonitorConfigItem(BaseModel):
    """Configuration for an individual monitor."""
    target_name: str
    monitor_type: str  # e.g., "NUMERIC_DRIFT", "CATEGORICAL_DRIFT", "MISSINGNESS", "LATENCY"
    method: str
    threshold: float
    warning_threshold: Optional[float] = None
    enabled: bool = True
    params: Dict[str, Any] = Field(default_factory=dict)


class MonitoringPolicy(BaseModel):
    """Explicit, versioned monitoring agreement."""
    policy_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    version: str = "1.0.0"
    name: str = "Default Monitoring Policy"
    
    feature_monitors: List[MonitorConfigItem] = Field(default_factory=list)
    prediction_monitors: List[MonitorConfigItem] = Field(default_factory=list)
    performance_monitors: List[MonitorConfigItem] = Field(default_factory=list)
    data_quality_monitors: List[MonitorConfigItem] = Field(default_factory=list)
    operational_monitors: List[MonitorConfigItem] = Field(default_factory=list)
    
    sampling_policy: str = "ALL_OBSERVATIONS"  # ALL_OBSERVATIONS, STRATIFIED, RESERVOIR
    aggregation_window: str = "1h"             # 1h, 24h, 7d
    evaluation_frequency: str = "1h"           # 1h, 6h, 24h
    
    alert_policies: Dict[str, Any] = Field(default_factory=dict)
    missing_data_policy: str = "RECORD_UNKNOWN"  # RECORD_UNKNOWN, ERROR, IMPUTE
    unknown_policy: str = "PRESERVE_UNKNOWN"     # PRESERVE_UNKNOWN
    baseline_policy: str = "IMMUTABLE_PINNED"    # IMMUTABLE_PINNED
    
    created_at: str = Field(default_factory=_utc_now_iso)
    is_immutable: bool = True


class MonitoringBaseline(BaseModel):
    """Immutable baseline distributions and reference metrics."""
    baseline_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    version: str = "1.0.0"
    source_type: BaselineSource = BaselineSource.P30_APPROVED_DEPLOYMENT
    source_snapshot_id: Optional[str] = None
    dataset_version: str = "1.0.0"
    feature_schema_version: str = "1.0.0"
    model_version: str = "1.0.0"
    
    population_definition: str = "REFERENCE_TEST_SPLIT"
    time_window: Optional[str] = None
    
    metric_definitions: Dict[str, float] = Field(default_factory=dict)
    distribution_definitions: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    
    created_at: str = Field(default_factory=_utc_now_iso)
    is_immutable: bool = True


# ---------------------------------------------------------------------------
# 2. Monitoring Results (Drift, Quality, Prediction, Performance, Operations)
# ---------------------------------------------------------------------------

class DataDriftResult(BaseModel):
    """Individual feature or target drift detection result."""
    result_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    feature_name: str
    method: DriftMethod = DriftMethod.PSI
    statistic: Optional[float] = None
    p_value: Optional[float] = None
    threshold: float = 0.2
    drift_result: DriftDetectionResult = DriftDetectionResult.UNKNOWN
    baseline_window: Optional[str] = None
    current_window: Optional[str] = None
    sample_size: int = 0
    effect_size: Optional[float] = None
    details: str = ""
    evidence_id: Optional[str] = None
    evaluated_at: str = Field(default_factory=_utc_now_iso)


class DataQualityMonitoringResult(BaseModel):
    """Data quality check in the live feature stream."""
    result_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    dimension: str  # MISSINGNESS, DUPLICATES, SCHEMA, OUTLIERS, RANGE, NULL_SPIKE
    target_feature: Optional[str] = None
    status: DataQualityStatus = DataQualityStatus.UNKNOWN
    observed_value: Optional[float] = None
    threshold: Optional[float] = None
    sample_size: int = 0
    details: str = ""
    evidence_id: Optional[str] = None
    evaluated_at: str = Field(default_factory=_utc_now_iso)


class PredictionMonitoringResult(BaseModel):
    """Output prediction stream characteristics."""
    result_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    task_type: str  # CLASSIFICATION, REGRESSION, MULTILABEL
    sample_size: int = 0
    mean_prediction: Optional[float] = None
    variance: Optional[float] = None
    quantiles: Dict[str, float] = Field(default_factory=dict)
    class_frequencies: Dict[str, float] = Field(default_factory=dict)
    confidence_distribution: Dict[str, float] = Field(default_factory=dict)
    prediction_entropy: Optional[float] = None
    abstention_rate: Optional[float] = None
    unknown_prediction_rate: Optional[float] = None
    details: str = ""
    evidence_id: Optional[str] = None
    evaluated_at: str = Field(default_factory=_utc_now_iso)


class PerformanceMonitoringResult(BaseModel):
    """Evaluated performance against verified ground-truth labels."""
    result_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    task_type: str
    metric_name: str
    baseline_value: Optional[float] = None
    current_value: Optional[float] = None
    difference: Optional[float] = None
    relative_difference: Optional[float] = None
    degradation_status: PerformanceDegradationStatus = PerformanceDegradationStatus.UNKNOWN
    sample_size: int = 0
    confidence_interval: Optional[List[float]] = None
    evaluation_window: Optional[str] = None
    details: str = ""
    evidence_id: Optional[str] = None
    evaluated_at: str = Field(default_factory=_utc_now_iso)


class OperationalMonitoringResult(BaseModel):
    """Operational telemetry observation."""
    result_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    dimension: str  # LATENCY, THROUGHPUT, ERROR_RATE, TIMEOUT_RATE, CPU, MEMORY, GPU, AVAILABILITY
    measured_value: Optional[float] = None
    required_value: Optional[float] = None
    unit: str = "ms"
    status: OperationalHealthStatus = OperationalHealthStatus.UNKNOWN
    window: str = "1h"
    source: str = "telemetry_collector"
    details: str = ""
    evidence_id: Optional[str] = None
    timestamp: str = Field(default_factory=_utc_now_iso)


# ---------------------------------------------------------------------------
# 3. Model Health Synthesis (5 Explicit Dimensions)
# ---------------------------------------------------------------------------

class ModelHealthEvaluation(BaseModel):
    """Multi-dimensional health evaluation (no opaque aggregate score)."""
    health_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    lifecycle_id: str
    overall_status: ModelHealthStatus = ModelHealthStatus.UNKNOWN
    
    data_quality_status: DataQualityStatus = DataQualityStatus.UNKNOWN
    drift_status: DriftDetectionResult = DriftDetectionResult.UNKNOWN
    performance_status: PerformanceDegradationStatus = PerformanceDegradationStatus.UNKNOWN
    operational_status: OperationalHealthStatus = OperationalHealthStatus.UNKNOWN
    incident_status: IncidentStatus = IncidentStatus.CLOSED
    
    active_alert_count: int = 0
    open_incident_count: int = 0
    findings: List[str] = Field(default_factory=list)
    evaluated_at: str = Field(default_factory=_utc_now_iso)


# ---------------------------------------------------------------------------
# 4. Alerts, Incidents & Root Causes
# ---------------------------------------------------------------------------

class MonitoringAlert(BaseModel):
    """Deduplicated monitoring alert with fingerprint."""
    alert_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    fingerprint: str
    lifecycle_id: str
    title: str
    description: str
    severity: AlertSeverity = AlertSeverity.MEDIUM
    status: AlertStatus = AlertStatus.OPEN
    dimension: str  # DATA_QUALITY, DRIFT, PERFORMANCE, OPERATIONS
    trigger_condition: str = ""
    first_seen: str = Field(default_factory=_utc_now_iso)
    last_seen: str = Field(default_factory=_utc_now_iso)
    occurrence_count: int = 1
    evidence_id: Optional[str] = None


class ModelIncident(BaseModel):
    """Tracked production model incident."""
    incident_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    lifecycle_id: str
    deployment_id: str
    model_version: str
    title: str = "Production Model Incident"
    severity: IncidentSeverity = IncidentSeverity.MEDIUM
    status: IncidentStatus = IncidentStatus.OPEN
    
    trigger_alert_ids: List[str] = Field(default_factory=list)
    observations: List[str] = Field(default_factory=list)
    hypotheses: List[IncidentHypothesis] = Field(default_factory=list)
    confirmed_findings: List[str] = Field(default_factory=list)
    root_cause_status: RootCauseStatus = RootCauseStatus.UNKNOWN
    
    created_at: str = Field(default_factory=_utc_now_iso)
    resolved_at: Optional[str] = None


# ---------------------------------------------------------------------------
# 5. Retraining & Rollback Advisory Signals
# ---------------------------------------------------------------------------

class RetrainingSignalRecord(BaseModel):
    """Human-reviewable signal regarding model retraining."""
    signal_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    lifecycle_id: str
    signal: RetrainingSignal = RetrainingSignal.NO_SIGNAL
    evidence_summary: str = ""
    supporting_findings: List[str] = Field(default_factory=list)
    confidence: str = "HIGH"
    generated_at: str = Field(default_factory=_utc_now_iso)


class RollbackSignalRecord(BaseModel):
    """Human-reviewable signal regarding model rollback."""
    signal_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    lifecycle_id: str
    signal: RollbackSignal = RollbackSignal.NO_SIGNAL
    evidence_summary: str = ""
    supporting_findings: List[str] = Field(default_factory=list)
    current_model_version: str = ""
    previous_approved_version: Optional[str] = None
    previous_snapshot_id: Optional[str] = None
    generated_at: str = Field(default_factory=_utc_now_iso)


# ---------------------------------------------------------------------------
# 6. Versions, Deployments & Interventions
# ---------------------------------------------------------------------------

class ModelVersionRecord(BaseModel):
    """Model version lineage entry in the version graph."""
    version_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    lifecycle_id: str
    model_id: str
    algorithm_id: str
    algorithm_version: str = "1.0.0"
    selection_id: str
    approval_id: str
    baseline_id: Optional[str] = None
    parent_version_id: Optional[str] = None
    status: str = "ACTIVE"  # ACTIVE, SUPERSEDED, RETIRED
    created_at: str = Field(default_factory=_utc_now_iso)


class DeploymentRecord(BaseModel):
    """Record of a deployment instantiation."""
    deployment_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    lifecycle_id: str
    model_version: str
    environment: str = "production"
    deployment_status: DeploymentStatus = DeploymentStatus.ACTIVE
    artifact_hash: str = ""
    configuration_hash: str = ""
    approval_id: str
    deployment_timestamp: str = Field(default_factory=_utc_now_iso)


class InterventionRecord(BaseModel):
    """Advisory human intervention recommendation and outcome history."""
    intervention_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    lifecycle_id: str
    action_type: InterventionType = InterventionType.INVESTIGATE
    trigger: str = ""
    actor: str = ""
    reason: str = ""
    evidence_links: List[str] = Field(default_factory=list)
    outcome: str = "PENDING_REVIEW"
    timestamp: str = Field(default_factory=_utc_now_iso)


# ---------------------------------------------------------------------------
# 7. Canonical Lifecycle Record & Snapshots
# ---------------------------------------------------------------------------

class ModelLifecycleRecord(BaseModel):
    """Canonical Phase 31 Model Lifecycle Record."""
    lifecycle_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    selection_id: str
    approval_id: str
    
    model_id: str
    algorithm_id: str
    algorithm_version: str = "1.0.0"
    implementation_id: str = "default"
    
    deployment_id: str
    deployment_version: str = "1.0.0"
    environment_id: str = "prod-us-east"
    
    baseline_snapshot_id: Optional[str] = None
    
    lifecycle_status: LifecycleStatus = LifecycleStatus.MONITORING
    health_status: ModelHealthStatus = ModelHealthStatus.UNKNOWN
    
    monitoring_policy_id: str
    
    current_metrics: List[Dict[str, Any]] = Field(default_factory=list)
    current_drift: List[DataDriftResult] = Field(default_factory=list)
    current_data_quality: List[DataQualityMonitoringResult] = Field(default_factory=list)
    current_operational_health: List[OperationalMonitoringResult] = Field(default_factory=list)
    
    alerts: List[MonitoringAlert] = Field(default_factory=list)
    incidents: List[ModelIncident] = Field(default_factory=list)
    interventions: List[InterventionRecord] = Field(default_factory=list)
    
    evidence_links: List[str] = Field(default_factory=list)
    provenance_links: List[str] = Field(default_factory=list)
    
    snapshot_id: Optional[str] = None
    
    created_at: str = Field(default_factory=_utc_now_iso)
    updated_at: str = Field(default_factory=_utc_now_iso)


class LifecycleMonitoringSnapshot(BaseModel):
    """Immutable, reproducible point-in-time snapshot of model monitoring."""
    snapshot_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    lifecycle_id: str
    selection_id: str
    approval_id: str
    model_version: str
    deployment_state: Dict[str, Any] = Field(default_factory=dict)
    baseline: Dict[str, Any] = Field(default_factory=dict)
    monitoring_policy: Dict[str, Any] = Field(default_factory=dict)
    
    current_observations: Dict[str, Any] = Field(default_factory=dict)
    drift_results: List[Dict[str, Any]] = Field(default_factory=list)
    data_quality_results: List[Dict[str, Any]] = Field(default_factory=list)
    prediction_results: List[Dict[str, Any]] = Field(default_factory=list)
    performance_results: List[Dict[str, Any]] = Field(default_factory=list)
    operational_results: List[Dict[str, Any]] = Field(default_factory=list)
    
    health_state: Dict[str, Any] = Field(default_factory=dict)
    alerts: List[Dict[str, Any]] = Field(default_factory=list)
    incidents: List[Dict[str, Any]] = Field(default_factory=list)
    signals: Dict[str, Any] = Field(default_factory=dict)
    
    snapshot_hash: str = ""
    created_at: str = Field(default_factory=_utc_now_iso)
