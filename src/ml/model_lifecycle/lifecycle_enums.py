"""Phase 31 — Model Lifecycle, Monitoring & Post-Deployment Intelligence Enums.

Defines all status machines, dimensions, results, and types for post-deployment
monitoring, drift detection, health evaluation, alerts, incidents, and signals.
"""

from enum import Enum


class LifecycleStatus(str, Enum):
    """Canonical lifecycle state of a model."""
    REGISTERED = "REGISTERED"
    STAGED = "STAGED"
    DEPLOYED = "DEPLOYED"
    MONITORING = "MONITORING"
    DEGRADED = "DEGRADED"
    INCIDENT = "INCIDENT"
    PAUSED = "PAUSED"
    ROLLED_BACK = "ROLLED_BACK"
    RETIRED = "RETIRED"
    SUPERSEDED = "SUPERSEDED"
    UNKNOWN = "UNKNOWN"


class ModelHealthStatus(str, Enum):
    """Overall multi-dimensional health state (never an opaque weighted score)."""
    HEALTHY = "HEALTHY"
    HEALTHY_WITH_WARNINGS = "HEALTHY_WITH_WARNINGS"
    DEGRADED = "DEGRADED"
    CRITICAL = "CRITICAL"
    UNKNOWN = "UNKNOWN"
    NOT_ENOUGH_DATA = "NOT_ENOUGH_DATA"
    CONFLICTING = "CONFLICTING"


class DriftDetectionResult(str, Enum):
    """Result of a statistical drift evaluation."""
    NOT_DETECTED = "NOT_DETECTED"
    DETECTED = "DETECTED"
    UNKNOWN = "UNKNOWN"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
    CONFLICTING = "CONFLICTING"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class DriftMethod(str, Enum):
    """Supported drift measurement algorithms."""
    PSI = "PSI"
    KS = "KS"
    WASSERSTEIN = "WASSERSTEIN"
    JENSEN_SHANNON = "JENSEN_SHANNON"
    CHI_SQUARE = "CHI_SQUARE"
    MISSING_RATE_DELTA = "MISSING_RATE_DELTA"


class DataQualityStatus(str, Enum):
    """Data quality status in production data stream."""
    NORMAL = "NORMAL"
    WARNING = "WARNING"
    DEGRADED = "DEGRADED"
    CRITICAL = "CRITICAL"
    UNKNOWN = "UNKNOWN"


class PerformanceDegradationStatus(str, Enum):
    """Status of ground-truth performance monitoring."""
    NOT_DETECTED = "NOT_DETECTED"
    DETECTED = "DETECTED"
    UNKNOWN = "UNKNOWN"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
    CONFLICTING = "CONFLICTING"


class OperationalHealthStatus(str, Enum):
    """Health of operational / system telemetry."""
    HEALTHY = "HEALTHY"
    WARNING = "WARNING"
    DEGRADED = "DEGRADED"
    CRITICAL = "CRITICAL"
    UNKNOWN = "UNKNOWN"


class AlertStatus(str, Enum):
    """Lifecycle status of a monitoring alert."""
    OPEN = "OPEN"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    INVESTIGATING = "INVESTIGATING"
    RESOLVED = "RESOLVED"
    SUPPRESSED = "SUPPRESSED"
    EXPIRED = "EXPIRED"


class AlertSeverity(str, Enum):
    """Severity of a monitoring alert."""
    INFO = "INFO"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class IncidentSeverity(str, Enum):
    """Severity classification for production model incidents."""
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class IncidentStatus(str, Enum):
    """Resolution status of a production incident."""
    OPEN = "OPEN"
    INVESTIGATING = "INVESTIGATING"
    MITIGATED = "MITIGATED"
    RESOLVED = "RESOLVED"
    CLOSED = "CLOSED"
    UNKNOWN = "UNKNOWN"


class RootCauseStatus(str, Enum):
    """Evidence confidence in root cause determination."""
    UNKNOWN = "UNKNOWN"
    SUSPECTED = "SUSPECTED"
    SUPPORTED = "SUPPORTED"
    CONFIRMED = "CONFIRMED"
    CONFLICTING = "CONFLICTING"


class IncidentHypothesis(str, Enum):
    """Working hypothesis for an active incident."""
    DATA_DRIFT = "DATA_DRIFT"
    DATA_QUALITY = "DATA_QUALITY"
    CONCEPT_DRIFT = "CONCEPT_DRIFT"
    PIPELINE_CHANGE = "PIPELINE_CHANGE"
    FEATURE_SCHEMA_CHANGE = "FEATURE_SCHEMA_CHANGE"
    MODEL_VERSION_CHANGE = "MODEL_VERSION_CHANGE"
    INFRASTRUCTURE = "INFRASTRUCTURE"
    DEPENDENCY_CHANGE = "DEPENDENCY_CHANGE"
    EXTERNAL_EVENT = "EXTERNAL_EVENT"
    UNKNOWN = "UNKNOWN"


class RetrainingSignal(str, Enum):
    """Human-reviewable signal regarding model retraining."""
    NO_SIGNAL = "NO_SIGNAL"
    REVIEW_RETRAINING = "REVIEW_RETRAINING"
    STRONG_RETRAINING_SIGNAL = "STRONG_RETRAINING_SIGNAL"
    UNKNOWN = "UNKNOWN"
    CONFLICTING = "CONFLICTING"


class RollbackSignal(str, Enum):
    """Human-reviewable signal regarding model rollback."""
    NO_SIGNAL = "NO_SIGNAL"
    REVIEW_ROLLBACK = "REVIEW_ROLLBACK"
    STRONG_ROLLBACK_SIGNAL = "STRONG_ROLLBACK_SIGNAL"
    UNKNOWN = "UNKNOWN"
    CONFLICTING = "CONFLICTING"


class DeploymentStatus(str, Enum):
    """Operational deployment state."""
    STAGED = "STAGED"
    ACTIVE = "ACTIVE"
    PAUSED = "PAUSED"
    ROLLED_BACK = "ROLLED_BACK"
    RETIRED = "RETIRED"
    FAILED = "FAILED"


class InterventionType(str, Enum):
    """Recommended human intervention action."""
    INVESTIGATE = "INVESTIGATE"
    RETRAIN = "RETRAIN"
    ROLLBACK = "ROLLBACK"
    UPDATE_MONITORING = "UPDATE_MONITORING"
    UPDATE_DATA_PIPELINE = "UPDATE_DATA_PIPELINE"
    UPDATE_FEATURE_PIPELINE = "UPDATE_FEATURE_PIPELINE"
    ESCALATE = "ESCALATE"
    NO_ACTION = "NO_ACTION"


class BaselineSource(str, Enum):
    """Origin of a monitoring baseline."""
    P28_EMPIRICAL = "P28_EMPIRICAL"
    P29_SYNTHESIS = "P29_SYNTHESIS"
    P30_APPROVED_DEPLOYMENT = "P30_APPROVED_DEPLOYMENT"
    POST_DEPLOYMENT_REFERENCE = "POST_DEPLOYMENT_REFERENCE"
