"""
Phase 30: Model Selection, Approval & Deployment Readiness Enums.

Strictly preserves architectural boundaries:
Evidence != Suitability != Empirical Performance != Decision Alternative != Selection != Approval != Deployment Readiness != Deployment.
"""

from enum import Enum


class SelectionStatus(str, Enum):
    """Canonical model selection status."""
    DRAFT = "DRAFT"
    VALIDATING = "VALIDATING"
    ELIGIBLE = "ELIGIBLE"
    SELECTED = "SELECTED"
    REJECTED = "REJECTED"
    CONDITIONAL = "CONDITIONAL"
    DEFERRED = "DEFERRED"
    SUPERSEDED = "SUPERSEDED"
    CANCELLED = "CANCELLED"
    INVALID = "INVALID"


class ApprovalStatus(str, Enum):
    """Canonical approval workflow status."""
    NOT_REQUESTED = "NOT_REQUESTED"
    PENDING_REVIEW = "PENDING_REVIEW"
    UNDER_REVIEW = "UNDER_REVIEW"
    APPROVED = "APPROVED"
    APPROVED_WITH_CONDITIONS = "APPROVED_WITH_CONDITIONS"
    REJECTED = "REJECTED"
    REVOKED = "REVOKED"
    EXPIRED = "EXPIRED"


class DeploymentReadinessStatus(str, Enum):
    """Canonical deployment readiness status."""
    NOT_ASSESSED = "NOT_ASSESSED"
    READY = "READY"
    READY_WITH_CONDITIONS = "READY_WITH_CONDITIONS"
    BLOCKED = "BLOCKED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    CONFLICTING = "CONFLICTING"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class SelectionEvaluationResult(str, Enum):
    """Machine-level selection evaluation result for a candidate."""
    SELECTABLE = "SELECTABLE"
    CONDITIONALLY_SELECTABLE = "CONDITIONALLY_SELECTABLE"
    NOT_SELECTABLE = "NOT_SELECTABLE"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    CONFLICTING = "CONFLICTING"


class CriterionPriority(str, Enum):
    """Explicit priority of a selection criterion."""
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    NOT_SPECIFIED = "NOT_SPECIFIED"


class CriterionPolicyType(str, Enum):
    """Explicit type of a selection criterion."""
    REQUIRED = "REQUIRED"
    PREFERRED = "PREFERRED"
    AVOID = "AVOID"
    INFORMATIONAL = "INFORMATIONAL"


class TiePolicy(str, Enum):
    """Policy when multiple candidates satisfy all explicit requirements."""
    HUMAN_SELECTION_REQUIRED = "HUMAN_SELECTION_REQUIRED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    DEFER_SELECTION = "DEFER_SELECTION"


class UnknownPolicy(str, Enum):
    """Explicit policy for handling UNKNOWN values in selection."""
    BLOCK_ON_UNKNOWN = "BLOCK_ON_UNKNOWN"
    ALLOW_WITH_WARNING = "ALLOW_WITH_WARNING"
    ALLOW_IF_NON_CRITICAL = "ALLOW_IF_NON_CRITICAL"


class ConflictPolicy(str, Enum):
    """Explicit policy for handling CONFLICTING evidence in selection."""
    BLOCK_ON_CONFLICT = "BLOCK_ON_CONFLICT"
    ALLOW_WITH_WARNING = "ALLOW_WITH_WARNING"
    REQUIRE_HUMAN_REVIEW = "REQUIRE_HUMAN_REVIEW"


class ReadinessDimension(str, Enum):
    """Dimensions evaluated for deployment readiness."""
    MODEL_ARTIFACT = "MODEL_ARTIFACT"
    DATA_VERSION = "DATA_VERSION"
    FEATURE_SCHEMA = "FEATURE_SCHEMA"
    PREPROCESSING = "PREPROCESSING"
    MODEL_VERSION = "MODEL_VERSION"
    DEPENDENCIES = "DEPENDENCIES"
    ENVIRONMENT = "ENVIRONMENT"
    RESOURCE_REQUIREMENTS = "RESOURCE_REQUIREMENTS"
    LATENCY = "LATENCY"
    MEMORY = "MEMORY"
    SECURITY = "SECURITY"
    REPRODUCIBILITY = "REPRODUCIBILITY"
    EXPLAINABILITY = "EXPLAINABILITY"
    MONITORING = "MONITORING"
    ROLLBACK = "ROLLBACK"
    VALIDATION = "VALIDATION"
    DOCUMENTATION = "DOCUMENTATION"
    APPROVAL = "APPROVAL"


class ReadinessEvaluation(str, Enum):
    """Evaluation outcome for an individual readiness dimension."""
    PASS = "PASS"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"
    CONFLICTING = "CONFLICTING"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    CONDITIONAL = "CONDITIONAL"


class RiskSeverity(str, Enum):
    """Severity of a deployment risk."""
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    UNKNOWN = "UNKNOWN"


class RiskLikelihood(str, Enum):
    """Likelihood of a deployment risk occurring."""
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    UNKNOWN = "UNKNOWN"


class BlockerCategory(str, Enum):
    """Categories of deployment blockers."""
    MISSING_ARTIFACT = "MISSING_ARTIFACT"
    SCHEMA_MISMATCH = "SCHEMA_MISMATCH"
    UNKNOWN_LATENCY = "UNKNOWN_LATENCY"
    UNKNOWN_MEMORY = "UNKNOWN_MEMORY"
    UNRESOLVED_CONFLICT = "UNRESOLVED_CONFLICT"
    FAILED_REQUIRED_CRITERION = "FAILED_REQUIRED_CRITERION"
    MISSING_APPROVAL = "MISSING_APPROVAL"
    MISSING_MONITORING = "MISSING_MONITORING"
    MISSING_ROLLBACK = "MISSING_ROLLBACK"
    REPRODUCIBILITY_FAILURE = "REPRODUCIBILITY_FAILURE"
    SECURITY_GAP = "SECURITY_GAP"
    VERSION_MISMATCH = "VERSION_MISMATCH"


class ExplainabilityReadinessStatus(str, Enum):
    """Readiness status of model explainability mechanisms."""
    AVAILABLE = "AVAILABLE"
    PARTIAL = "PARTIAL"
    MISSING = "MISSING"
    UNKNOWN = "UNKNOWN"
    NOT_REQUIRED = "NOT_REQUIRED"
