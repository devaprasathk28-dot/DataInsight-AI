"""Phase 34: Model Fleet & Portfolio Intelligence Enums.

Defines normalized enums for fleet lifecycle states, ownership verification,
criticality, dependency types, relationship statuses, fleet health dimensions,
risk dimensions, governance coverage states, review actions, and finding categories.
"""

from enum import Enum


class FleetStatus(str, Enum):
    """Lifecycle status of a Model Fleet entity."""
    ACTIVE = "ACTIVE"
    DRAFT = "DRAFT"
    ARCHIVED = "ARCHIVED"
    SUSPENDED = "SUSPENDED"
    UNKNOWN = "UNKNOWN"


class FleetLifecycleState(str, Enum):
    """Normalized lifecycle state of a model within a portfolio."""
    UNKNOWN = "UNKNOWN"
    REGISTERED = "REGISTERED"
    DEVELOPMENT = "DEVELOPMENT"
    VALIDATING = "VALIDATING"
    APPROVED = "APPROVED"
    STAGED = "STAGED"
    DEPLOYED = "DEPLOYED"
    MONITORING = "MONITORING"
    DEGRADED = "DEGRADED"
    INCIDENT = "INCIDENT"
    PAUSED = "PAUSED"
    ROLLED_BACK = "ROLLED_BACK"
    RETIRED = "RETIRED"
    SUPERSEDED = "SUPERSEDED"
    SHADOW = "SHADOW"  # Explicit operational extension



class OwnershipStatus(str, Enum):
    """Verification state of an ownership claim."""
    CONFIRMED = "CONFIRMED"
    CORROBORATED = "CORROBORATED"
    UNKNOWN = "UNKNOWN"
    CONFLICTING = "CONFLICTING"
    UNVERIFIED = "UNVERIFIED"


class OwnershipRole(str, Enum):
    """Specialized ownership and accountability roles."""
    TECHNICAL_OWNER = "TECHNICAL_OWNER"
    BUSINESS_OWNER = "BUSINESS_OWNER"
    DATA_OWNER = "DATA_OWNER"
    SECURITY_OWNER = "SECURITY_OWNER"
    OPERATIONS_OWNER = "OPERATIONS_OWNER"
    GOVERNANCE_OWNER = "GOVERNANCE_OWNER"


class ModelCriticality(str, Enum):
    """Organizational criticality classification."""
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    UNKNOWN = "UNKNOWN"
    CONFLICTING = "CONFLICTING"


class DependencyType(str, Enum):
    """Types of dependencies between models, assets, and systems."""
    MODEL_TO_DATASET = "MODEL_TO_DATASET"
    MODEL_TO_FEATURE = "MODEL_TO_FEATURE"
    MODEL_TO_MODEL = "MODEL_TO_MODEL"
    MODEL_TO_SERVICE = "MODEL_TO_SERVICE"
    MODEL_TO_API = "MODEL_TO_API"
    MODEL_TO_INFRASTRUCTURE = "MODEL_TO_INFRASTRUCTURE"
    MODEL_TO_ENVIRONMENT = "MODEL_TO_ENVIRONMENT"
    MODEL_TO_PIPELINE = "MODEL_TO_PIPELINE"
    MODEL_TO_HUMAN_PROCESS = "MODEL_TO_HUMAN_PROCESS"
    MODEL_TO_BUSINESS_PROCESS = "MODEL_TO_BUSINESS_PROCESS"


class RelationshipStatus(str, Enum):
    """Evidence status of a dependency relationship."""
    CONFIRMED = "CONFIRMED"
    CORROBORATED = "CORROBORATED"
    POSSIBLE = "POSSIBLE"
    UNKNOWN = "UNKNOWN"
    CONFLICTING = "CONFLICTING"


class DependencyImpactStatus(str, Enum):
    """Impact status of a shared dependency anomaly on dependent models."""
    POTENTIALLY_AFFECTED = "POTENTIALLY_AFFECTED"
    CONFIRMED_AFFECTED = "CONFIRMED_AFFECTED"
    UNAFFECTED = "UNAFFECTED"
    UNKNOWN = "UNKNOWN"
    CONFLICTING = "CONFLICTING"


class ModelInventoryHealth(str, Enum):
    """Model inventory registration health."""
    REGISTERED = "REGISTERED"
    UNREGISTERED = "UNREGISTERED"
    UNKNOWN = "UNKNOWN"


class LifecycleHealth(str, Enum):
    """Fleet-wide lifecycle state health."""
    CURRENT = "CURRENT"
    STALE = "STALE"
    UNKNOWN = "UNKNOWN"


class GovernanceHealth(str, Enum):
    """Fleet-wide governance compliance health."""
    COMPLETE = "COMPLETE"
    GAPS_PRESENT = "GAPS_PRESENT"
    UNKNOWN = "UNKNOWN"


class CoverageStatus(str, Enum):
    """Granular coverage status for monitoring, ownership, or dependencies."""
    COMPLETE = "COMPLETE"
    COVERED = "COVERED"
    PARTIAL = "PARTIAL"
    MISSING = "MISSING"
    UNKNOWN = "UNKNOWN"


class EvidenceHealth(str, Enum):
    """Integrity status of supporting fleet evidence."""
    SUFFICIENT = "SUFFICIENT"
    INSUFFICIENT = "INSUFFICIENT"
    CONFLICTING = "CONFLICTING"
    UNKNOWN = "UNKNOWN"


class LayerCoverageStatus(str, Enum):
    """Status of specific upstream lifecycle layer artifacts."""
    AVAILABLE = "AVAILABLE"
    MISSING = "MISSING"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    EXPIRED = "EXPIRED"
    UNKNOWN = "UNKNOWN"
    CONFLICTING = "CONFLICTING"


class PortfolioRiskCategory(str, Enum):
    """Discrete, unweighted portfolio risk dimensions."""
    DATA_CONCENTRATION = "DATA_CONCENTRATION"
    FEATURE_CONCENTRATION = "FEATURE_CONCENTRATION"
    INFRASTRUCTURE_CONCENTRATION = "INFRASTRUCTURE_CONCENTRATION"
    DEPENDENCY_CONCENTRATION = "DEPENDENCY_CONCENTRATION"
    OWNERSHIP_CONCENTRATION = "OWNERSHIP_CONCENTRATION"
    LIFECYCLE_GAP = "LIFECYCLE_GAP"
    MONITORING_GAP = "MONITORING_GAP"
    GOVERNANCE_GAP = "GOVERNANCE_GAP"
    SECURITY_GAP = "SECURITY_GAP"
    COMPLIANCE_GAP = "COMPLIANCE_GAP"
    OPERATIONAL_GAP = "OPERATIONAL_GAP"
    INCIDENT_CONCENTRATION = "INCIDENT_CONCENTRATION"


class FindingType(str, Enum):
    """Categories of portfolio findings."""
    ORPHANED_MODEL = "ORPHANED_MODEL"
    POTENTIALLY_STALE = "POTENTIALLY_STALE"
    GOVERNANCE_GAP = "GOVERNANCE_GAP"
    MONITORING_GAP = "MONITORING_GAP"
    APPROVAL_EXPIRED = "APPROVAL_EXPIRED"
    SHARED_DEPENDENCY_CONCENTRATION = "SHARED_DEPENDENCY_CONCENTRATION"
    OWNERSHIP_GAP = "OWNERSHIP_GAP"
    CROSS_MODEL_INCIDENT_CORRELATION = "CROSS_MODEL_INCIDENT_CORRELATION"
    CONFLICTING_DEPLOYMENT_STATE = "CONFLICTING_DEPLOYMENT_STATE"
    UNVERIFIED_CRITICALITY = "UNVERIFIED_CRITICALITY"


class FindingSeverity(str, Enum):
    """Categorical severity for portfolio findings."""
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    INFORMATIONAL = "INFORMATIONAL"


class ReviewActionType(str, Enum):
    """Standardized human-review actions recommended by portfolio intelligence."""
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    EVIDENCE_REQUIRED = "EVIDENCE_REQUIRED"
    OWNER_CONFIRMATION_REQUIRED = "OWNER_CONFIRMATION_REQUIRED"
    DEPENDENCY_REVIEW_REQUIRED = "DEPENDENCY_REVIEW_REQUIRED"
    MONITORING_REVIEW_REQUIRED = "MONITORING_REVIEW_REQUIRED"
    SECURITY_REVIEW_REQUIRED = "SECURITY_REVIEW_REQUIRED"
    DOCUMENTATION_REVIEW_REQUIRED = "DOCUMENTATION_REVIEW_REQUIRED"
    GOVERNANCE_REVIEW_REQUIRED = "GOVERNANCE_REVIEW_REQUIRED"
    DECOMMISSION_REVIEW_REQUIRED = "DECOMMISSION_REVIEW_REQUIRED"
    NO_ACTION_REQUIRED = "NO_ACTION_REQUIRED"

