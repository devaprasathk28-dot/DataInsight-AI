"""Phase 35: AI Governance, Compliance & Audit Intelligence Enums.

Defines normalized enums for governance requirements, control implementation,
assessment outcomes, compliance obligation applicability, evidence strength and freshness,
audit finding types and severities, conflict resolution states, and human review decisions.
"""

from enum import Enum


class GovernanceStatus(str, Enum):
    """Lifecycle status of a Governance registry or record."""
    ACTIVE = "ACTIVE"
    DRAFT = "DRAFT"
    ARCHIVED = "ARCHIVED"
    SUSPENDED = "SUSPENDED"
    UNKNOWN = "UNKNOWN"


class RequirementCategory(str, Enum):
    """Canonical categories of AI governance requirements."""
    OWNERSHIP = "OWNERSHIP"
    ACCOUNTABILITY = "ACCOUNTABILITY"
    DOCUMENTATION = "DOCUMENTATION"
    DATA_GOVERNANCE = "DATA_GOVERNANCE"
    MODEL_GOVERNANCE = "MODEL_GOVERNANCE"
    VALIDATION = "VALIDATION"
    MONITORING = "MONITORING"
    INCIDENT_MANAGEMENT = "INCIDENT_MANAGEMENT"
    CHANGE_MANAGEMENT = "CHANGE_MANAGEMENT"
    SECURITY = "SECURITY"
    PRIVACY = "PRIVACY"
    FAIRNESS = "FAIRNESS"
    EXPLAINABILITY = "EXPLAINABILITY"
    REPRODUCIBILITY = "REPRODUCIBILITY"
    HUMAN_OVERSIGHT = "HUMAN_OVERSIGHT"
    AUDITABILITY = "AUDITABILITY"
    RETENTION = "RETENTION"
    ACCESS_CONTROL = "ACCESS_CONTROL"
    RISK_MANAGEMENT = "RISK_MANAGEMENT"
    BUSINESS_CONTINUITY = "BUSINESS_CONTINUITY"
    OTHER = "OTHER"
    UNKNOWN = "UNKNOWN"


class RequirementScope(str, Enum):
    """Scope of governance requirement applicability."""
    MODEL_SPECIFIC = "MODEL_SPECIFIC"
    FLEET_WIDE = "FLEET_WIDE"
    ORGANIZATIONAL = "ORGANIZATIONAL"
    ENVIRONMENT_SPECIFIC = "ENVIRONMENT_SPECIFIC"
    UNKNOWN = "UNKNOWN"


class RequirementApplicability(str, Enum):
    """Applicability status of a requirement to a subject."""
    APPLICABLE = "APPLICABLE"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    POTENTIALLY_APPLICABLE = "POTENTIALLY_APPLICABLE"
    UNKNOWN = "UNKNOWN"
    CONFLICTING = "CONFLICTING"


class ControlType(str, Enum):
    """Structural type of governance control."""
    PREVENTATIVE = "PREVENTATIVE"
    DETECTIVE = "DETECTIVE"
    CORRECTIVE = "CORRECTIVE"
    DIRECTIVE = "DIRECTIVE"
    TECHNICAL = "TECHNICAL"
    OPERATIONAL = "OPERATIONAL"
    ADMINISTRATIVE = "ADMINISTRATIVE"
    UNKNOWN = "UNKNOWN"


class ControlImplementationStatus(str, Enum):
    """Concrete implementation state of a governance control."""
    IMPLEMENTED = "IMPLEMENTED"
    PARTIALLY_IMPLEMENTED = "PARTIALLY_IMPLEMENTED"
    NOT_IMPLEMENTED = "NOT_IMPLEMENTED"
    PLANNED = "PLANNED"
    UNKNOWN = "UNKNOWN"
    CONFLICTING = "CONFLICTING"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class ControlVerificationStatus(str, Enum):
    """Verification state of a control's evidence."""
    VERIFIED = "VERIFIED"
    UNVERIFIED = "UNVERIFIED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    UNKNOWN = "UNKNOWN"
    CONFLICTING = "CONFLICTING"


class AssessmentStatus(str, Enum):
    """Evidence-backed assessment state against a governance requirement or control."""
    SATISFIED = "SATISFIED"
    PARTIALLY_SATISFIED = "PARTIALLY_SATISFIED"
    NOT_SATISFIED = "NOT_SATISFIED"
    UNKNOWN = "UNKNOWN"
    CONFLICTING = "CONFLICTING"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class ObligationApplicability(str, Enum):
    """Applicability of a compliance or policy obligation."""
    APPLICABLE = "APPLICABLE"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    POTENTIALLY_APPLICABLE = "POTENTIALLY_APPLICABLE"
    UNKNOWN = "UNKNOWN"
    CONFLICTING = "CONFLICTING"


class ObligationAssessmentStatus(str, Enum):
    """Evidence status of a compliance obligation (never a legal determination)."""
    SATISFIED = "SATISFIED"
    PARTIALLY_SATISFIED = "PARTIALLY_SATISFIED"
    NOT_SATISFIED = "NOT_SATISFIED"
    UNKNOWN = "UNKNOWN"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    CONFLICTING = "CONFLICTING"
    NOT_ASSESSED = "NOT_ASSESSED"


class EvidenceType(str, Enum):
    """Category of supporting evidence."""
    POLICY_DOCUMENT = "POLICY_DOCUMENT"
    AUDIT_LOG = "AUDIT_LOG"
    TELEMETRY_RECORD = "TELEMETRY_RECORD"
    VALIDATION_REPORT = "VALIDATION_REPORT"
    APPROVAL_SIGN_OFF = "APPROVAL_SIGN_OFF"
    CHANGE_RECORD = "CHANGE_RECORD"
    INCIDENT_RECORD = "INCIDENT_RECORD"
    ARCHITECTURE_DIAGRAM = "ARCHITECTURE_DIAGRAM"
    CODE_ARTIFACT = "CODE_ARTIFACT"
    DATASET_METADATA = "DATASET_METADATA"
    HUMAN_ATTESTATION = "HUMAN_ATTESTATION"
    OTHER = "OTHER"
    UNKNOWN = "UNKNOWN"


class EvidenceStrength(str, Enum):
    """Reliability and strength of supporting governance evidence."""
    DIRECT = "DIRECT"
    CORROBORATED = "CORROBORATED"
    INDIRECT = "INDIRECT"
    UNVERIFIED = "UNVERIFIED"
    CONFLICTING = "CONFLICTING"
    UNKNOWN = "UNKNOWN"


class EvidenceFreshness(str, Enum):
    """Freshness status of evidence relative to explicit policy validity periods."""
    CURRENT = "CURRENT"
    AGING = "AGING"
    STALE = "STALE"
    EXPIRED = "EXPIRED"
    UNKNOWN = "UNKNOWN"
    CONFLICTING = "CONFLICTING"


class FindingCategory(str, Enum):
    """Categorical classification of governance audit findings."""
    OWNERSHIP_GAP = "OWNERSHIP_GAP"
    ACCOUNTABILITY_GAP = "ACCOUNTABILITY_GAP"
    DOCUMENTATION_GAP = "DOCUMENTATION_GAP"
    DATA_GOVERNANCE_GAP = "DATA_GOVERNANCE_GAP"
    MODEL_GOVERNANCE_GAP = "MODEL_GOVERNANCE_GAP"
    VALIDATION_GAP = "VALIDATION_GAP"
    MONITORING_GAP = "MONITORING_GAP"
    INCIDENT_GOVERNANCE_GAP = "INCIDENT_GOVERNANCE_GAP"
    CHANGE_GOVERNANCE_GAP = "CHANGE_GOVERNANCE_GAP"
    SECURITY_GAP = "SECURITY_GAP"
    PRIVACY_GAP = "PRIVACY_GAP"
    FAIRNESS_GAP = "FAIRNESS_GAP"
    EXPLAINABILITY_GAP = "EXPLAINABILITY_GAP"
    REPRODUCIBILITY_GAP = "REPRODUCIBILITY_GAP"
    HUMAN_OVERSIGHT_GAP = "HUMAN_OVERSIGHT_GAP"
    AUDITABILITY_GAP = "AUDITABILITY_GAP"
    RETENTION_GAP = "RETENTION_GAP"
    ACCESS_CONTROL_GAP = "ACCESS_CONTROL_GAP"
    RISK_GOVERNANCE_GAP = "RISK_GOVERNANCE_GAP"
    EVIDENCE_GAP = "EVIDENCE_GAP"
    CONFLICTING_EVIDENCE = "CONFLICTING_EVIDENCE"
    STALE_EVIDENCE = "STALE_EVIDENCE"
    UNKNOWN = "UNKNOWN"


class FindingSeverity(str, Enum):
    """Strictly categorical severity for audit findings without numeric formulas."""
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    UNKNOWN = "UNKNOWN"
    CONFLICTING = "CONFLICTING"


class FindingStatus(str, Enum):
    """Lifecycle status of an identified audit finding."""
    OPEN = "OPEN"
    UNDER_REVIEW = "UNDER_REVIEW"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    MITIGATION_PLANNED = "MITIGATION_PLANNED"
    RESOLVED = "RESOLVED"
    DISMISSED = "DISMISSED"
    SUPERSEDED = "SUPERSEDED"
    UNKNOWN = "UNKNOWN"
    CONFLICTING = "CONFLICTING"


class ConflictResolutionStatus(str, Enum):
    """Status of contradictory governance evidence or claims."""
    UNRESOLVED = "UNRESOLVED"
    UNDER_REVIEW = "UNDER_REVIEW"
    RESOLVED = "RESOLVED"
    WAIVED = "WAIVED"
    UNKNOWN = "UNKNOWN"


class ReviewDecision(str, Enum):
    """Explicit human governance reviewer decisions."""
    ACKNOWLEDGED = "ACKNOWLEDGED"
    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"
    DEFERRED = "DEFERRED"
    ESCALATED = "ESCALATED"
    CONDITIONAL = "CONDITIONAL"
    UNKNOWN = "UNKNOWN"
