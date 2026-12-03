"""
Phase 36: AI Risk, Impact & Responsible AI Intelligence - Canonical Enums.

Defines all categorical states, risk categories, impact domains, and review statuses for Phase 36.
CRITICAL INVARIANTS:
- No hidden weights or implicit scoring.
- Likelihood, Impact, Confidence are independent categorical states.
- UNKNOWN, CONFLICTING, INSUFFICIENT_EVIDENCE are first-class citizens.
- Risk Signal != Confirmed Risk.
- Potential Impact != Observed Harm.
- Fairness Metric Difference != Proven Discrimination.
- Security Signal != Confirmed Attack.
- Sensitive Data Presence != Privacy Violation.
- Control Existence != Control Effectiveness.
- Risk Finding != Automatic Remediation.
- Risk Acceptance != Automatic Approval.
- UNKNOWN != LOW_RISK / SAFE.
"""

from enum import Enum


class RiskCategory(str, Enum):
    """Canonical 33 Risk Taxonomy Categories."""
    MODEL_PERFORMANCE = "MODEL_PERFORMANCE"
    DATA_QUALITY = "DATA_QUALITY"
    DATA_DRIFT = "DATA_DRIFT"
    MODEL_DRIFT = "MODEL_DRIFT"
    ROBUSTNESS = "ROBUSTNESS"
    RELIABILITY = "RELIABILITY"
    SECURITY = "SECURITY"
    PRIVACY = "PRIVACY"
    FAIRNESS = "FAIRNESS"
    EXPLAINABILITY = "EXPLAINABILITY"
    INTERPRETABILITY = "INTERPRETABILITY"
    SAFETY = "SAFETY"
    MISUSE = "MISUSE"
    ABUSE = "ABUSE"
    HUMAN_OVERSIGHT = "HUMAN_OVERSIGHT"
    AUTOMATION_BIAS = "AUTOMATION_BIAS"
    OPERATIONAL = "OPERATIONAL"
    AVAILABILITY = "AVAILABILITY"
    LATENCY = "LATENCY"
    DEPENDENCY = "DEPENDENCY"
    SUPPLY_CHAIN = "SUPPLY_CHAIN"
    THIRD_PARTY = "THIRD_PARTY"
    BUSINESS = "BUSINESS"
    FINANCIAL = "FINANCIAL"
    REPUTATIONAL = "REPUTATIONAL"
    LEGAL = "LEGAL"
    REGULATORY = "REGULATORY"
    COMPLIANCE = "COMPLIANCE"
    ENVIRONMENTAL = "ENVIRONMENTAL"
    SYSTEMIC = "SYSTEMIC"
    CASCADING = "CASCADING"
    CONCENTRATION = "CONCENTRATION"
    UNKNOWN = "UNKNOWN"


class RiskState(str, Enum):
    """Explicit Lifecycle State of a Risk Record."""
    IDENTIFIED = "IDENTIFIED"
    ASSESSED = "ASSESSED"
    MONITORING = "MONITORING"
    TREATED = "TREATED"
    ACCEPTED = "ACCEPTED"
    MITIGATED = "MITIGATED"
    TRANSFERRED = "TRANSFERRED"
    AVOIDED = "AVOIDED"
    CLOSED = "CLOSED"
    UNKNOWN = "UNKNOWN"
    CONFLICTING = "CONFLICTING"


class LikelihoodLevel(str, Enum):
    """Evidence-backed Likelihood State."""
    RARE = "RARE"
    UNLIKELY = "UNLIKELY"
    POSSIBLE = "POSSIBLE"
    LIKELY = "LIKELY"
    ALMOST_CERTAIN = "ALMOST_CERTAIN"
    UNKNOWN = "UNKNOWN"
    CONFLICTING = "CONFLICTING"


class ImpactSeverity(str, Enum):
    """Categorical Impact Severity State."""
    NEGLIGIBLE = "NEGLIGIBLE"
    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    SEVERE = "SEVERE"
    UNKNOWN = "UNKNOWN"
    CONFLICTING = "CONFLICTING"


class ConfidenceLevel(str, Enum):
    """Categorical Confidence Level in Assessment."""
    VERY_LOW = "VERY_LOW"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    VERY_HIGH = "VERY_HIGH"
    UNKNOWN = "UNKNOWN"
    CONFLICTING = "CONFLICTING"


class ImpactDomain(str, Enum):
    """Explicit Impact Domain Category."""
    INDIVIDUAL = "INDIVIDUAL"
    CUSTOMER = "CUSTOMER"
    EMPLOYEE = "EMPLOYEE"
    STUDENT = "STUDENT"
    PATIENT = "PATIENT"
    COMMUNITY = "COMMUNITY"
    ORGANIZATION = "ORGANIZATION"
    BUSINESS = "BUSINESS"
    FINANCIAL = "FINANCIAL"
    OPERATIONAL = "OPERATIONAL"
    PUBLIC = "PUBLIC"
    ENVIRONMENTAL = "ENVIRONMENTAL"
    SYSTEMIC = "SYSTEMIC"
    UNKNOWN = "UNKNOWN"


class PartyCertainty(str, Enum):
    """Certainty Level for Affected Party Identification."""
    CONFIRMED = "CONFIRMED"
    CORROBORATED = "CORROBORATED"
    POSSIBLE = "POSSIBLE"
    UNKNOWN = "UNKNOWN"
    CONFLICTING = "CONFLICTING"


class ResponsibleAIDimension(str, Enum):
    """Canonical 10 Responsible AI Dimensions."""
    FAIRNESS = "FAIRNESS"
    TRANSPARENCY = "TRANSPARENCY"
    EXPLAINABILITY = "EXPLAINABILITY"
    HUMAN_OVERSIGHT = "HUMAN_OVERSIGHT"
    PRIVACY = "PRIVACY"
    SAFETY = "SAFETY"
    ROBUSTNESS = "ROBUSTNESS"
    ACCOUNTABILITY = "ACCOUNTABILITY"
    MISUSE_RESISTANCE = "MISUSE_RESISTANCE"
    ACCESSIBILITY = "ACCESSIBILITY"


class FairnessState(str, Enum):
    """Evidence State for Fairness Disparity."""
    NO_EVIDENCE = "NO_EVIDENCE"
    OBSERVED_DIFFERENCE = "OBSERVED_DIFFERENCE"
    STATISTICALLY_SUPPORTED_DIFFERENCE = "STATISTICALLY_SUPPORTED_DIFFERENCE"
    CONFLICTING = "CONFLICTING"
    UNKNOWN = "UNKNOWN"


class SecurityFindingState(str, Enum):
    """Evidence State for Security Findings."""
    OBSERVED = "OBSERVED"
    SUSPECTED = "SUSPECTED"
    SUPPORTED = "SUPPORTED"
    CONFIRMED = "CONFIRMED"
    UNKNOWN = "UNKNOWN"
    CONFLICTING = "CONFLICTING"


class HumanOversightState(str, Enum):
    """Human Oversight Implementation State."""
    REQUIRED = "REQUIRED"
    IMPLEMENTED = "IMPLEMENTED"
    PARTIALLY_IMPLEMENTED = "PARTIALLY_IMPLEMENTED"
    NOT_IMPLEMENTED = "NOT_IMPLEMENTED"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    UNKNOWN = "UNKNOWN"
    CONFLICTING = "CONFLICTING"


class ControlState(str, Enum):
    """Implementation Status of a Risk Control."""
    IMPLEMENTED = "IMPLEMENTED"
    PARTIALLY_IMPLEMENTED = "PARTIALLY_IMPLEMENTED"
    PLANNED = "PLANNED"
    NOT_IMPLEMENTED = "NOT_IMPLEMENTED"
    UNKNOWN = "UNKNOWN"
    CONFLICTING = "CONFLICTING"


class RiskTreatmentOption(str, Enum):
    """Treatment Options for Identified Risks."""
    MITIGATE = "MITIGATE"
    AVOID = "AVOID"
    TRANSFER = "TRANSFER"
    ACCEPT = "ACCEPT"
    MONITOR = "MONITOR"
    DEFER = "DEFER"
    UNKNOWN = "UNKNOWN"


class RiskAcceptanceState(str, Enum):
    """Human Review and Acceptance Status."""
    ACCEPTED = "ACCEPTED"
    CONDITIONALLY_ACCEPTED = "CONDITIONALLY_ACCEPTED"
    REJECTED = "REJECTED"
    DEFERRED = "DEFERRED"
    ESCALATED = "ESCALATED"
    UNKNOWN = "UNKNOWN"


class ResidualRiskLevel(str, Enum):
    """Evaluation of Inherent vs Controlled Residual Risk."""
    INHERENT_RISK = "INHERENT_RISK"
    CONTROLLED_RISK = "CONTROLLED_RISK"
    RESIDUAL_RISK = "RESIDUAL_RISK"
    UNKNOWN = "UNKNOWN"
    CONFLICTING = "CONFLICTING"


class RiskFindingCategory(str, Enum):
    """Advisory Risk Finding Categories."""
    HIGH_IMPACT_SCENARIO = "HIGH_IMPACT_SCENARIO"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    ROBUSTNESS_GAP = "ROBUSTNESS_GAP"
    FAIRNESS_EVIDENCE_GAP = "FAIRNESS_EVIDENCE_GAP"
    PRIVACY_EVIDENCE_GAP = "PRIVACY_EVIDENCE_GAP"
    SECURITY_EVIDENCE_GAP = "SECURITY_EVIDENCE_GAP"
    OVERSIGHT_GAP = "OVERSIGHT_GAP"
    CONTROL_GAP = "CONTROL_GAP"
    RISK_ACCEPTANCE_GAP = "RISK_ACCEPTANCE_GAP"
    MONITORING_GAP = "MONITORING_GAP"
    RESIDUAL_RISK_GAP = "RESIDUAL_RISK_GAP"
    CONFLICTING_RISK_EVIDENCE = "CONFLICTING_RISK_EVIDENCE"
    UNKNOWN = "UNKNOWN"


class RiskFindingSeverity(str, Enum):
    """Severity of a Risk Finding."""
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    INFO = "INFO"


class RiskEvidenceStrength(str, Enum):
    """Epistemic Strength of Supporting Evidence."""
    DIRECT_OBSERVATION = "DIRECT_OBSERVATION"
    STATISTICAL_TEST = "STATISTICAL_TEST"
    EMPIRICAL_BENCHMARK = "EMPIRICAL_BENCHMARK"
    AUDIT_LOG = "AUDIT_LOG"
    EXPERT_OPINION = "EXPERT_OPINION"
    ANECDOTAL = "ANECDOTAL"
    UNKNOWN = "UNKNOWN"
    CONFLICTING = "CONFLICTING"


class RiskScope(str, Enum):
    """Scope of Risk Evaluation."""
    MODEL_SPECIFIC = "MODEL_SPECIFIC"
    FLEET_WIDE = "FLEET_WIDE"
    SUBSYSTEM = "SUBSYSTEM"
    SYSTEMIC = "SYSTEMIC"
    UNKNOWN = "UNKNOWN"
