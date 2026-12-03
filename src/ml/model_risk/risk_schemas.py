"""
Phase 36: AI Risk, Impact & Responsible AI Intelligence - Canonical Schemas.

Defines Pydantic models for all 15 canonical risk entities:
1. RiskDefinitionRecord
2. RiskAssessmentRecord
3. ImpactAssessmentRecord
4. RiskEvidenceRecord
5. RiskScenarioRecord
6. AffectedPartyRecord
7. RiskControlRecord
8. RiskTreatmentRecord
9. ResidualRiskRecord
10. ResponsibleAIReviewRecord
11. RiskFindingRecord
12. RiskRegisterRecord
13. RiskSnapshotRecord
14. RiskProvenanceRecord
15. RiskConflictRecord
"""

from datetime import datetime, timezone
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field, ConfigDict

from src.ml.model_risk.risk_enums import (
    RiskCategory,
    RiskState,
    LikelihoodLevel,
    ImpactSeverity,
    ConfidenceLevel,
    ImpactDomain,
    PartyCertainty,
    ResponsibleAIDimension,
    FairnessState,
    SecurityFindingState,
    HumanOversightState,
    ControlState,
    RiskTreatmentOption,
    RiskAcceptanceState,
    ResidualRiskLevel,
    RiskFindingCategory,
    RiskFindingSeverity,
    RiskEvidenceStrength,
    RiskScope,
)


class RiskProvenanceRecord(BaseModel):
    """
    14. Lineage and provenance metadata for risk conclusions.
    """
    model_config = ConfigDict(extra="forbid")

    provenance_id: str = Field(..., description="Unique provenance ID, e.g. PROV-001")
    risk_id: str = Field(..., description="Associated risk ID")
    source_id: str = Field(..., description="Source entity ID (e.g. model, experiment, governance requirement)")
    source_type: str = Field(..., description="Source type (e.g. MODEL, GOVERNANCE, TELEMETRY, AUDIT)")
    source_snapshot: Optional[str] = Field(default=None, description="Cryptographic hash or version of source")
    engine_version: str = Field(default="1.0.0", description="Risk engine version producing this record")
    policy_version: str = Field(default="1.0.0", description="Policy version applied")
    derived_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Timestamp of provenance derivation"
    )


class RiskConflictRecord(BaseModel):
    """
    15. Explicitly recorded contradiction between risk evidence or assessments.
    """
    model_config = ConfigDict(extra="forbid")

    conflict_id: str = Field(..., description="Unique conflict ID, e.g. CNF-001")
    risk_id: str = Field(..., description="Associated risk ID")
    conflict_type: str = Field(..., description="Category of conflict (e.g. ASSESSMENT_DISAGREEMENT, EVIDENCE_CONTRADICTION)")
    source_a: str = Field(..., description="First source identifier")
    source_b: str = Field(..., description="Second source identifier")
    statement_a: str = Field(..., description="Assertion from source A")
    statement_b: str = Field(..., description="Contradicting assertion from source B")
    resolved: bool = Field(default=False, description="Whether conflict has been explicitly resolved by human review")
    resolution_notes: Optional[str] = Field(default=None, description="Human resolution notes if resolved")
    detected_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Detection timestamp"
    )


class RiskEvidenceRecord(BaseModel):
    """
    4. Empirical or observational evidence supporting a risk assessment.
    """
    model_config = ConfigDict(extra="forbid")

    evidence_id: str = Field(..., description="Unique evidence ID, e.g. EVI-001")
    risk_id: str = Field(..., description="Associated risk ID")
    source: str = Field(..., description="Source system, test suite, or assessor")
    source_type: str = Field(..., description="e.g. BENCHMARK_TEST, MONITORING_TELEMETRY, AUDIT_LOG, MANUAL_REVIEW")
    dimension: str = Field(..., description="Evaluated dimension or metric")
    observed_content: Dict[str, Any] = Field(default_factory=dict, description="Observed raw evidence data")
    strength: RiskEvidenceStrength = Field(default=RiskEvidenceStrength.UNKNOWN, description="Epistemic evidence strength")
    collected_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Evidence collection timestamp"
    )
    verified: bool = Field(default=False, description="True if evidence provenance is verified")
    notes: Optional[str] = Field(default=None, description="Contextual caveats")


class AffectedPartyRecord(BaseModel):
    """
    6. Stakeholder or entity potentially impacted by model risk.
    """
    model_config = ConfigDict(extra="forbid")

    party_id: str = Field(..., description="Unique party ID, e.g. PARTY-001")
    party_type: str = Field(..., description="Category (e.g. END_USER, PATIENT, APPLICANT, ENTERPRISE)")
    description: str = Field(..., description="Detailed description of affected entity group")
    relationship_to_model: str = Field(..., description="Nature of interaction or exposure to model decisions")
    evidence_ids: List[str] = Field(default_factory=list, description="Traceable evidence confirming potential impact")
    impact_domains: List[ImpactDomain] = Field(default_factory=list, description="Impact domains relevant to this party")
    certainty: PartyCertainty = Field(default=PartyCertainty.UNKNOWN, description="Epistemic certainty level")
    provenance: Optional[Dict[str, Any]] = Field(default=None, description="Provenance tracking details")


class RiskScenarioRecord(BaseModel):
    """
    5. Specific chain of events leading from trigger to consequence.
    """
    model_config = ConfigDict(extra="forbid")

    scenario_id: str = Field(..., description="Unique scenario ID, e.g. SCEN-001")
    risk_id: str = Field(..., description="Associated risk ID")
    model_id: Optional[str] = Field(default=None, description="Target model identifier if model-specific")
    trigger: str = Field(..., description="Initiating condition or distribution shift")
    failure_mode: str = Field(..., description="Mechanism of failure")
    misuse_mode: Optional[str] = Field(default=None, description="Potential misuse vector if applicable")
    consequence: str = Field(..., description="Downstream consequence of failure")
    affected_party_ids: List[str] = Field(default_factory=list, description="IDs of affected parties")
    likelihood: LikelihoodLevel = Field(default=LikelihoodLevel.UNKNOWN, description="Scenario likelihood")
    impact: ImpactSeverity = Field(default=ImpactSeverity.UNKNOWN, description="Scenario impact severity")
    evidence_ids: List[str] = Field(default_factory=list, description="Supporting evidence IDs")
    status: RiskState = Field(default=RiskState.IDENTIFIED, description="Scenario state")
    provenance: Optional[Dict[str, Any]] = Field(default=None, description="Provenance metadata")


class RiskControlRecord(BaseModel):
    """
    7. Preventive, detective, or mitigative risk safeguard.
    """
    model_config = ConfigDict(extra="forbid")

    control_id: str = Field(..., description="Unique control ID, e.g. CTRL-001")
    risk_id: str = Field(..., description="Associated risk ID")
    name: str = Field(..., description="Control name")
    control_type: str = Field(..., description="e.g. INPUT_GUARDRAIL, HUMAN_IN_THE_LOOP, DRIFT_MONITOR, RATE_LIMITER")
    description: str = Field(..., description="Detailed mechanism of control")
    status: ControlState = Field(default=ControlState.UNKNOWN, description="Implementation status")
    effectiveness_evaluated: bool = Field(default=False, description="Whether effectiveness was empirically tested")
    effectiveness_evidence_ids: List[str] = Field(default_factory=list, description="Evidence testing control efficacy")
    owner: str = Field(default="UNASSIGNED", description="Control maintainer or team")
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Control registration timestamp"
    )


class RiskTreatmentRecord(BaseModel):
    """
    8. Strategic decision on how to treat or manage identified risk.
    """
    model_config = ConfigDict(extra="forbid")

    treatment_id: str = Field(..., description="Unique treatment ID, e.g. TRT-001")
    risk_id: str = Field(..., description="Associated risk ID")
    treatment_option: RiskTreatmentOption = Field(default=RiskTreatmentOption.UNKNOWN, description="Treatment category")
    rationale: str = Field(..., description="Human rationale for selected treatment")
    assigned_owner: str = Field(default="UNASSIGNED", description="Assigned accountable person/team")
    target_date: Optional[str] = Field(default=None, description="Target completion ISO timestamp")
    status: str = Field(default="PENDING", description="Treatment progress state (e.g. PENDING, IN_PROGRESS, COMPLETED)")
    linked_control_ids: List[str] = Field(default_factory=list, description="Associated control IDs")
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Treatment record timestamp"
    )


class ResidualRiskRecord(BaseModel):
    """
    9. Explicit evaluation of inherent vs controlled residual risk.
    """
    model_config = ConfigDict(extra="forbid")

    residual_risk_id: str = Field(..., description="Unique residual risk ID, e.g. RES-001")
    risk_id: str = Field(..., description="Associated risk ID")
    inherent_likelihood: LikelihoodLevel = Field(default=LikelihoodLevel.UNKNOWN, description="Pre-control likelihood")
    inherent_impact: ImpactSeverity = Field(default=ImpactSeverity.UNKNOWN, description="Pre-control impact")
    controlled_likelihood: LikelihoodLevel = Field(default=LikelihoodLevel.UNKNOWN, description="Post-control likelihood")
    controlled_impact: ImpactSeverity = Field(default=ImpactSeverity.UNKNOWN, description="Post-control impact")
    residual_level: ResidualRiskLevel = Field(default=ResidualRiskLevel.UNKNOWN, description="Residual risk state")
    policy_id: Optional[str] = Field(default=None, description="Explicit organizational policy ID if calculated")
    evaluation_notes: str = Field(default="", description="Qualitative analysis notes")
    evidence_ids: List[str] = Field(default_factory=list, description="Supporting evidence IDs")
    is_unknown: bool = Field(default=True, description="True if residual risk could not be defensibly concluded")


class ResponsibleAIReviewRecord(BaseModel):
    """
    10. Dedicated Responsible AI review across 10 independent dimensions.
    """
    model_config = ConfigDict(extra="forbid")

    review_id: str = Field(..., description="Unique review ID, e.g. RAI-001")
    risk_id: str = Field(..., description="Associated risk ID")
    model_id: Optional[str] = Field(default=None, description="Target model ID")
    dimensions_evaluated: Dict[ResponsibleAIDimension, Dict[str, Any]] = Field(
        default_factory=dict,
        description="Detailed evaluations per Responsible AI dimension"
    )
    fairness_state: FairnessState = Field(default=FairnessState.UNKNOWN, description="Fairness disparity state")
    security_state: SecurityFindingState = Field(default=SecurityFindingState.UNKNOWN, description="Security state")
    human_oversight_state: HumanOversightState = Field(default=HumanOversightState.UNKNOWN, description="Human oversight state")
    reviewer: str = Field(..., description="Human reviewer name/ID")
    decision: RiskAcceptanceState = Field(default=RiskAcceptanceState.UNKNOWN, description="Review decision")
    decision_reason: str = Field(..., description="Explicit justification for decision")
    evidence_acknowledged: List[str] = Field(default_factory=list, description="Acknowledged evidence IDs")
    unknowns_acknowledged: List[str] = Field(default_factory=list, description="Acknowledged unknown states")
    conflicts_acknowledged: List[str] = Field(default_factory=list, description="Acknowledged conflict IDs")
    conditions: List[str] = Field(default_factory=list, description="Conditional stipulations if conditionally accepted")
    review_date: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Review timestamp"
    )
    next_review_date: Optional[str] = Field(default=None, description="Scheduled next review date")


class RiskFindingRecord(BaseModel):
    """
    11. Advisory risk finding or evidence gap requiring human attention.
    """
    model_config = ConfigDict(extra="forbid")

    finding_id: str = Field(..., description="Unique finding ID, e.g. FND-001")
    risk_id: str = Field(..., description="Associated risk ID")
    category: RiskFindingCategory = Field(default=RiskFindingCategory.UNKNOWN, description="Finding category")
    severity: RiskFindingSeverity = Field(default=RiskFindingSeverity.MEDIUM, description="Finding severity")
    title: str = Field(..., description="Concise finding headline")
    description: str = Field(..., description="Detailed description of finding")
    evidence_ids: List[str] = Field(default_factory=list, description="Supporting evidence IDs")
    remediation_guidance: str = Field(default="", description="Advisory remediation suggestion (not automatic)")
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Finding creation timestamp"
    )


class ImpactAssessmentRecord(BaseModel):
    """
    3. Multi-domain impact assessment for a risk.
    """
    model_config = ConfigDict(extra="forbid")

    impact_id: str = Field(..., description="Unique impact ID, e.g. IMP-001")
    risk_id: str = Field(..., description="Associated risk ID")
    impact_domains: List[ImpactDomain] = Field(default_factory=list, description="Impact domains evaluated")
    severity: ImpactSeverity = Field(default=ImpactSeverity.UNKNOWN, description="Categorical impact severity")
    affected_party_ids: List[str] = Field(default_factory=list, description="Associated affected party IDs")
    potential_impact_description: str = Field(..., description="Description of potential harm")
    observed_harm_confirmed: bool = Field(default=False, description="True ONLY if actual real-world harm is confirmed")
    evidence_ids: List[str] = Field(default_factory=list, description="Supporting evidence IDs")
    uncertainties: List[str] = Field(default_factory=list, description="Explicitly preserved uncertainty notes")
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Assessment timestamp"
    )


class RiskAssessmentRecord(BaseModel):
    """
    2. Comprehensive evaluation of risk likelihood, impact, and confidence.
    """
    model_config = ConfigDict(extra="forbid")

    assessment_id: str = Field(..., description="Unique assessment ID, e.g. ASM-001")
    risk_id: str = Field(..., description="Target risk definition ID")
    model_id: Optional[str] = Field(default=None, description="Target model ID if model-specific")
    fleet_id: Optional[str] = Field(default=None, description="Target fleet ID if fleet-wide")
    assessment_scope: RiskScope = Field(default=RiskScope.MODEL_SPECIFIC, description="Scope of assessment")
    likelihood: LikelihoodLevel = Field(default=LikelihoodLevel.UNKNOWN, description="Categorical likelihood")
    impact: ImpactSeverity = Field(default=ImpactSeverity.UNKNOWN, description="Categorical impact")
    confidence: ConfidenceLevel = Field(default=ConfidenceLevel.UNKNOWN, description="Epistemic confidence")
    evidence_ids: List[str] = Field(default_factory=list, description="IDs of supporting evidence records")
    assessment_method: str = Field(default="EMPIRICAL_SYNTHESIS", description="Methodology utilized")
    assessor: str = Field(default="SYSTEM", description="Assessor identity")
    assessed_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Assessment timestamp"
    )
    status: RiskState = Field(default=RiskState.ASSESSED, description="Risk state")
    unknowns: List[str] = Field(default_factory=list, description="Preserved unknown factors")
    conflicts: List[str] = Field(default_factory=list, description="Preserved conflicting observations")
    provenance: Optional[Dict[str, Any]] = Field(default=None, description="Provenance traceability")


class RiskDefinitionRecord(BaseModel):
    """
    1. Core canonical definition of an identified risk.
    """
    model_config = ConfigDict(extra="forbid")

    risk_id: str = Field(..., description="Unique risk ID, e.g. RSK-001")
    name: str = Field(..., description="Descriptive name of risk")
    category: RiskCategory = Field(default=RiskCategory.UNKNOWN, description="Taxonomy category")
    description: str = Field(..., description="Detailed explanation of risk context")
    scope: RiskScope = Field(default=RiskScope.MODEL_SPECIFIC, description="Scope of risk")
    model_id: Optional[str] = Field(default=None, description="Associated model ID")
    fleet_id: Optional[str] = Field(default=None, description="Associated fleet ID")
    status: RiskState = Field(default=RiskState.IDENTIFIED, description="Current lifecycle state")
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Creation timestamp"
    )
    provenance: Optional[Dict[str, Any]] = Field(default=None, description="Traceability metadata")


class RiskRegisterRecord(BaseModel):
    """
    12. Aggregate tabular view of a model/fleet risk item.
    """
    model_config = ConfigDict(extra="forbid")

    register_id: str = Field(..., description="Unique register entry ID, e.g. REG-001")
    fleet_id: Optional[str] = Field(default=None, description="Associated fleet ID")
    model_id: Optional[str] = Field(default=None, description="Associated model ID")
    risk_id: str = Field(..., description="Target risk definition ID")
    scenario_id: Optional[str] = Field(default=None, description="Associated scenario ID")
    likelihood: LikelihoodLevel = Field(default=LikelihoodLevel.UNKNOWN, description="Likelihood level")
    impact: ImpactSeverity = Field(default=ImpactSeverity.UNKNOWN, description="Impact severity")
    confidence: ConfidenceLevel = Field(default=ConfidenceLevel.UNKNOWN, description="Confidence level")
    controls: List[str] = Field(default_factory=list, description="Applied control names")
    treatment: RiskTreatmentOption = Field(default=RiskTreatmentOption.UNKNOWN, description="Treatment option")
    residual_risk: ResidualRiskLevel = Field(default=ResidualRiskLevel.UNKNOWN, description="Residual risk level")
    evidence_ids: List[str] = Field(default_factory=list, description="Supporting evidence IDs")
    owner: str = Field(default="UNASSIGNED", description="Accountable risk owner")
    review_date: Optional[str] = Field(default=None, description="Last or next review date")
    status: RiskState = Field(default=RiskState.IDENTIFIED, description="Overall risk status")


class RiskSnapshotRecord(BaseModel):
    """
    13. Immutable, content-hashed snapshot of risk intelligence state.
    """
    model_config = ConfigDict(extra="forbid")

    snapshot_id: str = Field(..., description="Unique snapshot ID, e.g. SNAP-RSK-001")
    risk_id: str = Field(..., description="Associated risk ID or registry scope")
    fleet_id: Optional[str] = Field(default=None, description="Optional fleet ID")
    risk_registry_version: str = Field(default="1.0.0", description="Registry version")
    assessment_snapshot: Dict[str, Any] = Field(default_factory=dict, description="Frozen assessment data")
    evidence_snapshot: List[Dict[str, Any]] = Field(default_factory=list, description="Frozen evidence items")
    control_snapshot: List[Dict[str, Any]] = Field(default_factory=list, description="Frozen controls")
    treatment_snapshot: List[Dict[str, Any]] = Field(default_factory=list, description="Frozen treatments")
    review_snapshot: List[Dict[str, Any]] = Field(default_factory=list, description="Frozen human reviews")
    source_versions: Dict[str, str] = Field(default_factory=dict, description="Upstream source version mapping")
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Snapshot creation timestamp"
    )
    content_hash: str = Field(..., description="Deterministic SHA-256 digest of content")
    schema_version: str = Field(default="1.0.0", description="Schema version")
