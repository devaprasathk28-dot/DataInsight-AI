"""
Phase 27: Algorithm Suitability & Decision Intelligence - Canonical Schemas.
Defines Pydantic models for explicit decision criteria profiles, granular suitability
evaluations, multi-criteria trade-off records, conflict records, decision support
summaries, evidence graph structures, immutable snapshots, and root decision records.

CRITICAL INVARIANTS:
- No hidden weights or implicit scoring.
- Suitability != Empirical Performance.
- All conclusions strictly cite upstream evidence and provenance.
"""

from typing import List, Optional, Dict, Any, Union
from pydantic import BaseModel, Field, ConfigDict
from datetime import datetime, timezone

from src.ml.algorithm_decision.decision_enums import (
    SuitabilityState,
    CriterionAlignmentState,
    CriterionPriority,
    CriterionDirection,
    CriterionCategory,
)
from src.ml.problem_dataset_algorithm.pda_enums import PDACompatibilityStatus, ConflictResolutionStatus


class DecisionCriterion(BaseModel):
    """
    Explicit user-defined or user-selected decision criterion.
    No criterion may influence suitability unless present in profile.
    """
    model_config = ConfigDict(extra="forbid")

    criterion_id: str = Field(..., description="Unique criterion identifier, e.g. CRIT-INTERP-01")
    name: str = Field(..., description="Standardized or custom criterion name")
    category: CriterionCategory = Field(..., description="Category classification")
    direction: CriterionDirection = Field(default=CriterionDirection.PREFERRED, description="User preference direction")
    priority: CriterionPriority = Field(default=CriterionPriority.MEDIUM, description="User assigned priority")
    hard_constraint: bool = Field(default=False, description="True if unmet criterion renders algorithm INCOMPATIBLE")
    user_defined: bool = Field(default=True, description="True if explicitly specified by user")
    description: str = Field(..., max_length=500, description="Detailed explanation of criterion intent")
    
    target_value: Optional[Any] = Field(default=None, description="Explicit target constraint value or threshold")
    unit: Optional[str] = Field(default=None, description="Unit of measurement if numerical constraint, e.g. ms, MB")
    source: Optional[str] = Field(default="USER_SPECIFIED", description="Origin of criterion")


class DecisionCriteriaProfile(BaseModel):
    """
    Immutable profile containing the complete set of user-defined decision criteria.
    """
    model_config = ConfigDict(extra="forbid")

    profile_id: str = Field(..., description="Profile ID, e.g. DCP-PROD-2026")
    name: str = Field(default="Decision Criteria Profile", description="Human-readable profile name")
    description: Optional[str] = Field(default=None, description="Profile description")
    criteria: List[DecisionCriterion] = Field(default_factory=list, description="Explicit list of criteria")
    user_defined: bool = Field(default=True, description="Flag indicating user ownership")
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Profile creation timestamp"
    )


class SuitabilityEvaluation(BaseModel):
    """
    Granular evaluation of a single algorithm against a single decision criterion.
    """
    model_config = ConfigDict(extra="forbid")

    evaluation_id: str = Field(..., description="Unique evaluation ID, e.g. SEVAL-001")
    decision_id: str = Field(..., description="Parent decision analysis ID")
    analysis_id: str = Field(..., description="Phase 26 PDA analysis ID reference")
    algorithm_id: str = Field(..., description="Algorithm ID from Phase 25")
    criterion_id: str = Field(..., description="Evaluated criterion ID")

    compatibility_state: PDACompatibilityStatus = Field(..., description="Phase 26 upstream compatibility status")
    criterion_alignment: CriterionAlignmentState = Field(..., description="Alignment state for this criterion")
    hard_constraint: bool = Field(default=False, description="Whether this criterion was a hard constraint")
    priority: CriterionPriority = Field(..., description="Criterion priority")

    observed_value: Any = Field(default=None, description="Documented property / capability observed")
    required_value: Any = Field(default=None, description="Criterion target constraint")

    evidence_ids: List[str] = Field(default_factory=list, description="Referenced evidence citations")
    provenance_ids: List[str] = Field(default_factory=list, description="Referenced provenance records")

    explanation: str = Field(..., max_length=1000, description="Structured factual explanation of evaluation outcome")
    limitations: List[str] = Field(default_factory=list, description="Known operational limitations or constraints")
    unresolved_questions: List[str] = Field(default_factory=list, description="Remaining unknown questions")
    
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Timestamp of evaluation"
    )


class SuitabilityTradeoffRecord(BaseModel):
    """
    Explicit multi-criteria trade-off comparison between two candidate algorithms.
    Does not collapse trade-offs into a single score.
    """
    model_config = ConfigDict(extra="forbid")

    tradeoff_id: str = Field(..., description="Unique trade-off record ID, e.g. TRADEOFF-001")
    decision_id: str = Field(..., description="Parent decision analysis ID")
    criterion_a: str = Field(..., description="First criterion dimension name")
    criterion_b: str = Field(..., description="Second criterion dimension name")
    algorithm_a: str = Field(..., description="First candidate algorithm ID")
    algorithm_b: str = Field(..., description="Second candidate algorithm ID")
    
    alignment_a_crit_a: CriterionAlignmentState = Field(..., description="Algorithm A on Criterion A")
    alignment_a_crit_b: CriterionAlignmentState = Field(..., description="Algorithm A on Criterion B")
    alignment_b_crit_a: CriterionAlignmentState = Field(..., description="Algorithm B on Criterion A")
    alignment_b_crit_b: CriterionAlignmentState = Field(..., description="Algorithm B on Criterion B")
    
    evidence_ids: List[str] = Field(default_factory=list, description="Referenced evidence citations")
    explanation: str = Field(..., max_length=1000, description="Neutral, objective trade-off explanation")


class SuitabilityConflictRecord(BaseModel):
    """
    Detailed record of conflicting evidence encountered during suitability assessment.
    """
    model_config = ConfigDict(extra="forbid")

    conflict_id: str = Field(..., description="Unique conflict ID, e.g. SCONF-001")
    decision_id: str = Field(..., description="Parent decision analysis ID")
    algorithm_id: str = Field(..., description="Algorithm ID with conflicting facts")
    criterion_id: str = Field(..., description="Criterion ID involved in conflict")
    conflicting_values: List[Dict[str, Any]] = Field(..., description="Conflicting factual assertions with sources")
    resolution_status: ConflictResolutionStatus = Field(
        default=ConflictResolutionStatus.UNRESOLVED,
        description="Resolution status"
    )
    resolution_notes: Optional[str] = Field(default=None, description="Notes if resolved or flagged")
    evidence_ids: List[str] = Field(default_factory=list, description="Evidence references")


class DecisionSupportSummary(BaseModel):
    """
    Transparent, criteria-driven summary for a single algorithm.
    Exposes satisfied, partially satisfied, unmet hard constraints, UNKNOWN, and trade-offs.
    Strictly NO 'BEST', '#1', or automated recommendation.
    """
    model_config = ConfigDict(extra="forbid")

    decision_id: str = Field(..., description="Parent decision analysis ID")
    algorithm_id: str = Field(..., description="Candidate algorithm ID")
    overall_suitability_state: SuitabilityState = Field(..., description="Aggregate suitability state")
    
    satisfied_criteria: List[str] = Field(default_factory=list, description="List of satisfied criterion names")
    partially_satisfied_criteria: List[str] = Field(default_factory=list, description="List of partially satisfied criterion names")
    unmet_hard_constraints: List[str] = Field(default_factory=list, description="List of unmet hard constraint names")
    unknown_criteria: List[str] = Field(default_factory=list, description="List of criteria with UNKNOWN evidence")
    conflicting_criteria: List[str] = Field(default_factory=list, description="List of criteria with conflicting evidence")
    conditional_criteria: List[str] = Field(default_factory=list, description="List of conditional criteria")
    
    tradeoffs_identified: List[str] = Field(default_factory=list, description="Trade-off summaries involving this algorithm")
    unresolved_questions: List[str] = Field(default_factory=list, description="Remaining unknown questions")
    explanation: str = Field(..., max_length=1500, description="Complete transparent reasoning breakdown")


class DecisionEvidenceGraphNode(BaseModel):
    """Node in the Decision Evidence Graph."""
    model_config = ConfigDict(extra="forbid")

    node_id: str = Field(..., description="Unique node identifier")
    node_type: str = Field(
        ...,
        description="Node type: PROBLEM, REQUIREMENT, DATASET, COMPATIBILITY, ALGORITHM_CAPABILITY, CRITERION, SUITABILITY_EVALUATION, EVIDENCE, DECISION_SUPPORT"
    )
    label: str = Field(..., description="Human-readable node label")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional context metadata")


class DecisionEvidenceGraphEdge(BaseModel):
    """Edge in the Decision Evidence Graph."""
    model_config = ConfigDict(extra="forbid")

    source: str = Field(..., description="Source node ID")
    target: str = Field(..., description="Target node ID")
    relationship: str = Field(..., description="Relationship type, e.g. DERIVED_FROM, EVALUATES, EVIDENCED_BY")


class DecisionEvidenceGraph(BaseModel):
    """Full Directed Acyclic Evidence Graph connecting problem to decision support."""
    model_config = ConfigDict(extra="forbid")

    nodes: List[DecisionEvidenceGraphNode] = Field(default_factory=list)
    edges: List[DecisionEvidenceGraphEdge] = Field(default_factory=list)


class DecisionProfile(BaseModel):
    """
    Root contract specifying a multi-algorithm suitability evaluation request.
    """
    model_config = ConfigDict(extra="forbid")

    decision_id: str = Field(..., description="Unique decision ID, e.g. DEC-2026-001")
    problem_id: str = Field(..., description="Phase 19 Problem Specification ID")
    dataset_id: str = Field(..., description="Phase 21/22 Dataset ID")
    bundle_id: Optional[str] = Field(default=None, description="Optional Phase 24 Bundle ID")
    candidate_algorithms: List[str] = Field(..., description="List of algorithm IDs to evaluate")
    criteria_profile: DecisionCriteriaProfile = Field(..., description="Explicit criteria profile")
    pda_analysis_ids: List[str] = Field(..., description="List of Phase 26 PDA analysis IDs for candidate algorithms")
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Decision profile creation timestamp"
    )
    snapshot_ids: Dict[str, str] = Field(
        default_factory=dict,
        description="Map of upstream snapshot IDs ensuring exact reproducibility"
    )


class AlgorithmDecisionRecord(BaseModel):
    """
    Canonical root record for Phase 27 Algorithm Decision Intelligence.
    Immutable, reproducible, and verifiable.
    """
    model_config = ConfigDict(extra="forbid")

    decision_id: str = Field(..., description="Unique decision analysis ID")
    decision_profile: DecisionProfile = Field(..., description="Decision profile specification")
    evaluations: List[SuitabilityEvaluation] = Field(default_factory=list, description="All granular evaluations")
    tradeoffs: List[SuitabilityTradeoffRecord] = Field(default_factory=list, description="All identified trade-offs")
    conflicts: List[SuitabilityConflictRecord] = Field(default_factory=list, description="All conflicting evidence records")
    summaries: Dict[str, DecisionSupportSummary] = Field(default_factory=dict, description="Algorithm summaries")
    evidence_graph: DecisionEvidenceGraph = Field(default_factory=DecisionEvidenceGraph, description="Full evidence graph")
    all_evidence_ids: List[str] = Field(default_factory=list, description="All evidence references cited")
    all_provenance_ids: List[str] = Field(default_factory=list, description="All provenance references cited")
    
    snapshot_id: str = Field(..., description="SHA-256 content hash snapshot ID")
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Creation timestamp"
    )
    is_immutable: bool = Field(default=True, description="Guarantees historical immutability")
