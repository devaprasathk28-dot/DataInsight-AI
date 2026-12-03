"""
Phase 29: Empirical Evidence Synthesis & Model Decision Intelligence - Canonical Schemas.

Defines Pydantic models for decision eligibility assessments, experiment comparability,
performance summaries, uncertainty summaries, resource trade-offs, failure analyses,
robustness evidence, criterion evaluations, Pareto frontiers, conflicts, alternatives,
evidence links, provenance records, immutable snapshots, and root analysis records.

CRITICAL INVARIANTS:
- No hidden weights or implicit scoring.
- Suitability != Empirical Performance != Decision Selection.
- UNKNOWN, CONFLICTING, and NOT_SATISFIED are strictly distinguished.
- All derived statistics retain explicit source fold/run/experiment IDs.
"""

from typing import List, Optional, Dict, Any, Union
from pydantic import BaseModel, Field, ConfigDict
from datetime import datetime, timezone

from src.ml.model_decision.decision_enums import (
    AnalysisStatus,
    EligibilityStatus,
    EligibilityDimension,
    ComparabilityStatus,
    ComparabilityDimension,
    CriterionEvaluationStatus,
    ParetoStatus,
    TradeoffStatus,
    DifferenceStatus,
    MetricDirection,
    RobustnessDimension,
    ResourceDimension,
    EvidenceSourceType,
)


class DecisionEligibilityAssessment(BaseModel):
    """
    Evaluation of a single P28 experiment's eligibility to contribute to decision synthesis.
    """
    model_config = ConfigDict(extra="forbid")

    assessment_id: str = Field(..., description="Unique ID, e.g. ELIG-EXP-001")
    experiment_id: str = Field(..., description="Target Phase 28 experiment ID")
    overall_status: EligibilityStatus = Field(..., description="Aggregated eligibility status")
    is_eligible: bool = Field(..., description="True if experiment can contribute to normal empirical synthesis")
    dimension_evaluations: Dict[EligibilityDimension, EligibilityStatus] = Field(
        default_factory=dict, description="Status across all 11 mandatory eligibility dimensions"
    )
    flagged_reasons: List[str] = Field(default_factory=list, description="Detailed explanation of warnings or failures")
    leakage_flagged: bool = Field(default=False, description="True if suspicious or confirmed leakage detected")
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Assessment timestamp"
    )


class ExperimentComparabilityRecord(BaseModel):
    """
    Evaluation of whether two or more experiments can be legitimately compared.
    """
    model_config = ConfigDict(extra="forbid")

    comparability_id: str = Field(..., description="Unique ID, e.g. COMP-001")
    experiment_id_a: str = Field(..., description="First experiment ID")
    experiment_id_b: str = Field(..., description="Second experiment ID")
    status: ComparabilityStatus = Field(..., description="Comparability outcome")
    dimension_compatibility: Dict[ComparabilityDimension, bool] = Field(
        default_factory=dict, description="Per-dimension compatibility boolean"
    )
    incompatibility_reasons: List[str] = Field(default_factory=list, description="Differences precluding direct comparison")
    notes: Optional[str] = Field(default=None, description="Additional context or caveats")
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Comparability evaluation timestamp"
    )


class PerformanceSummaryItem(BaseModel):
    """
    Synthesized empirical performance for a specific algorithm and metric.
    """
    model_config = ConfigDict(extra="forbid")

    summary_id: str = Field(..., description="Unique ID, e.g. PERF-SUM-001")
    algorithm_id: str = Field(..., description="Candidate algorithm ID")
    metric_name: str = Field(..., description="Name of the metric (e.g. macro_f1, accuracy, rmse)")
    direction: MetricDirection = Field(..., description="Optimization direction")
    
    mean_value: Optional[float] = Field(default=None, description="Mean metric value across folds/runs")
    median_value: Optional[float] = Field(default=None, description="Median metric value")
    std_value: Optional[float] = Field(default=None, description="Standard deviation")
    variance_value: Optional[float] = Field(default=None, description="Variance")
    min_value: Optional[float] = Field(default=None, description="Minimum observed fold value")
    max_value: Optional[float] = Field(default=None, description="Maximum observed fold value")
    fold_dispersion: Optional[float] = Field(default=None, description="Interquartile range or range across folds")
    
    n_folds: int = Field(default=0, description="Total number of evaluated folds")
    n_runs: int = Field(default=0, description="Total number of evaluated runs")
    source_experiment_ids: List[str] = Field(default_factory=list, description="Traceability: source experiment IDs")
    source_run_ids: List[str] = Field(default_factory=list, description="Traceability: source run IDs")
    source_fold_ids: List[str] = Field(default_factory=list, description="Traceability: source fold IDs")
    is_unknown: bool = Field(default=False, description="True if no empirical measurement was available")


class UncertaintySummaryItem(BaseModel):
    """
    Synthesized empirical uncertainty for a specific algorithm and metric.
    """
    model_config = ConfigDict(extra="forbid")

    uncertainty_id: str = Field(..., description="Unique ID, e.g. UNC-SUM-001")
    algorithm_id: str = Field(..., description="Candidate algorithm ID")
    metric_name: str = Field(..., description="Evaluated metric name")
    
    point_estimate: Optional[float] = Field(default=None, description="Point estimate (mean/median)")
    confidence_interval_lower: Optional[float] = Field(default=None, description="Lower bound of 95% CI")
    confidence_interval_upper: Optional[float] = Field(default=None, description="Upper bound of 95% CI")
    confidence_level: float = Field(default=0.95, description="Confidence level (e.g. 0.95)")
    uncertainty_method: str = Field(default="BOOTSTRAP_CI", description="Uncertainty calculation method")
    
    fold_range: Optional[List[float]] = Field(default=None, description="[min_fold, max_fold]")
    is_unknown: bool = Field(default=False, description="True if uncertainty was not measured / UNKNOWN")
    source_experiment_ids: List[str] = Field(default_factory=list, description="Traceability: source experiment IDs")


class ResourceSummaryItem(BaseModel):
    """
    Synthesized computational resource usage for an algorithm.
    """
    model_config = ConfigDict(extra="forbid")

    resource_summary_id: str = Field(..., description="Unique ID, e.g. RES-SUM-001")
    algorithm_id: str = Field(..., description="Candidate algorithm ID")
    dimension: ResourceDimension = Field(..., description="Resource dimension evaluated")
    
    observed_value: Optional[float] = Field(default=None, description="Measured numeric value")
    unit: str = Field(..., description="Unit of measurement (e.g. seconds, MB, parameters)")
    is_unknown: bool = Field(default=False, description="True if resource was unobserved / UNKNOWN")
    source_experiment_ids: List[str] = Field(default_factory=list, description="Traceability: source experiment IDs")


class FailureSummaryItem(BaseModel):
    """
    Synthesized failure statistics and categories for an algorithm.
    """
    model_config = ConfigDict(extra="forbid")

    failure_summary_id: str = Field(..., description="Unique ID, e.g. FAIL-SUM-001")
    algorithm_id: str = Field(..., description="Candidate algorithm ID")
    total_runs_attempted: int = Field(default=0, description="Total planned runs attempted")
    failed_runs_count: int = Field(default=0, description="Total runs that failed")
    invalid_runs_count: int = Field(default=0, description="Total runs marked invalid")
    failure_rate: Optional[float] = Field(default=None, description="Fraction of failed runs [0.0 - 1.0]")
    failure_categories_observed: List[str] = Field(default_factory=list, description="Observed failure categories")
    has_failure_data: bool = Field(default=True, description="Distinguishes zero failures from no failure data available")
    source_experiment_ids: List[str] = Field(default_factory=list, description="Traceability: source experiment IDs")


class RobustnessSummaryItem(BaseModel):
    """
    Synthesized empirical robustness characteristics.
    """
    model_config = ConfigDict(extra="forbid")

    robustness_id: str = Field(..., description="Unique ID, e.g. ROB-SUM-001")
    algorithm_id: str = Field(..., description="Candidate algorithm ID")
    dimension: RobustnessDimension = Field(..., description="Robustness dimension")
    observed_stability_score: Optional[float] = Field(default=None, description="Stability or perturbation score")
    is_unknown: bool = Field(default=False, description="True if robustness was not measured")
    evidence_description: str = Field(..., description="Description of empirical robustness observation")
    source_experiment_ids: List[str] = Field(default_factory=list, description="Traceability: source experiment IDs")


class EmpiricalCriterionEvaluation(BaseModel):
    """
    Evaluation of a Phase 27 decision criterion against actual Phase 28 empirical measurements.
    """
    model_config = ConfigDict(extra="forbid")

    evaluation_id: str = Field(..., description="Unique ID, e.g. CRIT-EVAL-001")
    criterion_id: str = Field(..., description="Phase 27 criterion ID")
    criterion_name: str = Field(..., description="Criterion name")
    algorithm_id: str = Field(..., description="Candidate algorithm ID")
    
    status: CriterionEvaluationStatus = Field(..., description="Empirical alignment status")
    hard_constraint: bool = Field(default=False, description="Whether this criterion was a hard constraint")
    required_value: Optional[Any] = Field(default=None, description="Target constraint from profile")
    observed_value: Optional[Any] = Field(default=None, description="Empirically measured value")
    
    explanation: str = Field(..., description="Structured explanation of evaluation")
    evidence_links: List[str] = Field(default_factory=list, description="Links to empirical evidence IDs")


class DecisionTradeoffItem(BaseModel):
    """
    Empirical multi-criteria trade-off identification between candidate algorithms.
    """
    model_config = ConfigDict(extra="forbid")

    tradeoff_id: str = Field(..., description="Unique ID, e.g. TRADEOFF-001")
    algorithm_a: str = Field(..., description="First algorithm ID")
    algorithm_b: str = Field(..., description="Second algorithm ID")
    status: TradeoffStatus = Field(..., description="Trade-off outcome")
    tradeoff_summary: str = Field(..., description="Factual description of trade-off (e.g. Higher accuracy vs Higher latency)")
    dimension_comparisons: Dict[str, Dict[str, Any]] = Field(
        default_factory=dict, description="Comparison breakdown across performance and resource dimensions"
    )
    evidence_links: List[str] = Field(default_factory=list, description="Referenced evidence links")


class ParetoAnalysisRecord(BaseModel):
    """
    Multi-objective Pareto efficiency classification across explicitly specified dimensions.
    """
    model_config = ConfigDict(extra="forbid")

    pareto_id: str = Field(..., description="Unique ID, e.g. PARETO-001")
    dimensions_evaluated: List[str] = Field(default_factory=list, description="Explicit dimensions (e.g. macro_f1, latency, memory)")
    pareto_efficient_algorithms: List[str] = Field(default_factory=list, description="Algorithms on Pareto frontier")
    dominated_algorithms: List[str] = Field(default_factory=list, description="Algorithms dominated by at least one candidate")
    unclassified_algorithms: List[str] = Field(default_factory=list, description="Algorithms with missing dimensions (UNKNOWN)")
    classification_by_algorithm: Dict[str, ParetoStatus] = Field(
        default_factory=dict, description="ParetoStatus per algorithm"
    )
    notes: str = Field(
        default="Pareto efficiency is a mathematical non-dominance relation, not a recommendation or superiority claim.",
        description="Mandatory disclaimer"
    )


class DecisionConflictItem(BaseModel):
    """
    Identification of empirical contradictions or incompatible evidence across experiments.
    """
    model_config = ConfigDict(extra="forbid")

    conflict_id: str = Field(..., description="Unique ID, e.g. CONF-001")
    algorithm_id: str = Field(..., description="Algorithm affected by conflicting observations")
    conflict_type: str = Field(..., description="Type of conflict (e.g. METRIC_DISCREPANCY, PROTOCOL_MISMATCH)")
    description: str = Field(..., description="Detailed description of contradiction")
    experiment_ids_involved: List[str] = Field(default_factory=list, description="Conflicting experiment IDs")
    suggested_investigation: Optional[str] = Field(default=None, description="Next steps for metadata investigation")


class DecisionAlternative(BaseModel):
    """
    Evidence-backed alternative presented for human decision-maker review.
    """
    model_config = ConfigDict(extra="forbid")

    alternative_id: str = Field(..., description="Unique ID, e.g. ALT-001")
    algorithm_id: str = Field(..., description="Candidate algorithm ID")
    empirical_strengths: List[str] = Field(default_factory=list, description="Empirically verified advantages")
    empirical_limitations: List[str] = Field(default_factory=list, description="Empirically verified disadvantages / costs")
    evidence_gaps: List[str] = Field(default_factory=list, description="Unmeasured / UNKNOWN dimensions")
    criteria_alignment_summary: str = Field(..., description="Summary of alignment with explicit criteria profile")
    is_pareto_efficient: Optional[bool] = Field(default=None, description="Pareto status if multi-objective analysis performed")


class DecisionEvidenceLink(BaseModel):
    """
    Traceability link from a decision finding back to source evidence.
    """
    model_config = ConfigDict(extra="forbid")

    link_id: str = Field(..., description="Unique ID, e.g. EVLINK-001")
    source_type: EvidenceSourceType = Field(..., description="Source phase/engine type")
    source_id: str = Field(..., description="ID of source entity (e.g. EXP-001, FOLD-2, CRIT-01)")
    target_finding: str = Field(..., description="Finding or summary relying on this source")
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Link creation timestamp"
    )


class DecisionProvenanceLink(BaseModel):
    """
    Audit provenance record linking upstream artifact hashes and environments.
    """
    model_config = ConfigDict(extra="forbid")

    provenance_id: str = Field(..., description="Unique ID, e.g. PROV-001")
    analysis_id: str = Field(..., description="Parent decision analysis ID")
    phase_25_snapshot_id: Optional[str] = Field(default=None, description="P25 registry snapshot ID")
    phase_26_snapshot_id: Optional[str] = Field(default=None, description="P26 compatibility snapshot ID")
    phase_27_snapshot_id: Optional[str] = Field(default=None, description="P27 decision profile snapshot ID")
    phase_28_snapshot_ids: List[str] = Field(default_factory=list, description="P28 experiment snapshot IDs")
    dataset_version: str = Field(..., description="Dataset version string")
    code_version: str = Field(default="1.0.0", description="Codebase version")
    environment_hash: str = Field(..., description="Hardware/software environment SHA-256")
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Provenance record timestamp"
    )


class DecisionAnalysisSnapshot(BaseModel):
    """
    Tamper-evident, reproducible snapshot of the entire Phase 29 analysis.
    """
    model_config = ConfigDict(extra="forbid")

    snapshot_id: str = Field(..., description="Unique ID, e.g. DSNAP-001")
    analysis_id: str = Field(..., description="Parent decision analysis ID")
    snapshot_sha256: str = Field(..., description="Deterministic SHA-256 hash of analysis record")
    dataset_version: str = Field(..., description="Dataset version")
    decision_profile_id: Optional[str] = Field(default=None, description="Referenced Phase 27 criteria profile ID")
    experiment_ids: List[str] = Field(default_factory=list, description="Evaluated experiment IDs")
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Snapshot timestamp"
    )


class EmpiricalDecisionAnalysisRecord(BaseModel):
    """
    Top-level Phase 29 canonical record containing the complete synthesized decision evidence graph.
    """
    model_config = ConfigDict(extra="forbid")

    analysis_id: str = Field(..., description="Unique analysis ID, e.g. EDA-2026-0001")
    problem_id: str = Field(..., description="Upstream Problem ID")
    dataset_id: str = Field(..., description="Upstream Dataset ID")
    dataset_version: str = Field(..., description="Explicit dataset version")
    bundle_id: Optional[str] = Field(default=None, description="Dataset bundle ID if applicable")
    experiment_ids: List[str] = Field(default_factory=list, description="List of evaluated P28 experiment IDs")
    
    decision_profile_id: Optional[str] = Field(default=None, description="Phase 27 decision criteria profile ID")
    analysis_status: AnalysisStatus = Field(default=AnalysisStatus.PLANNED, description="Current analysis status")
    
    candidate_algorithms: List[str] = Field(default_factory=list, description="Evaluated candidate algorithm IDs")
    comparison_metrics: List[str] = Field(default_factory=list, description="Metrics analyzed across candidates")
    
    eligibility_assessments: Dict[str, DecisionEligibilityAssessment] = Field(
        default_factory=dict, description="Eligibility assessment per experiment ID"
    )
    comparability_records: List[ExperimentComparabilityRecord] = Field(
        default_factory=list, description="Pairwise comparability records"
    )
    performance_summaries: List[PerformanceSummaryItem] = Field(
        default_factory=list, description="Aggregated empirical performance summaries"
    )
    uncertainty_summaries: List[UncertaintySummaryItem] = Field(
        default_factory=list, description="Synthesized uncertainty intervals"
    )
    resource_summaries: List[ResourceSummaryItem] = Field(
        default_factory=list, description="Measured resource statistics"
    )
    failure_summaries: List[FailureSummaryItem] = Field(
        default_factory=list, description="Failure rate and category summaries"
    )
    robustness_summaries: List[RobustnessSummaryItem] = Field(
        default_factory=list, description="Empirical robustness evidence summaries"
    )
    
    criterion_evaluations: List[EmpiricalCriterionEvaluation] = Field(
        default_factory=list, description="Evaluations against explicit P27 decision criteria"
    )
    tradeoffs: List[DecisionTradeoffItem] = Field(
        default_factory=list, description="Identified multi-criteria trade-offs"
    )
    pareto_analysis: Optional[ParetoAnalysisRecord] = Field(
        default=None, description="Pareto non-dominance analysis if requested"
    )
    conflicts: List[DecisionConflictItem] = Field(
        default_factory=list, description="Detected empirical contradictions"
    )
    unresolved_questions: List[str] = Field(
        default_factory=list, description="Documented unknown or missing evidence questions"
    )
    decision_alternatives: List[DecisionAlternative] = Field(
        default_factory=list, description="Evidence-backed options for human decision-maker"
    )
    
    evidence_links: List[DecisionEvidenceLink] = Field(
        default_factory=list, description="Traceability links to source evidence"
    )
    provenance_links: List[DecisionProvenanceLink] = Field(
        default_factory=list, description="Provenance lineage records"
    )
    
    decision_snapshot_id: Optional[str] = Field(default=None, description="Immutable snapshot ID")
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Analysis creation timestamp"
    )
    updated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Last update timestamp"
    )


# =============================================================================
# Request / Response Models for REST API & CLI
# =============================================================================

class CreateDecisionAnalysisRequest(BaseModel):
    """Payload to plan and register a new empirical decision analysis."""
    problem_id: str = Field(..., description="Problem ID")
    dataset_id: str = Field(..., description="Dataset ID")
    dataset_version: str = Field(default="1.0.0", description="Dataset version")
    bundle_id: Optional[str] = Field(default=None, description="Bundle ID")
    experiment_ids: List[str] = Field(..., description="Phase 28 experiment IDs to synthesize")
    decision_profile_id: Optional[str] = Field(default=None, description="Optional Phase 27 criteria profile ID")
    comparison_metrics: Optional[List[str]] = Field(default=None, description="Specific metrics to analyze")
    pareto_dimensions: Optional[List[str]] = Field(default=None, description="Dimensions for Pareto analysis")


class ValidateDecisionAnalysisRequest(BaseModel):
    """Payload to validate eligibility and comparability before full synthesis."""
    experiment_ids: List[str] = Field(..., description="Phase 28 experiment IDs")
    dataset_version: Optional[str] = Field(default=None, description="Expected dataset version")
    decision_profile_id: Optional[str] = Field(default=None, description="Phase 27 criteria profile ID")
