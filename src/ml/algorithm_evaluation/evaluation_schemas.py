"""Phase 28 — Canonical Schemas and Data Models for Empirical Algorithm Evaluation.

Defines:
- ExperimentProtocol, SplitConfig, PreprocessingConfig
- MetricDefinition, MetricResult, FoldResult, RunResult
- UncertaintyResult, StatisticalComparisonResult
- ExperimentResourceMeasurement, ExperimentFailure
- ExperimentEvidence, ExperimentEligibilityRecord
- AlgorithmExperimentRecord, ExperimentComparisonRecord
- ExperimentSnapshot
"""

from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any, Dict, List, Optional
import hashlib
import json

from src.ml.algorithm_evaluation.evaluation_enums import (
    ExperimentStatus,
    ExperimentEligibilityStatus,
    SplitStrategy,
    MetricDirection,
    TaskType,
    UncertaintyMethod,
    StatisticalTestMethod,
    FailureCategory,
    LeakageType,
    LeakageStatus,
    EvidenceSourceType,
)


@dataclass
class MetricDefinition:
    """Explicit definition of an evaluation metric."""
    metric_id: str
    name: str
    definition: str
    direction: MetricDirection
    applicability: List[TaskType]
    aggregation_method: str = "MEAN"
    min_value: Optional[float] = None
    max_value: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metric_id": self.metric_id,
            "name": self.name,
            "definition": self.definition,
            "direction": self.direction.value,
            "applicability": [t.value for t in self.applicability],
            "aggregation_method": self.aggregation_method,
            "min_value": self.min_value,
            "max_value": self.max_value,
        }


@dataclass
class ExperimentSplitConfig:
    """Configuration for data splitting and validation."""
    split_strategy: SplitStrategy = SplitStrategy.K_FOLD
    train_ratio: float = 0.8
    validation_ratio: float = 0.2
    test_ratio: float = 0.0
    fold_count: int = 5
    repeat_count: int = 1
    shuffle: bool = True
    random_seed: int = 42
    group_column: Optional[str] = None
    stratify_column: Optional[str] = None
    temporal_column: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "split_strategy": self.split_strategy.value,
            "train_ratio": self.train_ratio,
            "validation_ratio": self.validation_ratio,
            "test_ratio": self.test_ratio,
            "fold_count": self.fold_count,
            "repeat_count": self.repeat_count,
            "shuffle": self.shuffle,
            "random_seed": self.random_seed,
            "group_column": self.group_column,
            "stratify_column": self.stratify_column,
            "temporal_column": self.temporal_column,
        }


@dataclass
class ExperimentPreprocessingConfig:
    """Preprocessing protocol applied strictly inside training folds."""
    missing_value_strategy: str = "MEDIAN_IMPUTE"
    encoding_strategy: str = "ONE_HOT_ENCODE"
    scaling_strategy: str = "STANDARD_SCALE"
    feature_selection: Optional[str] = None
    dimensionality_reduction: Optional[str] = None
    text_processing: Optional[str] = None
    image_processing: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "missing_value_strategy": self.missing_value_strategy,
            "encoding_strategy": self.encoding_strategy,
            "scaling_strategy": self.scaling_strategy,
            "feature_selection": self.feature_selection,
            "dimensionality_reduction": self.dimensionality_reduction,
            "text_processing": self.text_processing,
            "image_processing": self.image_processing,
        }


@dataclass
class ExperimentProtocol:
    """First-class experimental protocol definition."""
    protocol_id: str
    protocol_version: str = "1.0.0"
    dataset_id: str = ""
    dataset_version: str = "1.0.0"
    bundle_id: Optional[str] = None
    target_definition: str = "target"
    task_type: TaskType = TaskType.BINARY_CLASSIFICATION
    feature_selection_policy: str = "ALL_COMPATIBLE_FEATURES"
    split_config: ExperimentSplitConfig = field(default_factory=ExperimentSplitConfig)
    preprocessing_config: ExperimentPreprocessingConfig = field(default_factory=ExperimentPreprocessingConfig)
    target_metrics: List[str] = field(default_factory=lambda: ["accuracy", "f1"])
    schema_snapshot: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    def get_hash(self) -> str:
        """Deterministic protocol hash."""
        raw = json.dumps({
            "protocol_version": self.protocol_version,
            "dataset_id": self.dataset_id,
            "dataset_version": self.dataset_version,
            "target_definition": self.target_definition,
            "task_type": self.task_type.value,
            "split_config": self.split_config.to_dict(),
            "preprocessing_config": self.preprocessing_config.to_dict(),
            "target_metrics": sorted(self.target_metrics),
        }, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "protocol_id": self.protocol_id,
            "protocol_version": self.protocol_version,
            "dataset_id": self.dataset_id,
            "dataset_version": self.dataset_version,
            "bundle_id": self.bundle_id,
            "target_definition": self.target_definition,
            "task_type": self.task_type.value,
            "feature_selection_policy": self.feature_selection_policy,
            "split_config": self.split_config.to_dict(),
            "preprocessing_config": self.preprocessing_config.to_dict(),
            "target_metrics": self.target_metrics,
            "schema_snapshot": self.schema_snapshot,
            "protocol_hash": self.get_hash(),
            "created_at": self.created_at,
        }


@dataclass
class UncertaintyResult:
    """Uncertainty quantification for an empirical metric."""
    metric_name: str
    estimate: float
    lower_bound: float
    upper_bound: float
    confidence_level: float = 0.95
    method: UncertaintyMethod = UncertaintyMethod.FOLD_VARIABILITY
    sample_count: int = 5

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metric_name": self.metric_name,
            "estimate": round(self.estimate, 6),
            "lower_bound": round(self.lower_bound, 6),
            "upper_bound": round(self.upper_bound, 6),
            "confidence_level": self.confidence_level,
            "method": self.method.value,
            "sample_count": self.sample_count,
        }


@dataclass
class FoldResult:
    """Empirical observations recorded during a single validation fold."""
    fold_id: int
    train_size: int
    validation_size: int
    test_size: int = 0
    metrics: Dict[str, float] = field(default_factory=dict)
    fit_time_seconds: float = 0.0
    predict_time_seconds: float = 0.0
    peak_memory_mb: Optional[float] = None
    random_seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fold_id": self.fold_id,
            "train_size": self.train_size,
            "validation_size": self.validation_size,
            "test_size": self.test_size,
            "metrics": {k: round(v, 6) for k, v in self.metrics.items()},
            "fit_time_seconds": round(self.fit_time_seconds, 6),
            "predict_time_seconds": round(self.predict_time_seconds, 6),
            "peak_memory_mb": round(self.peak_memory_mb, 2) if self.peak_memory_mb is not None else None,
            "random_seed": self.random_seed,
        }


@dataclass
class RunResult:
    """Summary of execution across all folds for an algorithm run."""
    run_id: str
    repeat_index: int = 0
    fold_results: List[FoldResult] = field(default_factory=list)
    aggregated_metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)
    total_fit_time: float = 0.0
    total_predict_time: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "repeat_index": self.repeat_index,
            "fold_results": [f.to_dict() for f in self.fold_results],
            "aggregated_metrics": self.aggregated_metrics,
            "total_fit_time": round(self.total_fit_time, 6),
            "total_predict_time": round(self.total_predict_time, 6),
        }


@dataclass
class ExperimentResourceMeasurement:
    """Observed hardware and execution resources.
    
    If not observed, remains UNKNOWN rather than inferred.
    """
    measurement_id: str
    experiment_id: str
    cpu_time_seconds: Optional[float] = None
    wall_time_seconds: Optional[float] = None
    peak_memory_mb: Optional[float] = None
    gpu_time_seconds: Optional[float] = None
    gpu_memory_mb: Optional[float] = None
    measurement_method: str = "OBSERVED_PROCESS_TELEMETRY"
    measurement_environment: Dict[str, Any] = field(default_factory=dict)
    hardware_identifier: str = "UNKNOWN"
    software_environment: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "measurement_id": self.measurement_id,
            "experiment_id": self.experiment_id,
            "cpu_time_seconds": round(self.cpu_time_seconds, 6) if self.cpu_time_seconds is not None else None,
            "wall_time_seconds": round(self.wall_time_seconds, 6) if self.wall_time_seconds is not None else None,
            "peak_memory_mb": round(self.peak_memory_mb, 2) if self.peak_memory_mb is not None else None,
            "gpu_time_seconds": round(self.gpu_time_seconds, 6) if self.gpu_time_seconds is not None else None,
            "gpu_memory_mb": round(self.gpu_memory_mb, 2) if self.gpu_memory_mb is not None else None,
            "measurement_method": self.measurement_method,
            "measurement_environment": self.measurement_environment,
            "hardware_identifier": self.hardware_identifier,
            "software_environment": self.software_environment,
        }


@dataclass
class ExperimentFailure:
    """Structured representation of an experiment failure."""
    failure_id: str
    experiment_id: str
    category: FailureCategory
    stage: str
    message: str
    exception_type: str
    recoverable: bool = False
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "failure_id": self.failure_id,
            "experiment_id": self.experiment_id,
            "category": self.category.value,
            "stage": self.stage,
            "message": self.message,
            "exception_type": self.exception_type,
            "recoverable": self.recoverable,
            "timestamp": self.timestamp,
        }


@dataclass
class ExperimentEvidence:
    """Traceable empirical evidence unit with provenance."""
    evidence_id: str
    experiment_id: str
    claim_type: str
    metric_name: str
    observed_value: Any
    source_type: EvidenceSourceType
    experiment_run_id: Optional[str] = None
    fold_id: Optional[int] = None
    method: str = "EMPIRICAL_EVALUATION"
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "experiment_id": self.experiment_id,
            "claim_type": self.claim_type,
            "metric_name": self.metric_name,
            "observed_value": self.observed_value,
            "source_type": self.source_type.value,
            "experiment_run_id": self.experiment_run_id,
            "fold_id": self.fold_id,
            "method": self.method,
            "created_at": self.created_at,
        }


@dataclass
class ExperimentEligibilityRecord:
    """Pre-experiment validation record checking compatibility and suitability."""
    eligibility_id: str
    algorithm_id: str
    compatibility_status: str
    suitability_status: str
    eligibility_status: ExperimentEligibilityStatus
    blocking_reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    evidence_ids: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "eligibility_id": self.eligibility_id,
            "algorithm_id": self.algorithm_id,
            "compatibility_status": self.compatibility_status,
            "suitability_status": self.suitability_status,
            "eligibility_status": self.eligibility_status.value,
            "blocking_reasons": self.blocking_reasons,
            "warnings": self.warnings,
            "evidence_ids": self.evidence_ids,
        }


@dataclass
class StatisticalComparisonResult:
    """Paired statistical comparison between two algorithms on the same folds."""
    comparison_id: str
    algorithm_a: str
    algorithm_b: str
    metric_name: str
    test_name: StatisticalTestMethod
    null_hypothesis: str
    alternative: str
    statistic: float
    p_value: float
    effect_estimate: float
    ci_lower: float
    ci_upper: float
    is_statistically_significant: bool
    assumptions_met: bool = True
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "comparison_id": self.comparison_id,
            "algorithm_a": self.algorithm_a,
            "algorithm_b": self.algorithm_b,
            "metric_name": self.metric_name,
            "test_name": self.test_name.value,
            "null_hypothesis": self.null_hypothesis,
            "alternative": self.alternative,
            "statistic": round(self.statistic, 6),
            "p_value": round(self.p_value, 6),
            "effect_estimate": round(self.effect_estimate, 6),
            "ci_lower": round(self.ci_lower, 6),
            "ci_upper": round(self.ci_upper, 6),
            "is_statistically_significant": self.is_statistically_significant,
            "assumptions_met": self.assumptions_met,
            "warnings": self.warnings,
        }


@dataclass
class AlgorithmExperimentRecord:
    """Canonical artifact representing a completed or evaluated algorithm experiment."""
    experiment_id: str
    problem_id: str
    dataset_id: str
    bundle_id: Optional[str]
    algorithm_id: str
    algorithm_version: str
    implementation_id: str
    phase_26_analysis_id: Optional[str]
    phase_27_decision_id: Optional[str]
    experiment_protocol_id: str

    task_type: TaskType
    paradigm: str = "SUPERVISED"
    modality: str = "TABULAR"

    split_strategy: SplitStrategy = SplitStrategy.K_FOLD
    validation_strategy: str = "5_FOLD_CV"
    preprocessing_protocol: Dict[str, Any] = field(default_factory=dict)
    random_seed: int = 42
    fold_count: int = 5
    repeat_count: int = 1

    metric_definitions: List[Dict[str, Any]] = field(default_factory=list)
    metric_results: Dict[str, Dict[str, float]] = field(default_factory=dict)
    fold_results: List[Dict[str, Any]] = field(default_factory=list)
    run_results: List[Dict[str, Any]] = field(default_factory=list)

    computational_measurements: Dict[str, Any] = field(default_factory=dict)
    resource_measurements: Optional[Dict[str, Any]] = None

    uncertainty_results: List[Dict[str, Any]] = field(default_factory=list)

    failure_events: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)

    evidence_ids: List[str] = field(default_factory=list)
    provenance_ids: List[str] = field(default_factory=list)

    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    completed_at: Optional[str] = None

    experiment_status: ExperimentStatus = ExperimentStatus.PLANNED
    snapshot_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "problem_id": self.problem_id,
            "dataset_id": self.dataset_id,
            "bundle_id": self.bundle_id,
            "algorithm_id": self.algorithm_id,
            "algorithm_version": self.algorithm_version,
            "implementation_id": self.implementation_id,
            "phase_26_analysis_id": self.phase_26_analysis_id,
            "phase_27_decision_id": self.phase_27_decision_id,
            "experiment_protocol_id": self.experiment_protocol_id,
            "task_type": self.task_type.value,
            "paradigm": self.paradigm,
            "modality": self.modality,
            "split_strategy": self.split_strategy.value,
            "validation_strategy": self.validation_strategy,
            "preprocessing_protocol": self.preprocessing_protocol,
            "random_seed": self.random_seed,
            "fold_count": self.fold_count,
            "repeat_count": self.repeat_count,
            "metric_definitions": self.metric_definitions,
            "metric_results": self.metric_results,
            "fold_results": self.fold_results,
            "run_results": self.run_results,
            "computational_measurements": self.computational_measurements,
            "resource_measurements": self.resource_measurements,
            "uncertainty_results": self.uncertainty_results,
            "failure_events": self.failure_events,
            "warnings": self.warnings,
            "limitations": self.limitations,
            "evidence_ids": self.evidence_ids,
            "provenance_ids": self.provenance_ids,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "experiment_status": self.experiment_status.value,
            "snapshot_id": self.snapshot_id,
        }


@dataclass
class ExperimentSnapshot:
    """Immutable, reproducible snapshot of an experiment."""
    snapshot_id: str
    experiment_id: str
    dataset_version: str
    dataset_hash: str
    algorithm_version: str
    implementation_version: str
    protocol_version: str
    protocol_hash: str
    software_environment: Dict[str, str]
    random_seed: int
    dependency_versions: Dict[str, str]
    feature_schema_hash: str
    preprocessing_config_hash: str
    experiment_config_hash: str
    snapshot_sha256: str
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "experiment_id": self.experiment_id,
            "dataset_version": self.dataset_version,
            "dataset_hash": self.dataset_hash,
            "algorithm_version": self.algorithm_version,
            "implementation_version": self.implementation_version,
            "protocol_version": self.protocol_version,
            "protocol_hash": self.protocol_hash,
            "software_environment": self.software_environment,
            "random_seed": self.random_seed,
            "dependency_versions": self.dependency_versions,
            "feature_schema_hash": self.feature_schema_hash,
            "preprocessing_config_hash": self.preprocessing_config_hash,
            "experiment_config_hash": self.experiment_config_hash,
            "snapshot_sha256": self.snapshot_sha256,
            "created_at": self.created_at,
        }
