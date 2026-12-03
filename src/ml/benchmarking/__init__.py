"""
Phase 16: Model Benchmarking & Selection Intelligence Package.
"""

from src.ml.benchmarking.benchmark_schema import (
    BenchmarkStatus, RecommendationStatus, EvidenceQuality,
    TASK_REGRESSION, TASK_BINARY, TASK_MULTICLASS, TASK_MULTILABEL,
    PRIMARY_METRICS_BY_TASK, METRIC_DIRECTIONS, MANDATORY_BENCHMARK_CAVEATS
)
from src.ml.benchmarking.model_candidate_registry import ModelCandidateRegistry
from src.ml.benchmarking.cv_engine import CVEngine
from src.ml.benchmarking.benchmark_evaluator import BenchmarkEvaluator
from src.ml.benchmarking.model_ranker import ModelRanker
from src.ml.benchmarking.pareto_analyzer import ParetoAnalyzer
from src.ml.benchmarking.benchmark_runner import BenchmarkRunner

__all__ = [
    "BenchmarkStatus",
    "RecommendationStatus",
    "EvidenceQuality",
    "TASK_REGRESSION",
    "TASK_BINARY",
    "TASK_MULTICLASS",
    "TASK_MULTILABEL",
    "PRIMARY_METRICS_BY_TASK",
    "METRIC_DIRECTIONS",
    "MANDATORY_BENCHMARK_CAVEATS",
    "ModelCandidateRegistry",
    "CVEngine",
    "BenchmarkEvaluator",
    "ModelRanker",
    "ParetoAnalyzer",
    "BenchmarkRunner"
]
