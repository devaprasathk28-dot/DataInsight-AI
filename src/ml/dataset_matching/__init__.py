"""
Phase 23 — Problem–Dataset Matching Intelligence Engine
"""

from src.ml.dataset_matching.matching_schema import (
    MatchStatus,
    EvaluationStatus,
    RequirementCategory,
    FeatureMatchType,
    SemanticMatchMethod,
    TargetMatchType,
    RequirementEvaluation,
    FeatureEvaluationItem,
    CoverageMetrics,
    DatasetMatchRecord,
    DatasetMatchRequest,
    BatchMatchRequest,
)
from src.ml.dataset_matching.matching_engine import DatasetMatchingEngine
from src.ml.dataset_matching.feature_matcher import FeatureMatcher
from src.ml.dataset_matching.target_matcher import TargetMatcher
from src.ml.dataset_matching.modality_temporal_matcher import ModalityTemporalMatcher
from src.ml.dataset_matching.governance_matcher import GovernanceMatcher

__all__ = [
    "MatchStatus",
    "EvaluationStatus",
    "RequirementCategory",
    "FeatureMatchType",
    "SemanticMatchMethod",
    "TargetMatchType",
    "RequirementEvaluation",
    "FeatureEvaluationItem",
    "CoverageMetrics",
    "DatasetMatchRecord",
    "DatasetMatchRequest",
    "BatchMatchRequest",
    "DatasetMatchingEngine",
    "FeatureMatcher",
    "TargetMatcher",
    "ModalityTemporalMatcher",
    "GovernanceMatcher",
]
