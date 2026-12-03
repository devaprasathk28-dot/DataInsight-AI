"""
Phase 24: Dataset Bundle & Compatibility Intelligence Package.
"""

from src.ml.dataset_bundle.bundle_schema import (
    DatasetBundleRecord,
    BundleMember,
    BundleMemberRole,
    DatasetRelationship,
    RelationshipType,
    JoinKeyEvaluation,
    JoinKeyMatchType,
    JoinCardinality,
    JoinRiskType,
    EntityAlignmentStatus,
    TemporalAlignmentStatus,
    SpatialAlignmentStatus,
    SchemaCompatibilityStatus,
    GovernanceCompatibilityStatus,
    DuplicationStatus,
    BundleEvaluationStatus,
    BundleRequirementEvaluation,
    BundleCompatibilityPlan,
    BundleCoverageMetrics,
    BundleStatus,
    BundleEvaluationRequest,
)
from src.ml.dataset_bundle.join_key_analyzer import JoinKeyAnalyzer
from src.ml.dataset_bundle.alignment_analyzer import AlignmentAnalyzer
from src.ml.dataset_bundle.governance_compatibility_analyzer import GovernanceCompatibilityAnalyzer
from src.ml.dataset_bundle.bundle_engine import DatasetBundleEngine

__all__ = [
    "DatasetBundleRecord",
    "BundleMember",
    "BundleMemberRole",
    "DatasetRelationship",
    "RelationshipType",
    "JoinKeyEvaluation",
    "JoinKeyMatchType",
    "JoinCardinality",
    "JoinRiskType",
    "EntityAlignmentStatus",
    "TemporalAlignmentStatus",
    "SpatialAlignmentStatus",
    "SchemaCompatibilityStatus",
    "GovernanceCompatibilityStatus",
    "DuplicationStatus",
    "BundleEvaluationStatus",
    "BundleRequirementEvaluation",
    "BundleCompatibilityPlan",
    "BundleCoverageMetrics",
    "BundleStatus",
    "BundleEvaluationRequest",
    "JoinKeyAnalyzer",
    "AlignmentAnalyzer",
    "GovernanceCompatibilityAnalyzer",
    "DatasetBundleEngine",
]
