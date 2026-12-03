"""
Phase 20: Requirement Conflict Detector.
Detects contradictions or incompatibilities across requirements (e.g. streaming vs static snapshot,
image modality with strictly tabular features, unsupervised task with target requirement).
Never silently resolves substantive conflicts; marks them for clarification.
"""

from typing import List, Any
from src.ml.data_requirements.requirement_schema import (
    RequirementConflict, SeverityLevel, ConflictResolutionStatus
)


class ConflictDetector:
    """Detects logical and operational conflicts across generated data requirements."""

    @classmethod
    def detect_conflicts(cls, spec_obj: Any, drs_dict: dict) -> List[RequirementConflict]:
        conflicts: List[RequirementConflict] = []
        ml_paradigm = (getattr(spec_obj, "ml_paradigm", "") or "").upper()
        task_type = (getattr(spec_obj, "task_type", "") or "").upper()
        deploy_ctx = (getattr(spec_obj, "deployment_context", "") or "").upper()
        modality = drs_dict.get("modality_requirements", {}).get("primary_modality", "TABULAR")
        freshness = drs_dict.get("freshness_requirements", {}).get("snapshot_vs_stream", "STATIC_SNAPSHOT")
        target_req = drs_dict.get("target_requirements", {})

        # 1. Conflict: Real-time deployment vs Static snapshot constraint
        if deploy_ctx == "REAL_TIME" and freshness == "STATIC_SNAPSHOT":
            conflicts.append(
                RequirementConflict(
                    conflict_id="CONF-001",
                    conflicting_requirements=["deployment_context=REAL_TIME", "snapshot_vs_stream=STATIC_SNAPSHOT"],
                    explanation="Real-time operational deployment requires streaming data ingestion, but data requirement specifies a static snapshot.",
                    severity=SeverityLevel.HIGH.value,
                    resolution_status=ConflictResolutionStatus.REQUIRES_USER_CLARIFICATION.value
                )
            )

        # 2. Conflict: Unsupervised learning with active Target requirement or target concept
        has_target_in_unsupervised = (
            ml_paradigm == "UNSUPERVISED_LEARNING" and (
                target_req.get("target_required") == "REQUIRED" or
                bool(getattr(spec_obj, "target_concept", None))
            )
        )
        if has_target_in_unsupervised:
            conflicts.append(
                RequirementConflict(
                    conflict_id="CONF-002",
                    conflicting_requirements=["ml_paradigm=UNSUPERVISED_LEARNING", f"target_concept={getattr(spec_obj, 'target_concept', 'REQUIRED')}"],
                    explanation="Unsupervised tasks operate intrinsically on unlabeled structure; specifying a predictive target creates a task paradigm contradiction.",
                    severity=SeverityLevel.CRITICAL.value,
                    resolution_status=ConflictResolutionStatus.REQUIRES_USER_CLARIFICATION.value
                )
            )

        # 3. Conflict: Modality mismatch (e.g. image primary modality with 0 image features)
        features = drs_dict.get("features", [])
        if modality == "IMAGE" and features and not any(f.get("semantic_type") == "IMAGE_DATA" for f in features):
            conflicts.append(
                RequirementConflict(
                    conflict_id="CONF-003",
                    conflicting_requirements=["primary_modality=IMAGE", "features=TABULAR_ONLY"],
                    explanation="Primary modality was specified as IMAGE, but extracted feature concepts contain only tabular numeric/categorical descriptors.",
                    severity=SeverityLevel.MEDIUM.value,
                    resolution_status=ConflictResolutionStatus.REQUIRES_USER_CLARIFICATION.value
                )
            )

        return conflicts
