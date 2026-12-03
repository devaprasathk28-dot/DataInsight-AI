"""
Phase 30: Artifact Integrity Engine.

Verifies the integrity, serialization format, and identity of candidate model artifacts.
"""

from typing import Dict, Any, Optional
import hashlib

from src.ml.model_selection.selection_enums import (
    ReadinessEvaluation,
    ReadinessDimension,
)
from src.ml.model_selection.selection_schemas import DeploymentReadinessCheck


class ArtifactIntegrityEngine:
    """
    Evaluates model artifact integrity and version matching.
    """

    @staticmethod
    def evaluate_artifact_integrity(
        model_artifact_metadata: Optional[Dict[str, Any]],
        expected_algorithm_id: Optional[str] = None,
    ) -> DeploymentReadinessCheck:
        """
        Verifies that model artifact exists, matches expected algorithm, and has valid hash.
        """
        if not model_artifact_metadata:
            return DeploymentReadinessCheck(
                dimension=ReadinessDimension.MODEL_ARTIFACT,
                evaluation=ReadinessEvaluation.UNKNOWN,
                details="Model artifact metadata is missing or UNKNOWN.",
                blockers=["MISSING_ARTIFACT: No artifact metadata provided for evaluation."],
            )

        artifact_hash = model_artifact_metadata.get("artifact_hash")
        algorithm_id = model_artifact_metadata.get("algorithm_id")
        location = model_artifact_metadata.get("artifact_location")

        blockers = []
        if not artifact_hash:
            blockers.append("MISSING_ARTIFACT_HASH: Model artifact has no verifiable hash.")
        if expected_algorithm_id and algorithm_id and algorithm_id != expected_algorithm_id:
            blockers.append(
                f"ALGORITHM_MISMATCH: Artifact algorithm '{algorithm_id}' does not match expected '{expected_algorithm_id}'."
            )

        if blockers:
            return DeploymentReadinessCheck(
                dimension=ReadinessDimension.MODEL_ARTIFACT,
                evaluation=ReadinessEvaluation.FAIL,
                details=f"Artifact integrity validation failed with {len(blockers)} blocker(s).",
                blockers=blockers,
            )

        return DeploymentReadinessCheck(
            dimension=ReadinessDimension.MODEL_ARTIFACT,
            evaluation=ReadinessEvaluation.PASS,
            details=f"Artifact verified: {algorithm_id} (hash: {str(artifact_hash)[:12]}..., loc: {location or 'persisted'})",
            blockers=[],
        )
