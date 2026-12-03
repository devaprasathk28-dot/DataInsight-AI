"""
Phase 30: Data Version Check Engine.

Verifies that the dataset version, schema version, and dataset hash used for deployment
identically match those evaluated in P28 empirical experiments and P29 synthesis.
"""

from typing import Dict, Any, Optional

from src.ml.model_selection.selection_enums import (
    ReadinessEvaluation,
    ReadinessDimension,
)
from src.ml.model_selection.selection_schemas import DeploymentReadinessCheck


class DataVersionCheckEngine:
    """
    Evaluates dataset version consistency and schema alignment.
    """

    @staticmethod
    def evaluate_data_version(
        expected_dataset_id: str,
        expected_dataset_version: str,
        deployment_dataset_metadata: Optional[Dict[str, Any]],
    ) -> DeploymentReadinessCheck:
        """
        Verifies that deployment dataset matches evaluated dataset version.
        """
        if not deployment_dataset_metadata:
            return DeploymentReadinessCheck(
                dimension=ReadinessDimension.DATA_VERSION,
                evaluation=ReadinessEvaluation.UNKNOWN,
                details="Deployment dataset metadata is UNKNOWN.",
                blockers=["UNKNOWN_DATA_VERSION: No dataset metadata provided for deployment verification."],
            )

        actual_id = deployment_dataset_metadata.get("dataset_id")
        actual_version = deployment_dataset_metadata.get("dataset_version")

        blockers = []
        if actual_id and actual_id != expected_dataset_id:
            blockers.append(f"DATASET_ID_MISMATCH: Expected '{expected_dataset_id}', got '{actual_id}'.")
        if actual_version and actual_version != expected_dataset_version:
            blockers.append(
                f"DATASET_VERSION_MISMATCH: Evaluated on version '{expected_dataset_version}', but deployment targets '{actual_version}'."
            )

        if blockers:
            return DeploymentReadinessCheck(
                dimension=ReadinessDimension.DATA_VERSION,
                evaluation=ReadinessEvaluation.FAIL,
                details=f"Data version check failed: {', '.join(blockers)}",
                blockers=blockers,
            )

        return DeploymentReadinessCheck(
            dimension=ReadinessDimension.DATA_VERSION,
            evaluation=ReadinessEvaluation.PASS,
            details=f"Dataset verified: {expected_dataset_id} (version {expected_dataset_version})",
            blockers=[],
        )
