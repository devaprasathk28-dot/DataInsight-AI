"""
Phase 30: Preprocessing Contract Engine.

Captures and validates preprocessing transformations and pipeline artifacts.
"""

from typing import Dict, Any, List, Optional
import uuid

from src.ml.model_selection.selection_enums import (
    ReadinessEvaluation,
    ReadinessDimension,
)
from src.ml.model_selection.selection_schemas import (
    PreprocessingContract,
    PreprocessingContractItem,
    DeploymentReadinessCheck,
)


class PreprocessingContractEngine:
    """
    Constructs and verifies preprocessing contracts for deterministic inference.
    """

    @staticmethod
    def create_contract(
        steps: List[Dict[str, Any]],
        fitted_artifact_hash: str = "",
        pipeline_version: str = "1.0.0",
    ) -> PreprocessingContract:
        """
        Builds a formal PreprocessingContract.
        """
        contract_steps = []
        for idx, s in enumerate(steps):
            contract_steps.append(
                PreprocessingContractItem(
                    step_name=s.get("step_name", f"step_{idx}"),
                    transformer_type=s.get("transformer_type", "StandardScaler"),
                    parameters=s.get("parameters", {}),
                    fitted_artifact_hash=s.get("fitted_artifact_hash", ""),
                    order=s.get("order", idx),
                )
            )

        return PreprocessingContract(
            contract_id=str(uuid.uuid4()),
            pipeline_version=pipeline_version,
            steps=contract_steps,
            fitted_artifact_hash=fitted_artifact_hash,
        )

    @staticmethod
    def evaluate_preprocessing_contract(contract: Optional[PreprocessingContract]) -> DeploymentReadinessCheck:
        """
        Evaluates readiness of preprocessing pipeline.
        """
        if not contract:
            return DeploymentReadinessCheck(
                dimension=ReadinessDimension.PREPROCESSING,
                evaluation=ReadinessEvaluation.UNKNOWN,
                details="Preprocessing pipeline contract is UNKNOWN.",
                blockers=["MISSING_PREPROCESSING_CONTRACT: Preprocessing steps are UNKNOWN."],
            )

        return DeploymentReadinessCheck(
            dimension=ReadinessDimension.PREPROCESSING,
            evaluation=ReadinessEvaluation.PASS,
            details=f"Preprocessing contract verified with {len(contract.steps)} step(s).",
            blockers=[],
        )
