"""
Phase 30: Feature Contract Engine.

Generates and validates feature contracts for runtime inference.
"""

from typing import Dict, Any, List, Optional
import uuid

from src.ml.model_selection.selection_enums import (
    ReadinessEvaluation,
    ReadinessDimension,
)
from src.ml.model_selection.selection_schemas import (
    FeatureContract,
    FeatureContractItem,
    DeploymentReadinessCheck,
)


class FeatureContractEngine:
    """
    Constructs and verifies feature schema contracts.
    """

    @staticmethod
    def create_contract(
        dataset_id: str,
        dataset_version: str,
        features: List[Dict[str, Any]],
        target_column: Optional[str] = None,
        target_datatype: Optional[str] = None,
    ) -> FeatureContract:
        """
        Builds a formal FeatureContract from feature specifications.
        """
        contract_items = []
        for idx, f in enumerate(features):
            contract_items.append(
                FeatureContractItem(
                    feature_name=f.get("name") or f.get("feature_name", f"feature_{idx}"),
                    datatype=f.get("datatype", "float"),
                    required=f.get("required", True),
                    nullable=f.get("nullable", False),
                    encoding=f.get("encoding", "RAW"),
                    ordering=f.get("ordering", idx),
                    units=f.get("units"),
                    allowed_range=f.get("allowed_range"),
                    source=f.get("source", "DATASET_SCHEMA"),
                    version="1.0.0",
                )
            )

        return FeatureContract(
            contract_id=str(uuid.uuid4()),
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            features=contract_items,
            target_column=target_column,
            target_datatype=target_datatype,
        )

    @staticmethod
    def evaluate_feature_contract(contract: Optional[FeatureContract]) -> DeploymentReadinessCheck:
        """
        Evaluates readiness based on feature contract presence and completeness.
        """
        if not contract or not contract.features:
            return DeploymentReadinessCheck(
                dimension=ReadinessDimension.FEATURE_SCHEMA,
                evaluation=ReadinessEvaluation.UNKNOWN,
                details="No feature contract specified.",
                blockers=["MISSING_FEATURE_CONTRACT: Feature schema is UNKNOWN."],
            )

        return DeploymentReadinessCheck(
            dimension=ReadinessDimension.FEATURE_SCHEMA,
            evaluation=ReadinessEvaluation.PASS,
            details=f"Feature contract verified with {len(contract.features)} defined feature(s).",
            blockers=[],
        )
