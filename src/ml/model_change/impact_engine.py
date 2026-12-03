"""Phase 32: Change Impact Engine.

Analyzes affected downstream and upstream components, models, metrics, and deployments.
"""

from typing import Any, Dict, List, Optional
import uuid

from src.ml.model_change.change_schemas import ChangeImpactEvaluation


class ChangeImpactEngine:
    """Evaluates systemic footprint and impacted entities of a change proposal."""

    @staticmethod
    def evaluate_impact(
        model_version: str,
        deployment_id: str,
        affected_features: Optional[List[str]] = None,
        affected_datasets: Optional[List[str]] = None,
        is_target_modified: bool = False,
    ) -> ChangeImpactEvaluation:
        """Determines all affected downstream artifacts and governance gates."""
        features = affected_features or []
        datasets = affected_datasets or []
        metrics = ["macro_f1", "brier_score", "inference_latency_p95"]
        if is_target_modified:
            metrics.append("historical_benchmark_comparisons_invalidated")

        gov_impact = (
            "CRITICAL_REQUIRES_FULL_P28_P29_P30_REQUALIFICATION"
            if is_target_modified
            else "STANDARD_P28_EXPERIMENTATION_AND_P30_REVIEW"
        )

        return ChangeImpactEvaluation(
            impact_id=str(uuid.uuid4()),
            affected_models=[model_version],
            affected_features=features,
            affected_datasets=datasets,
            affected_metrics=metrics,
            affected_deployments=[deployment_id],
            governance_impact=gov_impact,
            details={
                "target_definition_modified": is_target_modified,
                "feature_count": len(features),
                "dataset_count": len(datasets),
            },
        )
