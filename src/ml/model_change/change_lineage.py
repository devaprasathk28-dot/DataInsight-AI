"""Phase 32: Model Change Lineage.

Establishes the traceability link between production models, change requests,
and prospective experiment specifications.
"""

from typing import List, Optional
import uuid

from src.ml.model_change.change_schemas import ModelChangeLineage


class ChangeLineageEngine:
    """Maintains genealogical lineage from deployed model to future candidate experiments."""

    @staticmethod
    def create_lineage(
        source_model_version: str,
        source_deployment_id: str,
        change_request_id: str,
        trigger_ids: Optional[List[str]] = None,
        retraining_plan_id: Optional[str] = None,
        experiment_spec_id: Optional[str] = None,
        target_candidate_version: Optional[str] = None,
    ) -> ModelChangeLineage:
        """Constructs a lineage record linking change justification to future artifacts."""
        return ModelChangeLineage(
            lineage_id=str(uuid.uuid4()),
            source_model_version=source_model_version,
            source_deployment_id=source_deployment_id,
            change_request_id=change_request_id,
            trigger_ids=trigger_ids or [],
            retraining_plan_id=retraining_plan_id,
            experiment_spec_id=experiment_spec_id,
            target_candidate_version=target_candidate_version,
        )
