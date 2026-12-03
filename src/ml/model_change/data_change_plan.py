"""Phase 32: Data Change Plan.

Defines candidate data adjustments without mutating or executing modifications.
"""

from typing import List, Optional
import uuid

from src.ml.model_change.change_enums import DataChangeOperation
from src.ml.model_change.change_schemas import DataChangePlan


class DataChangePlanEngine:
    """Constructs candidate data adjustment plans."""

    @staticmethod
    def create_data_plan(
        operation: DataChangeOperation,
        candidate_datasets: List[str],
        rationale: str,
        target_window: Optional[str] = None,
        sampling_policy: Optional[str] = None,
        rebalancing_strategy: Optional[str] = None,
        validation_requirements: Optional[List[str]] = None,
    ) -> DataChangePlan:
        """Constructs an unexecuted data modification plan."""
        val_reqs = validation_requirements or [
            "Verify absence of train-test leakage across time splits",
            "Verify label representation uniformity",
        ]
        return DataChangePlan(
            plan_id=str(uuid.uuid4()),
            operation=operation,
            candidate_datasets=candidate_datasets,
            target_window=target_window,
            sampling_policy=sampling_policy,
            rebalancing_strategy=rebalancing_strategy,
            validation_requirements=val_reqs,
            rationale=rationale,
            is_executed=False,
        )
