"""Phase 32: Label Change Plan.

Defines candidate target definition and labeling adjustments.
Flagging target semantic modifications as breaking changes to upstream baselines.
"""

from typing import List, Optional
import uuid

from src.ml.model_change.change_schemas import LabelChangePlan


class LabelChangePlanEngine:
    """Constructs candidate label adjustment plans."""

    @staticmethod
    def create_label_plan(
        current_target_definition: str,
        proposed_target_definition: Optional[str] = None,
        reason: str = "",
        business_impact: str = "UNKNOWN",
        compatibility_impact: str = "UNKNOWN",
        validation_requirements: Optional[List[str]] = None,
    ) -> LabelChangePlan:
        """Constructs an unexecuted label modification proposal."""
        is_modified = bool(
            proposed_target_definition and
            proposed_target_definition != current_target_definition
        )
        val_reqs = validation_requirements or [
            "Assess historical metric incompatibility if target semantics modified",
            "Verify label consistency across historical validation slices",
        ]
        return LabelChangePlan(
            plan_id=str(uuid.uuid4()),
            current_target_definition=current_target_definition,
            proposed_target_definition=proposed_target_definition,
            is_target_definition_modified=is_modified,
            reason=reason,
            business_impact=business_impact,
            compatibility_impact=compatibility_impact if is_modified else "COMPATIBLE",
            validation_requirements=val_reqs,
            is_executed=False,
        )
