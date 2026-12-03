"""Phase 40: Resource Requirement Engine."""

from typing import List, Optional
from src.ml.model_operations.operation_enums import ResourceType, ResourceState
from src.ml.model_operations.operation_schemas import ResourceRequirementRecord


class ResourceRequirementEngine:
    """Tracks infrastructure, credential, access, tooling, and data requirements."""

    @staticmethod
    def record_resource_requirement(
        task_id: str,
        name: str,
        resource_type: ResourceType = ResourceType.COMPUTE,
        quantity: float = 1.0,
        unit: str = "units",
        state: ResourceState = ResourceState.AVAILABLE,
        reservation_window: Optional[str] = None,
        access_reference: Optional[str] = None,
        evidence_ids: Optional[List[str]] = None,
    ) -> ResourceRequirementRecord:
        return ResourceRequirementRecord(
            task_id=task_id,
            name=name,
            resource_type=resource_type,
            quantity=quantity,
            unit=unit,
            state=state,
            reservation_window=reservation_window,
            access_reference=access_reference,
            evidence_ids=evidence_ids or [],
        )
