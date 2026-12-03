"""Phase 39: Crisis Registry for Lifecycle State & Querying."""

from typing import List, Optional
from src.ml.model_crisis.crisis_enums import CrisisState, CrisisType
from src.ml.model_crisis.crisis_schemas import CrisisRecord
from src.ml.model_crisis.crisis_store import CrisisStore, global_crisis_store


class CrisisRegistry:
    """Manages registration, indexing, and lookup of Crisis Intelligence records."""

    def __init__(self, store: Optional[CrisisStore] = None):
        self.store = store or global_crisis_store

    def register_crisis(
        self,
        crisis_id: str,
        title: str,
        crisis_type: CrisisType,
        description: str,
        state: CrisisState = CrisisState.SIGNAL,
        fleet_id: Optional[str] = None,
        model_id: Optional[str] = None,
        dataset_version_id: Optional[str] = None,
    ) -> CrisisRecord:
        """Registers a new crisis intelligence record."""
        rec = CrisisRecord(
            crisis_id=crisis_id,
            title=title,
            crisis_type=crisis_type,
            state=state,
            description=description,
            fleet_id=fleet_id,
            model_id=model_id,
            dataset_version_id=dataset_version_id,
        )
        self.store.save_crisis(rec)
        return rec

    def get_crisis(self, crisis_id: str) -> Optional[CrisisRecord]:
        return self.store.get_crisis(crisis_id)

    def list_crises(self) -> List[CrisisRecord]:
        return self.store.list_crises()
