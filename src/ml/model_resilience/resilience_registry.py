"""
Phase 38: Resilience Registry Management Engine.
"""

import uuid
from typing import Dict, Any, List, Optional
from datetime import datetime, timezone

from src.ml.model_resilience.resilience_enums import (
    ResilienceAssessmentState,
    RecoveryReadinessState,
)
from src.ml.model_resilience.resilience_schemas import ResilienceProfileRecord
from src.ml.model_resilience.resilience_store import ResilienceStore


class ResilienceRegistry:
    """Manages the lifecycle, profile registration, and references of AI resilience profiles."""

    def __init__(self, store: Optional[ResilienceStore] = None):
        self.store = store or ResilienceStore()

    def create_profile(
        self,
        model_id: str,
        title: str,
        description: str = "",
        fleet_id: Optional[str] = None,
        readiness_state: RecoveryReadinessState = RecoveryReadinessState.UNKNOWN,
        overall_resilience_state: ResilienceAssessmentState = ResilienceAssessmentState.UNKNOWN,
    ) -> ResilienceProfileRecord:
        rid = f"RES-{uuid.uuid4().hex[:10]}"
        now = datetime.now(timezone.utc).isoformat()
        profile = ResilienceProfileRecord(
            resilience_id=rid,
            model_id=model_id,
            fleet_id=fleet_id,
            title=title,
            description=description,
            readiness_state=readiness_state,
            overall_resilience_state=overall_resilience_state,
            created_at=now,
            updated_at=now,
        )
        return self.store.save_profile(profile)

    def get_profile(self, resilience_id: str) -> Optional[ResilienceProfileRecord]:
        return self.store.get_profile(resilience_id)

    def list_profiles(
        self,
        model_id: Optional[str] = None,
        fleet_id: Optional[str] = None,
    ) -> List[ResilienceProfileRecord]:
        return self.store.list_profiles(model_id=model_id, fleet_id=fleet_id)

    def update_profile_state(
        self,
        resilience_id: str,
        readiness_state: Optional[RecoveryReadinessState] = None,
        overall_resilience_state: Optional[ResilienceAssessmentState] = None,
    ) -> ResilienceProfileRecord:
        profile = self.get_profile(resilience_id)
        if not profile:
            raise KeyError(f"Resilience profile '{resilience_id}' not found.")
        if readiness_state:
            profile.readiness_state = readiness_state
        if overall_resilience_state:
            profile.overall_resilience_state = overall_resilience_state
        profile.updated_at = datetime.now(timezone.utc).isoformat()
        return self.store.save_profile(profile)
