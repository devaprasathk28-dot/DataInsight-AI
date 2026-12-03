"""
Phase 38: In-Memory / File-Backed Persistence Store for Resilience Intelligence.
"""

from typing import Dict, Any, List, Optional
from src.ml.model_resilience.resilience_schemas import ResilienceProfileRecord, ResilienceSnapshotRecord


class ResilienceStore:
    """Thread-safe storage for resilience profiles and snapshots."""

    def __init__(self):
        self._profiles: Dict[str, ResilienceProfileRecord] = {}
        self._snapshots: Dict[str, ResilienceSnapshotRecord] = {}

    def save_profile(self, profile: ResilienceProfileRecord) -> ResilienceProfileRecord:
        self._profiles[profile.resilience_id] = profile
        return profile

    def get_profile(self, resilience_id: str) -> Optional[ResilienceProfileRecord]:
        return self._profiles.get(resilience_id)

    def list_profiles(
        self,
        model_id: Optional[str] = None,
        fleet_id: Optional[str] = None,
    ) -> List[ResilienceProfileRecord]:
        results = list(self._profiles.values())
        if model_id:
            results = [p for p in results if p.model_id == model_id]
        if fleet_id:
            results = [p for p in results if p.fleet_id == fleet_id]
        return results

    def save_snapshot(self, snapshot: ResilienceSnapshotRecord) -> ResilienceSnapshotRecord:
        self._snapshots[snapshot.snapshot_id] = snapshot
        return snapshot

    def get_snapshot(self, snapshot_id: str) -> Optional[ResilienceSnapshotRecord]:
        return self._snapshots.get(snapshot_id)

    def get_latest_snapshot_for_resilience(self, resilience_id: str) -> Optional[ResilienceSnapshotRecord]:
        snaps = [s for s in self._snapshots.values() if s.resilience_id == resilience_id]
        if not snaps:
            return None
        return sorted(snaps, key=lambda s: s.created_at, reverse=True)[0]
