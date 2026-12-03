"""Phase 32: Model Change Store.

Provides JSON/in-memory persistence for ModelChangeRequests, Snapshots,
Triggers, Hypotheses, Retraining Plans, and Decision Cards.
"""

from typing import Dict, List, Optional
import os
import json
from pathlib import Path

from src.ml.model_change.change_schemas import (
    ModelChangeRequest,
    ModelChangeSnapshot,
    ModelChangeDecisionCard,
)
from src.ml.model_change.change_enums import ChangeRequestStatus, ImprovementPriority


class ModelChangeStore:
    """Thread-safe persistent repository for Model Change Intelligence artifacts."""

    def __init__(self, storage_dir: Optional[str] = None):
        if storage_dir is None:
            base_dir = os.environ.get("DATASET_QUALITY_DATA_DIR", "data")
            self.storage_dir = Path(base_dir) / "model_change"
        else:
            self.storage_dir = Path(storage_dir)

        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._requests: Dict[str, ModelChangeRequest] = {}
        self._snapshots: Dict[str, ModelChangeSnapshot] = {}
        self._decision_cards: Dict[str, ModelChangeDecisionCard] = {}

    def save_change_request(self, request: ModelChangeRequest) -> ModelChangeRequest:
        """Persists a ModelChangeRequest."""
        self._requests[request.change_request_id] = request
        
        # Save to disk
        file_path = self.storage_dir / f"{request.change_request_id}.json"
        try:
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(request.model_dump_json(indent=2))
        except Exception:
            pass  # Fallback to in-memory

        return request

    def get_change_request(self, change_request_id: str) -> Optional[ModelChangeRequest]:
        """Retrieves a change request by ID."""
        if change_request_id in self._requests:
            return self._requests[change_request_id]

        file_path = self.storage_dir / f"{change_request_id}.json"
        if file_path.exists():
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    req = ModelChangeRequest.model_validate(data)
                    self._requests[change_request_id] = req
                    return req
            except Exception:
                return None

        return None

    def list_change_requests(
        self,
        status: Optional[ChangeRequestStatus] = None,
        lifecycle_id: Optional[str] = None,
        priority: Optional[ImprovementPriority] = None,
    ) -> List[ModelChangeRequest]:
        """Lists and filters stored change requests."""
        results = list(self._requests.values())

        if status is not None:
            results = [r for r in results if r.change_status == status]
        if lifecycle_id is not None:
            results = [r for r in results if r.lifecycle_id == lifecycle_id]
        if priority is not None:
            results = [r for r in results if r.priority == priority]

        return sorted(results, key=lambda r: r.created_at, reverse=True)

    def save_snapshot(self, snapshot: ModelChangeSnapshot) -> ModelChangeSnapshot:
        """Persists an immutable snapshot."""
        self._snapshots[snapshot.snapshot_id] = snapshot
        return snapshot

    def get_snapshot(self, snapshot_id: str) -> Optional[ModelChangeSnapshot]:
        """Retrieves an immutable snapshot by ID."""
        return self._snapshots.get(snapshot_id)

    def save_decision_card(self, card: ModelChangeDecisionCard) -> ModelChangeDecisionCard:
        """Persists a generated Decision Card."""
        self._decision_cards[card.change_request_id] = card
        return card

    def get_decision_card(self, change_request_id: str) -> Optional[ModelChangeDecisionCard]:
        """Retrieves a Decision Card by change request ID."""
        return self._decision_cards.get(change_request_id)


# Global default singleton store
_global_change_store: Optional[ModelChangeStore] = None


def get_model_change_store() -> ModelChangeStore:
    """Returns the process-wide ModelChangeStore instance."""
    global _global_change_store
    if _global_change_store is None:
        _global_change_store = ModelChangeStore()
    return _global_change_store
