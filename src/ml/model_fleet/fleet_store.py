"""Phase 34: Fleet Store.

JSON disk persistence for Model Fleet records, inventory assets, and snapshots.
"""

from typing import Dict, List, Optional
import os
import json

from src.ml.model_fleet.fleet_schemas import ModelFleetRecord


class FleetStore:
    """Handles local disk storage and indexing of Model Fleet records."""

    def __init__(self, storage_dir: Optional[str] = None):
        self.storage_dir = storage_dir or os.path.join("outputs", "model_fleets")
        os.makedirs(self.storage_dir, exist_ok=True)

    def save_fleet(self, fleet: ModelFleetRecord) -> None:
        """Saves a model fleet record to disk."""
        filepath = os.path.join(self.storage_dir, f"{fleet.fleet_id}.json")
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(fleet.model_dump_json(indent=2))

    def get_fleet(self, fleet_id: str) -> Optional[ModelFleetRecord]:
        """Retrieves a model fleet record by ID."""
        filepath = os.path.join(self.storage_dir, f"{fleet_id}.json")
        if not os.path.exists(filepath):
            return None
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            return ModelFleetRecord.model_validate(data)
        except Exception:
            return None

    def list_all(self) -> List[ModelFleetRecord]:
        """Lists all stored model fleet records."""
        fleets = []
        if not os.path.exists(self.storage_dir):
            return []
        for fname in os.listdir(self.storage_dir):
            if fname.endswith(".json"):
                fpath = os.path.join(self.storage_dir, fname)
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    fleets.append(ModelFleetRecord.model_validate(data))
                except Exception:
                    continue
        return sorted(fleets, key=lambda fl: fl.created_at, reverse=True)
