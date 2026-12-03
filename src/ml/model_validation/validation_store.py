"""Phase 33: Validation Persistence Store.

Stores and queries ChangeValidationRecords, ReleaseContracts, and Snapshots.
"""

import json
import os
from typing import Dict, List, Optional

from src.ml.model_validation.validation_enums import ValidationStatus
from src.ml.model_validation.validation_schemas import ChangeValidationRecord


class ValidationStore:
    """JSON-based persistent storage for Change Validation records."""

    def __init__(self, storage_dir: str = "data/validations"):
        self.storage_dir = storage_dir
        os.makedirs(self.storage_dir, exist_ok=True)

    def _file_path(self, validation_id: str) -> str:
        return os.path.join(self.storage_dir, f"{validation_id}.json")

    def save(self, record: ChangeValidationRecord) -> ChangeValidationRecord:
        """Persists a validation record."""
        path = self._file_path(record.validation_id)
        with open(path, "w", encoding="utf-8") as f:
            f.write(record.model_dump_json(indent=2))
        return record

    def get(self, validation_id: str) -> Optional[ChangeValidationRecord]:
        """Retrieves a validation record by ID."""
        path = self._file_path(validation_id)
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return ChangeValidationRecord.model_validate(data)

    def list_all(
        self,
        status: Optional[str] = None,
        change_request_id: Optional[str] = None,
    ) -> List[ChangeValidationRecord]:
        """Lists all validation records with optional filtering."""
        results: List[ChangeValidationRecord] = []
        for filename in os.listdir(self.storage_dir):
            if filename.endswith(".json"):
                path = os.path.join(self.storage_dir, filename)
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    rec = ChangeValidationRecord.model_validate(data)
                    if status and rec.status.value != status:
                        continue
                    if change_request_id and rec.change_request_id != change_request_id:
                        continue
                    results.append(rec)
                except Exception:
                    continue
        return results
