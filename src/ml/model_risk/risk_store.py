"""
Phase 36: Risk Storage Engine.

Persists and retrieves RiskRegistry objects to/from JSON storage in data/risk_registries/.
"""

import os
import json
from typing import Dict, List, Optional
from pathlib import Path

from src.ml.model_risk.risk_registry import RiskRegistry


class RiskStore:
    """
    Handles JSON file storage for RiskRegistry aggregates.
    """

    DEFAULT_STORAGE_DIR = "data/risk_registries"

    def __init__(self, storage_dir: Optional[str] = None):
        self.storage_dir = Path(storage_dir or self.DEFAULT_STORAGE_DIR)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._memory_cache: Dict[str, RiskRegistry] = {}

    def save(self, registry: RiskRegistry) -> str:
        """
        Saves a RiskRegistry to disk.
        """
        risk_id = registry.definition.risk_id
        self._memory_cache[risk_id] = registry
        file_path = self.storage_dir / f"{risk_id}.json"
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(registry.model_dump_json(indent=2))
        return str(file_path)

    def get(self, risk_id: str) -> Optional[RiskRegistry]:
        """
        Loads a RiskRegistry by risk_id.
        """
        if risk_id in self._memory_cache:
            return self._memory_cache[risk_id]

        file_path = self.storage_dir / f"{risk_id}.json"
        if not file_path.exists():
            return None

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            reg = RiskRegistry.model_validate(data)
            self._memory_cache[risk_id] = reg
            return reg
        except Exception:
            return None

    def list_all(self) -> List[RiskRegistry]:
        """
        Lists all stored risk registries.
        """
        registries = []
        if not self.storage_dir.exists():
            return list(self._memory_cache.values())

        for p in self.storage_dir.glob("*.json"):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
                reg = RiskRegistry.model_validate(data)
                self._memory_cache[reg.definition.risk_id] = reg
                registries.append(reg)
            except Exception:
                continue

        # Include any in-memory only items
        for r_id, reg in self._memory_cache.items():
            if not any(r.definition.risk_id == r_id for r in registries):
                registries.append(reg)

        return registries

    def delete(self, risk_id: str) -> bool:
        """
        Deletes a risk registry from disk and cache.
        """
        self._memory_cache.pop(risk_id, None)
        file_path = self.storage_dir / f"{risk_id}.json"
        if file_path.exists():
            try:
                os.remove(file_path)
                return True
            except Exception:
                return False
        return True
