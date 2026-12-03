"""Phase 35: Governance Storage Engine.

Provides atomic, versioned, snapshot-compatible persistence for governance records
in `data/governance/`.
"""

from typing import Dict, List, Optional, Any
import os
import json
from pathlib import Path

from src.ml.governance.governance_schemas import GovernanceRegistryRecord


class GovernanceStore:
    """Handles local disk persistence of governance registries and snapshots."""

    def __init__(self, base_dir: str = "data/governance"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir = self.base_dir / "snapshots"
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.packages_dir = self.base_dir / "packages"
        self.packages_dir.mkdir(parents=True, exist_ok=True)

    def save_registry(self, registry: GovernanceRegistryRecord) -> str:
        """Atomically saves a governance registry to JSON."""
        file_path = self.base_dir / f"{registry.governance_id}.json"
        temp_path = self.base_dir / f"{registry.governance_id}.tmp"

        with open(temp_path, "w", encoding="utf-8") as f:
            f.write(registry.model_dump_json(indent=2))

        os.replace(temp_path, file_path)
        return str(file_path)

    def load_registry(self, governance_id: str) -> Optional[GovernanceRegistryRecord]:
        """Loads a governance registry by ID."""
        file_path = self.base_dir / f"{governance_id}.json"
        if not file_path.exists():
            return None

        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return GovernanceRegistryRecord.model_validate(data)

    def list_registries(self) -> List[GovernanceRegistryRecord]:
        """Lists all stored governance registries."""
        registries = []
        for p in self.base_dir.glob("gov-*.json"):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    registries.append(GovernanceRegistryRecord.model_validate(data))
            except Exception:
                continue
        return registries

    def save_snapshot(self, snapshot_id: str, snapshot_data: Dict[str, Any]) -> str:
        """Saves an immutable snapshot record."""
        file_path = self.snapshots_dir / f"{snapshot_id}.json"
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(snapshot_data, f, indent=2, default=str)
        return str(file_path)

    def load_snapshot(self, snapshot_id: str) -> Optional[Dict[str, Any]]:
        """Loads a snapshot record by ID."""
        file_path = self.snapshots_dir / f"{snapshot_id}.json"
        if not file_path.exists():
            return None
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def save_audit_package(self, package_id: str, package_data: Dict[str, Any]) -> str:
        """Saves an audit package."""
        file_path = self.packages_dir / f"{package_id}.json"
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(package_data, f, indent=2, default=str)
        return str(file_path)

    def load_audit_package(self, package_id: str) -> Optional[Dict[str, Any]]:
        """Loads an audit package by ID."""
        file_path = self.packages_dir / f"{package_id}.json"
        if not file_path.exists():
            return None
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
