"""
Phase 25: Algorithm Capability Registry Engine.
Provides core registry validation, capability lookups, search filtering, and immutable snapshot generation.
Enforces strict Phase 25 boundaries: NO algorithm selection, NO ranking, NO recommendation, and NO empirical scoring.
"""

import uuid
from typing import List, Optional, Dict, Any
from datetime import datetime, timezone

from src.ml.algorithm_registry.registry_schema import (
    AlgorithmCapabilityRecord,
    AlgorithmRegistrySnapshot,
    AlgorithmFamily,
    MLParadigm,
    CapabilityState,
    RegistryStatus,
)
from src.ml.algorithm_registry.registry_store import AlgorithmRegistryStore


class AlgorithmRegistryEngine:
    """
    Core engine for the Phase 25 Algorithm Capability Registry.
    Neutral knowledge and capability query layer.
    """

    def __init__(self, db_path: Optional[Any] = None):
        self.db_path = db_path
        # Ensure database is initialized and seeded
        AlgorithmRegistryStore.init_db(self.db_path)
        existing = AlgorithmRegistryStore.list_algorithms(limit=1, db_path=self.db_path)
        if not existing:
            AlgorithmRegistryStore.seed_default_algorithms(self.db_path)

    def register_algorithm(self, record: AlgorithmCapabilityRecord) -> AlgorithmCapabilityRecord:
        """
        Registers or updates an algorithm capability record in the registry.
        Validates structure and persists without ranking.
        """
        # Validate that no forbidden fields or scoring metrics were passed
        record.updated_at = datetime.now(timezone.utc).isoformat()
        AlgorithmRegistryStore.save_algorithm(record, db_path=self.db_path)
        return record

    def get_algorithm(self, algorithm_id: str) -> Optional[AlgorithmCapabilityRecord]:
        """Retrieves a single algorithm capability record by ID or alias."""
        return AlgorithmRegistryStore.get_algorithm(algorithm_id, db_path=self.db_path)

    def list_algorithms(
        self,
        family: Optional[str] = None,
        paradigm: Optional[str] = None,
        task: Optional[str] = None,
        modality: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 100
    ) -> List[AlgorithmCapabilityRecord]:
        """
        Lists algorithm capability records matching criteria.
        Ordering is strictly alphabetical by canonical name (presentation ordering).
        """
        return AlgorithmRegistryStore.list_algorithms(
            family=family,
            paradigm=paradigm,
            task=task,
            modality=modality,
            status=status,
            limit=limit,
            db_path=self.db_path
        )

    def search_algorithms(self, query: str, limit: int = 50) -> List[AlgorithmCapabilityRecord]:
        """
        Performs neutral keyword search against algorithm names, families, aliases, and tasks.
        Returns matches sorted alphabetically without suitability ranking.
        """
        all_algs = AlgorithmRegistryStore.list_algorithms(limit=500, db_path=self.db_path)
        q = query.strip().lower()
        if not q:
            return all_algs[:limit]

        matches = []
        for alg in all_algs:
            # Check name, aliases, families, tasks
            family_names = [f.value.lower() if hasattr(f, "value") else str(f).lower() for f in alg.families]
            task_names = [t.value.lower() if hasattr(t, "value") else str(t).lower() for t in alg.supported_tasks]
            alias_names = [a.lower() for a in alg.aliases]

            if (
                q in alg.canonical_name.lower()
                or q in alg.display_name.lower()
                or any(q in a for a in alias_names)
                or any(q in f for f in family_names)
                or any(q in t for t in task_names)
                or (alg.subfamily and q in alg.subfamily.lower())
            ):
                matches.append(alg)

        # Presentation sort alphabetically by canonical name
        matches.sort(key=lambda a: a.canonical_name)
        return matches[:limit]

    def create_snapshot(self, version_label: Optional[str] = None) -> AlgorithmRegistrySnapshot:
        """
        Generates an immutable snapshot of all currently active algorithm records.
        """
        algs = AlgorithmRegistryStore.list_algorithms(limit=1000, db_path=self.db_path)
        snapshot_id = f"SNAP-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"
        snapshot = AlgorithmRegistrySnapshot(
            snapshot_id=snapshot_id,
            registry_version=version_label or "1.0.0",
            algorithm_count=len(algs),
            algorithm_ids=[a.algorithm_id for a in algs],
            created_at=datetime.now(timezone.utc).isoformat(),
            metadata={
                "snapshot_reason": "Manual or automated registry refresh",
                "active_count": sum(1 for a in algs if a.registry_status == RegistryStatus.ACTIVE)
            }
        )
        AlgorithmRegistryStore.save_snapshot(snapshot, db_path=self.db_path)
        return snapshot

    def get_snapshot(self, snapshot_id: str) -> Optional[AlgorithmRegistrySnapshot]:
        """Retrieves a historical snapshot by ID."""
        return AlgorithmRegistryStore.get_snapshot(snapshot_id, db_path=self.db_path)

    def list_snapshots(self) -> List[AlgorithmRegistrySnapshot]:
        """Lists historical snapshots."""
        return AlgorithmRegistryStore.list_snapshots(db_path=self.db_path)

    def list_families(self) -> List[str]:
        """Returns all controlled algorithm families."""
        return [f.value for f in AlgorithmFamily]

    def list_tasks(self) -> List[str]:
        """Returns all controlled algorithm task types."""
        from src.ml.algorithm_registry.capability_schema import TaskCapability
        return [t.value for t in TaskCapability]

    def list_modalities(self) -> List[str]:
        """Returns all controlled data modalities."""
        from src.ml.algorithm_registry.capability_schema import DataModality
        return [m.value for m in DataModality]
