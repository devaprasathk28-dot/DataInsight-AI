"""
Phase 25: Algorithm Capability Registry Service.
High-level service interface for algorithm capabilities, evidence queries, snapshots, and search.
"""

from typing import List, Optional, Dict, Any

from src.ml.algorithm_registry.registry_schema import (
    AlgorithmCapabilityRecord,
    AlgorithmRegistrySnapshot,
)
from src.ml.algorithm_registry.registry_engine import AlgorithmRegistryEngine
from src.ml.algorithm_registry.registry_store import AlgorithmRegistryStore


class AlgorithmRegistryService:
    """Service layer exposing registry endpoints, lookup methods, and snapshot managers."""

    def __init__(self, db_path: Optional[Any] = None):
        self.db_path = db_path
        self.engine = AlgorithmRegistryEngine(db_path=self.db_path)

    def register_algorithm(self, record: AlgorithmCapabilityRecord) -> AlgorithmCapabilityRecord:
        return self.engine.register_algorithm(record)

    def get_algorithm(self, algorithm_id: str) -> Optional[AlgorithmCapabilityRecord]:
        return self.engine.get_algorithm(algorithm_id)

    def list_algorithms(
        self,
        family: Optional[str] = None,
        paradigm: Optional[str] = None,
        task: Optional[str] = None,
        modality: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 100
    ) -> List[AlgorithmCapabilityRecord]:
        return self.engine.list_algorithms(
            family=family,
            paradigm=paradigm,
            task=task,
            modality=modality,
            status=status,
            limit=limit
        )

    def search_algorithms(self, query: str, limit: int = 50) -> List[AlgorithmCapabilityRecord]:
        return self.engine.search_algorithms(query=query, limit=limit)

    def get_algorithm_capabilities(self, algorithm_id: str) -> Optional[Dict[str, Any]]:
        rec = self.get_algorithm(algorithm_id)
        if not rec:
            return None
        return {
            "algorithm_id": rec.algorithm_id,
            "canonical_name": rec.canonical_name,
            "modality_capabilities": rec.modality_capabilities.model_dump(),
            "feature_capabilities": rec.feature_capabilities.model_dump(),
            "preprocessing": rec.preprocessing.model_dump(),
            "output_characteristics": rec.output_characteristics.model_dump(),
            "multi_target_capabilities": rec.multi_target_capabilities.model_dump(),
            "imbalance_capabilities": rec.imbalance_capabilities.model_dump(),
            "interpretability": rec.interpretability.model_dump(),
            "explainability_compatibility": rec.explainability_compatibility.model_dump(),
            "computational": rec.computational.model_dump(),
            "deployment": rec.deployment.model_dump(),
            "robustness": rec.robustness.model_dump()
        }

    def get_algorithm_requirements(self, algorithm_id: str) -> Optional[Dict[str, Any]]:
        rec = self.get_algorithm(algorithm_id)
        if not rec:
            return None
        return {
            "algorithm_id": rec.algorithm_id,
            "canonical_name": rec.canonical_name,
            "requirements": [r.model_dump() for r in rec.requirements],
            "input_requirements": rec.input_requirements.model_dump(),
            "target_requirements": rec.target_requirements.model_dump(),
            "sample_dimensionality": rec.sample_dimensionality.model_dump()
        }

    def get_algorithm_constraints(self, algorithm_id: str) -> Optional[Dict[str, Any]]:
        rec = self.get_algorithm(algorithm_id)
        if not rec:
            return None
        return {
            "algorithm_id": rec.algorithm_id,
            "canonical_name": rec.canonical_name,
            "constraints": [c.model_dump() for c in rec.constraints],
            "contraindications": [ct.model_dump() for ct in rec.contraindications]
        }

    def get_algorithm_limitations(self, algorithm_id: str) -> Optional[Dict[str, Any]]:
        rec = self.get_algorithm(algorithm_id)
        if not rec:
            return None
        return {
            "algorithm_id": rec.algorithm_id,
            "canonical_name": rec.canonical_name,
            "limitations": [l.model_dump() for l in rec.limitations]
        }

    def get_algorithm_implementations(self, algorithm_id: str) -> Optional[Dict[str, Any]]:
        rec = self.get_algorithm(algorithm_id)
        if not rec:
            return None
        return {
            "algorithm_id": rec.algorithm_id,
            "canonical_name": rec.canonical_name,
            "implementations": [i.model_dump() for i in rec.implementations]
        }

    def get_algorithm_evidence(self, algorithm_id: str) -> Optional[Dict[str, Any]]:
        rec = self.get_algorithm(algorithm_id)
        if not rec:
            return None
        return {
            "algorithm_id": rec.algorithm_id,
            "canonical_name": rec.canonical_name,
            "evidence": [e.model_dump() for e in rec.evidence]
        }

    def get_algorithm_provenance(self, algorithm_id: str) -> Optional[Dict[str, Any]]:
        rec = self.get_algorithm(algorithm_id)
        if not rec:
            return None
        return {
            "algorithm_id": rec.algorithm_id,
            "canonical_name": rec.canonical_name,
            "provenance": [p.model_dump() for p in rec.provenance],
            "conflicts": [c.model_dump() for c in rec.conflicts]
        }

    def get_algorithm_versions(self, algorithm_id: str) -> Optional[Dict[str, Any]]:
        rec = self.get_algorithm(algorithm_id)
        if not rec:
            return None
        return {
            "algorithm_id": rec.algorithm_id,
            "canonical_name": rec.canonical_name,
            "record_version": rec.record_version,
            "registry_version": rec.registry_version,
            "created_at": rec.created_at,
            "updated_at": rec.updated_at
        }

    def list_families(self) -> List[str]:
        return self.engine.list_families()

    def list_tasks(self) -> List[str]:
        return self.engine.list_tasks()

    def list_modalities(self) -> List[str]:
        return self.engine.list_modalities()

    def create_snapshot(self, version_label: Optional[str] = None) -> AlgorithmRegistrySnapshot:
        return self.engine.create_snapshot(version_label=version_label)

    def get_snapshot(self, snapshot_id: str) -> Optional[AlgorithmRegistrySnapshot]:
        return self.engine.get_snapshot(snapshot_id)

    def list_snapshots(self) -> List[AlgorithmRegistrySnapshot]:
        return self.engine.list_snapshots()

    def refresh_registry(self) -> AlgorithmRegistrySnapshot:
        """Seeds or updates defaults and creates a new immutable snapshot."""
        AlgorithmRegistryStore.seed_default_algorithms(self.db_path)
        return self.create_snapshot()
