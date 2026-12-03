"""
Phase 25: Algorithm Capability Registry Service Bridge.
Exposes AlgorithmRegistryService and AlgorithmRegistryStore in src/services.
"""

from src.ml.algorithm_registry.registry_service import AlgorithmRegistryService
from src.ml.algorithm_registry.registry_store import AlgorithmRegistryStore
from src.ml.algorithm_registry.registry_schema import (
    AlgorithmCapabilityRecord,
    AlgorithmFamily,
    MLParadigm,
    CapabilityState,
    RegistryStatus,
    AlgorithmRegistrySnapshot,
)

__all__ = [
    "AlgorithmRegistryService",
    "AlgorithmRegistryStore",
    "AlgorithmCapabilityRecord",
    "AlgorithmFamily",
    "MLParadigm",
    "CapabilityState",
    "RegistryStatus",
    "AlgorithmRegistrySnapshot",
]
