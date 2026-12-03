"""
Phase 38: Recovery Dependency & SPOF Engine.

CRITICAL INVARIANTS:
- Shared dependency != Shared recovery capability.
- Redundant components != Independent components.
- Alternative provider != Proven substitute.
"""

import uuid
from typing import Dict, Any, List, Optional

from src.ml.model_resilience.resilience_enums import (
    RecoveryDependencyType,
    DependencyRelationState,
)
from src.ml.model_resilience.resilience_schemas import RecoveryDependencyRecord


class RecoveryDependencyEngine:
    """Evaluates critical recovery-time dependencies, SPOFs, and substitution viability."""

    def __init__(self):
        self._dependencies: Dict[str, RecoveryDependencyRecord] = {}

    def register_dependency(
        self,
        resilience_id: str,
        name: str,
        dependency_type: RecoveryDependencyType = RecoveryDependencyType.UNKNOWN,
        relation_state: DependencyRelationState = DependencyRelationState.POSSIBLE,
        is_single_point_of_failure: bool = False,
        redundancy_available: bool = False,
        redundancy_independent: bool = False,
        substitute_provider: Optional[str] = None,
        substitute_proven: bool = False,
        evidence_ids: Optional[List[str]] = None,
        notes: str = "",
    ) -> RecoveryDependencyRecord:
        did = f"DEP-REC-{uuid.uuid4().hex[:10]}"
        record = RecoveryDependencyRecord(
            dependency_id=did,
            resilience_id=resilience_id,
            name=name,
            dependency_type=dependency_type,
            relation_state=relation_state,
            is_single_point_of_failure=is_single_point_of_failure,
            redundancy_available=redundancy_available,
            redundancy_independent=redundancy_independent,
            substitute_provider=substitute_provider,
            substitute_proven=substitute_proven,
            evidence_ids=evidence_ids or [],
            notes=notes,
        )
        self._dependencies[did] = record
        return record

    def get_dependency(self, dependency_id: str) -> Optional[RecoveryDependencyRecord]:
        return self._dependencies.get(dependency_id)

    def list_dependencies(self, resilience_id: Optional[str] = None) -> List[RecoveryDependencyRecord]:
        if resilience_id:
            return [d for d in self._dependencies.values() if d.resilience_id == resilience_id]
        return list(self._dependencies.values())
