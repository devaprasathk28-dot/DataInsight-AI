"""
Phase 29: Decision Provenance Engine.

Captures immutable lineage linking upstream snapshot IDs, code version, and environment.
CRITICAL INVARIANTS:
- Provenance enables exact audit replay of decision synthesis.
- Hardware/software environment hash is deterministically calculated.
"""

from typing import Dict, Any, List, Optional
from datetime import datetime, timezone
import hashlib
import platform
import uuid

from src.ml.model_decision.decision_schemas import DecisionProvenanceLink


class ProvenanceEngine:
    """
    Generates and verifies provenance records for empirical decision analyses.
    """

    @staticmethod
    def get_environment_hash() -> str:
        env_str = f"{platform.system()}_{platform.release()}_{platform.python_version()}"
        return hashlib.sha256(env_str.encode("utf-8")).hexdigest()

    @classmethod
    def generate_provenance_link(
        cls,
        analysis_id: str,
        dataset_version: str,
        phase_25_snapshot_id: Optional[str] = None,
        phase_26_snapshot_id: Optional[str] = None,
        phase_27_snapshot_id: Optional[str] = None,
        phase_28_snapshot_ids: Optional[List[str]] = None,
        code_version: str = "1.0.0"
    ) -> DecisionProvenanceLink:
        return DecisionProvenanceLink(
            provenance_id=f"PROV-{uuid.uuid4().hex[:8].upper()}",
            analysis_id=analysis_id,
            phase_25_snapshot_id=phase_25_snapshot_id,
            phase_26_snapshot_id=phase_26_snapshot_id,
            phase_27_snapshot_id=phase_27_snapshot_id,
            phase_28_snapshot_ids=phase_28_snapshot_ids or [],
            dataset_version=dataset_version,
            code_version=code_version,
            environment_hash=cls.get_environment_hash(),
            created_at=datetime.now(timezone.utc).isoformat()
        )
