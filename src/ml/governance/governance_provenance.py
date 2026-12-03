"""Phase 35: Governance Provenance & Lineage Engine.

Maintains bidirectional provenance tracing from upstream phases (P30, P31, P32, P33, P34)
through governance requirements, controls, evidence, assessments, findings, and audit packages.
"""

from typing import Dict, List, Optional, Any
from datetime import datetime, timezone
import uuid

from src.ml.governance.governance_schemas import GovernanceProvenanceRecord


class GovernanceProvenanceEngine:
    """Manages lineage and provenance records."""

    @staticmethod
    def create_provenance_record(
        subject_id: str,
        upstream_phase: str,
        upstream_reference_id: str,
        transformation_applied: str,
        engine_version: str = "1.0.0",
        policy_version: Optional[str] = None,
    ) -> GovernanceProvenanceRecord:
        """Constructs an immutable provenance link."""
        if not subject_id or not str(subject_id).strip():
            raise ValueError("subject_id must be provided.")
        if not upstream_phase or not str(upstream_phase).strip():
            raise ValueError("upstream_phase must be provided.")
        if not upstream_reference_id or not str(upstream_reference_id).strip():
            raise ValueError("upstream_reference_id must be provided.")

        return GovernanceProvenanceRecord(
            subject_id=subject_id.strip(),
            upstream_phase=upstream_phase.strip().upper(),
            upstream_reference_id=upstream_reference_id.strip(),
            transformation_applied=transformation_applied.strip(),
            derived_at=datetime.now(timezone.utc).isoformat(),
            engine_version=engine_version,
            policy_version=policy_version,
        )

    @staticmethod
    def trace_lineage(
        subject_id: str,
        provenance_records: List[GovernanceProvenanceRecord],
    ) -> List[Dict[str, Any]]:
        """Extracts chronological lineage trace for a subject."""
        matching = [p for p in provenance_records if p.subject_id == subject_id]
        matching.sort(key=lambda p: p.derived_at)
        return [p.model_dump() for p in matching]
