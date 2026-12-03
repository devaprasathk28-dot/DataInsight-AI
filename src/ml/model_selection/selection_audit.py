"""
Phase 30: Selection Audit Engine.

Maintains an append-only audit log for all mutations, recording before/after state hashes,
actors, timestamps, and explicit reasons.
"""

from typing import Dict, Any, List, Optional
import hashlib
import json
import uuid
from datetime import datetime, timezone

from src.ml.model_selection.selection_schemas import SelectionAuditRecord


class SelectionAuditEngine:
    """
    Appends audit log records with SHA-256 state tracking.
    """

    @staticmethod
    def create_audit_entry(
        entity_type: str,
        entity_id: str,
        action: str,
        actor: str,
        reason: str,
        before_state: Optional[Dict[str, Any]] = None,
        after_state: Optional[Dict[str, Any]] = None,
    ) -> SelectionAuditRecord:
        """
        Creates a new immutable audit record with cryptographic hash before/after state tracking.
        """
        before_hash = ""
        if before_state is not None:
            before_hash = hashlib.sha256(
                json.dumps(before_state, sort_keys=True, default=str).encode("utf-8")
            ).hexdigest()

        after_hash = ""
        if after_state is not None:
            after_hash = hashlib.sha256(
                json.dumps(after_state, sort_keys=True, default=str).encode("utf-8")
            ).hexdigest()

        return SelectionAuditRecord(
            audit_id=str(uuid.uuid4()),
            entity_type=entity_type,
            entity_id=entity_id,
            action=action,
            actor=actor or "SYSTEM",
            timestamp=datetime.now(timezone.utc).isoformat(),
            before_hash=before_hash,
            after_hash=after_hash,
            reason=reason or "State transition",
        )
