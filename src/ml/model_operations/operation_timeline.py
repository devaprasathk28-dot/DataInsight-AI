"""Phase 40: Operational Timeline & Append-Only Audit Log Engine."""

import hashlib
import json
from typing import Dict, Any, List, Optional
from src.ml.model_operations.operation_enums import OperationalTimelineEventType
from src.ml.model_operations.operation_schemas import OperationalTimelineRecord


class OperationalTimelineEngine:
    """Manages append-only chronological operational event logging with SHA-256 hash chains."""

    @staticmethod
    def append_event(
        plan_id: str,
        event_type: OperationalTimelineEventType,
        actor: str,
        actor_type: str = "HUMAN_OPERATOR",
        entity_id: Optional[str] = None,
        summary: str = "",
        details: Optional[Dict[str, Any]] = None,
        previous_event_hash: Optional[str] = None,
        evidence_ids: Optional[List[str]] = None,
    ) -> OperationalTimelineRecord:
        """Appends an event to the operational timeline, computing its SHA-256 hash chaining to the previous hash."""
        details_payload = details or {}
        event_body = {
            "plan_id": plan_id,
            "event_type": event_type.value,
            "actor": actor,
            "actor_type": actor_type,
            "entity_id": entity_id,
            "summary": summary,
            "details": details_payload,
            "previous_event_hash": previous_event_hash or "",
            "evidence_ids": evidence_ids or [],
        }
        serialized = json.dumps(event_body, sort_keys=True, default=str)
        event_hash = hashlib.sha256(serialized.encode("utf-8")).hexdigest()

        return OperationalTimelineRecord(
            plan_id=plan_id,
            event_type=event_type,
            actor=actor,
            actor_type=actor_type,
            entity_id=entity_id,
            summary=summary,
            details=details_payload,
            previous_event_hash=previous_event_hash,
            event_hash=event_hash,
            evidence_ids=evidence_ids or [],
        )

    @staticmethod
    def verify_timeline_integrity(timeline: List[OperationalTimelineRecord]) -> bool:
        """Verifies the immutable SHA-256 hash chain across all operational events."""
        if not timeline:
            return True
        prev_hash = None
        for event in timeline:
            if event.previous_event_hash != prev_hash:
                return False
            event_body = {
                "plan_id": event.plan_id,
                "event_type": event.event_type.value,
                "actor": event.actor,
                "actor_type": event.actor_type,
                "entity_id": event.entity_id,
                "summary": event.summary,
                "details": event.details,
                "previous_event_hash": event.previous_event_hash or "",
                "evidence_ids": event.evidence_ids,
            }
            serialized = json.dumps(event_body, sort_keys=True, default=str)
            expected_hash = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
            if event.event_hash != expected_hash:
                return False
            prev_hash = event.event_hash
        return True
