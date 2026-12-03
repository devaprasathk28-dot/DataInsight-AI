"""Phase 39: Immutable Crisis Timeline Engine."""

import uuid
from typing import Dict, Any, Optional
from src.ml.model_crisis.crisis_enums import TimelineEventType
from src.ml.model_crisis.crisis_schemas import CrisisTimelineRecord


class CrisisTimelineEngine:
    """Maintains an append-only, immutable chronological timeline of all crisis events."""

    @staticmethod
    def append_event(
        crisis_id: str,
        event_type: TimelineEventType,
        summary: str,
        actor: str,
        details: Optional[Dict[str, Any]] = None,
        source_record_id: Optional[str] = None,
    ) -> CrisisTimelineRecord:
        """Appends a new timeline event. Events are immutable and never updated in-place."""
        timeline_id = f"tml-cr-{uuid.uuid4().hex[:8]}"
        return CrisisTimelineRecord(
            timeline_id=timeline_id,
            crisis_id=crisis_id,
            event_type=event_type,
            summary=summary,
            actor=actor,
            details=details or {},
            source_record_id=source_record_id,
        )
