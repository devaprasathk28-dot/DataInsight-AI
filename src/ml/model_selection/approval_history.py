"""
Phase 30: Approval History Tracker.

Maintains an append-only, immutable history of all approval actions and transitions.
"""

from typing import List, Dict, Any, Optional
from src.ml.model_selection.selection_schemas import ApprovalHistoryRecord


class ApprovalHistoryTracker:
    """
    Manages immutable approval records.
    """

    @staticmethod
    def append_record(
        history: List[ApprovalHistoryRecord],
        new_record: ApprovalHistoryRecord,
    ) -> List[ApprovalHistoryRecord]:
        """
        Appends a record immutably and returns the updated history list.
        """
        updated = list(history)
        updated.append(new_record)
        return updated
