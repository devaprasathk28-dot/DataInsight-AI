"""
Phase 38: Backup & Restore Intelligence Engine.

CRITICAL INVARIANTS:
- Backup existence != Recoverability.
- Backup != Valid / restorable backup.
- Restoration procedure != Tested restore.
- Never infer recoverability solely from backup presence.
"""

import uuid
from typing import Dict, Any, List, Optional

from src.ml.model_resilience.resilience_enums import ResilienceAssessmentState
from src.ml.model_resilience.resilience_schemas import BackupRecoveryRecord


class BackupRecoveryEngine:
    """Evaluates backup existence, freshness, integrity verification, and restoration evidence."""

    def __init__(self):
        self._backups: Dict[str, BackupRecoveryRecord] = {}

    def analyze_backup(
        self,
        resilience_id: str,
        backup_scope: str,
        backup_exists: bool = False,
        backup_freshness_seconds: Optional[float] = None,
        integrity_verified: bool = False,
        restoration_tested: bool = False,
        last_tested_restore_at: Optional[str] = None,
        encryption_verified: bool = False,
        retention_verified: bool = False,
        limitations: Optional[List[str]] = None,
        evidence_ids: Optional[List[str]] = None,
    ) -> BackupRecoveryRecord:
        bid = f"BAK-REC-{uuid.uuid4().hex[:10]}"

        # Determine evidence-based state
        if not backup_exists:
            status = ResilienceAssessmentState.NOT_SUPPORTED
        elif backup_exists and integrity_verified and restoration_tested:
            status = ResilienceAssessmentState.SUPPORTED
        elif backup_exists and (integrity_verified or restoration_tested):
            status = ResilienceAssessmentState.PARTIALLY_SUPPORTED
        elif backup_exists:
            status = ResilienceAssessmentState.INSUFFICIENT_EVIDENCE
        else:
            status = ResilienceAssessmentState.UNKNOWN

        record = BackupRecoveryRecord(
            backup_id=bid,
            resilience_id=resilience_id,
            backup_scope=backup_scope,
            backup_exists=backup_exists,
            backup_freshness_seconds=backup_freshness_seconds,
            integrity_verified=integrity_verified,
            restoration_tested=restoration_tested,
            last_tested_restore_at=last_tested_restore_at,
            encryption_verified=encryption_verified,
            retention_verified=retention_verified,
            limitations=limitations or [],
            evidence_ids=evidence_ids or [],
            status=status,
        )
        self._backups[bid] = record
        return record

    def get_backup(self, backup_id: str) -> Optional[BackupRecoveryRecord]:
        return self._backups.get(backup_id)

    def list_backups(self, resilience_id: Optional[str] = None) -> List[BackupRecoveryRecord]:
        if resilience_id:
            return [b for b in self._backups.values() if b.resilience_id == resilience_id]
        return list(self._backups.values())
