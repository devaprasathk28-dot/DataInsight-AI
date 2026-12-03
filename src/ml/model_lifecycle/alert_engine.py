"""Monitoring Alert Engine.

Manages alert creation, fingerprint-based deduplication, occurrence counting,
and alert lifecycle state transitions (OPEN -> ACKNOWLEDGED -> RESOLVED).
"""

import hashlib
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from src.ml.model_lifecycle.lifecycle_enums import AlertSeverity, AlertStatus
from src.ml.model_lifecycle.lifecycle_schemas import MonitoringAlert


class MonitoringAlertEngine:
    """Generates and manages deduplicated monitoring alerts."""

    @staticmethod
    def generate_fingerprint(
        lifecycle_id: str,
        dimension: str,
        target_name: str,
        trigger_condition: str,
    ) -> str:
        """Computes deterministic fingerprint for alert deduplication."""
        raw = f"{lifecycle_id}:{dimension}:{target_name}:{trigger_condition}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @classmethod
    def create_or_update_alert(
        cls,
        existing_alerts: List[MonitoringAlert],
        lifecycle_id: str,
        dimension: str,
        target_name: str,
        trigger_condition: str,
        title: str,
        description: str,
        severity: AlertSeverity = AlertSeverity.MEDIUM,
        evidence_id: Optional[str] = None,
    ) -> MonitoringAlert:
        """Deduplicates against active alerts, incrementing count if already open."""
        fingerprint = cls.generate_fingerprint(lifecycle_id, dimension, target_name, trigger_condition)
        now = datetime.now(timezone.utc).isoformat()

        # Check for open/acknowledged alert with matching fingerprint
        for a in existing_alerts:
            if a.fingerprint == fingerprint and a.status in (AlertStatus.OPEN, AlertStatus.ACKNOWLEDGED, AlertStatus.INVESTIGATING):
                a.last_seen = now
                a.occurrence_count += 1
                return a

        new_alert = MonitoringAlert(
            fingerprint=fingerprint,
            lifecycle_id=lifecycle_id,
            title=title,
            description=description,
            severity=severity,
            status=AlertStatus.OPEN,
            dimension=dimension,
            trigger_condition=trigger_condition,
            first_seen=now,
            last_seen=now,
            occurrence_count=1,
            evidence_id=evidence_id,
        )
        existing_alerts.append(new_alert)
        return new_alert

    @staticmethod
    def update_alert_status(
        alert: MonitoringAlert,
        new_status: AlertStatus,
    ) -> MonitoringAlert:
        """Transitions alert lifecycle state."""
        alert.status = new_status
        alert.last_seen = datetime.now(timezone.utc).isoformat()
        return alert
