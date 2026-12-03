"""Model Incident Engine.

Manages post-deployment model incidents, linking triggering alerts, observations,
hypotheses, and investigation milestones.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from src.ml.model_lifecycle.lifecycle_enums import (
    IncidentSeverity,
    IncidentStatus,
    IncidentHypothesis,
    RootCauseStatus,
)
from src.ml.model_lifecycle.lifecycle_schemas import ModelIncident


class ModelIncidentEngine:
    """Manages production model incidents and resolution lifecycle."""

    @staticmethod
    def create_incident(
        lifecycle_id: str,
        deployment_id: str,
        model_version: str,
        title: str,
        severity: IncidentSeverity = IncidentSeverity.MEDIUM,
        trigger_alert_ids: Optional[List[str]] = None,
        initial_observations: Optional[List[str]] = None,
        initial_hypotheses: Optional[List[IncidentHypothesis]] = None,
    ) -> ModelIncident:
        """Opens a new production incident."""
        return ModelIncident(
            lifecycle_id=lifecycle_id,
            deployment_id=deployment_id,
            model_version=model_version,
            title=title,
            severity=severity,
            status=IncidentStatus.OPEN,
            trigger_alert_ids=trigger_alert_ids or [],
            observations=initial_observations or [],
            hypotheses=initial_hypotheses or [IncidentHypothesis.UNKNOWN],
            confirmed_findings=[],
            root_cause_status=RootCauseStatus.UNKNOWN,
        )

    @staticmethod
    def add_finding(
        incident: ModelIncident,
        finding: str,
    ) -> ModelIncident:
        """Appends an empirical finding to an active incident."""
        incident.confirmed_findings.append(finding)
        return incident

    @staticmethod
    def resolve_incident(
        incident: ModelIncident,
        root_cause_status: RootCauseStatus = RootCauseStatus.SUPPORTED,
    ) -> ModelIncident:
        """Marks an incident resolved with timestamp and final root cause status."""
        incident.status = IncidentStatus.RESOLVED
        incident.root_cause_status = root_cause_status
        incident.resolved_at = datetime.now(timezone.utc).isoformat()
        return incident
