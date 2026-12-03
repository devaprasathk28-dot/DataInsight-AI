"""
Phase 37: Incident Service.

Provides high-level service layer for incident APIs, CLI commands,
and fleet/model intelligence integration.
"""

from typing import Dict, List, Optional, Any

from src.ml.model_incident.incident_enums import (
    IncidentState,
    IncidentSeverity,
    IncidentType,
    IncidentEvidenceType,
    IncidentEvidenceStrength,
    IncidentImpactDomain,
    IncidentImpactStatus,
    HarmState,
    CausalityState,
    RootCauseCategory,
    RootCauseHypothesisStatus,
    InvestigationStatus,
    SafetyEventState,
    NearMissState,
    SafetyCaseStatus,
    IncidentFindingCategory,
    CorrectiveActionType,
    IncidentReviewDecision,
    PartyCertainty,
    TimelineEventType,
)
from src.ml.model_incident.incident_schemas import (
    IncidentRecord,
    IncidentEvidenceRecord,
    IncidentSignalRecord,
    IncidentTimelineRecord,
    IncidentImpactRecord,
    AffectedPartyRecord,
    HarmAssessmentRecord,
    CausalAssessmentRecord,
    RootCauseHypothesisRecord,
    IncidentInvestigationRecord,
    SafetyEventRecord,
    NearMissRecord,
    SafetyCaseRecord,
    IncidentFindingRecord,
    CorrectiveActionRecommendationRecord,
    IncidentReviewRecord,
    IncidentSnapshotRecord,
    IncidentAssessmentRecord,
    IncidentConflictRecord,
)
from src.ml.model_incident.incident_service import ModelIncidentService


class IncidentService(ModelIncidentService):
    """Alias for ModelIncidentService in the top-level services directory."""
    pass


__all__ = ["IncidentService", "ModelIncidentService"]
