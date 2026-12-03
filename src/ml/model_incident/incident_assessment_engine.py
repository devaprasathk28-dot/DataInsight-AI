"""
Phase 37: Incident Assessment Engine.

Synthesizes multi-dimensional incident intelligence (evidence, timeline, impact, harm, causality, findings, recommendations, reviews).
"""

import uuid
from typing import Dict, Any, List, Optional

from src.ml.model_incident.incident_enums import (
    IncidentState,
    IncidentSeverity,
    HarmState,
    CausalityState,
)
from src.ml.model_incident.incident_schemas import (
    IncidentAssessmentRecord,
    IncidentRecord,
    IncidentEvidenceRecord,
    IncidentTimelineRecord,
    IncidentImpactRecord,
    AffectedPartyRecord,
    HarmAssessmentRecord,
    CausalAssessmentRecord,
    RootCauseHypothesisRecord,
    IncidentFindingRecord,
    CorrectiveActionRecommendationRecord,
    IncidentReviewRecord,
    IncidentConflictRecord,
    utc_now_iso,
)


class IncidentAssessmentEngine:
    """Synthesizes comprehensive assessments from all sub-engines."""

    @staticmethod
    def synthesize_assessment(
        incident: IncidentRecord,
        evidence: Optional[List[IncidentEvidenceRecord]] = None,
        timeline: Optional[List[IncidentTimelineRecord]] = None,
        impacts: Optional[List[IncidentImpactRecord]] = None,
        affected_parties: Optional[List[AffectedPartyRecord]] = None,
        harm_assessments: Optional[List[HarmAssessmentRecord]] = None,
        causal_assessments: Optional[List[CausalAssessmentRecord]] = None,
        hypotheses: Optional[List[RootCauseHypothesisRecord]] = None,
        findings: Optional[List[IncidentFindingRecord]] = None,
        recommendations: Optional[List[CorrectiveActionRecommendationRecord]] = None,
        reviews: Optional[List[IncidentReviewRecord]] = None,
        conflicts: Optional[List[IncidentConflictRecord]] = None,
    ) -> IncidentAssessmentRecord:
        """Synthesizes an immutable holistic assessment record."""
        ev_list = evidence or []
        tm_list = timeline or []
        imp_list = impacts or []
        pty_list = affected_parties or []
        hrm_list = harm_assessments or []
        csl_list = causal_assessments or []
        hyp_list = hypotheses or []
        fnd_list = findings or []
        rec_list = recommendations or []
        rev_list = reviews or []
        cnf_list = conflicts or []

        # Determine composite harm state
        harm_st = HarmState.UNKNOWN
        if hrm_list:
            if any(h.state == HarmState.CONFIRMED for h in hrm_list):
                harm_st = HarmState.CONFIRMED
            elif any(h.state == HarmState.CORROBORATED for h in hrm_list):
                harm_st = HarmState.CORROBORATED
            elif any(h.state == HarmState.OBSERVED for h in hrm_list):
                harm_st = HarmState.OBSERVED
            elif any(h.state == HarmState.POTENTIAL for h in hrm_list):
                harm_st = HarmState.POTENTIAL
            elif all(h.state in (HarmState.NONE_OBSERVED, HarmState.NO_HARM_OBSERVED) for h in hrm_list):
                harm_st = HarmState.NONE_OBSERVED

        # Determine composite causality state
        csl_st = CausalityState.NOT_ASSESSED
        if csl_list:
            if any(c.causality_state == CausalityState.CONFIRMED for c in csl_list):
                csl_st = CausalityState.CONFIRMED
            elif any(c.causality_state == CausalityState.SUPPORTED for c in csl_list):
                csl_st = CausalityState.SUPPORTED
            elif any(c.causality_state == CausalityState.SUSPECTED for c in csl_list):
                csl_st = CausalityState.SUSPECTED
            elif any(c.causality_state == CausalityState.CONFLICTING for c in csl_list):
                csl_st = CausalityState.CONFLICTING
            elif any(c.causality_state == CausalityState.REFUTED for c in csl_list):
                csl_st = CausalityState.REFUTED
            else:
                csl_st = CausalityState.UNKNOWN

        assessment_id = f"asm-{uuid.uuid4().hex[:8]}"

        return IncidentAssessmentRecord(
            assessment_id=assessment_id,
            incident_id=incident.incident_id,
            model_id=incident.model_id,
            fleet_id=incident.fleet_id,
            status=incident.status,
            severity=incident.severity,
            harm_state=harm_st,
            causality_state=csl_st,
            has_conflicts=len(cnf_list) > 0,
            evidence_count=len(ev_list),
            signals_count=len(incident.signal_ids),
            impact_count=len(imp_list),
            findings_count=len(fnd_list),
            recommendations_count=len(rec_list),
            evidence=ev_list,
            timeline=tm_list,
            impacts=imp_list,
            affected_parties=pty_list,
            harm_assessments=hrm_list,
            causal_assessments=csl_list,
            hypotheses=hyp_list,
            findings=fnd_list,
            recommendations=rec_list,
            reviews=rev_list,
            conflicts=cnf_list,
            assessed_at=utc_now_iso(),
            provenance=incident.provenance,
        )
