"""
Phase 37: Canonical CLI Command Suite for AI Incident, Harm & Safety Intelligence.

Implements exactly the 12 canonical CLI commands:
1. incident-list
2. incident-show
3. incident-create
4. incident-validate
5. incident-triage
6. incident-assess
7. incident-impact
8. incident-investigate
9. incident-causality
10. incident-findings
11. incident-review
12. incident-snapshot
"""

import json
from typing import Dict, Any, List, Optional

from src.ml.model_incident.incident_enums import (
    IncidentState,
    IncidentSeverity,
    IncidentType,
    IncidentImpactDomain,
    IncidentImpactStatus,
    HarmState,
    CausalityState,
    InvestigationStatus,
    IncidentReviewDecision,
    PartyCertainty,
)
from src.ml.model_incident.incident_service import ModelIncidentService


class IncidentCLI:
    """CLI executor for Phase 37 Canonical commands."""

    def __init__(self, service: Optional[ModelIncidentService] = None):
        self.service = service or ModelIncidentService()

    def incident_list(
        self,
        model_id: Optional[str] = None,
        fleet_id: Optional[str] = None,
        status: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """1. incident-list: Lists all incidents with optional filters."""
        st = IncidentState(status.upper()) if status else None
        incidents = self.service.list_incidents(model_id=model_id, fleet_id=fleet_id, status=st)
        return [i.model_dump() for i in incidents]

    def incident_show(self, incident_id: str) -> Dict[str, Any]:
        """2. incident-show: Retrieves a detailed incident record."""
        inc = self.service.get_incident(incident_id)
        if not inc:
            raise ValueError(f"Incident '{incident_id}' not found.")
        return inc.model_dump()

    def incident_create(
        self,
        model_id: str,
        title: str,
        description: str,
        incident_type: str = "UNKNOWN",
        severity: str = "UNKNOWN",
        fleet_id: Optional[str] = None,
        creator: str = "cli_user",
    ) -> Dict[str, Any]:
        """3. incident-create: Creates a new incident."""
        try:
            itype = IncidentType(incident_type.upper())
        except Exception:
            itype = IncidentType.UNKNOWN
        try:
            sev = IncidentSeverity(severity.upper())
        except Exception:
            sev = IncidentSeverity.UNKNOWN

        inc = self.service.create_incident(
            model_id=model_id,
            incident_type=itype,
            title=title,
            description=description,
            fleet_id=fleet_id,
            severity=sev,
            creator=creator,
        )
        return inc.model_dump()

    def incident_validate(self, incident_id: str) -> Dict[str, Any]:
        """4. incident-validate: Validates data integrity, state, and provenance."""
        return self.service.validate_incident(incident_id)

    def incident_triage(
        self,
        incident_id: str,
        new_state: str,
        actor: str = "cli_operator",
        rationale: str = "",
    ) -> Dict[str, Any]:
        """5. incident-triage: Transitions incident lifecycle state."""
        st = IncidentState(new_state.upper())
        inc = self.service.triage_incident(
            incident_id=incident_id,
            new_state=st,
            actor=actor,
            rationale=rationale,
        )
        return inc.model_dump()

    def incident_assess(self, incident_id: str) -> Dict[str, Any]:
        """6. incident-assess: Produces a holistic multi-engine incident assessment."""
        asmt = self.service.assess_incident(incident_id)
        return asmt.model_dump()

    def incident_impact(
        self,
        incident_id: str,
        domain: Optional[str] = None,
        description: Optional[str] = None,
        severity: Optional[str] = None,
    ) -> Dict[str, Any]:
        """7. incident-impact: Records or queries impact assessments."""
        if domain and description:
            dom = IncidentImpactDomain(domain.upper())
            sev = IncidentSeverity(severity.upper()) if severity else IncidentSeverity.UNKNOWN
            self.service.record_impact(
                incident_id=incident_id,
                domain=dom,
                description=description,
                severity=sev,
            )
        return self.service.get_impact(incident_id)

    def incident_investigate(
        self,
        incident_id: str,
        investigator: Optional[str] = None,
        scope: Optional[str] = None,
        questions: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """8. incident-investigate: Initiates or retrieves investigation dossiers."""
        if investigator and scope:
            inv = self.service.start_investigation(
                incident_id=incident_id,
                investigator=investigator,
                scope=scope,
                questions=questions,
            )
            return inv.model_dump()
        invs = self.service.get_investigation(incident_id)
        return {"investigations": [i.model_dump() for i in invs]}

    def incident_causality(
        self,
        incident_id: str,
        causal_claim: Optional[str] = None,
        causality_state: Optional[str] = None,
        alternative_explanations: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """9. incident-causality: Evaluates or retrieves causal assessments."""
        if causal_claim and causality_state:
            st = CausalityState(causality_state.upper())
            csl = self.service.assess_causality(
                incident_id=incident_id,
                causal_claim=causal_claim,
                causality_state=st,
                alternative_explanations=alternative_explanations,
            )
            return csl.model_dump()
        csls = self.service.get_causality(incident_id)
        return {"causal_assessments": [c.model_dump() for c in csls]}

    def incident_findings(self, incident_id: str) -> Dict[str, Any]:
        """10. incident-findings: Retrieves synthesized incident findings."""
        fnds = self.service.get_findings(incident_id)
        return {"findings": [f.model_dump() for f in fnds]}

    def incident_review(
        self,
        incident_id: str,
        reviewer: Optional[str] = None,
        decision: Optional[str] = None,
        reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        """11. incident-review: Records or retrieves human governance reviews."""
        if reviewer and decision and reason:
            dec = IncidentReviewDecision(decision.upper())
            rev = self.service.record_review(
                incident_id=incident_id,
                reviewer=reviewer,
                decision=dec,
                reason=reason,
            )
            return rev.model_dump()
        revs = self.service.get_reviews(incident_id)
        return {"reviews": [r.model_dump() for r in revs]}

    def incident_snapshot(self, incident_id: str) -> Dict[str, Any]:
        """12. incident-snapshot: Creates and retrieves immutable cryptographic snapshot."""
        snap = self.service.get_snapshot(incident_id)
        return snap.model_dump()
