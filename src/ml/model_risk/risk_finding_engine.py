"""
Phase 36: Risk Finding Intelligence Engine.

Scans risk definitions, assessments, scenarios, and controls to generate advisory audit findings.
CRITICAL INVARIANTS:
- Risk findings are advisory review guidance only; NEVER automatic remediation actions.
- Gaps are explicitly categorized without assuming low risk.
"""

import uuid
from typing import List, Optional
from datetime import datetime, timezone

from src.ml.model_risk.risk_enums import (
    RiskFindingCategory,
    RiskFindingSeverity,
    LikelihoodLevel,
    ImpactSeverity,
    ControlState,
    PartyCertainty,
)
from src.ml.model_risk.risk_schemas import (
    RiskFindingRecord,
    RiskDefinitionRecord,
    RiskAssessmentRecord,
    ImpactAssessmentRecord,
    RiskScenarioRecord,
    RiskControlRecord,
    AffectedPartyRecord,
    RiskEvidenceRecord,
)


class RiskFindingEngine:
    """
    Scans risk artifacts and generates advisory findings.
    """

    @classmethod
    def create_finding(
        cls,
        risk_id: str,
        category: RiskFindingCategory,
        severity: RiskFindingSeverity,
        title: str,
        description: str,
        evidence_ids: Optional[List[str]] = None,
        remediation_guidance: str = ""
    ) -> RiskFindingRecord:
        """
        Creates an explicit RiskFindingRecord.
        """
        finding_id = f"FND-{uuid.uuid4().hex[:8].upper()}"
        return RiskFindingRecord(
            finding_id=finding_id,
            risk_id=risk_id,
            category=category,
            severity=severity,
            title=title,
            description=description,
            evidence_ids=evidence_ids or [],
            remediation_guidance=remediation_guidance,
            created_at=datetime.now(timezone.utc).isoformat()
        )

    @classmethod
    def scan_for_findings(
        cls,
        risk_def: RiskDefinitionRecord,
        assessment: Optional[RiskAssessmentRecord] = None,
        impact: Optional[ImpactAssessmentRecord] = None,
        scenarios: Optional[List[RiskScenarioRecord]] = None,
        controls: Optional[List[RiskControlRecord]] = None,
        parties: Optional[List[AffectedPartyRecord]] = None,
        evidence: Optional[List[RiskEvidenceRecord]] = None
    ) -> List[RiskFindingRecord]:
        """
        Synthesizes advisory findings across all risk facets.
        """
        findings: List[RiskFindingRecord] = []
        r_id = risk_def.risk_id
        scen_list = scenarios or []
        ctrl_list = controls or []
        pty_list = parties or []
        evi_list = evidence or []

        # 1. Check for High Impact Scenarios
        for s in scen_list:
            if s.impact in (ImpactSeverity.HIGH, ImpactSeverity.SEVERE):
                findings.append(cls.create_finding(
                    risk_id=r_id,
                    category=RiskFindingCategory.HIGH_IMPACT_SCENARIO,
                    severity=RiskFindingSeverity.HIGH if s.impact == ImpactSeverity.HIGH else RiskFindingSeverity.CRITICAL,
                    title=f"High-Impact Scenario Flagged: {s.trigger}",
                    description=f"Scenario '{s.scenario_id}' describes {s.impact.value} severity impact upon '{s.failure_mode}'.",
                    evidence_ids=s.evidence_ids,
                    remediation_guidance="Conduct formal human stakeholder and safety review before promotion."
                ))

        # 2. Check for Evidence Gaps
        if not evi_list:
            findings.append(cls.create_finding(
                risk_id=r_id,
                category=RiskFindingCategory.INSUFFICIENT_EVIDENCE,
                severity=RiskFindingSeverity.MEDIUM,
                title="Zero Supporting Risk Evidence",
                description="Risk definition has no attached empirical or observational evidence records.",
                remediation_guidance="Attach benchmark telemetry or audit logs to corroborate assertions."
            ))

        # 3. Check for Control Gaps
        if not ctrl_list:
            findings.append(cls.create_finding(
                risk_id=r_id,
                category=RiskFindingCategory.CONTROL_GAP,
                severity=RiskFindingSeverity.MEDIUM,
                title="No Safeguard Controls Registered",
                description="No preventative or mitigative risk controls have been registered for this risk.",
                remediation_guidance="Design and register preventative guardrails or monitoring controls."
            ))
        else:
            unevaluated_controls = [c for c in ctrl_list if not c.effectiveness_evaluated]
            if unevaluated_controls:
                findings.append(cls.create_finding(
                    risk_id=r_id,
                    category=RiskFindingCategory.CONTROL_GAP,
                    severity=RiskFindingSeverity.LOW,
                    title="Control Effectiveness Unverified",
                    description=f"{len(unevaluated_controls)} registered control(s) lack empirical effectiveness testing.",
                    remediation_guidance="Execute stress tests to verify control efficacy."
                ))

        # 4. Check for Affected Party Uncertainty
        for p in pty_list:
            if p.certainty == PartyCertainty.UNKNOWN:
                findings.append(cls.create_finding(
                    risk_id=r_id,
                    category=RiskFindingCategory.INSUFFICIENT_EVIDENCE,
                    severity=RiskFindingSeverity.LOW,
                    title=f"Affected Party Certainty Unknown: {p.party_type}",
                    description=f"Party '{p.party_id}' ({p.party_type}) has UNKNOWN certainty.",
                    remediation_guidance="Corroborate stakeholder exposure with usage telemetry."
                ))

        return findings
