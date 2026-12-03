"""
Phase 36: Model Risk Registry Aggregate.

Core aggregate managing all risk facets for a specific risk entity or model portfolio.
CRITICAL INVARIANTS:
- Explicit preservation of all 15 canonical records.
- Complete traceability and validation without automatic destructive actions.
"""

from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field, ConfigDict

from src.ml.model_risk.risk_enums import (
    RiskCategory,
    RiskState,
    LikelihoodLevel,
    ImpactSeverity,
    ConfidenceLevel,
    ImpactDomain,
    PartyCertainty,
    ControlState,
    RiskTreatmentOption,
    RiskAcceptanceState,
    RiskScope,
    RiskEvidenceStrength,
)
from src.ml.model_risk.risk_schemas import (
    RiskDefinitionRecord,
    RiskAssessmentRecord,
    ImpactAssessmentRecord,
    RiskEvidenceRecord,
    RiskScenarioRecord,
    AffectedPartyRecord,
    RiskControlRecord,
    RiskTreatmentRecord,
    ResidualRiskRecord,
    ResponsibleAIReviewRecord,
    RiskFindingRecord,
    RiskRegisterRecord,
    RiskSnapshotRecord,
    RiskProvenanceRecord,
    RiskConflictRecord,
)
from src.ml.model_risk.risk_definition_engine import RiskDefinitionEngine
from src.ml.model_risk.risk_assessment_engine import RiskAssessmentEngine
from src.ml.model_risk.impact_assessment_engine import ImpactAssessmentEngine
from src.ml.model_risk.risk_scenario_engine import RiskScenarioEngine
from src.ml.model_risk.affected_party_engine import AffectedPartyEngine
from src.ml.model_risk.risk_evidence_engine import RiskEvidenceEngine
from src.ml.model_risk.risk_control_engine import RiskControlEngine
from src.ml.model_risk.risk_treatment_engine import RiskTreatmentEngine
from src.ml.model_risk.residual_risk_engine import ResidualRiskEngine
from src.ml.model_risk.risk_finding_engine import RiskFindingEngine
from src.ml.model_risk.risk_conflict_engine import RiskConflictEngine
from src.ml.model_risk.risk_review_engine import RiskReviewEngine
from src.ml.model_risk.risk_lineage import RiskLineageEngine
from src.ml.model_risk.risk_snapshot import RiskSnapshotEngine
from src.ml.model_risk.risk_policy import FormalRiskPolicy


class RiskRegistry(BaseModel):
    """
    In-memory and persisted container for a complete risk lifecycle.
    """
    model_config = ConfigDict(extra="forbid")

    definition: RiskDefinitionRecord
    assessment: Optional[RiskAssessmentRecord] = None
    impact: Optional[ImpactAssessmentRecord] = None
    scenarios: List[RiskScenarioRecord] = Field(default_factory=list)
    affected_parties: List[AffectedPartyRecord] = Field(default_factory=list)
    evidence: List[RiskEvidenceRecord] = Field(default_factory=list)
    controls: List[RiskControlRecord] = Field(default_factory=list)
    treatments: List[RiskTreatmentRecord] = Field(default_factory=list)
    residual_risk: Optional[ResidualRiskRecord] = None
    reviews: List[ResponsibleAIReviewRecord] = Field(default_factory=list)
    findings: List[RiskFindingRecord] = Field(default_factory=list)
    conflicts: List[RiskConflictRecord] = Field(default_factory=list)
    provenance_records: List[RiskProvenanceRecord] = Field(default_factory=list)

    @classmethod
    def create(
        cls,
        name: str,
        category: RiskCategory = RiskCategory.UNKNOWN,
        description: str = "",
        scope: RiskScope = RiskScope.MODEL_SPECIFIC,
        model_id: Optional[str] = None,
        fleet_id: Optional[str] = None,
        status: RiskState = RiskState.IDENTIFIED,
        provenance: Optional[Dict[str, Any]] = None
    ) -> "RiskRegistry":
        """
        Initializes a new RiskRegistry with an explicit definition.
        """
        definition = RiskDefinitionEngine.define_risk(
            name=name,
            category=category,
            description=description,
            scope=scope,
            model_id=model_id,
            fleet_id=fleet_id,
            status=status,
            provenance=provenance
        )
        reg = cls(definition=definition)
        # Scan initial advisory findings
        reg.refresh_findings()
        return reg

    def add_assessment(
        self,
        likelihood: LikelihoodLevel = LikelihoodLevel.UNKNOWN,
        impact: ImpactSeverity = ImpactSeverity.UNKNOWN,
        confidence: ConfidenceLevel = ConfidenceLevel.UNKNOWN,
        evidence_ids: Optional[List[str]] = None,
        assessment_method: str = "EMPIRICAL_SYNTHESIS",
        assessor: str = "SYSTEM_RISK_ENGINE",
        unknowns: Optional[List[str]] = None,
        conflicts: Optional[List[str]] = None,
        provenance: Optional[Dict[str, Any]] = None
    ) -> RiskAssessmentRecord:
        """
        Sets or updates the risk assessment record.
        """
        # If evidence_ids not provided, use existing evidence in registry
        ev_ids = evidence_ids if evidence_ids is not None else [e.evidence_id for e in self.evidence]
        asmt = RiskAssessmentEngine.assess_risk(
            risk_id=self.definition.risk_id,
            model_id=self.definition.model_id,
            fleet_id=self.definition.fleet_id,
            assessment_scope=self.definition.scope,
            likelihood=likelihood,
            impact=impact,
            confidence=confidence,
            evidence_ids=ev_ids,
            assessment_method=assessment_method,
            assessor=assessor,
            unknowns=unknowns,
            conflicts=conflicts,
            provenance=provenance
        )
        self.assessment = asmt
        self.definition.status = RiskState.ASSESSED
        self.refresh_findings()
        return asmt

    def add_impact(
        self,
        potential_impact_description: str,
        impact_domains: Optional[List[ImpactDomain]] = None,
        severity: ImpactSeverity = ImpactSeverity.UNKNOWN,
        affected_party_ids: Optional[List[str]] = None,
        observed_harm_confirmed: bool = False,
        evidence_ids: Optional[List[str]] = None,
        uncertainties: Optional[List[str]] = None
    ) -> ImpactAssessmentRecord:
        """
        Sets or updates the impact assessment record.
        """
        ev_ids = evidence_ids if evidence_ids is not None else [e.evidence_id for e in self.evidence]
        pty_ids = affected_party_ids if affected_party_ids is not None else [p.party_id for p in self.affected_parties]
        imp = ImpactAssessmentEngine.evaluate_impact(
            risk_id=self.definition.risk_id,
            potential_impact_description=potential_impact_description,
            impact_domains=impact_domains,
            severity=severity,
            affected_party_ids=pty_ids,
            observed_harm_confirmed=observed_harm_confirmed,
            evidence_ids=ev_ids,
            uncertainties=uncertainties
        )
        self.impact = imp
        self.refresh_findings()
        return imp

    def add_scenario(
        self,
        trigger: str,
        failure_mode: str,
        consequence: str,
        misuse_mode: Optional[str] = None,
        affected_party_ids: Optional[List[str]] = None,
        likelihood: LikelihoodLevel = LikelihoodLevel.UNKNOWN,
        impact: ImpactSeverity = ImpactSeverity.UNKNOWN,
        evidence_ids: Optional[List[str]] = None,
        provenance: Optional[Dict[str, Any]] = None
    ) -> RiskScenarioRecord:
        """
        Adds a risk scenario.
        """
        scen = RiskScenarioEngine.create_scenario(
            risk_id=self.definition.risk_id,
            model_id=self.definition.model_id,
            trigger=trigger,
            failure_mode=failure_mode,
            misuse_mode=misuse_mode,
            consequence=consequence,
            affected_party_ids=affected_party_ids,
            likelihood=likelihood,
            impact=impact,
            evidence_ids=evidence_ids,
            status=RiskState.IDENTIFIED,
            provenance=provenance
        )
        self.scenarios.append(scen)
        self.refresh_findings()
        return scen

    def add_affected_party(
        self,
        party_type: str,
        description: str,
        relationship_to_model: str,
        impact_domains: Optional[List[ImpactDomain]] = None,
        evidence_ids: Optional[List[str]] = None,
        certainty: PartyCertainty = PartyCertainty.UNKNOWN,
        provenance: Optional[Dict[str, Any]] = None
    ) -> AffectedPartyRecord:
        """
        Registers an affected party.
        """
        pty = AffectedPartyEngine.register_affected_party(
            party_type=party_type,
            description=description,
            relationship_to_model=relationship_to_model,
            impact_domains=impact_domains,
            evidence_ids=evidence_ids,
            certainty=certainty,
            provenance=provenance
        )
        self.affected_parties.append(pty)
        self.refresh_findings()
        return pty

    def add_evidence(
        self,
        source: str,
        source_type: str,
        dimension: str,
        observed_content: Dict[str, Any],
        strength: RiskEvidenceStrength = RiskEvidenceStrength.UNKNOWN,
        verified: bool = False,
        notes: Optional[str] = None
    ) -> RiskEvidenceRecord:
        """
        Attaches a risk evidence record.
        """
        evi = RiskEvidenceEngine.create_evidence(
            risk_id=self.definition.risk_id,
            source=source,
            source_type=source_type,
            dimension=dimension,
            observed_content=observed_content,
            strength=strength,
            verified=verified,
            notes=notes
        )
        self.evidence.append(evi)
        self.refresh_findings()
        return evi

    def add_control(
        self,
        name: str,
        control_type: str,
        description: str,
        status: ControlState = ControlState.UNKNOWN,
        effectiveness_evaluated: bool = False,
        effectiveness_evidence_ids: Optional[List[str]] = None,
        owner: str = "UNASSIGNED"
    ) -> RiskControlRecord:
        """
        Registers a risk control.
        """
        ctrl = RiskControlEngine.register_control(
            risk_id=self.definition.risk_id,
            name=name,
            control_type=control_type,
            description=description,
            status=status,
            effectiveness_evaluated=effectiveness_evaluated,
            effectiveness_evidence_ids=effectiveness_evidence_ids,
            owner=owner
        )
        self.controls.append(ctrl)
        self.refresh_findings()
        return ctrl

    def add_treatment(
        self,
        treatment_option: RiskTreatmentOption,
        rationale: str,
        assigned_owner: str = "UNASSIGNED",
        target_date: Optional[str] = None,
        linked_control_ids: Optional[List[str]] = None,
        status: str = "PENDING"
    ) -> RiskTreatmentRecord:
        """
        Records a treatment strategy.
        """
        trt = RiskTreatmentEngine.record_treatment(
            risk_id=self.definition.risk_id,
            treatment_option=treatment_option,
            rationale=rationale,
            assigned_owner=assigned_owner,
            target_date=target_date,
            linked_control_ids=linked_control_ids,
            status=status
        )
        self.treatments.append(trt)
        self.definition.status = RiskState.TREATED
        return trt

    def evaluate_residual(
        self,
        policy: Optional[FormalRiskPolicy] = None
    ) -> ResidualRiskRecord:
        """
        Evaluates residual risk posture.
        """
        lh = self.assessment.likelihood if self.assessment else LikelihoodLevel.UNKNOWN
        imp = self.impact.severity if self.impact else (self.assessment.impact if self.assessment else ImpactSeverity.UNKNOWN)
        ev_ids = [e.evidence_id for e in self.evidence]
        res = ResidualRiskEngine.evaluate_residual_risk(
            risk_id=self.definition.risk_id,
            inherent_likelihood=lh,
            inherent_impact=imp,
            active_controls=self.controls,
            evidence_ids=ev_ids,
            policy=policy
        )
        self.residual_risk = res
        return res

    def record_review(
        self,
        reviewer: str,
        decision: RiskAcceptanceState,
        decision_reason: str,
        evidence_acknowledged: Optional[List[str]] = None,
        unknowns_acknowledged: Optional[List[str]] = None,
        conflicts_acknowledged: Optional[List[str]] = None,
        conditions: Optional[List[str]] = None,
        next_review_date: Optional[str] = None
    ) -> ResponsibleAIReviewRecord:
        """
        Records human risk review.
        """
        rev = RiskReviewEngine.record_human_review(
            risk_id=self.definition.risk_id,
            reviewer=reviewer,
            decision=decision,
            decision_reason=decision_reason,
            model_id=self.definition.model_id,
            evidence_acknowledged=evidence_acknowledged,
            unknowns_acknowledged=unknowns_acknowledged,
            conflicts_acknowledged=conflicts_acknowledged,
            conditions=conditions,
            next_review_date=next_review_date
        )
        self.reviews.append(rev)
        if decision == RiskAcceptanceState.ACCEPTED:
            self.definition.status = RiskState.ACCEPTED
        return rev

    def add_conflict(
        self,
        conflict_type: str,
        source_a: str,
        source_b: str,
        statement_a: str,
        statement_b: str,
        resolved: bool = False,
        resolution_notes: Optional[str] = None
    ) -> RiskConflictRecord:
        """
        Records a preserved risk conflict.
        """
        cnf = RiskConflictEngine.record_conflict(
            risk_id=self.definition.risk_id,
            conflict_type=conflict_type,
            source_a=source_a,
            source_b=source_b,
            statement_a=statement_a,
            statement_b=statement_b,
            resolved=resolved,
            resolution_notes=resolution_notes
        )
        self.conflicts.append(cnf)
        self.definition.status = RiskState.CONFLICTING
        return cnf

    def refresh_findings(self) -> List[RiskFindingRecord]:
        """
        Refreshes the advisory audit findings.
        """
        self.findings = RiskFindingEngine.scan_for_findings(
            risk_def=self.definition,
            assessment=self.assessment,
            impact=self.impact,
            scenarios=self.scenarios,
            controls=self.controls,
            parties=self.affected_parties,
            evidence=self.evidence
        )
        return self.findings

    def get_register_record(self) -> RiskRegisterRecord:
        """
        Returns a tabular view of the risk item.
        """
        lh = self.assessment.likelihood if self.assessment else LikelihoodLevel.UNKNOWN
        imp = self.impact.severity if self.impact else (self.assessment.impact if self.assessment else ImpactSeverity.UNKNOWN)
        conf = self.assessment.confidence if self.assessment else ConfidenceLevel.UNKNOWN
        res_lvl = self.residual_risk.residual_level if self.residual_risk else ResidualRiskLevel.UNKNOWN
        trt_opt = self.treatments[-1].treatment_option if self.treatments else RiskTreatmentOption.UNKNOWN
        owner = self.treatments[-1].assigned_owner if self.treatments else "UNASSIGNED"
        rev_date = self.reviews[-1].review_date if self.reviews else None

        return RiskRegisterRecord(
            register_id=f"REG-{self.definition.risk_id}",
            fleet_id=self.definition.fleet_id,
            model_id=self.definition.model_id,
            risk_id=self.definition.risk_id,
            scenario_id=self.scenarios[0].scenario_id if self.scenarios else None,
            likelihood=lh,
            impact=imp,
            confidence=conf,
            controls=[c.name for c in self.controls],
            treatment=trt_opt,
            residual_risk=res_lvl,
            evidence_ids=[e.evidence_id for e in self.evidence],
            owner=owner,
            review_date=rev_date,
            status=self.definition.status
        )

    def get_lineage(self) -> Dict[str, Any]:
        """
        Returns complete lineage graph trace.
        """
        return RiskLineageEngine.build_lineage_trace(
            risk_def=self.definition,
            assessment=self.assessment,
            impact=self.impact,
            scenarios=self.scenarios,
            evidence=self.evidence,
            controls=self.controls,
            treatments=self.treatments,
            residual_risk=self.residual_risk,
            reviews=self.reviews
        )

    def create_snapshot(self) -> RiskSnapshotRecord:
        """
        Creates an immutable cryptographic snapshot.
        """
        asmt_dict = self.assessment.model_dump() if self.assessment else {}
        evi_dicts = [e.model_dump() for e in self.evidence]
        ctrl_dicts = [c.model_dump() for c in self.controls]
        trt_dicts = [t.model_dump() for t in self.treatments]
        rev_dicts = [r.model_dump() for r in self.reviews]

        return RiskSnapshotEngine.create_snapshot(
            risk_id=self.definition.risk_id,
            fleet_id=self.definition.fleet_id,
            assessment_snapshot=asmt_dict,
            evidence_snapshot=evi_dicts,
            control_snapshot=ctrl_dicts,
            treatment_snapshot=trt_dicts,
            review_snapshot=rev_dicts
        )
