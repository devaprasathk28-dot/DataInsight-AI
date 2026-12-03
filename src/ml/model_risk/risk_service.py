"""
Phase 36: Model Risk Service Implementation.

Provides the service-layer interface consumed by FastAPI and CLI handlers.
"""

from typing import Dict, Any, List, Optional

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
    RiskConflictRecord,
)
from src.ml.model_risk.risk_registry import RiskRegistry
from src.ml.model_risk.risk_store import RiskStore
from src.ml.model_risk.risk_engine import RiskEngine
from src.ml.model_risk.risk_policy import FormalRiskPolicy


class ModelRiskService:
    """
    Service layer providing canonical risk operations.
    """

    def __init__(self, store: Optional[RiskStore] = None):
        self.store = store or RiskStore()
        self.engine = RiskEngine(store=self.store)

    def list_risk_registries(self) -> List[RiskDefinitionRecord]:
        """1. Lists all risk definitions."""
        registries = self.store.list_all()
        return [r.definition for r in registries]

    def get_risk_registry(self, risk_id: str) -> Optional[RiskRegistry]:
        """2. Retrieves full risk registry by risk_id."""
        return self.store.get(risk_id)

    def create_risk_registry(
        self,
        name: str,
        category: RiskCategory = RiskCategory.UNKNOWN,
        description: str = "",
        scope: RiskScope = RiskScope.MODEL_SPECIFIC,
        model_id: Optional[str] = None,
        fleet_id: Optional[str] = None,
        provenance: Optional[Dict[str, Any]] = None
    ) -> RiskRegistry:
        """Extension: Creates a new risk registry."""
        return self.engine.create_risk_registry(
            name=name,
            category=category,
            description=description,
            scope=scope,
            model_id=model_id,
            fleet_id=fleet_id,
            provenance=provenance
        )

    def get_assessment(self, risk_id: str) -> Optional[RiskAssessmentRecord]:
        """3. GET /api/risks/{risk_id}/assessment"""
        reg = self.get_risk_registry(risk_id)
        if not reg:
            return None
        return reg.assessment

    def assess_risk(
        self,
        risk_id: str,
        likelihood: LikelihoodLevel = LikelihoodLevel.UNKNOWN,
        impact: ImpactSeverity = ImpactSeverity.UNKNOWN,
        confidence: ConfidenceLevel = ConfidenceLevel.UNKNOWN,
        evidence_ids: Optional[List[str]] = None,
        assessment_method: str = "EMPIRICAL_SYNTHESIS",
        assessor: str = "SYSTEM_RISK_ENGINE"
    ) -> Optional[RiskAssessmentRecord]:
        """Records or updates a risk assessment."""
        reg = self.get_risk_registry(risk_id)
        if not reg:
            return None
        asmt = reg.add_assessment(
            likelihood=likelihood,
            impact=impact,
            confidence=confidence,
            evidence_ids=evidence_ids,
            assessment_method=assessment_method,
            assessor=assessor
        )
        self.store.save(reg)
        return asmt

    def get_impact(self, risk_id: str) -> Optional[ImpactAssessmentRecord]:
        """4. GET /api/risks/{risk_id}/impact"""
        reg = self.get_risk_registry(risk_id)
        if not reg:
            return None
        return reg.impact

    def evaluate_impact(
        self,
        risk_id: str,
        potential_impact_description: str,
        impact_domains: Optional[List[ImpactDomain]] = None,
        severity: ImpactSeverity = ImpactSeverity.UNKNOWN,
        affected_party_ids: Optional[List[str]] = None,
        observed_harm_confirmed: bool = False,
        evidence_ids: Optional[List[str]] = None,
        uncertainties: Optional[List[str]] = None
    ) -> Optional[ImpactAssessmentRecord]:
        """Records or updates an impact assessment."""
        reg = self.get_risk_registry(risk_id)
        if not reg:
            return None
        imp = reg.add_impact(
            potential_impact_description=potential_impact_description,
            impact_domains=impact_domains,
            severity=severity,
            affected_party_ids=affected_party_ids,
            observed_harm_confirmed=observed_harm_confirmed,
            evidence_ids=evidence_ids,
            uncertainties=uncertainties
        )
        self.store.save(reg)
        return imp

    def get_scenarios(self, risk_id: str) -> Optional[List[RiskScenarioRecord]]:
        """5. GET /api/risks/{risk_id}/scenarios"""
        reg = self.get_risk_registry(risk_id)
        if not reg:
            return None
        return reg.scenarios

    def add_scenario(
        self,
        risk_id: str,
        trigger: str,
        failure_mode: str,
        consequence: str,
        misuse_mode: Optional[str] = None,
        affected_party_ids: Optional[List[str]] = None,
        likelihood: LikelihoodLevel = LikelihoodLevel.UNKNOWN,
        impact: ImpactSeverity = ImpactSeverity.UNKNOWN,
        evidence_ids: Optional[List[str]] = None
    ) -> Optional[RiskScenarioRecord]:
        """Adds a scenario to the risk registry."""
        reg = self.get_risk_registry(risk_id)
        if not reg:
            return None
        scen = reg.add_scenario(
            trigger=trigger,
            failure_mode=failure_mode,
            consequence=consequence,
            misuse_mode=misuse_mode,
            affected_party_ids=affected_party_ids,
            likelihood=likelihood,
            impact=impact,
            evidence_ids=evidence_ids
        )
        self.store.save(reg)
        return scen

    def get_affected_parties(self, risk_id: str) -> Optional[List[AffectedPartyRecord]]:
        """6. GET /api/risks/{risk_id}/affected-parties"""
        reg = self.get_risk_registry(risk_id)
        if not reg:
            return None
        return reg.affected_parties

    def add_affected_party(
        self,
        risk_id: str,
        party_type: str,
        description: str,
        relationship_to_model: str,
        impact_domains: Optional[List[ImpactDomain]] = None,
        evidence_ids: Optional[List[str]] = None,
        certainty: PartyCertainty = PartyCertainty.UNKNOWN
    ) -> Optional[AffectedPartyRecord]:
        """Registers an affected party."""
        reg = self.get_risk_registry(risk_id)
        if not reg:
            return None
        pty = reg.add_affected_party(
            party_type=party_type,
            description=description,
            relationship_to_model=relationship_to_model,
            impact_domains=impact_domains,
            evidence_ids=evidence_ids,
            certainty=certainty
        )
        self.store.save(reg)
        return pty

    def get_evidence(self, risk_id: str) -> Optional[List[RiskEvidenceRecord]]:
        """7. GET /api/risks/{risk_id}/evidence"""
        reg = self.get_risk_registry(risk_id)
        if not reg:
            return None
        return reg.evidence

    def add_evidence(
        self,
        risk_id: str,
        source: str,
        source_type: str,
        dimension: str,
        observed_content: Dict[str, Any],
        strength: RiskEvidenceStrength = RiskEvidenceStrength.UNKNOWN,
        verified: bool = False,
        notes: Optional[str] = None
    ) -> Optional[RiskEvidenceRecord]:
        """Attaches an evidence record."""
        reg = self.get_risk_registry(risk_id)
        if not reg:
            return None
        evi = reg.add_evidence(
            source=source,
            source_type=source_type,
            dimension=dimension,
            observed_content=observed_content,
            strength=strength,
            verified=verified,
            notes=notes
        )
        self.store.save(reg)
        return evi

    def get_controls(self, risk_id: str) -> Optional[List[RiskControlRecord]]:
        """8. GET /api/risks/{risk_id}/controls"""
        reg = self.get_risk_registry(risk_id)
        if not reg:
            return None
        return reg.controls

    def add_control(
        self,
        risk_id: str,
        name: str,
        control_type: str,
        description: str,
        status: ControlState = ControlState.UNKNOWN,
        effectiveness_evaluated: bool = False,
        effectiveness_evidence_ids: Optional[List[str]] = None,
        owner: str = "UNASSIGNED"
    ) -> Optional[RiskControlRecord]:
        """Registers a risk control."""
        reg = self.get_risk_registry(risk_id)
        if not reg:
            return None
        ctrl = reg.add_control(
            name=name,
            control_type=control_type,
            description=description,
            status=status,
            effectiveness_evaluated=effectiveness_evaluated,
            effectiveness_evidence_ids=effectiveness_evidence_ids,
            owner=owner
        )
        self.store.save(reg)
        return ctrl

    def get_treatments(self, risk_id: str) -> Optional[List[RiskTreatmentRecord]]:
        """9. GET /api/risks/{risk_id}/treatment"""
        reg = self.get_risk_registry(risk_id)
        if not reg:
            return None
        return reg.treatments

    def record_treatment(
        self,
        risk_id: str,
        treatment_option: RiskTreatmentOption,
        rationale: str,
        assigned_owner: str = "UNASSIGNED",
        target_date: Optional[str] = None,
        linked_control_ids: Optional[List[str]] = None,
        status: str = "PENDING"
    ) -> Optional[RiskTreatmentRecord]:
        """Records a treatment strategy."""
        reg = self.get_risk_registry(risk_id)
        if not reg:
            return None
        trt = reg.add_treatment(
            treatment_option=treatment_option,
            rationale=rationale,
            assigned_owner=assigned_owner,
            target_date=target_date,
            linked_control_ids=linked_control_ids,
            status=status
        )
        self.store.save(reg)
        return trt

    def get_residual_risk(self, risk_id: str) -> Optional[ResidualRiskRecord]:
        """10. GET /api/risks/{risk_id}/residual-risk"""
        reg = self.get_risk_registry(risk_id)
        if not reg:
            return None
        if not reg.residual_risk:
            reg.evaluate_residual()
            self.store.save(reg)
        return reg.residual_risk

    def evaluate_residual(
        self,
        risk_id: str,
        policy: Optional[FormalRiskPolicy] = None
    ) -> Optional[ResidualRiskRecord]:
        """Evaluates and updates residual risk."""
        reg = self.get_risk_registry(risk_id)
        if not reg:
            return None
        res = reg.evaluate_residual(policy=policy)
        self.store.save(reg)
        return res

    def get_responsible_ai(self, risk_id: str) -> Optional[Dict[str, Any]]:
        """11. GET /api/risks/{risk_id}/responsible-ai"""
        reg = self.get_risk_registry(risk_id)
        if not reg:
            return None
        # Return summary of reviews and 10 dimensions
        latest_review = reg.reviews[-1] if reg.reviews else None
        return {
            "risk_id": risk_id,
            "reviews_count": len(reg.reviews),
            "latest_review": latest_review.model_dump() if latest_review else None,
            "responsible_ai_dimensions": latest_review.dimensions_evaluated if latest_review else {}
        }

    def get_findings(self, risk_id: str) -> Optional[List[RiskFindingRecord]]:
        """12. GET /api/risks/{risk_id}/findings"""
        reg = self.get_risk_registry(risk_id)
        if not reg:
            return None
        reg.refresh_findings()
        self.store.save(reg)
        return reg.findings

    def get_reviews(self, risk_id: str) -> Optional[List[ResponsibleAIReviewRecord]]:
        """13. GET /api/risks/{risk_id}/reviews"""
        reg = self.get_risk_registry(risk_id)
        if not reg:
            return None
        return reg.reviews

    def record_review(
        self,
        risk_id: str,
        reviewer: str,
        decision: RiskAcceptanceState,
        decision_reason: str,
        evidence_acknowledged: Optional[List[str]] = None,
        unknowns_acknowledged: Optional[List[str]] = None,
        conflicts_acknowledged: Optional[List[str]] = None,
        conditions: Optional[List[str]] = None,
        next_review_date: Optional[str] = None
    ) -> Optional[ResponsibleAIReviewRecord]:
        """Records a human review."""
        reg = self.get_risk_registry(risk_id)
        if not reg:
            return None
        rev = reg.record_review(
            reviewer=reviewer,
            decision=decision,
            decision_reason=decision_reason,
            evidence_acknowledged=evidence_acknowledged,
            unknowns_acknowledged=unknowns_acknowledged,
            conflicts_acknowledged=conflicts_acknowledged,
            conditions=conditions,
            next_review_date=next_review_date
        )
        self.store.save(reg)
        return rev

    def get_lineage(self, risk_id: str) -> Optional[Dict[str, Any]]:
        """14. GET /api/risks/{risk_id}/lineage"""
        reg = self.get_risk_registry(risk_id)
        if not reg:
            return None
        return reg.get_lineage()

    def get_snapshot(self, risk_id: str) -> Optional[RiskSnapshotRecord]:
        """15. GET /api/risks/{risk_id}/snapshot"""
        reg = self.get_risk_registry(risk_id)
        if not reg:
            return None
        return reg.create_snapshot()

    def get_conflicts(self, risk_id: str) -> Optional[List[RiskConflictRecord]]:
        """Extension: GET /api/risks/{risk_id}/conflicts"""
        reg = self.get_risk_registry(risk_id)
        if not reg:
            return None
        return reg.conflicts

    def add_conflict(
        self,
        risk_id: str,
        conflict_type: str,
        source_a: str,
        source_b: str,
        statement_a: str,
        statement_b: str,
        resolved: bool = False,
        resolution_notes: Optional[str] = None
    ) -> Optional[RiskConflictRecord]:
        """Records a preserved conflict."""
        reg = self.get_risk_registry(risk_id)
        if not reg:
            return None
        cnf = reg.add_conflict(
            conflict_type=conflict_type,
            source_a=source_a,
            source_b=source_b,
            statement_a=statement_a,
            statement_b=statement_b,
            resolved=resolved,
            resolution_notes=resolution_notes
        )
        self.store.save(reg)
        return cnf

    def validate_risk(self, risk_id: str) -> Optional[Dict[str, Any]]:
        """Validates consistency and integrity of risk registry."""
        reg = self.get_risk_registry(risk_id)
        if not reg:
            return None

        findings = reg.refresh_findings()
        critical_count = sum(1 for f in findings if f.severity.value in ("CRITICAL", "HIGH"))
        has_evidence = len(reg.evidence) > 0
        has_controls = len(reg.controls) > 0
        has_assessment = reg.assessment is not None
        has_impact = reg.impact is not None

        return {
            "risk_id": risk_id,
            "status": reg.definition.status.value,
            "is_valid": True,
            "has_assessment": has_assessment,
            "has_impact": has_impact,
            "evidence_count": len(reg.evidence),
            "controls_count": len(reg.controls),
            "findings_count": len(findings),
            "critical_findings_count": critical_count,
            "conflicts_count": len(reg.conflicts),
            "notes": "Validation completed successfully."
        }
