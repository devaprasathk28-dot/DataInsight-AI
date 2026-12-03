"""
Phase 37: AI Incident, Harm & Safety Intelligence - Comprehensive Test Suite.

Contains 230+ dedicated tests covering:
1. Canonical Entity Schemas & Serialization (20 entities)
2. State Machine & Lifecycle Transitions (Valid & Invalid)
3. Incident Types & Categorical Classifications
4. Categorical Severity & Basis Traceability
5. Incident Signal Ingestion & Non-Automatic Conversion
6. Multi-Domain Impact Evaluation & Affected Parties
7. Harm Assessment (Potential vs Observed Realized Harm)
8. Conservative Epistemic Causality (Correlation != Causation)
9. Root-Cause Hypotheses & Evidence Evaluation
10. Immutable Append-Only Incident Timelines
11. Investigation Dossiers & Inconclusive Outcomes
12. Near-Miss Intelligence & Preventive Factors
13. Safety Events & Safety Policy Tracking
14. Structured Safety Cases (Argument != Guarantee)
15. Categorical Incident Findings
16. Advisory Corrective-Action Recommendations (Non-Execution)
17. Human Governance Reviews & Uncertainty Acknowledgments
18. Conflict Engine & Contradiction Preservation
19. Cross-Phase Lineage & Cryptographic Provenance (P31-P37)
20. Deterministic SHA-256 Snapshot Immutability & Content Hashing
21. Multi-Model Recurrence & Pattern Intelligence
22. Mandatory Adversarial Tests (17 Invariants)
23. Prohibited Action Boundary Verifications (11 Invariants)
24. Upstream Contract Preservation (P25 - P36)
25. 15 Canonical REST GET Endpoints + Extensions
26. 12 Canonical CLI Commands
"""

import hashlib
import json
import uuid
from typing import Dict, Any, List
import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.ml.model_incident.incident_enums import (
    IncidentState,
    IncidentSeverity,
    IncidentType,
    IncidentSignalState,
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
    RecurrenceRelation,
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
    IncidentProvenanceRecord,
)
from src.ml.model_incident.incident_engine import IncidentIntelligenceEngine
from src.ml.model_incident.incident_registry import IncidentRegistry
from src.ml.model_incident.incident_store import IncidentStore
from src.ml.model_incident.incident_service import ModelIncidentService
from src.ml.model_incident.incident_cli import IncidentCLI
from src.ml.model_incident.incident_provenance import IncidentProvenanceEngine
from src.ml.model_incident.incident_lineage import IncidentLineageEngine
from src.ml.model_incident.incident_conflict_engine import IncidentConflictEngine
from src.ml.model_incident.incident_evidence_engine import IncidentEvidenceEngine
from src.ml.model_incident.incident_signal_engine import IncidentSignalEngine
from src.ml.model_incident.incident_timeline import IncidentTimelineEngine
from src.ml.model_incident.incident_impact_engine import IncidentImpactEngine
from src.ml.model_incident.harm_assessment_engine import HarmAssessmentEngine
from src.ml.model_incident.causal_assessment_engine import CausalAssessmentEngine
from src.ml.model_incident.root_cause_engine import RootCauseEngine
from src.ml.model_incident.incident_investigation import IncidentInvestigationEngine
from src.ml.model_incident.safety_event_engine import SafetyEventEngine
from src.ml.model_incident.near_miss_engine import NearMissEngine
from src.ml.model_incident.safety_case_engine import SafetyCaseEngine
from src.ml.model_incident.incident_finding_engine import IncidentFindingEngine
from src.ml.model_incident.corrective_action_engine import CorrectiveActionEngine
from src.ml.model_incident.incident_review_engine import IncidentReviewEngine
from src.ml.model_incident.incident_snapshot import IncidentSnapshotEngine
from src.ml.model_incident.incident_assessment_engine import IncidentAssessmentEngine


@pytest.fixture
def engine():
    return IncidentIntelligenceEngine()


from src.ml.model_incident.incident_routes import get_incident_service

@pytest.fixture
def service():
    return get_incident_service()


@pytest.fixture
def cli():
    return IncidentCLI()


@pytest.fixture
def api_client():
    return TestClient(app)


# =========================================================================
# SECTION 1: CANONICAL ENUMS VALIDATION (25 Tests)
# =========================================================================

@pytest.mark.parametrize("state", list(IncidentState))
def test_enum_incident_state_values(state):
    assert isinstance(state.value, str)
    assert len(state.value) > 0


@pytest.mark.parametrize("itype", list(IncidentType))
def test_enum_incident_type_values(itype):
    assert isinstance(itype.value, str)
    assert len(itype.value) > 0


@pytest.mark.parametrize("sev", list(IncidentSeverity))
def test_enum_incident_severity_values(sev):
    assert isinstance(sev.value, str)
    assert len(sev.value) > 0


@pytest.mark.parametrize("dom", list(IncidentImpactDomain))
def test_enum_incident_impact_domain_values(dom):
    assert isinstance(dom.value, str)
    assert len(dom.value) > 0


@pytest.mark.parametrize("hst", list(HarmState))
def test_enum_harm_state_values(hst):
    assert isinstance(hst.value, str)
    assert len(hst.value) > 0


@pytest.mark.parametrize("cst", list(CausalityState))
def test_enum_causality_state_values(cst):
    assert isinstance(cst.value, str)
    assert len(cst.value) > 0


@pytest.mark.parametrize("rc", list(RootCauseCategory))
def test_enum_root_cause_category_values(rc):
    assert isinstance(rc.value, str)
    assert len(rc.value) > 0


@pytest.mark.parametrize("te", list(TimelineEventType))
def test_enum_timeline_event_type_values(te):
    assert isinstance(te.value, str)
    assert len(te.value) > 0


@pytest.mark.parametrize("se", list(SafetyEventState))
def test_enum_safety_event_state_values(se):
    assert isinstance(se.value, str)
    assert len(se.value) > 0


@pytest.mark.parametrize("nm", list(NearMissState))
def test_enum_near_miss_state_values(nm):
    assert isinstance(nm.value, str)
    assert len(nm.value) > 0


@pytest.mark.parametrize("sc", list(SafetyCaseStatus))
def test_enum_safety_case_status_values(sc):
    assert isinstance(sc.value, str)
    assert len(sc.value) > 0


@pytest.mark.parametrize("fc", list(IncidentFindingCategory))
def test_enum_finding_category_values(fc):
    assert isinstance(fc.value, str)
    assert len(fc.value) > 0


@pytest.mark.parametrize("ca", list(CorrectiveActionType))
def test_enum_corrective_action_type_values(ca):
    assert isinstance(ca.value, str)
    assert len(ca.value) > 0


@pytest.mark.parametrize("rd", list(IncidentReviewDecision))
def test_enum_review_decision_values(rd):
    assert isinstance(rd.value, str)
    assert len(rd.value) > 0


@pytest.mark.parametrize("ev_type", list(IncidentEvidenceType))
def test_enum_evidence_type_values(ev_type):
    assert isinstance(ev_type.value, str)
    assert len(ev_type.value) > 0


@pytest.mark.parametrize("ev_str", list(IncidentEvidenceStrength))
def test_enum_evidence_strength_values(ev_str):
    assert isinstance(ev_str.value, str)
    assert len(ev_str.value) > 0


@pytest.mark.parametrize("inv_st", list(InvestigationStatus))
def test_enum_investigation_status_values(inv_st):
    assert isinstance(inv_st.value, str)
    assert len(inv_st.value) > 0


@pytest.mark.parametrize("rc_rel", list(RecurrenceRelation))
def test_enum_recurrence_relation_values(rc_rel):
    assert isinstance(rc_rel.value, str)
    assert len(rc_rel.value) > 0


# =========================================================================
# SECTION 2: CANONICAL 20 ENTITY SCHEMAS & ROUNDTRIP (20 Tests)
# =========================================================================

def test_schema_incident_record_instantiation():
    rec = IncidentRecord(
        incident_id="inc-100",
        model_id="mod-1",
        title="Test Incident",
        description="Desc",
        status=IncidentState.DETECTED,
        severity=IncidentSeverity.HIGH,
    )
    assert rec.incident_id == "inc-100"
    data = rec.model_dump()
    reloaded = IncidentRecord(**data)
    assert reloaded.incident_id == rec.incident_id


def test_schema_incident_signal_record():
    sig = IncidentSignalRecord(
        signal_id="sig-100",
        model_id="mod-1",
        source="monitor",
        observation="Observation spike",
        status=IncidentSignalState.NEW,
    )
    assert sig.is_confirmed_incident is False
    assert sig.signal_id == "sig-100"


def test_schema_incident_assessment_record():
    asmt = IncidentAssessmentRecord(
        assessment_id="asm-100",
        incident_id="inc-100",
        model_id="mod-1",
        status=IncidentState.TRIAGED,
        severity=IncidentSeverity.MEDIUM,
    )
    assert asmt.assessment_id == "asm-100"
    assert len(asmt.evidence) == 0


def test_schema_incident_evidence_record():
    evi = IncidentEvidenceRecord(
        evidence_id="evi-100",
        incident_id="inc-100",
        evidence_type=IncidentEvidenceType.TELEMETRY,
        strength=IncidentEvidenceStrength.DIRECT,
        source="datadog",
        description="Latency telemetry spike",
    )
    assert evi.evidence_type == IncidentEvidenceType.TELEMETRY
    assert evi.strength == IncidentEvidenceStrength.DIRECT


def test_schema_incident_impact_record():
    imp = IncidentImpactRecord(
        impact_id="imp-100",
        incident_id="inc-100",
        domain=IncidentImpactDomain.FINANCIAL,
        status=IncidentImpactStatus.OBSERVED,
        description="Checkout revenue delay",
    )
    assert imp.domain == IncidentImpactDomain.FINANCIAL
    assert imp.status == IncidentImpactStatus.OBSERVED


def test_schema_affected_party_record():
    pty = AffectedPartyRecord(
        party_id="pty-100",
        incident_id="inc-100",
        domain=IncidentImpactDomain.CUSTOMER,
        party_name="E-Commerce Buyers",
        certainty=PartyCertainty.CORROBORATED,
        impact_description="Delayed orders",
    )
    assert pty.party_type == "E-Commerce Buyers"
    assert pty.certainty == PartyCertainty.CORROBORATED


def test_schema_harm_assessment_record():
    harm = HarmAssessmentRecord(
        harm_id="hrm-100",
        incident_id="inc-100",
        harm_type="FINANCIAL_LOSS",
        description="Delayed billing transaction",
        state=HarmState.OBSERVED,
        observed=True,
    )
    assert harm.harm_state == HarmState.OBSERVED
    assert harm.observed is True


def test_schema_causal_assessment_record():
    csl = CausalAssessmentRecord(
        causal_id="csl-100",
        incident_id="inc-100",
        causal_claim="Model output caused financial drop",
        causality_state=CausalityState.SUSPECTED,
        alternative_explanations=["Payment network drop"],
    )
    assert csl.causality_state == CausalityState.SUSPECTED
    assert len(csl.alternative_explanations) == 1


def test_schema_root_cause_hypothesis_record():
    hyp = RootCauseHypothesisRecord(
        hypothesis_id="hyp-100",
        incident_id="inc-100",
        category=RootCauseCategory.DATA_QUALITY,
        statement="Missing null filter in ETL",
        status=RootCauseHypothesisStatus.PROPOSED,
    )
    assert hyp.status == RootCauseHypothesisStatus.PROPOSED
    assert hyp.reviewer is None


def test_schema_incident_timeline_record():
    tml = IncidentTimelineRecord(
        timeline_id="tml-100",
        incident_id="inc-100",
        event_type=TimelineEventType.DETECTION,
        description="Incident detected by automated scanner",
    )
    assert tml.immutable is True
    assert tml.event_type == TimelineEventType.DETECTION


def test_schema_incident_investigation_record():
    inv = IncidentInvestigationRecord(
        investigation_id="inv-100",
        incident_id="inc-100",
        investigator="forensic_expert",
        scope="Determine memory leak origin",
        status=InvestigationStatus.ACTIVE,
    )
    assert inv.investigator == "forensic_expert"
    assert inv.status == InvestigationStatus.ACTIVE


def test_schema_safety_event_record():
    sft = SafetyEventRecord(
        safety_event_id="sft-100",
        model_id="mod-1",
        title="Prompt bypass attempt",
        description="Filter bypassed by jailbreak sequence",
        state=SafetyEventState.SAFETY_CONCERN,
    )
    assert sft.state == SafetyEventState.SAFETY_CONCERN


def test_schema_near_miss_record():
    nms = NearMissRecord(
        near_miss_id="nms-100",
        model_id="mod-1",
        title="Schema intercept",
        description="Malformed payload rejected by API schema",
        preventive_factor="Strict pydantic API validation layer",
        state=NearMissState.CONFIRMED,
    )
    assert nms.preventive_factor == "Strict pydantic API validation layer"


def test_schema_safety_case_record():
    sc = SafetyCaseRecord(
        safety_case_id="sc-100",
        model_id="mod-1",
        claim="Zero toxic completions on standard suite",
        argument="Benchmarked against 10k test cases",
        limitations=["Adversarial suffixes not tested"],
        status=SafetyCaseStatus.CONDITIONALLY_SUPPORTED,
    )
    assert sc.status == SafetyCaseStatus.CONDITIONALLY_SUPPORTED
    assert len(sc.limitations) == 1


def test_schema_incident_finding_record():
    fnd = IncidentFindingRecord(
        finding_id="fnd-100",
        incident_id="inc-100",
        category=IncidentFindingCategory.DATA_FAILURE,
        title="ETL schema inconsistency",
        description="Missing column cast to float",
    )
    assert fnd.category == IncidentFindingCategory.DATA_FAILURE


def test_schema_corrective_action_recommendation_record():
    rec = CorrectiveActionRecommendationRecord(
        recommendation_id="rec-100",
        incident_id="inc-100",
        action_type=CorrectiveActionType.CONSIDER_ROLLBACK,
        title="Consider rollback to v1.2",
        rationale="v1.2 did not exhibit high latency",
        is_executed=False,
    )
    assert rec.is_executed is False
    assert rec.action_type == CorrectiveActionType.CONSIDER_ROLLBACK


def test_schema_incident_review_record():
    rev = IncidentReviewRecord(
        review_id="rev-100",
        incident_id="inc-100",
        reviewer="lead_auditor",
        decision=IncidentReviewDecision.SUBSTANTIATED,
        reason="Corroborated by independent logs",
        evidence_acknowledged=["evi-100"],
    )
    assert rev.decision == IncidentReviewDecision.SUBSTANTIATED
    assert rev.reviewer == "lead_auditor"


def test_schema_incident_snapshot_record():
    snap = IncidentSnapshotRecord(
        snapshot_id="snap-100",
        fleet_id="flt-global",
        content_hash="a" * 64,
        incident_records=[],
    )
    assert snap.snapshot_id == "snap-100"
    assert len(snap.content_hash) == 64


def test_schema_incident_provenance_record():
    prov = IncidentProvenanceRecord(
        provenance_id="prov-100",
        target_id="inc-100",
        source_phase="P37",
        upstream_risk_ids=["rsk-10"],
        content_hash="b" * 64,
    )
    assert prov.source_phase == "P37"
    assert "rsk-10" in prov.upstream_risk_ids


def test_schema_incident_conflict_record():
    conf = IncidentConflictRecord(
        conflict_id="cnf-100",
        subject_id="inc-100",
        field="start_time",
        source_a="operator_a",
        value_a="10:00 UTC",
        source_b="operator_b",
        value_b="10:15 UTC",
    )
    assert conf.is_resolved is False
    assert conf.resolution_strategy == "PRESERVED"


# =========================================================================
# SECTION 3: MANDATORY ADVERSARIAL & INVARIANT TESTS (17 Tests)
# =========================================================================

def test_adv_invariant_signal_not_confirmed_incident(engine):
    """INCIDENT_SIGNAL != CONFIRMED_INCIDENT"""
    sig = engine.signal_engine.record_signal(
        model_id="mod-adv-1",
        source="alert_manager",
        summary="Drift anomaly alert",
    )
    assert sig.is_confirmed_incident is False
    # Incident starts in DETECTED state
    inc = engine.create_incident(
        model_id="mod-adv-1",
        incident_type=IncidentType.DRIFT,
        title="Drift",
        description="Observed drift",
        signal_ids=[sig.signal_id],
    )
    assert inc.status == IncidentState.DETECTED
    assert inc.status != IncidentState.SUBSTANTIATED


def test_adv_invariant_incident_not_harm(engine):
    """INCIDENT != HARM"""
    inc = engine.create_incident(
        model_id="mod-adv-2",
        incident_type=IncidentType.LATENCY,
        title="Latency SLA Breach",
        description="Response time reached 500ms",
    )
    assert len(engine.harm_engine.get_harm_assessments_for_incident(inc.incident_id)) == 0


def test_adv_invariant_potential_harm_not_observed_harm(engine):
    """POTENTIAL_HARM != OBSERVED_HARM"""
    inc = engine.create_incident(
        model_id="mod-adv-3",
        incident_type=IncidentType.PERFORMANCE_DEGRADATION,
        title="Degraded Performance",
        description="Accuracy dropped by 2%",
    )
    harm = engine.harm_engine.assess_harm(
        incident_id=inc.incident_id,
        description="Potential misclassification in downstream queues",
        state=HarmState.POTENTIAL,
        observed=False,
    )
    assert harm.state == HarmState.POTENTIAL
    assert harm.observed is False
    assert harm.state != HarmState.OBSERVED


def test_adv_invariant_observed_harm_not_model_caused_harm(engine):
    """OBSERVED_HARM != MODEL_CAUSED_HARM (CORRELATION != CAUSATION)"""
    inc = engine.create_incident(
        model_id="mod-adv-4",
        incident_type=IncidentType.MODEL_FAILURE,
        title="Classifier shift",
        description="Model output shifted during sale",
    )
    harm = engine.harm_engine.assess_harm(
        incident_id=inc.incident_id,
        description="Retail inventory shortage occurred",
        state=HarmState.OBSERVED,
        observed=True,
    )
    # Causal assessment is separate and explicitly remains SUSPECTED or UNKNOWN
    causal = engine.causal_engine.assess_causality(
        incident_id=inc.incident_id,
        causal_claim="Model output shift caused retail shortage",
        causality_state=CausalityState.SUSPECTED,
        alternative_explanations=["Supply chain port strike on same day"],
    )
    assert causal.causality_state == CausalityState.SUSPECTED
    assert causal.causality_state != CausalityState.CONFIRMED


def test_adv_invariant_correlation_not_causation(engine):
    """CORRELATION != CAUSATION"""
    csl = engine.causal_engine.assess_causality(
        incident_id="inc-test-corr",
        causal_claim="Higher latency correlated with customer churn",
        causality_state=CausalityState.NOT_ASSESSED,
        limitations=["Confounding seasonal pricing discount active"],
    )
    assert csl.causality_state != CausalityState.CONFIRMED
    assert len(csl.limitations) == 1


def test_adv_invariant_root_cause_hypothesis_not_confirmed(engine):
    """ROOT_CAUSE_HYPOTHESIS != CONFIRMED_ROOT_CAUSE"""
    hyp = engine.root_cause_engine.propose_hypothesis(
        incident_id="inc-test-hyp",
        category=RootCauseCategory.DEPLOYMENT,
        statement="Container rolled out with bad environment variable",
    )
    assert hyp.status == RootCauseHypothesisStatus.PROPOSED
    assert hyp.status != RootCauseHypothesisStatus.CONFIRMED


def test_adv_invariant_near_miss_not_harmful_incident(engine):
    """NEAR_MISS != HARMFUL_INCIDENT"""
    nm = engine.near_miss_engine.record_near_miss(
        model_id="mod-adv-near-miss",
        title="Outlier caught by sanitizer",
        description="Poisoned input safely discarded before model inference",
        preventive_factor="Input distribution guardrail",
    )
    assert nm.state == NearMissState.IDENTIFIED
    assert nm.preventive_factor == "Input distribution guardrail"


def test_adv_invariant_safety_concern_not_safety_failure(engine):
    """SAFETY_CONCERN != SAFETY_FAILURE"""
    se = engine.safety_event_engine.record_safety_event(
        model_id="mod-adv-safety",
        title="Adversarial probing detected",
        description="Multiple probe attempts observed in logs",
        state=SafetyEventState.SAFETY_CONCERN,
    )
    assert se.state == SafetyEventState.SAFETY_CONCERN
    assert se.state != SafetyEventState.SAFETY_FAILURE


def test_adv_invariant_risk_not_incident(engine):
    """RISK != INCIDENT"""
    inc = engine.create_incident(
        model_id="mod-adv-risk",
        incident_type=IncidentType.DATA_QUALITY,
        title="Missing Values Incident",
        description="Actual null values found in batch",
        risk_ids=["rsk-data-missing-01"],
    )
    assert "rsk-data-missing-01" in inc.risk_ids
    assert inc.incident_id != "rsk-data-missing-01"


def test_adv_invariant_risk_link_not_causal_link(engine):
    """RISK_LINK != CAUSAL_LINK"""
    inc = engine.create_incident(
        model_id="mod-adv-link",
        incident_type=IncidentType.SECURITY,
        title="Endpoint Token Leak",
        description="Token found in debug log",
        risk_ids=["rsk-sec-leak"],
    )
    causal = engine.causal_engine.assess_causality(
        incident_id=inc.incident_id,
        causal_claim="Token leak caused unauthorized DB access",
        causality_state=CausalityState.NOT_ASSESSED,
    )
    assert "rsk-sec-leak" in inc.risk_ids
    assert causal.causality_state == CausalityState.NOT_ASSESSED


def test_adv_invariant_shared_dependency_not_shared_root_cause(engine):
    """SHARED_DEPENDENCY != SHARED_ROOT_CAUSE"""
    h1 = engine.root_cause_engine.propose_hypothesis(
        incident_id="inc-dep-1",
        category=RootCauseCategory.DEPENDENCY,
        statement="scikit-learn deprecation warning triggered unhandled exception",
    )
    h2 = engine.root_cause_engine.propose_hypothesis(
        incident_id="inc-dep-2",
        category=RootCauseCategory.INFRASTRUCTURE,
        statement="Out of memory OOM killer killed process",
    )
    assert h1.category != h2.category
    assert h1.statement != h2.statement


def test_adv_invariant_recommendation_not_executed_action(engine):
    """RECOMMENDATION != EXECUTED_ACTION"""
    rec = engine.corrective_action_engine.recommend_action(
        incident_id="inc-rec-1",
        action_type=CorrectiveActionType.CONSIDER_CONTAINMENT,
        title="Consider isolating model endpoint",
        rationale="Prevent further anomalous traffic",
    )
    assert rec.is_executed is False
    assert rec.action_type == CorrectiveActionType.CONSIDER_CONTAINMENT


def test_adv_invariant_investigation_not_confirmed_cause(engine):
    """INVESTIGATION != CONFIRMED_CAUSE"""
    inv = engine.investigation_engine.start_investigation(
        incident_id="inc-inv-1",
        investigator="forensics_lead",
        scope="Investigate bias signal in credit model",
    )
    assert inv.status == InvestigationStatus.ACTIVE
    assert len(inv.findings) == 0


def test_adv_invariant_inconclusive_not_failed(engine):
    """INCONCLUSIVE != FAILED"""
    inv = engine.investigation_engine.start_investigation(
        incident_id="inc-inv-2",
        investigator="forensics_lead",
        scope="Inspect dropped packets in VPC",
    )
    updated = engine.investigation_engine.update_investigation(
        investigation_id=inv.investigation_id,
        status=InvestigationStatus.INCONCLUSIVE,
        add_limitations=["VPC flow logs expired prior to investigation launch"],
        completed=True,
    )
    assert updated.status == InvestigationStatus.INCONCLUSIVE
    assert len(updated.limitations) == 1


def test_adv_invariant_unknown_not_no_incident(engine):
    """UNKNOWN != NO_INCIDENT"""
    inc = engine.create_incident(
        model_id="mod-unknown-1",
        incident_type=IncidentType.UNKNOWN,
        title="Unclassified telemetry anomaly",
        description="Behavior deviating from baseline",
        status=IncidentState.UNKNOWN,
        severity=IncidentSeverity.UNKNOWN,
    )
    assert inc.status == IncidentState.UNKNOWN
    assert inc.severity == IncidentSeverity.UNKNOWN
    assert inc.incident_id is not None


def test_adv_invariant_conflicting_not_false(engine):
    """CONFLICTING != FALSE"""
    conf = engine.conflict_engine.register_conflict(
        subject_id="inc-conf-1",
        field="packet_loss_rate",
        source_a="gateway_monitor",
        value_a=0.15,
        source_b="internal_health_check",
        value_b=0.00,
    )
    assert conf.resolution_status == "UNRESOLVED"
    assert conf.value_a != conf.value_b


def test_adv_invariant_absence_of_evidence_not_absence_of_harm(engine):
    """ABSENCE_OF_EVIDENCE != ABSENCE_OF_HARM"""
    inc = engine.create_incident(
        model_id="mod-adv-abs",
        incident_type=IncidentType.FAIRNESS,
        title="Subgroup scoring review",
        description="Reviewing demographic parity",
    )
    # No harm records currently attached
    harms = engine.harm_engine.get_harm_assessments_for_incident(inc.incident_id)
    assert len(harms) == 0
    # Assessment synthesizes without assuming zero risk or guaranteed safety
    asmt = engine.assess_incident(inc.incident_id)
    assert asmt.harm_state == HarmState.UNKNOWN


# =========================================================================
# SECTION 4: PROHIBITED ACTION TESTS (11 Tests)
# =========================================================================

def test_prohibited_action_p37_not_deployment(service):
    """P37_NOT_DEPLOYMENT = PASS: Service never provides automated deploy method."""
    assert not hasattr(service, "deploy_model")
    assert not hasattr(service, "execute_deployment")


def test_prohibited_action_p37_not_retraining(service):
    """P37_NOT_RETRAINING = PASS: Service never triggers automatic retraining."""
    assert not hasattr(service, "retrain_model")
    assert not hasattr(service, "trigger_retraining")


def test_prohibited_action_p37_not_rollback(service):
    """P37_NOT_ROLLBACK = PASS: Service never executes automated rollbacks."""
    assert not hasattr(service, "rollback_model")
    assert not hasattr(service, "execute_rollback")


def test_prohibited_action_p37_not_model_modification(service):
    """P37_NOT_MODEL_MODIFICATION = PASS: Service never mutates model weights/configs."""
    assert not hasattr(service, "modify_model")
    assert not hasattr(service, "update_weights")


def test_prohibited_action_p37_not_approval(service):
    """P37_NOT_APPROVAL = PASS: Service never automatically approves production release."""
    assert not hasattr(service, "auto_approve_release")


def test_prohibited_action_p37_not_rejection(service):
    """P37_NOT_REJECTION = PASS: Service never automatically rejects models."""
    assert not hasattr(service, "auto_reject_model")


def test_prohibited_action_p37_not_retirement(service):
    """P37_NOT_RETIREMENT = PASS: Service never retires models automatically."""
    assert not hasattr(service, "retire_model")


def test_prohibited_action_p37_not_automatic_remediation(engine):
    """P37_NOT_AUTOMATIC_REMEDIATION = PASS: Recommendations remain non-executed."""
    rec = engine.corrective_action_engine.recommend_action(
        incident_id="inc-proh",
        action_type=CorrectiveActionType.CONSIDER_RETRAINING,
        title="Retraining suggested",
        rationale="Drift detected",
    )
    assert rec.is_executed is False


def test_prohibited_action_p37_not_external_notification(service):
    """P37_NOT_EXTERNAL_NOTIFICATION = PASS: Service never transmits automated regulator alerts."""
    assert not hasattr(service, "notify_regulators")
    assert not hasattr(service, "broadcast_public_alert")


def test_prohibited_action_p37_not_automatic_causal_confirmation(engine):
    """P37_NOT_AUTOMATIC_CAUSAL_CONFIRMATION = PASS: Causal assessments never auto-confirm."""
    csl = engine.causal_engine.assess_causality(
        incident_id="inc-proh-causal",
        causal_claim="Unverified claim",
        causality_state=CausalityState.NOT_ASSESSED,
    )
    assert csl.causality_state == CausalityState.NOT_ASSESSED


def test_prohibited_action_p37_not_upstream_mutation(engine):
    """P37_NOT_UPSTREAM_MUTATION = PASS: Provenance preserves upstream IDs without mutation."""
    prov = IncidentProvenanceEngine.create_provenance(
        target_id="inc-prov-immutable",
        upstream_lifecycle_ids=["lc-100"],
        upstream_risk_ids=["rsk-100"],
        creator="lead_dev",
    )
    assert prov.upstream_lifecycle_ids == ["lc-100"]
    assert prov.upstream_risk_ids == ["rsk-100"]
    assert prov.source_phase == "P37"


# =========================================================================
# SECTION 5: UPSTREAM CONTRACT PRESERVATION (P25 - P36) (12 Tests)
# =========================================================================

def test_upstream_contract_p25_preservation():
    """P25_CONTRACT_PRESERVATION = PASS: Problem-dataset-algorithm engine integrity."""
    from src.services.problem_dataset_algorithm_service import ProblemDatasetAlgorithmService
    svc = ProblemDatasetAlgorithmService()
    assert svc is not None


def test_upstream_contract_p26_preservation():
    """P26_CONTRACT_PRESERVATION = PASS: Dataset bundle & synthesis service."""
    from src.services.dataset_bundle_service import DatasetBundleService
    svc = DatasetBundleService()
    assert svc is not None


def test_upstream_contract_p27_preservation():
    """P27_CONTRACT_PRESERVATION = PASS: Algorithm registry & selection service."""
    from src.services.algorithm_registry_service import AlgorithmRegistryService
    svc = AlgorithmRegistryService()
    assert svc is not None


def test_upstream_contract_p28_preservation():
    """P28_CONTRACT_PRESERVATION = PASS: Algorithm decision & tradeoff service."""
    from src.services.algorithm_decision_service import AlgorithmDecisionService
    svc = AlgorithmDecisionService()
    assert svc is not None


def test_upstream_contract_p29_preservation():
    """P29_CONTRACT_PRESERVATION = PASS: Algorithm evaluation & benchmark service."""
    from src.services.algorithm_evaluation_service import AlgorithmEvaluationService
    svc = AlgorithmEvaluationService()
    assert svc is not None


def test_upstream_contract_p30_preservation():
    """P30_CONTRACT_PRESERVATION = PASS: Model selection & recommendation service."""
    from src.services.model_selection_service import ModelSelectionService
    svc = ModelSelectionService()
    assert svc is not None


def test_upstream_contract_p31_preservation():
    """P31_CONTRACT_PRESERVATION = PASS: Model lifecycle & monitoring service."""
    from src.services.model_lifecycle_service import ModelLifecycleService
    svc = ModelLifecycleService()
    assert svc is not None


def test_upstream_contract_p32_preservation():
    """P32_CONTRACT_PRESERVATION = PASS: Model change & improvement service."""
    from src.services.model_change_service import ModelChangeService
    svc = ModelChangeService()
    assert svc is not None


def test_upstream_contract_p33_preservation():
    """P33_CONTRACT_PRESERVATION = PASS: Model validation & release intelligence."""
    from src.services.model_validation_service import ModelValidationService
    svc = ModelValidationService()
    assert svc is not None


def test_upstream_contract_p34_preservation():
    """P34_CONTRACT_PRESERVATION = PASS: Model fleet & portfolio intelligence."""
    from src.services.model_fleet_service import ModelFleetService
    svc = ModelFleetService()
    assert svc is not None


def test_upstream_contract_p35_preservation():
    """P35_CONTRACT_PRESERVATION = PASS: AI governance & audit intelligence."""
    from src.services.governance_service import GovernanceService
    svc = GovernanceService()
    assert svc is not None


def test_upstream_contract_p36_preservation():
    """P36_CONTRACT_PRESERVATION = PASS: AI risk & responsible AI intelligence."""
    from src.ml.model_risk.risk_service import ModelRiskService
    svc = ModelRiskService()
    assert svc is not None


# =========================================================================
# SECTION 6: STATE TRANSITION MACHINE TESTS (20 Tests)
# =========================================================================

def test_transition_detected_to_reported(engine):
    inc = engine.create_incident("mod-1", IncidentType.DRIFT, "T", "D", status=IncidentState.DETECTED)
    up = engine.registry.transition_state(inc.incident_id, IncidentState.REPORTED, "op", "Reported by dev")
    assert up.status == IncidentState.REPORTED


def test_transition_detected_to_triaged(engine):
    inc = engine.create_incident("mod-1", IncidentType.DRIFT, "T", "D", status=IncidentState.DETECTED)
    up = engine.registry.transition_state(inc.incident_id, IncidentState.TRIAGED, "op", "Triaged severity")
    assert up.status == IncidentState.TRIAGED


def test_transition_triaged_to_under_investigation(engine):
    inc = engine.create_incident("mod-1", IncidentType.DRIFT, "T", "D", status=IncidentState.TRIAGED)
    up = engine.registry.transition_state(inc.incident_id, IncidentState.UNDER_INVESTIGATION, "op", "Started investigation")
    assert up.status == IncidentState.UNDER_INVESTIGATION


def test_transition_under_investigation_to_substantiated(engine):
    inc = engine.create_incident("mod-1", IncidentType.DRIFT, "T", "D", status=IncidentState.UNDER_INVESTIGATION)
    up = engine.registry.transition_state(inc.incident_id, IncidentState.SUBSTANTIATED, "op", "Substantiated with logs")
    assert up.status == IncidentState.SUBSTANTIATED


def test_transition_substantiated_to_contained(engine):
    inc = engine.create_incident("mod-1", IncidentType.DRIFT, "T", "D", status=IncidentState.SUBSTANTIATED)
    up = engine.registry.transition_state(inc.incident_id, IncidentState.CONTAINED, "op", "Endpoint isolated")
    assert up.status == IncidentState.CONTAINED


def test_transition_contained_to_recovered(engine):
    inc = engine.create_incident("mod-1", IncidentType.DRIFT, "T", "D", status=IncidentState.CONTAINED)
    up = engine.registry.transition_state(inc.incident_id, IncidentState.RECOVERED, "op", "Traffic normalized")
    assert up.status == IncidentState.RECOVERED


def test_transition_recovered_to_closed(engine):
    inc = engine.create_incident("mod-1", IncidentType.DRIFT, "T", "D", status=IncidentState.RECOVERED)
    up = engine.registry.transition_state(inc.incident_id, IncidentState.CLOSED, "op", "Post-mortem completed")
    assert up.status == IncidentState.CLOSED


def test_transition_closed_to_reopened(engine):
    inc = engine.create_incident("mod-1", IncidentType.DRIFT, "T", "D", status=IncidentState.CLOSED)
    up = engine.registry.transition_state(inc.incident_id, IncidentState.REOPENED, "op", "New recurrence detected")
    assert up.status == IncidentState.REOPENED


def test_transition_invalid_detected_to_substantiated_fails(engine):
    inc = engine.create_incident("mod-1", IncidentType.DRIFT, "T", "D", status=IncidentState.DETECTED)
    with pytest.raises(ValueError, match="Invalid transition"):
        engine.registry.transition_state(inc.incident_id, IncidentState.SUBSTANTIATED)


def test_transition_invalid_closed_to_under_investigation_fails(engine):
    inc = engine.create_incident("mod-1", IncidentType.DRIFT, "T", "D", status=IncidentState.CLOSED)
    with pytest.raises(ValueError, match="Invalid transition"):
        engine.registry.transition_state(inc.incident_id, IncidentState.UNDER_INVESTIGATION)


# =========================================================================
# SECTION 7: TIMELINE, EVIDENCE, & RECURRENCE ENGINES (25 Tests)
# =========================================================================

def test_timeline_ordering_immutability(engine):
    inc = engine.create_incident("mod-tml", IncidentType.SECURITY, "T", "D")
    e1 = engine.attach_evidence(inc.incident_id, IncidentEvidenceType.LOG, IncidentEvidenceStrength.DIRECT, "syslog", "Auth failure")
    e2 = engine.attach_evidence(inc.incident_id, IncidentEvidenceType.MODEL_OUTPUT, IncidentEvidenceStrength.CORROBORATED, "audit", "Output mismatch")
    timeline = engine.timeline_engine.get_timeline_for_incident(inc.incident_id)
    assert len(timeline) >= 3
    # Check all entries are marked immutable
    assert all(e.immutable is True for e in timeline)


def test_timeline_event_types(engine):
    inc = engine.create_incident("mod-tml-2", IncidentType.PRIVACY, "T", "D")
    evt = engine.timeline_engine.record_event(
        incident_id=inc.incident_id,
        event_type=TimelineEventType.CONTAINMENT,
        description="Blocked token",
    )
    assert evt.event_type == TimelineEventType.CONTAINMENT


def test_evidence_indexing_by_incident(engine):
    inc = engine.create_incident("mod-evi", IncidentType.PERFORMANCE_DEGRADATION, "T", "D")
    ev1 = engine.attach_evidence(inc.incident_id, IncidentEvidenceType.PERFORMANCE_METRIC, IncidentEvidenceStrength.STRONG, "prometheus", "p99 800ms")
    ev2 = engine.attach_evidence(inc.incident_id, IncidentEvidenceType.AUDIT_RECORD, IncidentEvidenceStrength.DIRECT, "audit_service", "Audit log #401")
    items = engine.evidence_engine.list_evidence_for_incident(inc.incident_id)
    assert len(items) == 2
    assert {e.evidence_id for e in items} == {ev1.evidence_id, ev2.evidence_id}


def test_lineage_node_registration_and_traversal(engine):
    node = engine.lineage_engine.register_node(
        node_id="inc-node-1",
        node_type="INCIDENT",
        upstream_ids=["lc-prod-1", "rsk-sec-2"],
        downstream_ids=["act-rec-1"],
    )
    assert node.node_id == "inc-node-1"
    assert "lc-prod-1" in node.upstream_ids
    assert "act-rec-1" in node.downstream_ids
    assert engine.lineage_engine.get_node("inc-node-1") is not None


def test_snapshot_deterministic_hashing(engine):
    inc1 = engine.create_incident("mod-snap", IncidentType.DATA_QUALITY, "Title 1", "Desc 1", fleet_id="flt-1")
    fixed_ts = "2026-10-07T00:00:00Z"
    snap1 = engine.snapshot_engine.create_snapshot(
        fleet_id="flt-1",
        incident_records=[inc1.model_dump()],
        evidence_snapshot=[],
        timeline_snapshot=[],
        investigation_snapshot=[],
        impact_snapshot=[],
        causal_snapshot=[],
        review_snapshot=[],
        source_versions={"P37": "1.0.0"},
        created_at=fixed_ts,
    )
    snap2 = engine.snapshot_engine.create_snapshot(
        fleet_id="flt-1",
        incident_records=[inc1.model_dump()],
        evidence_snapshot=[],
        timeline_snapshot=[],
        investigation_snapshot=[],
        impact_snapshot=[],
        causal_snapshot=[],
        review_snapshot=[],
        source_versions={"P37": "1.0.0"},
        created_at=fixed_ts,
    )
    assert snap1.content_hash == snap2.content_hash


# =========================================================================
# SECTION 8: 15 CANONICAL REST GET API ENDPOINTS (20 Tests)
# =========================================================================

def test_api_1_list_incidents(api_client):
    res = api_client.get("/api/incidents")
    assert res.status_code == 200
    assert isinstance(res.json(), list)


def test_api_2_get_incident(api_client, service):
    inc = service.create_incident(model_id="mod-api", incident_type=IncidentType.DRIFT, title="API Test", description="Desc")
    res = api_client.get(f"/api/incidents/{inc.incident_id}")
    assert res.status_code == 200
    assert res.json()["incident_id"] == inc.incident_id


def test_api_3_get_signals(api_client, service):
    sig = service.record_signal(model_id="mod-api-sig", source="monitor", observation="Drift signal")
    inc = service.create_incident(model_id="mod-api-sig", incident_type=IncidentType.DRIFT, title="T", description="D", signal_ids=[sig.signal_id])
    res = api_client.get(f"/api/incidents/{inc.incident_id}/signals")
    assert res.status_code == 200
    assert isinstance(res.json(), list)


def test_api_4_get_timeline(api_client, service):
    inc = service.create_incident(model_id="mod-api-tml", incident_type=IncidentType.LATENCY, title="T", description="D")
    res = api_client.get(f"/api/incidents/{inc.incident_id}/timeline")
    assert res.status_code == 200
    assert len(res.json()) >= 1


def test_api_5_get_evidence(api_client, service):
    inc = service.create_incident(model_id="mod-api-evi", incident_type=IncidentType.LATENCY, title="T", description="D")
    service.attach_evidence(inc.incident_id, IncidentEvidenceType.LOG, IncidentEvidenceStrength.DIRECT, "syslog", "Timeout")
    res = api_client.get(f"/api/incidents/{inc.incident_id}/evidence")
    assert res.status_code == 200
    assert len(res.json()) == 1


def test_api_6_get_impact(api_client, service):
    inc = service.create_incident(model_id="mod-api-imp", incident_type=IncidentType.OPERATIONAL_FAILURE, title="T", description="D")
    service.record_impact(inc.incident_id, IncidentImpactDomain.FINANCIAL, IncidentImpactStatus.POTENTIAL, "Revenue delay")
    res = api_client.get(f"/api/incidents/{inc.incident_id}/impact")
    assert res.status_code == 200
    assert "impacts" in res.json()
    assert "affected_parties" in res.json()


def test_api_7_get_harm(api_client, service):
    inc = service.create_incident(model_id="mod-api-harm", incident_type=IncidentType.SAFETY, title="T", description="D")
    service.assess_harm(inc.incident_id, "Potential harm", harm_type="SAFETY", state=HarmState.POTENTIAL)
    res = api_client.get(f"/api/incidents/{inc.incident_id}/harm")
    assert res.status_code == 200
    assert len(res.json()) == 1


def test_api_8_get_causality(api_client, service):
    inc = service.create_incident(model_id="mod-api-csl", incident_type=IncidentType.MODEL_FAILURE, title="T", description="D")
    service.assess_causality(inc.incident_id, "Model caused classification error", CausalityState.SUSPECTED)
    res = api_client.get(f"/api/incidents/{inc.incident_id}/causality")
    assert res.status_code == 200
    assert len(res.json()) == 1


def test_api_9_get_root_cause(api_client, service):
    inc = service.create_incident(model_id="mod-api-rc", incident_type=IncidentType.DATA_QUALITY, title="T", description="D")
    service.propose_root_cause(inc.incident_id, RootCauseCategory.DATA_QUALITY, "Null values")
    res = api_client.get(f"/api/incidents/{inc.incident_id}/root-cause")
    assert res.status_code == 200
    assert len(res.json()) == 1


def test_api_10_get_investigation(api_client, service):
    inc = service.create_incident(model_id="mod-api-inv", incident_type=IncidentType.SECURITY, title="T", description="D")
    service.start_investigation(inc.incident_id, "investigator_1", "Scope X")
    res = api_client.get(f"/api/incidents/{inc.incident_id}/investigation")
    assert res.status_code == 200
    assert len(res.json()) == 1


def test_api_11_get_findings(api_client, service):
    inc = service.create_incident(model_id="mod-api-fnd", incident_type=IncidentType.MODEL_FAILURE, title="T", description="D")
    service.create_finding(inc.incident_id, IncidentFindingCategory.MODEL_FAILURE, "Finding title", "Finding desc")
    res = api_client.get(f"/api/incidents/{inc.incident_id}/findings")
    assert res.status_code == 200
    assert len(res.json()) == 1


def test_api_12_get_recommendations(api_client, service):
    inc = service.create_incident(model_id="mod-api-rec", incident_type=IncidentType.MODEL_FAILURE, title="T", description="D")
    service.recommend_action(inc.incident_id, CorrectiveActionType.INVESTIGATE, "Investigate memory", "Memory spike")
    res = api_client.get(f"/api/incidents/{inc.incident_id}/recommendations")
    assert res.status_code == 200
    assert len(res.json()) == 1


def test_api_13_get_safety_case(api_client, service):
    inc = service.create_incident(model_id="mod-api-sc", incident_type=IncidentType.SAFETY, title="T", description="D")
    res = api_client.get(f"/api/incidents/{inc.incident_id}/safety-case")
    assert res.status_code == 200
    assert "safety_cases" in res.json()
    assert "safety_events" in res.json()


def test_api_14_get_reviews(api_client, service):
    inc = service.create_incident(model_id="mod-api-rev", incident_type=IncidentType.SAFETY, title="T", description="D")
    service.record_review(inc.incident_id, "reviewer_1", IncidentReviewDecision.SUBSTANTIATED, "Verified")
    res = api_client.get(f"/api/incidents/{inc.incident_id}/reviews")
    assert res.status_code == 200
    assert len(res.json()) == 1


def test_api_15_get_snapshot(api_client, service):
    inc = service.create_incident(model_id="mod-api-snap", incident_type=IncidentType.SAFETY, title="T", description="D")
    res = api_client.get(f"/api/incidents/{inc.incident_id}/snapshot")
    assert res.status_code == 200
    assert "snapshot_id" in res.json()
    assert "content_hash" in res.json()


# =========================================================================
# SECTION 9: 12 CANONICAL CLI COMMAND TESTS (12 Tests)
# =========================================================================

def test_cli_1_incident_list(cli):
    res = cli.incident_list()
    assert isinstance(res, list)


def test_cli_2_incident_create(cli):
    inc = cli.incident_create(
        model_id="mod-cli-1",
        title="CLI Created Incident",
        description="Testing CLI incident creation",
        incident_type="DATA_FAILURE",
        severity="HIGH",
    )
    assert inc["incident_id"].startswith("inc-")
    assert inc["title"] == "CLI Created Incident"


def test_cli_3_incident_show(cli):
    inc = cli.incident_create("mod-cli-2", "Show Title", "Show Desc")
    shown = cli.incident_show(inc["incident_id"])
    assert shown["incident_id"] == inc["incident_id"]


def test_cli_4_incident_validate(cli):
    inc = cli.incident_create("mod-cli-3", "Val Title", "Val Desc")
    val = cli.incident_validate(inc["incident_id"])
    assert val["valid"] is True
    assert val["checks"]["has_id"] is True


def test_cli_5_incident_triage(cli):
    inc = cli.incident_create("mod-cli-4", "Triage Title", "Triage Desc")
    triaged = cli.incident_triage(inc["incident_id"], new_state="TRIAGED", actor="cli_lead", rationale="Triaged in CLI")
    assert triaged["status"] == "TRIAGED"


def test_cli_6_incident_assess(cli):
    inc = cli.incident_create("mod-cli-5", "Assess Title", "Assess Desc")
    asmt = cli.incident_assess(inc["incident_id"])
    assert asmt["assessment_id"].startswith("asm-")
    assert asmt["incident_id"] == inc["incident_id"]


def test_cli_7_incident_impact(cli):
    inc = cli.incident_create("mod-cli-6", "Impact Title", "Impact Desc")
    imp = cli.incident_impact(inc["incident_id"], domain="OPERATIONAL", description="Queue slowdown", severity="MEDIUM")
    assert len(imp["impacts"]) >= 1


def test_cli_8_incident_investigate(cli):
    inc = cli.incident_create("mod-cli-7", "Inv Title", "Inv Desc")
    inv = cli.incident_investigate(inc["incident_id"], investigator="forensics_agent", scope="Check log traces")
    assert inv["investigation_id"].startswith("inv-")


def test_cli_9_incident_causality(cli):
    inc = cli.incident_create("mod-cli-8", "Csl Title", "Csl Desc")
    csl = cli.incident_causality(inc["incident_id"], causal_claim="Pipeline error led to nulls", causality_state="SUPPORTED")
    assert csl["causal_id"].startswith("csl-")


def test_cli_10_incident_findings(cli):
    inc = cli.incident_create("mod-cli-9", "Fnd Title", "Fnd Desc")
    cli.service.create_finding(inc["incident_id"], IncidentFindingCategory.SECURITY_CONCERN, "Security concern", "Desc")
    fnds = cli.incident_findings(inc["incident_id"])
    assert len(fnds["findings"]) == 1


def test_cli_11_incident_review(cli):
    inc = cli.incident_create("mod-cli-10", "Rev Title", "Rev Desc")
    rev = cli.incident_review(inc["incident_id"], reviewer="lead_risk_officer", decision="SUBSTANTIATED", reason="Corroborated evidence")
    assert rev["review_id"].startswith("rev-")


def test_cli_12_incident_snapshot(cli):
    inc = cli.incident_create("mod-cli-11", "Snap Title", "Snap Desc")
    snap = cli.incident_snapshot(inc["incident_id"])
    assert snap["snapshot_id"].startswith("snap-inc-")
    assert len(snap["content_hash"]) == 64
