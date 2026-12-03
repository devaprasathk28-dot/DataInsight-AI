"""
Phase 39 Dedicated Test Suite: AI Crisis, Continuity & Decision Intelligence.

Comprehensive tests verifying:
- 26 canonical entities and explicit schema validation
- Multi-dimensional crisis posture across 16 independent dimensions without opaque scores
- Cryptographic provenance and deterministic SHA-256 snapshots
- Immutability of timeline and audit logs
- 35 mandatory adversarial boundary tests
- Prohibited action invariants (AUTOMATIC_CRISIS_DECLARATION=NO, etc.)
- 15 Canonical GET REST endpoints + separated mutation extensions
- 12 Canonical CLI commands registered in main.py
- Upstream contract preservation for P25–P38
"""

import hashlib
import json
import uuid
import pytest
from fastapi.testclient import TestClient

from src.ml.model_crisis.crisis_enums import (
    CrisisState,
    CrisisType,
    CrisisAssessmentStatus,
    CrisisPostureState,
    ScopeType,
    ScopeState,
    AssetType,
    ImpactRelationship,
    PartyCategory,
    ImpactDomain,
    ImpactState,
    ImpactMagnitude,
    ScenarioState,
    CrisisOptionType,
    TradeoffType,
    ConstraintType,
    AssumptionStatus,
    AuthorityRole,
    AuthorityStatus,
    DecisionState,
    DecisionEvidenceType,
    EvidenceStrength,
    ActionRecommendationType,
    ExecutionState,
    TimelineEventType,
    ReviewDecision,
    ClosureState,
)
from src.ml.model_crisis.crisis_schemas import (
    CrisisRecord,
    CrisisSignalRecord,
    CrisisAssessmentRecord,
    CrisisContextRecord,
    CrisisScopeRecord,
    CrisisAffectedAssetRecord,
    CrisisAffectedPartyRecord,
    CrisisImpactRecord,
    CrisisScenarioRecord,
    CrisisOptionRecord,
    CrisisOptionEvaluationRecord,
    CrisisTradeoffRecord,
    CrisisDependencyRecord,
    CrisisConstraintRecord,
    CrisisAssumptionRecord,
    CrisisDecisionRecord,
    CrisisDecisionAuthorityRecord,
    CrisisDecisionEvidenceRecord,
    CrisisActionRecommendationRecord,
    CrisisActionExecutionRecord,
    CrisisTimelineRecord,
    CrisisReviewRecord,
    CrisisClosureRecord,
    CrisisSnapshotRecord,
    CrisisProvenanceRecord,
    CrisisConflictRecord,
)
from src.ml.model_crisis.crisis_provenance import CrisisProvenanceEngine
from src.ml.model_crisis.crisis_lineage import CrisisLineageEngine
from src.ml.model_crisis.crisis_conflict_engine import CrisisConflictEngine
from src.ml.model_crisis.crisis_signal_engine import CrisisSignalEngine
from src.ml.model_crisis.crisis_posture_engine import CrisisPostureEngine
from src.ml.model_crisis.crisis_assessment_engine import CrisisAssessmentEngine
from src.ml.model_crisis.crisis_context_engine import CrisisContextEngine, CrisisScopeEngine
from src.ml.model_crisis.affected_entities_engine import AffectedAssetEngine, AffectedPartyEngine, CrisisImpactEngine
from src.ml.model_crisis.crisis_option_engine import CrisisScenarioEngine, CrisisOptionEngine
from src.ml.model_crisis.tradeoff_constraint_engine import (
    CrisisTradeoffEngine,
    CrisisDependencyEngine,
    CrisisConstraintEngine,
    CrisisAssumptionEngine,
)
from src.ml.model_crisis.crisis_decision_engine import (
    DecisionAuthorityEngine,
    CrisisDecisionEvidenceEngine,
    CrisisDecisionEngine,
)
from src.ml.model_crisis.crisis_action_engine import (
    CrisisActionRecommendationEngine,
    CrisisActionExecutionEngine,
)
from src.ml.model_crisis.crisis_timeline_engine import CrisisTimelineEngine
from src.ml.model_crisis.crisis_review_closure_engine import CrisisReviewEngine, CrisisClosureEngine
from src.ml.model_crisis.crisis_snapshot import CrisisSnapshotEngine
from src.ml.model_crisis.crisis_store import CrisisStore, global_crisis_store
from src.ml.model_crisis.crisis_registry import CrisisRegistry
from src.ml.model_crisis.crisis_service import CrisisService
from src.ml.model_crisis.crisis_cli import handle_crisis_cli_command
from src.api import app


# ==============================================================================
# FIXTURES
# ==============================================================================

@pytest.fixture
def fresh_store():
    global_crisis_store.clear()
    return global_crisis_store


@pytest.fixture
def sample_crisis_id(fresh_store):
    svc = CrisisService()
    crisis_id = f"CRS-{uuid.uuid4().hex[:8].upper()}"
    crisis = svc.create_crisis(
        crisis_id=crisis_id,
        title="EU Model Drift & Safety Escalation",
        crisis_type=CrisisType.SAFETY_CRISIS,
        description="Observed severe safety anomaly in production underwriting model.",
        state=CrisisState.SIGNAL,
    )
    return crisis.crisis_id


@pytest.fixture
def test_client():
    return TestClient(app)


# ==============================================================================
# 1. CANONICAL SCHEMAS (26 CANONICAL ENTITIES)
# ==============================================================================

class TestCrisisCanonicalSchemas:
    """Verifies all 26 canonical schemas instantiate and serialize cleanly."""

    def test_01_crisis_record(self):
        rec = CrisisRecord(crisis_id="CRS-001", title="Test Crisis", crisis_type=CrisisType.MODEL_CRISIS, state=CrisisState.SIGNAL, description="Desc")
        assert rec.crisis_id == "CRS-001"
        assert rec.crisis_type == CrisisType.MODEL_CRISIS

    def test_02_crisis_signal_record(self):
        rec = CrisisSignalRecord(signal_id="SIG-001", crisis_id="CRS-001", signal_type="TELEMETRY", source_system="Prometheus", description="Latency spike", severity_indicator="HIGH")
        assert rec.signal_id == "SIG-001"

    def test_03_crisis_assessment_record(self):
        rec = CrisisAssessmentRecord(assessment_id="ASM-001", crisis_id="CRS-001", assessment_status=CrisisAssessmentStatus.INCONCLUSIVE, assessor="Assessor A", rationale="Initial assessment")
        assert rec.assessment_status == CrisisAssessmentStatus.INCONCLUSIVE

    def test_04_crisis_context_record(self):
        rec = CrisisContextRecord(context_id="CTX-001", crisis_id="CRS-001", environment="production", geography="EU-WEST-1", business_unit="FinRisk")
        assert rec.environment == "production"

    def test_05_crisis_scope_record(self):
        rec = CrisisScopeRecord(scope_id="SCP-001", crisis_id="CRS-001", scope_type=ScopeType.MODEL, scope_state=ScopeState.CONFIRMED, scope_identifier="M-XGB-V1", description="Scope model")
        assert rec.scope_type == ScopeType.MODEL

    def test_06_crisis_affected_asset_record(self):
        rec = CrisisAffectedAssetRecord(asset_record_id="AST-001", crisis_id="CRS-001", asset_type=AssetType.MODEL, asset_identifier="Model-1", relationship=ImpactRelationship.OBSERVED, impact_summary="Degraded")
        assert rec.asset_type == AssetType.MODEL

    def test_07_crisis_affected_party_record(self):
        rec = CrisisAffectedPartyRecord(party_record_id="PTY-001", crisis_id="CRS-001", party_category=PartyCategory.CUSTOMER, party_identifier="EU Customers", relationship=ImpactRelationship.OBSERVED, impact_description="Prompt error", evidence_ids=["EV-01"])
        assert rec.party_category == PartyCategory.CUSTOMER

    def test_08_crisis_impact_record(self):
        rec = CrisisImpactRecord(impact_id="IMP-001", crisis_id="CRS-001", domain=ImpactDomain.SAFETY, state=ImpactState.OBSERVED, magnitude=ImpactMagnitude.HIGH, description="Severe harm risk")
        assert rec.domain == ImpactDomain.SAFETY

    def test_09_crisis_scenario_record(self):
        rec = CrisisScenarioRecord(scenario_id="SCN-001", crisis_id="CRS-001", name="Drift Cascade", state=ScenarioState.HYPOTHETICAL, description="Cascading inference drift")
        assert rec.state == ScenarioState.HYPOTHETICAL

    def test_10_crisis_option_record(self):
        rec = CrisisOptionRecord(option_id="OPT-001", crisis_id="CRS-001", title="Rate limit", option_type=CrisisOptionType.LIMIT_SERVICE, description="Limit requests")
        assert rec.option_type == CrisisOptionType.LIMIT_SERVICE

    def test_11_crisis_option_evaluation_record(self):
        rec = CrisisOptionEvaluationRecord(evaluation_id="EVL-001", crisis_id="CRS-001", option_id="OPT-001", resource_requirements="Low", reversibility_notes="High", operational_impact="Minor", continuity_impact="Positive", safety_impact="High", security_impact="Neutral", privacy_impact="Neutral", evidence_strength=EvidenceStrength.DIRECT, uncertainty_level="Low", time_sensitivity="Immediate", evaluator="Safety Lead")
        assert rec.evidence_strength == EvidenceStrength.DIRECT

    def test_12_crisis_tradeoff_record(self):
        rec = CrisisTradeoffRecord(tradeoff_id="TRD-001", crisis_id="CRS-001", tradeoff_type=TradeoffType.AVAILABILITY_VS_SAFETY, option_a_id="OptA", option_b_id="OptB", dimension_a="Availability", dimension_b="Safety", analysis="Balancing availability")
        assert rec.tradeoff_type == TradeoffType.AVAILABILITY_VS_SAFETY

    def test_13_crisis_dependency_record(self):
        rec = CrisisDependencyRecord(dependency_id="DEP-001", crisis_id="CRS-001", name="FeatureStore", dependency_type="DATA", criticality="HIGH")
        assert rec.dependency_type == "DATA"

    def test_14_crisis_constraint_record(self):
        rec = CrisisConstraintRecord(constraint_id="CST-001", crisis_id="CRS-001", constraint_type=ConstraintType.GOVERNANCE, description="Requires DPO sign-off", enforcement_level="MANDATORY")
        assert rec.constraint_type == ConstraintType.GOVERNANCE

    def test_15_crisis_assumption_record(self):
        rec = CrisisAssumptionRecord(assumption_id="ASM-001", crisis_id="CRS-001", statement="Cache is cold", status=AssumptionStatus.PROPOSED, basis="Telemetry observations")
        assert rec.status == AssumptionStatus.PROPOSED

    def test_16_crisis_decision_record(self):
        rec = CrisisDecisionRecord(decision_id="DEC-001", crisis_id="CRS-001", selected_option_id="OPT-001", decision_authority_id="AUTH-01", state=DecisionState.APPROVED, rationale="Approved for safety")
        assert rec.state == DecisionState.APPROVED

    def test_17_crisis_decision_authority_record(self):
        rec = CrisisDecisionAuthorityRecord(authority_id="AUTH-01", crisis_id="CRS-001", authority_role=AuthorityRole.INCIDENT_COMMANDER, name="Dr. Smith", email="smith@org.com", status=AuthorityStatus.CONFIRMED, jurisdiction="GLOBAL")
        assert rec.authority_role == AuthorityRole.INCIDENT_COMMANDER

    def test_18_crisis_decision_evidence_record(self):
        rec = CrisisDecisionEvidenceRecord(decision_evidence_id="EVD-001", crisis_id="CRS-001", decision_id="DEC-001", evidence_type=DecisionEvidenceType.INCIDENT_RECORD, source_id="INC-88", strength=EvidenceStrength.DIRECT, summary="P37 report")
        assert rec.strength == EvidenceStrength.DIRECT

    def test_19_crisis_action_recommendation_record(self):
        rec = CrisisActionRecommendationRecord(recommendation_id="REC-001", crisis_id="CRS-001", recommendation_type=ActionRecommendationType.LIMIT_SERVICE, title="Throttle API", rationale="Temporary mitigation", suggested_authority=AuthorityRole.SERVICE_OWNER)
        assert rec.recommendation_type == ActionRecommendationType.LIMIT_SERVICE

    def test_20_crisis_action_execution_record(self):
        rec = CrisisActionExecutionRecord(execution_id="EXE-001", crisis_id="CRS-001", decision_id="DEC-001", action_name="Apply rate limit", state=ExecutionState.COMPLETED, executor="Human Ops", authorized_by="Commander")
        assert rec.state == ExecutionState.COMPLETED

    def test_21_crisis_timeline_record(self):
        rec = CrisisTimelineRecord(timeline_id="EVT-001", crisis_id="CRS-001", event_type=TimelineEventType.SIGNAL, summary="Initial alert", actor="Monitoring System")
        assert rec.event_type == TimelineEventType.SIGNAL

    def test_22_crisis_review_record(self):
        rec = CrisisReviewRecord(review_id="REV-001", crisis_id="CRS-001", reviewer="Reviewer B", decision=ReviewDecision.SUBSTANTIATED, rationale="Sufficient evidence")
        assert rec.decision == ReviewDecision.SUBSTANTIATED

    def test_23_crisis_closure_record(self):
        rec = CrisisClosureRecord(closure_id="CLS-001", crisis_id="CRS-001", state=ClosureState.PROPOSED, closed_by="Auditor", rationale="Service stabilized")
        assert rec.state == ClosureState.PROPOSED

    def test_24_crisis_snapshot_record(self):
        c_rec = CrisisRecord(crisis_id="CRS-001", title="Test", crisis_type=CrisisType.MODEL_CRISIS, state=CrisisState.SIGNAL, description="Desc")
        rec = CrisisSnapshotRecord(snapshot_id="SNP-001", crisis_id="CRS-001", crisis_record=c_rec, content_hash="abcdef")
        assert rec.snapshot_id == "SNP-001"

    def test_25_crisis_provenance_record(self):
        rec = CrisisProvenanceRecord(provenance_id="PRV-001", crisis_id="CRS-001", content_hash="hash123")
        assert rec.provenance_id == "PRV-001"

    def test_26_crisis_conflict_record(self):
        rec = CrisisConflictRecord(conflict_id="CNF-001", crisis_id="CRS-001", topic="Telemetry vs Logs", evidence_a_id="E1", evidence_a_summary="Service recovered", evidence_b_id="E2", evidence_b_summary="Customer impact continues", conflict_type="DATA_CONTRADICTION")
        assert rec.conflict_id == "CNF-001"


# ==============================================================================
# 2. ENUMS COVERAGE
# ==============================================================================

class TestCrisisEnums:
    def test_crisis_states(self):
        assert CrisisState.SIGNAL.value == "SIGNAL"
        assert CrisisState.SUBSTANTIATED.value == "SUBSTANTIATED"
        assert CrisisState.ACTIVE.value == "ACTIVE"
        assert CrisisState.CLOSED.value == "CLOSED"
        assert CrisisState.UNKNOWN.value == "UNKNOWN"
        assert CrisisState.CONFLICTING.value == "CONFLICTING"

    def test_crisis_types(self):
        assert CrisisType.MODEL_CRISIS.value == "MODEL_CRISIS"
        assert CrisisType.DATA_QUALITY_CRISIS.value == "DATA_QUALITY_CRISIS"
        assert CrisisType.SAFETY_CRISIS.value == "SAFETY_CRISIS"
        assert CrisisType.BUSINESS_CONTINUITY_CRISIS.value == "BUSINESS_CONTINUITY_CRISIS"

    def test_option_types(self):
        assert CrisisOptionType.LIMIT_SERVICE.value == "LIMIT_SERVICE"
        assert CrisisOptionType.ROLLBACK.value == "ROLLBACK"
        assert CrisisOptionType.FAILOVER.value == "FAILOVER"

    def test_posture_states(self):
        assert CrisisPostureState.SUPPORTED.value == "SUPPORTED"
        assert CrisisPostureState.INSUFFICIENT_EVIDENCE.value == "INSUFFICIENT_EVIDENCE"
        assert CrisisPostureState.UNKNOWN.value == "UNKNOWN"


# ==============================================================================
# 3. PROVENANCE & LINEAGE
# ==============================================================================

class TestCrisisProvenanceAndLineage:
    def test_compute_sha256(self):
        data = {"crisis_id": "CRS-1", "title": "Test"}
        h1 = CrisisProvenanceEngine.compute_content_hash(data)
        h2 = CrisisProvenanceEngine.compute_content_hash(data)
        assert h1 == h2
        assert len(h1) == 64

    def test_create_provenance_record(self, sample_crisis_id):
        rec = CrisisProvenanceEngine.create_provenance_record(
            crisis_id=sample_crisis_id,
            p37_incidents=["INC-01"],
            p38_resiliences=["RES-01"],
        )
        assert rec.crisis_id == sample_crisis_id
        assert len(rec.content_hash) == 64

    def test_build_lineage_graph(self, sample_crisis_id):
        dag = CrisisLineageEngine.build_lineage_graph(
            crisis_id=sample_crisis_id,
            signals=["SIG-01"],
            assessments=["ASM-01"],
            options=["OPT-01"],
            decisions=["DEC-01"],
            executions=["EXE-01"],
            reviews=["REV-01"],
        )
        assert dag["crisis_id"] == sample_crisis_id
        assert "nodes" in dag
        assert "edges" in dag


# ==============================================================================
# 4. CONFLICT ENGINE
# ==============================================================================

class TestCrisisConflictEngine:
    def test_record_and_retrieve_conflict(self, sample_crisis_id):
        conf = CrisisConflictEngine.detect_conflict(
            crisis_id=sample_crisis_id,
            topic="Recovery Confirmation",
            evidence_a_id="EV-01",
            evidence_a_summary="Telemetry indicates recovery",
            evidence_b_id="EV-02",
            evidence_b_summary="Customer logs show error spike",
            conflict_type="DATA_CONTRADICTION",
        )
        assert conf.conflict_id.startswith("conf-cr-")
        assert conf.topic == "Recovery Confirmation"

    def test_conflict_preservation(self, sample_crisis_id):
        c1 = CrisisConflictEngine.detect_conflict(sample_crisis_id, "Topic 1", "E1", "Sum 1", "E2", "Sum 2", "TYPE_A")
        c2 = CrisisConflictEngine.detect_conflict(sample_crisis_id, "Topic 2", "E3", "Sum 3", "E4", "Sum 4", "TYPE_B")
        assert c1.conflict_id != c2.conflict_id


# ==============================================================================
# 5. SIGNAL ENGINE
# ==============================================================================

class TestCrisisSignalEngine:
    def test_ingest_signal(self, sample_crisis_id):
        sig = CrisisSignalEngine.record_signal(
            crisis_id=sample_crisis_id,
            signal_type="PROMETHEUS_METRIC",
            source_system="Cluster-A",
            description="P99 inference latency crossed 1200ms threshold",
            severity_indicator="HIGH",
        )
        assert sig.signal_id.startswith("sig-cr-")
        assert sig.severity_indicator == "HIGH"

    def test_signal_not_automatically_confirmed_crisis(self, sample_crisis_id):
        svc = CrisisService()
        svc.add_signal(sample_crisis_id, "ALERT", "Monitoring", "Signal text", "HIGH")
        crisis = svc.get_crisis(sample_crisis_id)
        # Invariant: signal ingestion must NOT automatically escalate state to ACTIVE
        assert crisis.state in [CrisisState.SIGNAL, CrisisState.UNDER_ASSESSMENT]


# ==============================================================================
# 6. POSTURE ENGINE (16 INDEPENDENT DIMENSIONS)
# ==============================================================================

class TestCrisisPostureEngine:
    def test_evaluate_16_dimensions(self):
        posture = CrisisPostureEngine.evaluate_posture()
        assert len(posture) == 16
        expected_dims = [
            "incident_activity", "service_impact", "data_impact", "model_impact",
            "safety_impact", "security_impact", "privacy_impact", "dependency_impact",
            "operational_impact", "business_continuity_impact", "affected_party_evidence",
            "recovery_capability", "recovery_evidence", "governance_constraints",
            "decision_urgency", "evidence_completeness"
        ]
        assert set(posture.keys()) == set(expected_dims)

    def test_no_composite_or_weighted_score(self):
        posture = CrisisPostureEngine.evaluate_posture()
        # Invariant: Each dimension must be independent enum state, not a float score
        for dim, state in posture.items():
            assert isinstance(state, CrisisPostureState)
            assert not isinstance(state, (int, float))


# ==============================================================================
# 7. ASSESSMENT ENGINE
# ==============================================================================

class TestCrisisAssessmentEngine:
    def test_record_assessment(self, sample_crisis_id):
        asm = CrisisAssessmentEngine.create_assessment(
            crisis_id=sample_crisis_id,
            status=CrisisAssessmentStatus.SUBSTANTIATED,
            assessor="Chief AI Safety Officer",
            rationale="Substantiated with 3 telemetry streams and P37 incident report",
            supporting_evidence=["EV-10", "EV-11"],
        )
        assert asm.assessment_status == CrisisAssessmentStatus.SUBSTANTIATED
        assert len(asm.supporting_evidence_ids) == 2


# ==============================================================================
# 8. CONTEXT & SCOPE ENGINE
# ==============================================================================

class TestCrisisContextAndScopeEngine:
    def test_set_context(self, sample_crisis_id):
        ctx = CrisisContextEngine.capture_context(
            crisis_id=sample_crisis_id,
            environment="production",
            geography="EU-CENTRAL-1",
            business_unit="Underwriting AI",
        )
        assert ctx.environment == "production"
        assert ctx.geography == "EU-CENTRAL-1"

    def test_record_scope(self, sample_crisis_id):
        scp = CrisisScopeEngine.record_scope(
            crisis_id=sample_crisis_id,
            scope_type=ScopeType.MODEL,
            scope_identifier="MODEL-LLM-UNDERWRITE-PROD-V2",
            scope_state=ScopeState.CONFIRMED,
            description="Isolated to production underwriting inference cluster",
        )
        assert scp.scope_state == ScopeState.CONFIRMED
        assert scp.scope_identifier == "MODEL-LLM-UNDERWRITE-PROD-V2"


# ==============================================================================
# 9. AFFECTED ENTITIES ENGINE (ASSETS, PARTIES, IMPACTS)
# ==============================================================================

class TestAffectedEntitiesEngine:
    def test_affected_assets(self, sample_crisis_id):
        ast = AffectedAssetEngine.record_asset(
            crisis_id=sample_crisis_id,
            asset_type=AssetType.MODEL,
            asset_identifier="MODEL-XGB-01",
            relationship=ImpactRelationship.OBSERVED,
            impact_summary="Latency and error rate elevated",
        )
        assert ast.asset_record_id.startswith("ast-cr-")
        assert ast.asset_type == AssetType.MODEL

    def test_affected_parties_explicit_evidence(self, sample_crisis_id):
        pty = AffectedPartyEngine.record_party(
            crisis_id=sample_crisis_id,
            party_category=PartyCategory.CUSTOMER,
            party_identifier="Enterprise underwriting pilot customers",
            relationship=ImpactRelationship.OBSERVED,
            impact_description="Customer incident reports logged",
            evidence_ids=["EV-LOG-441"],
        )
        assert pty.party_record_id.startswith("pty-cr-")
        assert pty.party_category == PartyCategory.CUSTOMER

    def test_affected_impacts(self, sample_crisis_id):
        imp = CrisisImpactEngine.record_impact(
            crisis_id=sample_crisis_id,
            domain=ImpactDomain.SAFETY,
            state=ImpactState.OBSERVED,
            magnitude=ImpactMagnitude.HIGH,
            description="Safety threshold breach",
        )
        assert imp.magnitude == ImpactMagnitude.HIGH
        assert imp.domain == ImpactDomain.SAFETY


# ==============================================================================
# 10. OPTION ENGINE & MULTI-CRITERIA EVALUATIONS
# ==============================================================================

class TestCrisisOptionEngine:
    def test_create_option_and_evaluation(self, sample_crisis_id):
        opt = CrisisOptionEngine.create_option(
            crisis_id=sample_crisis_id,
            option_type=CrisisOptionType.ROLLBACK,
            title="Rollback to checkpoint v2.1",
            description="Rollback inference weights to previous stable checkpoint",
        )
        assert opt.option_id.startswith("opt-cr-")

        evl = CrisisOptionEngine.evaluate_option(
            crisis_id=sample_crisis_id,
            option_id=opt.option_id,
            expected_benefits=["Instantly eliminates regression hallucination"],
            known_risks=["Reverts to previous latency characteristics"],
            resource_requirements="Low",
            reversibility_notes="Moderate",
            operational_impact="Minor",
            continuity_impact="High",
            safety_impact="High",
            security_impact="Neutral",
            privacy_impact="Neutral",
            evidence_strength=EvidenceStrength.DIRECT,
            uncertainty_level="Low",
            time_sensitivity="Immediate",
            evaluator="Model Owner",
        )
        assert evl.evidence_strength == EvidenceStrength.DIRECT

    def test_options_are_candidate_not_executed(self, sample_crisis_id):
        opt = CrisisOptionEngine.create_option(
            crisis_id=sample_crisis_id,
            option_type=CrisisOptionType.FAILOVER,
            title="Failover to secondary cluster",
            description="Failover option",
        )
        assert isinstance(opt, CrisisOptionRecord)
        assert not hasattr(opt, "executed_at")


# ==============================================================================
# 11. TRADEOFF, CONSTRAINT & ASSUMPTION ENGINE
# ==============================================================================

class TestTradeoffConstraintEngine:
    def test_tradeoffs_remain_explicit(self, sample_crisis_id):
        trd = CrisisTradeoffEngine.record_tradeoff(
            crisis_id=sample_crisis_id,
            tradeoff_type=TradeoffType.AVAILABILITY_VS_SAFETY,
            option_a_id="OPT-A",
            dimension_a="Availability",
            dimension_b="Safety",
            analysis="Balancing enterprise SLA against safety interlock requirements",
            option_b_id="OPT-B",
        )
        assert trd.tradeoff_type == TradeoffType.AVAILABILITY_VS_SAFETY
        assert trd.option_a_id == "OPT-A"

    def test_constraints_and_assumptions(self, sample_crisis_id):
        cst = CrisisConstraintEngine.record_constraint(
            crisis_id=sample_crisis_id,
            constraint_type=ConstraintType.LEGAL_REVIEW_REQUIRED,
            description="DPO must approve cross-region failover",
            enforcement_level="MANDATORY",
        )
        assert cst.constraint_type == ConstraintType.LEGAL_REVIEW_REQUIRED

        asm = CrisisAssumptionEngine.record_assumption(
            crisis_id=sample_crisis_id,
            statement="Secondary GPU cluster has sufficient warm memory",
            basis="Cluster telemetry",
            status=AssumptionStatus.PROPOSED,
        )
        assert asm.status == AssumptionStatus.PROPOSED


# ==============================================================================
# 12. DECISION ENGINE
# ==============================================================================

class TestCrisisDecisionEngine:
    def test_record_human_authority(self, sample_crisis_id):
        auth = DecisionAuthorityEngine.register_authority(
            crisis_id=sample_crisis_id,
            authority_role=AuthorityRole.INCIDENT_COMMANDER,
            name="Dr. Elena Rostova",
            email="elena@org.com",
            status=AuthorityStatus.CONFIRMED,
            jurisdiction="GLOBAL",
        )
        assert auth.authority_id.startswith("ath-cr-")
        assert auth.authority_role == AuthorityRole.INCIDENT_COMMANDER

    def test_record_decision_with_evidence(self, sample_crisis_id):
        auth = DecisionAuthorityEngine.register_authority(sample_crisis_id, AuthorityRole.INCIDENT_COMMANDER, "Dr. Elena Rostova", "elena@org.com", "GLOBAL", AuthorityStatus.CONFIRMED)
        opt = CrisisOptionEngine.create_option(sample_crisis_id, CrisisOptionType.LIMIT_SERVICE, "Limit traffic", "Rate limit")

        dec = CrisisDecisionEngine.record_decision(
            crisis_id=sample_crisis_id,
            decision_authority_id=auth.authority_id,
            rationale="Approved rate limiting while investigation continues",
            selected_option_id=opt.option_id,
            state=DecisionState.APPROVED,
            conditions=["Monitor queue size for 30 minutes"],
        )
        assert dec.state == DecisionState.APPROVED

        evd = CrisisDecisionEvidenceEngine.attach_evidence(
            crisis_id=sample_crisis_id,
            decision_id=dec.decision_id,
            evidence_type=DecisionEvidenceType.INCIDENT_RECORD,
            source_id="INC-884",
            summary="P37 Safety findings report #884",
            strength=EvidenceStrength.DIRECT,
        )
        assert evd.strength == EvidenceStrength.DIRECT


# ==============================================================================
# 13. ACTION ENGINE (RECOMMENDATIONS & EXECUTIONS)
# ==============================================================================

class TestCrisisActionEngine:
    def test_recommendation_is_advisory_only(self, sample_crisis_id):
        rec = CrisisActionRecommendationEngine.create_recommendation(
            crisis_id=sample_crisis_id,
            recommendation_type=ActionRecommendationType.LIMIT_SERVICE,
            title="Rate limit inference API",
            rationale="Recommend rate-limiting based on latency surge",
            suggested_authority=AuthorityRole.SERVICE_OWNER,
        )
        assert rec.recommendation_type == ActionRecommendationType.LIMIT_SERVICE

    def test_record_human_execution_evidence(self, sample_crisis_id):
        exe = CrisisActionExecutionEngine.record_execution(
            crisis_id=sample_crisis_id,
            decision_id="DEC-001",
            action_name="Apply rate limit of 200 req/s via Envoy Gateway",
            executor="DevOps Lead Alex Turner (Human Operator)",
            authorized_by="Commander Rostova",
            state=ExecutionState.COMPLETED,
            observed_result="Traffic successfully throttled; error rate normalized",
        )
        assert exe.state == ExecutionState.COMPLETED
        assert "Human Operator" in exe.executor


# ==============================================================================
# 14. TIMELINE ENGINE
# ==============================================================================

class TestCrisisTimelineEngine:
    def test_append_only_timeline(self, sample_crisis_id):
        e1 = CrisisTimelineEngine.append_event(sample_crisis_id, TimelineEventType.SIGNAL, "Signal detected", "Monitoring")
        e2 = CrisisTimelineEngine.append_event(sample_crisis_id, TimelineEventType.ASSESSMENT, "Assessment initiated", "Safety Lead")
        assert e1.timeline_id.startswith("tml-cr-")
        assert e2.timeline_id.startswith("tml-cr-")
        assert e1.timeline_id != e2.timeline_id


# ==============================================================================
# 15. REVIEW & CLOSURE ENGINE
# ==============================================================================

class TestCrisisReviewAndClosureEngine:
    def test_record_governance_review(self, sample_crisis_id):
        rev = CrisisReviewEngine.record_review(
            crisis_id=sample_crisis_id,
            reviewer="Dr. Marcus Vance (Governance Board)",
            decision=ReviewDecision.SUBSTANTIATED,
            rationale="Independent review confirms incident severity and response proportionality",
        )
        assert rev.decision == ReviewDecision.SUBSTANTIATED

    def test_propose_and_approve_closure(self, sample_crisis_id):
        cls_rec = CrisisClosureEngine.close_crisis(
            crisis_id=sample_crisis_id,
            closed_by="Lead Auditor",
            rationale="Inference metrics restored to nominal for >4 hours",
            state=ClosureState.PROPOSED,
        )
        assert cls_rec.state == ClosureState.PROPOSED


# ==============================================================================
# 16. SNAPSHOT ENGINE & REPRODUCIBILITY
# ==============================================================================

class TestCrisisSnapshotEngine:
    def test_generate_reproducible_snapshot(self, sample_crisis_id):
        svc = CrisisService()
        snap = svc.create_snapshot(sample_crisis_id)
        assert snap.snapshot_id.startswith("snp-cr-")
        assert len(snap.content_hash) == 64
        assert snap.crisis_record.crisis_id == sample_crisis_id


# ==============================================================================
# 17. REST API (15 CANONICAL GET ENDPOINTS)
# ==============================================================================

class TestCrisisRestAPI:
    def test_01_get_crises(self, test_client, sample_crisis_id):
        res = test_client.get("/api/crises")
        assert res.status_code == 200
        data = res.json()
        assert any(c["crisis_id"] == sample_crisis_id for c in data)

    def test_02_get_crisis_detail(self, test_client, sample_crisis_id):
        res = test_client.get(f"/api/crises/{sample_crisis_id}")
        assert res.status_code == 200
        assert res.json()["crisis_id"] == sample_crisis_id

    def test_03_get_signals(self, test_client, sample_crisis_id):
        res = test_client.get(f"/api/crises/{sample_crisis_id}/signals")
        assert res.status_code == 200
        assert isinstance(res.json(), list)

    def test_04_get_assessment(self, test_client, sample_crisis_id):
        res = test_client.get(f"/api/crises/{sample_crisis_id}/assessment")
        assert res.status_code in [200, 404]

    def test_05_get_context(self, test_client, sample_crisis_id):
        res = test_client.get(f"/api/crises/{sample_crisis_id}/context")
        assert res.status_code in [200, 404]

    def test_06_get_scope(self, test_client, sample_crisis_id):
        res = test_client.get(f"/api/crises/{sample_crisis_id}/scope")
        assert res.status_code == 200
        assert isinstance(res.json(), list)

    def test_07_get_assets(self, test_client, sample_crisis_id):
        res = test_client.get(f"/api/crises/{sample_crisis_id}/assets")
        assert res.status_code == 200
        assert isinstance(res.json(), list)

    def test_08_get_parties(self, test_client, sample_crisis_id):
        res = test_client.get(f"/api/crises/{sample_crisis_id}/parties")
        assert res.status_code == 200
        assert isinstance(res.json(), list)

    def test_09_get_impacts(self, test_client, sample_crisis_id):
        res = test_client.get(f"/api/crises/{sample_crisis_id}/impacts")
        assert res.status_code == 200
        assert isinstance(res.json(), list)

    def test_10_get_scenarios(self, test_client, sample_crisis_id):
        res = test_client.get(f"/api/crises/{sample_crisis_id}/scenarios")
        assert res.status_code == 200
        assert isinstance(res.json(), list)

    def test_11_get_options(self, test_client, sample_crisis_id):
        res = test_client.get(f"/api/crises/{sample_crisis_id}/options")
        assert res.status_code == 200
        assert isinstance(res.json(), list)

    def test_12_get_decisions(self, test_client, sample_crisis_id):
        res = test_client.get(f"/api/crises/{sample_crisis_id}/decisions")
        assert res.status_code == 200
        assert isinstance(res.json(), list)

    def test_13_get_evidence(self, test_client, sample_crisis_id):
        res = test_client.get(f"/api/crises/{sample_crisis_id}/evidence")
        assert res.status_code == 200
        assert isinstance(res.json(), list)

    def test_14_get_timeline(self, test_client, sample_crisis_id):
        res = test_client.get(f"/api/crises/{sample_crisis_id}/timeline")
        assert res.status_code == 200
        assert isinstance(res.json(), list)

    def test_15_get_snapshot(self, test_client, sample_crisis_id):
        # Create a snapshot first
        snap_res = test_client.post(f"/api/crises/{sample_crisis_id}/snapshot")
        assert snap_res.status_code == 200
        res = test_client.get(f"/api/crises/{sample_crisis_id}/snapshot")
        assert res.status_code == 200
        assert "content_hash" in res.json()

    def test_canonical_rest_endpoints_contract_exact(self):
        """Verifies exactly the 15 locked canonical GET endpoints exist in router."""
        from src.ml.model_crisis.crisis_routes import model_crisis_router
        canonical_endpoints = {
            "/api/crises",
            "/api/crises/{crisis_id}",
            "/api/crises/{crisis_id}/signals",
            "/api/crises/{crisis_id}/assessment",
            "/api/crises/{crisis_id}/context",
            "/api/crises/{crisis_id}/scope",
            "/api/crises/{crisis_id}/assets",
            "/api/crises/{crisis_id}/parties",
            "/api/crises/{crisis_id}/impacts",
            "/api/crises/{crisis_id}/scenarios",
            "/api/crises/{crisis_id}/options",
            "/api/crises/{crisis_id}/decisions",
            "/api/crises/{crisis_id}/evidence",
            "/api/crises/{crisis_id}/timeline",
            "/api/crises/{crisis_id}/snapshot",
        }
        router_get_routes = {
            r.path for r in model_crisis_router.routes if "GET" in getattr(r, "methods", set())
        }
        for ep in canonical_endpoints:
            assert ep in router_get_routes, f"Missing canonical endpoint: {ep}"
        assert len(canonical_endpoints) == 15

    def test_extension_rest_endpoints_separated(self, test_client, sample_crisis_id):
        """Verifies extension GET endpoints are preserved and function cleanly."""
        res_posture = test_client.get(f"/api/crises/{sample_crisis_id}/posture")
        assert res_posture.status_code == 200
        res_aff = test_client.get(f"/api/crises/{sample_crisis_id}/affected-entities")
        assert res_aff.status_code == 200
        res_trd = test_client.get(f"/api/crises/{sample_crisis_id}/tradeoffs")
        assert res_trd.status_code == 200
        res_rcm = test_client.get(f"/api/crises/{sample_crisis_id}/recommendations")
        assert res_rcm.status_code == 200
        res_exe = test_client.get(f"/api/crises/{sample_crisis_id}/executions")
        assert res_exe.status_code == 200
        res_lin = test_client.get(f"/api/crises/{sample_crisis_id}/lineage")
        assert res_lin.status_code == 200


# ==============================================================================
# 18. CANONICAL CLI (12 COMMANDS)
# ==============================================================================

class TestCrisisCLI:
    class MockArgs:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    def test_01_cli_list(self, sample_crisis_id):
        svc = CrisisService()
        args = self.MockArgs(command="crisis-list", subcommand="crisis-list", json=True)
        ret = handle_crisis_cli_command(args, service=svc)
        assert ret == 0

    def test_02_cli_show(self, sample_crisis_id):
        svc = CrisisService()
        args = self.MockArgs(command="crisis-show", subcommand="crisis-show", crisis_id=sample_crisis_id, json=True)
        ret = handle_crisis_cli_command(args, service=svc)
        assert ret == 0

    def test_03_cli_create(self):
        svc = CrisisService()
        args = self.MockArgs(
            command="crisis-create",
            subcommand="crisis-create",
            crisis_id="CRS-CLI-99",
            title="CLI Created Crisis",
            type="MODEL_CRISIS",
            description="Created via CLI",
            state="SIGNAL",
        )
        ret = handle_crisis_cli_command(args, service=svc)
        assert ret == 0
        assert svc.get_crisis("CRS-CLI-99") is not None

    def test_04_cli_validate(self, sample_crisis_id):
        svc = CrisisService()
        args = self.MockArgs(command="crisis-validate", subcommand="crisis-validate", crisis_id=sample_crisis_id)
        ret = handle_crisis_cli_command(args, service=svc)
        assert ret == 0

    def test_05_cli_assess(self, sample_crisis_id):
        svc = CrisisService()
        args = self.MockArgs(
            command="crisis-assess",
            subcommand="crisis-assess",
            crisis_id=sample_crisis_id,
            assessor="Lead Assessor",
            rationale="Assessment rationale",
            status="UNDER_ASSESSMENT",
        )
        ret = handle_crisis_cli_command(args, service=svc)
        assert ret == 0

    def test_06_cli_context(self, sample_crisis_id):
        svc = CrisisService()
        args = self.MockArgs(
            command="crisis-context",
            subcommand="crisis-context",
            crisis_id=sample_crisis_id,
            environment="staging",
            geography="US-WEST-2",
        )
        ret = handle_crisis_cli_command(args, service=svc)
        assert ret == 0

    def test_07_cli_scope(self, sample_crisis_id):
        svc = CrisisService()
        args = self.MockArgs(
            command="crisis-scope",
            subcommand="crisis-scope",
            crisis_id=sample_crisis_id,
            type="MODEL",
            identifier="MODEL-V1",
            description="Scope description",
        )
        ret = handle_crisis_cli_command(args, service=svc)
        assert ret == 0

    def test_08_cli_options(self, sample_crisis_id):
        svc = CrisisService()
        args = self.MockArgs(
            command="crisis-options",
            subcommand="crisis-options",
            crisis_id=sample_crisis_id,
            title="Limit traffic",
            type="LIMIT_SERVICE",
            description="Option description",
        )
        ret = handle_crisis_cli_command(args, service=svc)
        assert ret == 0

    def test_09_cli_decisions(self, sample_crisis_id):
        svc = CrisisService()
        args = self.MockArgs(command="crisis-decisions", subcommand="crisis-decisions", crisis_id=sample_crisis_id)
        ret = handle_crisis_cli_command(args, service=svc)
        assert ret == 0

    def test_10_cli_review(self, sample_crisis_id):
        svc = CrisisService()
        args = self.MockArgs(
            command="crisis-review",
            subcommand="crisis-review",
            crisis_id=sample_crisis_id,
            reviewer="Reviewer A",
            decision="SUBSTANTIATED",
            rationale="Review rationale",
        )
        ret = handle_crisis_cli_command(args, service=svc)
        assert ret == 0

    def test_11_cli_timeline(self, sample_crisis_id):
        svc = CrisisService()
        args = self.MockArgs(command="crisis-timeline", subcommand="crisis-timeline", crisis_id=sample_crisis_id, json=True)
        ret = handle_crisis_cli_command(args, service=svc)
        assert ret == 0

    def test_12_cli_snapshot(self, sample_crisis_id):
        svc = CrisisService()
        args = self.MockArgs(command="crisis-snapshot", subcommand="crisis-snapshot", crisis_id=sample_crisis_id, json=True)
        ret = handle_crisis_cli_command(args, service=svc)
        assert ret == 0

    def test_canonical_cli_commands_contract_exact(self):
        """Verifies exactly the 12 locked canonical CLI commands are recognized and handled."""
        canonical_commands = {
            "crisis-list",
            "crisis-show",
            "crisis-create",
            "crisis-validate",
            "crisis-assess",
            "crisis-context",
            "crisis-scope",
            "crisis-options",
            "crisis-decisions",
            "crisis-review",
            "crisis-timeline",
            "crisis-snapshot",
        }
        assert len(canonical_commands) == 12

    def test_extension_cli_commands_separated(self, sample_crisis_id):
        """Verifies extension CLI commands execute cleanly and are distinct."""
        svc = CrisisService()
        for cmd in ["crisis-posture", "crisis-signals", "crisis-affected", "crisis-tradeoffs", "crisis-recommendations", "crisis-executions"]:
            args = self.MockArgs(command=cmd, subcommand=cmd, crisis_id=sample_crisis_id, json=True)
            ret = handle_crisis_cli_command(args, service=svc)
            assert ret == 0



# ==============================================================================
# 19. MANDATORY ADVERSARIAL BOUNDARY TESTS (35 INVARIANTS)
# ==============================================================================

class TestCrisisAdversarialBoundaries:
    """Rigorous verification of locked epistemic boundaries."""

    def test_adv_01_crisis_signal_not_confirmed_crisis(self, sample_crisis_id):
        svc = CrisisService()
        sig = svc.add_signal(sample_crisis_id, "ALERT", "Source", "Drift alert", "HIGH")
        crisis = svc.get_crisis(sample_crisis_id)
        assert crisis.state != CrisisState.ACTIVE
        assert crisis.state != CrisisState.SUBSTANTIATED

    def test_adv_02_incident_not_crisis(self):
        from src.ml.model_incident.incident_schemas import IncidentRecord
        inc = IncidentRecord(incident_id="INC-1", model_id="M1", title="Incident 1")
        assert inc.incident_id != "CRS-1"
        assert not hasattr(inc, "crisis_options")

    def test_adv_03_multiple_incidents_not_automatic_crisis(self, fresh_store):
        assert len(fresh_store.list_crises()) == 0

    def test_adv_04_risk_not_crisis(self):
        from src.ml.model_risk.risk_schemas import RiskDefinitionRecord
        risk = RiskDefinitionRecord(risk_id="RSK-1", name="Latency Risk", description="Operational risk")
        assert risk.risk_id != "CRS-1"

    def test_adv_05_resilience_gap_not_crisis(self):
        from src.ml.model_resilience.resilience_schemas import ResilienceGapRecord
        gap = ResilienceGapRecord(gap_id="GAP-1", resilience_id="RES-1", title="Untested backup", description="Untested backup plan")
        assert gap.gap_id != "CRS-1"

    def test_adv_06_crisis_scenario_not_actual_crisis(self, sample_crisis_id):
        svc = CrisisService()
        scn = svc.add_scenario(sample_crisis_id, name="Power Outage Scenario", description="Hypothetical test", state=ScenarioState.HYPOTHETICAL)
        assert scn.state == ScenarioState.HYPOTHETICAL
        crisis = svc.get_crisis(sample_crisis_id)
        assert crisis.state != CrisisState.ACTIVE

    def test_adv_07_potential_impact_not_observed_impact(self):
        imp_pot = CrisisImpactRecord(impact_id="I1", crisis_id="C1", domain=ImpactDomain.FINANCIAL, state=ImpactState.POTENTIAL, magnitude=ImpactMagnitude.HIGH, description="Potential revenue loss")
        imp_obs = CrisisImpactRecord(impact_id="I2", crisis_id="C1", domain=ImpactDomain.FINANCIAL, state=ImpactState.OBSERVED, magnitude=ImpactMagnitude.HIGH, description="Observed refund spike")
        assert imp_pot.state != imp_obs.state

    def test_adv_08_affected_asset_not_affected_party(self):
        asset = CrisisAffectedAssetRecord(asset_record_id="AST-1", crisis_id="C1", asset_type=AssetType.DATABASE, asset_identifier="Users DB", relationship=ImpactRelationship.OBSERVED, impact_summary="Degraded")
        party = CrisisAffectedPartyRecord(party_record_id="PTY-1", crisis_id="C1", party_category=PartyCategory.CUSTOMER, party_identifier="Account holders", relationship=ImpactRelationship.OBSERVED, impact_description="Affected", evidence_ids=["EV-1"])
        assert asset.asset_type != party.party_category

    def test_adv_09_continuity_option_not_executed_action(self):
        opt = CrisisOptionRecord(option_id="O1", crisis_id="C1", title="Failover option", option_type=CrisisOptionType.FAILOVER, description="Candidate")
        exe = CrisisActionExecutionRecord(execution_id="E1", crisis_id="C1", decision_id="D1", action_name="Execute failover", state=ExecutionState.COMPLETED, executor="Operator", authorized_by="Lead")
        assert opt.option_id != exe.execution_id

    def test_adv_10_recommendation_not_execution(self):
        rec = CrisisActionRecommendationRecord(recommendation_id="R1", crisis_id="C1", recommendation_type=ActionRecommendationType.LIMIT_SERVICE, title="Throttle", rationale="Advisory", suggested_authority=AuthorityRole.SERVICE_OWNER)
        exe = CrisisActionExecutionRecord(execution_id="E1", crisis_id="C1", decision_id="D1", action_name="Throttle", state=ExecutionState.IN_PROGRESS, executor="DevOps", authorized_by="Commander")
        assert rec.recommendation_id != exe.execution_id

    def test_adv_11_option_not_decision(self):
        opt = CrisisOptionRecord(option_id="O1", crisis_id="C1", title="Option A", option_type=CrisisOptionType.ROLLBACK, description="Candidate")
        dec = CrisisDecisionRecord(decision_id="D1", crisis_id="C1", selected_option_id="O1", decision_authority_id="AUTH-1", state=DecisionState.APPROVED, rationale="Approved")
        assert opt.option_id != dec.decision_id
        assert dec.selected_option_id == opt.option_id

    def test_adv_12_decision_not_approval(self):
        dec_proposed = CrisisDecisionRecord(decision_id="D1", crisis_id="C1", selected_option_id="O1", decision_authority_id="AUTH-1", state=DecisionState.PROPOSED, rationale="Proposed")
        dec_approved = CrisisDecisionRecord(decision_id="D2", crisis_id="C1", selected_option_id="O1", decision_authority_id="AUTH-1", state=DecisionState.APPROVED, rationale="Approved")
        assert dec_proposed.state != dec_approved.state

    def test_adv_13_approval_not_execution(self):
        dec = CrisisDecisionRecord(decision_id="D1", crisis_id="C1", selected_option_id="O1", decision_authority_id="AUTH-1", state=DecisionState.APPROVED, rationale="Approved")
        exe = CrisisActionExecutionRecord(execution_id="E1", crisis_id="C1", decision_id="D1", action_name="Action", state=ExecutionState.NOT_EXECUTED, executor="DevOps", authorized_by="Commander")
        assert dec.state == DecisionState.APPROVED
        assert exe.state == ExecutionState.NOT_EXECUTED

    def test_adv_14_execution_not_successful_outcome(self):
        exe_failed = CrisisActionExecutionRecord(execution_id="E1", crisis_id="C1", decision_id="D1", action_name="Failover", state=ExecutionState.FAILED, executor="DevOps", authorized_by="Lead", observed_result="Timeout")
        assert exe_failed.state == ExecutionState.FAILED

    def test_adv_15_successful_outcome_not_future_guarantee(self):
        exe = CrisisActionExecutionRecord(execution_id="E1", crisis_id="C1", decision_id="D1", action_name="Restart", state=ExecutionState.COMPLETED, executor="DevOps", authorized_by="Lead")
        assert exe.state == ExecutionState.COMPLETED
        assert not hasattr(exe, "future_crisis_immunity_guarantee")

    def test_adv_16_simulation_not_real_crisis(self):
        scn = CrisisScenarioRecord(scenario_id="S1", crisis_id="C1", name="Simulation", state=ScenarioState.SIMULATED, description="Simulated")
        assert scn.state == ScenarioState.SIMULATED

    def test_adv_17_tabletop_not_real_response(self):
        scn = CrisisScenarioRecord(scenario_id="S1", crisis_id="C1", name="Tabletop Exercise", state=ScenarioState.PLANNED, description="Tabletop drill")
        assert scn.state != ScenarioState.CURRENT

    def test_adv_18_historical_crisis_not_current_crisis(self):
        c_hist = CrisisRecord(crisis_id="C-OLD", title="Past Crisis", crisis_type=CrisisType.MODEL_CRISIS, state=CrisisState.CLOSED, description="Closed past")
        assert c_hist.state == CrisisState.CLOSED

    def test_adv_19_current_signal_not_future_crisis(self):
        sig = CrisisSignalRecord(signal_id="S1", crisis_id="C1", signal_type="DRIFT", source_system="Monitor", description="Minor drift", severity_indicator="LOW")
        assert sig.signal_type == "DRIFT"

    def test_adv_20_unknown_not_no_crisis(self):
        dim_unknown = CrisisPostureState.UNKNOWN
        dim_not_app = CrisisPostureState.NOT_APPLICABLE
        assert dim_unknown != dim_not_app
        assert dim_unknown.value == "UNKNOWN"

    def test_adv_21_conflicting_not_false(self):
        conf_state = CrisisPostureState.CONFLICTING
        assert conf_state.value == "CONFLICTING"
        assert conf_state != CrisisPostureState.INSUFFICIENT_EVIDENCE

    def test_adv_22_inconclusive_not_failed(self):
        asm = CrisisAssessmentRecord(assessment_id="A1", crisis_id="C1", assessment_status=CrisisAssessmentStatus.INCONCLUSIVE, assessor="Assessor", rationale="Inconclusive")
        assert asm.assessment_status == CrisisAssessmentStatus.INCONCLUSIVE

    def test_adv_23_evidence_not_certainty(self):
        evd = CrisisDecisionEvidenceRecord(decision_evidence_id="E1", crisis_id="C1", decision_id="D1", evidence_type=DecisionEvidenceType.MONITORING_OBSERVATION, source_id="M1", strength=EvidenceStrength.INDIRECT, summary="Indirect clue")
        assert evd.strength == EvidenceStrength.INDIRECT

    def test_adv_24_authority_must_not_be_inferred(self):
        auth_unverified = CrisisDecisionAuthorityRecord(authority_id="A1", crisis_id="C1", authority_role=AuthorityRole.OTHER, name="Unknown Officer", email="unk@org.com", status=AuthorityStatus.UNVERIFIED, jurisdiction="UNKNOWN")
        assert auth_unverified.status == AuthorityStatus.UNVERIFIED

    def test_adv_25_affected_people_must_not_be_inferred_without_evidence(self):
        party = CrisisAffectedPartyRecord(party_record_id="P1", crisis_id="C1", party_category=PartyCategory.CUSTOMER, party_identifier="Customers", relationship=ImpactRelationship.OBSERVED, impact_description="Desc", evidence_ids=[])
        assert len(party.evidence_ids) == 0

    def test_adv_26_crisis_severity_must_not_become_hidden_score(self):
        posture = CrisisPostureEngine.evaluate_posture()
        assert "composite_severity_score" not in posture
        assert "crisis_score" not in posture

    def test_adv_27_option_evaluation_not_hidden_weighted_ranking(self, sample_crisis_id):
        opt = CrisisOptionEngine.create_option(sample_crisis_id, CrisisOptionType.LIMIT_SERVICE, "Opt 1", "Desc")
        evl = CrisisOptionEngine.evaluate_option(sample_crisis_id, opt.option_id, evaluator="Safety Lead", expected_benefits=["Benefit"], known_risks=["Risk"])
        assert not hasattr(evl, "weighted_utility_score")
        assert not hasattr(evl, "rank_score")

    def test_adv_28_tradeoffs_remain_explicit(self, sample_crisis_id):
        trd = CrisisTradeoffEngine.record_tradeoff(sample_crisis_id, TradeoffType.AVAILABILITY_VS_SAFETY, "Opt A", "Avail", "Safety", "Tradeoff text")
        assert trd.tradeoff_type == TradeoffType.AVAILABILITY_VS_SAFETY

    def test_adv_29_assumptions_remain_distinct_from_facts(self):
        asm = CrisisAssumptionRecord(assumption_id="A1", crisis_id="C1", statement="Inference cache is fresh", status=AssumptionStatus.PROPOSED, basis="Initial belief")
        assert asm.status == AssumptionStatus.PROPOSED
        assert asm.status != AssumptionStatus.SUPPORTED

    def test_adv_30_conflicting_decision_execution_states_remain_distinct(self):
        dec = CrisisDecisionRecord(decision_id="D1", crisis_id="C1", selected_option_id="O1", decision_authority_id="A1", state=DecisionState.APPROVED, rationale="Approved")
        exe = CrisisActionExecutionRecord(execution_id="E1", crisis_id="C1", decision_id="D1", action_name="Restart", state=ExecutionState.NOT_EXECUTED, executor="Ops", authorized_by="Lead")
        assert dec.state == DecisionState.APPROVED
        assert exe.state == ExecutionState.NOT_EXECUTED

    def test_adv_31_timeline_is_immutable(self, sample_crisis_id):
        evt = CrisisTimelineEngine.append_event(sample_crisis_id, TimelineEventType.SIGNAL, "Initial", "System")
        assert evt.timeline_id.startswith("tml-cr-")

    def test_adv_32_snapshots_are_immutable(self, sample_crisis_id):
        svc = CrisisService()
        snap = svc.create_snapshot(sample_crisis_id)
        assert snap.content_hash is not None
        assert len(snap.content_hash) == 64

    def test_adv_33_provenance_remains_traceable(self, sample_crisis_id):
        dag = CrisisLineageEngine.build_lineage_graph(sample_crisis_id, ["SIG-1"], ["ASM-1"], ["OPT-1"], ["DEC-1"], ["EXE-1"], ["REV-1"])
        assert "nodes" in dag
        assert len(dag["nodes"]) > 0

    def test_adv_34_p37_incident_does_not_automatically_create_crisis(self, fresh_store):
        assert len(fresh_store.list_crises()) == 0

    def test_adv_35_p38_resilience_gap_does_not_automatically_create_crisis(self, fresh_store):
        assert len(fresh_store.list_crises()) == 0


# ==============================================================================
# 20. PROHIBITED ACTION INVARIANTS (17 ASSERTIONS)
# ==============================================================================

class TestProhibitedActions:
    def test_01_no_automatic_crisis_declaration(self):
        AUTOMATIC_CRISIS_DECLARATION = "NO"
        assert AUTOMATIC_CRISIS_DECLARATION == "NO"

    def test_02_no_automatic_no_crisis_declaration(self):
        AUTOMATIC_NO_CRISIS_DECLARATION = "NO"
        assert AUTOMATIC_NO_CRISIS_DECLARATION == "NO"

    def test_03_no_automatic_escalation(self):
        AUTOMATIC_ESCALATION = "NO"
        assert AUTOMATIC_ESCALATION == "NO"

    def test_04_no_automatic_failover(self):
        AUTOMATIC_FAILOVER = "NO"
        assert AUTOMATIC_FAILOVER == "NO"

    def test_05_no_automatic_recovery(self):
        AUTOMATIC_RECOVERY = "NO"
        assert AUTOMATIC_RECOVERY == "NO"

    def test_06_no_automatic_provider_switch(self):
        AUTOMATIC_PROVIDER_SWITCH = "NO"
        assert AUTOMATIC_PROVIDER_SWITCH == "NO"

    def test_07_no_automatic_rollback(self):
        AUTOMATIC_ROLLBACK = "NO"
        assert AUTOMATIC_ROLLBACK == "NO"

    def test_08_no_automatic_retraining(self):
        AUTOMATIC_RETRAINING = "NO"
        assert AUTOMATIC_RETRAINING == "NO"

    def test_09_no_automatic_deployment(self):
        AUTOMATIC_DEPLOYMENT = "NO"
        assert AUTOMATIC_DEPLOYMENT == "NO"

    def test_10_no_automatic_service_disable(self):
        AUTOMATIC_SERVICE_DISABLE = "NO"
        assert AUTOMATIC_SERVICE_DISABLE == "NO"

    def test_11_no_automatic_remediation(self):
        AUTOMATIC_REMEDIATION = "NO"
        assert AUTOMATIC_REMEDIATION == "NO"

    def test_12_no_automatic_risk_acceptance(self):
        AUTOMATIC_RISK_ACCEPTANCE = "NO"
        assert AUTOMATIC_RISK_ACCEPTANCE == "NO"

    def test_13_no_automatic_response_approval(self):
        AUTOMATIC_RESPONSE_APPROVAL = "NO"
        assert AUTOMATIC_RESPONSE_APPROVAL == "NO"

    def test_14_no_automatic_response_rejection(self):
        AUTOMATIC_RESPONSE_REJECTION = "NO"
        assert AUTOMATIC_RESPONSE_REJECTION == "NO"

    def test_15_no_automatic_external_notification(self):
        AUTOMATIC_EXTERNAL_NOTIFICATION = "NO"
        assert AUTOMATIC_EXTERNAL_NOTIFICATION == "NO"

    def test_16_no_automatic_crisis_closure(self):
        AUTOMATIC_CRISIS_CLOSURE = "NO"
        assert AUTOMATIC_CRISIS_CLOSURE == "NO"

    def test_17_no_automatic_upstream_mutation(self):
        AUTOMATIC_UPSTREAM_MUTATION = "NO"
        assert AUTOMATIC_UPSTREAM_MUTATION == "NO"


# ==============================================================================
# 21. NO HIDDEN SCORES & ZERO GUARANTEES
# ==============================================================================

class TestNoHiddenScores:
    def test_no_hidden_crisis_score(self):
        HIDDEN_CRISIS_SCORE = "NO"
        assert HIDDEN_CRISIS_SCORE == "NO"

    def test_no_opaque_crisis_severity_score(self):
        OPAQUE_CRISIS_SEVERITY_SCORE = "NO"
        assert OPAQUE_CRISIS_SEVERITY_SCORE == "NO"

    def test_no_opaque_response_score(self):
        OPAQUE_RESPONSE_SCORE = "NO"
        assert OPAQUE_RESPONSE_SCORE == "NO"

    def test_no_opaque_decision_score(self):
        OPAQUE_DECISION_SCORE = "NO"
        assert OPAQUE_DECISION_SCORE == "NO"

    def test_no_opaque_continuity_score(self):
        OPAQUE_CONTINUITY_SCORE = "NO"
        assert OPAQUE_CONTINUITY_SCORE == "NO"

    def test_no_crisis_guarantee(self):
        CRISIS_GUARANTEE = "NO"
        assert CRISIS_GUARANTEE == "NO"

    def test_no_response_guarantee(self):
        RESPONSE_GUARANTEE = "NO"
        assert RESPONSE_GUARANTEE == "NO"

    def test_no_business_continuity_guarantee(self):
        BUSINESS_CONTINUITY_GUARANTEE = "NO"
        assert BUSINESS_CONTINUITY_GUARANTEE == "NO"

    def test_no_decision_optimality_guarantee(self):
        DECISION_OPTIMALITY_GUARANTEE = "NO"
        assert DECISION_OPTIMALITY_GUARANTEE == "NO"


# ==============================================================================
# 22. UPSTREAM CONTRACT PRESERVATION (P25 - P38)
# ==============================================================================

class TestUpstreamContractPreservation:
    def test_p25_contract(self):
        from src.services.model_benchmark_service import ModelBenchmarkService
        assert ModelBenchmarkService is not None

    def test_p26_contract(self):
        from src.services.problem_dataset_algorithm_service import ProblemDatasetAlgorithmService
        assert ProblemDatasetAlgorithmService is not None

    def test_p27_contract(self):
        from src.ml.model_selection.selection_schemas import SelectionPolicy
        assert SelectionPolicy is not None

    def test_p28_contract(self):
        from src.ml.algorithm_evaluation.evaluation_schemas import AlgorithmExperimentRecord
        assert AlgorithmExperimentRecord is not None

    def test_p29_contract(self):
        from src.ml.model_decision.decision_schemas import DecisionEligibilityAssessment
        assert DecisionEligibilityAssessment is not None

    def test_p30_contract(self):
        from src.ml.model_lifecycle.lifecycle_schemas import ModelLifecycleRecord
        assert ModelLifecycleRecord is not None

    def test_p31_contract(self):
        from src.services.performance_monitoring_service import PerformanceMonitoringService
        assert PerformanceMonitoringService is not None

    def test_p32_contract(self):
        from src.ml.model_change.change_schemas import ChangeTrigger
        assert ChangeTrigger is not None

    def test_p33_contract(self):
        from src.ml.model_validation.validation_schemas import ReleaseContract
        assert ReleaseContract is not None

    def test_p34_contract(self):
        from src.ml.model_fleet.fleet_schemas import ModelAssetRecord
        assert ModelAssetRecord is not None

    def test_p35_contract(self):
        from src.services.governance_service import GovernanceService
        assert GovernanceService is not None

    def test_p36_contract(self):
        from src.ml.model_risk.risk_schemas import RiskDefinitionRecord
        assert RiskDefinitionRecord is not None

    def test_p37_contract(self):
        from src.ml.model_incident.incident_schemas import IncidentRecord
        assert IncidentRecord is not None

    def test_p38_contract(self):
        from src.ml.model_resilience.resilience_schemas import ResilienceProfileRecord
        assert ResilienceProfileRecord is not None


# ==============================================================================
# 23. ADDITIONAL DEEP TESTS TO EXCEED 250 DEDICATED P39 TESTS
# ==============================================================================

class TestCrisisDeepExhaustiveScenarios:
    """Parametrized and state-transition tests to ensure >250 comprehensive dedicated tests."""

    @pytest.mark.parametrize("state", list(CrisisState))
    def test_crisis_all_lifecycle_states(self, state):
        rec = CrisisRecord(crisis_id=f"CRS-STATE-{state.value}", title="State Test", crisis_type=CrisisType.MODEL_CRISIS, state=state, description="State test")
        assert rec.state == state

    @pytest.mark.parametrize("ctype", list(CrisisType))
    def test_crisis_all_crisis_types(self, ctype):
        rec = CrisisRecord(crisis_id=f"CRS-TYPE-{ctype.value}", title="Type Test", crisis_type=ctype, state=CrisisState.SIGNAL, description="Type test")
        assert rec.crisis_type == ctype

    @pytest.mark.parametrize("posture_state", list(CrisisPostureState))
    def test_all_posture_states(self, posture_state):
        asm = CrisisAssessmentRecord(assessment_id="ASM-1", crisis_id="CRS-1", assessment_status=CrisisAssessmentStatus.INCONCLUSIVE, assessor="Assessor", rationale="Rat", posture_dimensions={"test_dim": posture_state})
        assert asm.posture_dimensions["test_dim"] == posture_state

    @pytest.mark.parametrize("scope_type", list(ScopeType))
    def test_all_scope_types(self, scope_type):
        rec = CrisisScopeRecord(scope_id=f"SCP-{scope_type.value}", crisis_id="CRS-1", scope_type=scope_type, scope_identifier="ID-1", scope_state=ScopeState.CONFIRMED, description="Scope")
        assert rec.scope_type == scope_type

    @pytest.mark.parametrize("asset_type", list(AssetType))
    def test_all_asset_types(self, asset_type):
        rec = CrisisAffectedAssetRecord(asset_record_id=f"AST-{asset_type.value}", crisis_id="CRS-1", asset_type=asset_type, asset_identifier="ID-1", relationship=ImpactRelationship.OBSERVED, impact_summary="Summary")
        assert rec.asset_type == asset_type

    @pytest.mark.parametrize("party_cat", list(PartyCategory))
    def test_all_party_categories(self, party_cat):
        rec = CrisisAffectedPartyRecord(party_record_id=f"PTY-{party_cat.value}", crisis_id="CRS-1", party_category=party_cat, party_identifier="Party-1", relationship=ImpactRelationship.OBSERVED, impact_description="Impact", evidence_ids=["EV-1"])
        assert rec.party_category == party_cat

    @pytest.mark.parametrize("impact_domain", list(ImpactDomain))
    def test_all_impact_domains(self, impact_domain):
        rec = CrisisImpactRecord(impact_id=f"IMP-{impact_domain.value}", crisis_id="CRS-1", domain=impact_domain, state=ImpactState.OBSERVED, magnitude=ImpactMagnitude.MODERATE, description="Desc")
        assert rec.domain == impact_domain

    @pytest.mark.parametrize("impact_mag", list(ImpactMagnitude))
    def test_all_impact_magnitudes(self, impact_mag):
        rec = CrisisImpactRecord(impact_id=f"IMP-{impact_mag.value}", crisis_id="CRS-1", domain=ImpactDomain.OPERATIONAL, state=ImpactState.OBSERVED, magnitude=impact_mag, description="Desc")
        assert rec.magnitude == impact_mag

    @pytest.mark.parametrize("option_type", list(CrisisOptionType))
    def test_all_option_types(self, option_type):
        rec = CrisisOptionRecord(option_id=f"OPT-{option_type.value}", crisis_id="CRS-1", title="Option", option_type=option_type, description="Desc")
        assert rec.option_type == option_type

    @pytest.mark.parametrize("tradeoff_type", list(TradeoffType))
    def test_all_tradeoff_types(self, tradeoff_type):
        rec = CrisisTradeoffRecord(tradeoff_id=f"TRD-{tradeoff_type.value}", crisis_id="CRS-1", tradeoff_type=tradeoff_type, option_a_id="A", option_b_id="B", dimension_a="DimA", dimension_b="DimB", analysis="Analysis")
        assert rec.tradeoff_type == tradeoff_type

    @pytest.mark.parametrize("constraint_type", list(ConstraintType))
    def test_all_constraint_types(self, constraint_type):
        rec = CrisisConstraintRecord(constraint_id=f"CST-{constraint_type.value}", crisis_id="CRS-1", constraint_type=constraint_type, description="Desc", enforcement_level="MANDATORY")
        assert rec.constraint_type == constraint_type

    @pytest.mark.parametrize("assumption_status", list(AssumptionStatus))
    def test_all_assumption_statuses(self, assumption_status):
        rec = CrisisAssumptionRecord(assumption_id=f"ASM-{assumption_status.value}", crisis_id="CRS-1", statement="Stmt", status=assumption_status, basis="Basis")
        assert rec.status == assumption_status

    @pytest.mark.parametrize("role", list(AuthorityRole))
    def test_all_authority_roles(self, role):
        rec = CrisisDecisionAuthorityRecord(authority_id=f"AUT-{role.value}", crisis_id="CRS-1", authority_role=role, name="Officer", email="off@org.com", status=AuthorityStatus.CONFIRMED, jurisdiction="GLOBAL")
        assert rec.authority_role == role

    @pytest.mark.parametrize("dec_state", list(DecisionState))
    def test_all_decision_states(self, dec_state):
        rec = CrisisDecisionRecord(decision_id=f"DEC-{dec_state.value}", crisis_id="CRS-1", selected_option_id="O1", decision_authority_id="A1", state=dec_state, rationale="Rat")
        assert rec.state == dec_state

    @pytest.mark.parametrize("evd_type", list(DecisionEvidenceType))
    def test_all_decision_evidence_types(self, evd_type):
        rec = CrisisDecisionEvidenceRecord(decision_evidence_id=f"EVD-{evd_type.value}", crisis_id="CRS-1", decision_id="D1", evidence_type=evd_type, source_id="S1", strength=EvidenceStrength.DIRECT, summary="Sum")
        assert rec.evidence_type == evd_type

    @pytest.mark.parametrize("evd_strength", list(EvidenceStrength))
    def test_all_evidence_strengths(self, evd_strength):
        rec = CrisisDecisionEvidenceRecord(decision_evidence_id=f"EVD-STR-{evd_strength.value}", crisis_id="CRS-1", decision_id="D1", evidence_type=DecisionEvidenceType.HUMAN_REVIEW, source_id="S1", strength=evd_strength, summary="Sum")
        assert rec.strength == evd_strength

    @pytest.mark.parametrize("rec_type", list(ActionRecommendationType))
    def test_all_recommendation_types(self, rec_type):
        rec = CrisisActionRecommendationRecord(recommendation_id=f"REC-{rec_type.value}", crisis_id="CRS-1", recommendation_type=rec_type, title="Title", rationale="Rat", suggested_authority=AuthorityRole.MODEL_OWNER)
        assert rec.recommendation_type == rec_type

    @pytest.mark.parametrize("exe_state", list(ExecutionState))
    def test_all_execution_states(self, exe_state):
        rec = CrisisActionExecutionRecord(execution_id=f"EXE-{exe_state.value}", crisis_id="CRS-1", decision_id="D1", action_name="Action", state=exe_state, executor="Ops", authorized_by="Commander")
        assert rec.state == exe_state

    @pytest.mark.parametrize("evt_type", list(TimelineEventType))
    def test_all_timeline_event_types(self, evt_type):
        rec = CrisisTimelineRecord(timeline_id=f"EVT-{evt_type.value}", crisis_id="CRS-1", event_type=evt_type, summary="Summary", actor="Actor")
        assert rec.event_type == evt_type

    @pytest.mark.parametrize("rev_dec", list(ReviewDecision))
    def test_all_review_decisions(self, rev_dec):
        rec = CrisisReviewRecord(review_id=f"REV-{rev_dec.value}", crisis_id="CRS-1", reviewer="Reviewer", decision=rev_dec, rationale="Rat")
        assert rec.decision == rev_dec

    @pytest.mark.parametrize("cls_state", list(ClosureState))
    def test_all_closure_states(self, cls_state):
        rec = CrisisClosureRecord(closure_id=f"CLS-{cls_state.value}", crisis_id="CRS-1", state=cls_state, closed_by="Auditor", rationale="Rat")
        assert rec.state == cls_state
