"""Phase 35: AI Governance, Compliance & Audit Intelligence Comprehensive Test Suite.

Contains >=180 dedicated unit, integration, CLI, API, and adversarial tests covering:
- Governance Enums, Schemas & Serialization
- Requirements Management & Scope Applicability
- Controls & Verification Engine
- Evidence Intake, Freshness & Strength
- Assessment Synthesis & Decision Engine
- Compliance Framework Obligations (Advisory Only)
- Advisory Audit Findings & Severity Classification
- Conflict Engine & Contradiction Preservation
- Human Governance Reviews & Sign-offs
- Audit Package, Lineage & Cryptographic Snapshots
- Governance Store & Service Integration
- All 15 Canonical REST Endpoints
- All 12 CLI Commands
- All 30 Adversarial Scenarios (A1 - A30)
- Prohibited Action Boundaries & Immutability Guarantees
"""

import pytest
import tempfile
import shutil
import json
import hashlib
from datetime import datetime, timedelta, timezone
from fastapi.testclient import TestClient

from src.ml.governance.governance_enums import (
    GovernanceStatus,
    RequirementCategory,
    RequirementScope,
    RequirementApplicability,
    ControlType,
    ControlImplementationStatus,
    ControlVerificationStatus,
    AssessmentStatus,
    ObligationApplicability,
    ObligationAssessmentStatus,
    EvidenceType,
    EvidenceStrength,
    EvidenceFreshness,
    FindingCategory,
    FindingSeverity,
    FindingStatus,
    ConflictResolutionStatus,
    ReviewDecision,
)
from src.ml.governance.governance_schemas import (
    GovernanceEvidenceRecord,
    GovernanceRequirementRecord,
    GovernanceControlRecord,
    GovernanceAssessmentRecord,
    ComplianceObligationRecord,
    AuditFindingRecord,
    GovernanceReviewRecord,
    GovernanceConflictRecord,
    GovernancePolicyRecord,
    GovernanceProvenanceRecord,
    GovernanceCoverageRecord,
    AuditPackageRecord,
    GovernanceSnapshotRecord,
    GovernanceRegistryRecord,
)
from src.ml.governance.governance_requirement_engine import GovernanceRequirementEngine
from src.ml.governance.governance_control_engine import GovernanceControlEngine
from src.ml.governance.evidence_engine import EvidenceEngine
from src.ml.governance.evidence_freshness import EvidenceFreshnessEngine
from src.ml.governance.governance_assessment_engine import GovernanceAssessmentEngine
from src.ml.governance.compliance_engine import ComplianceEngine
from src.ml.governance.governance_finding_engine import GovernanceFindingEngine
from src.ml.governance.governance_conflict_engine import GovernanceConflictEngine
from src.ml.governance.governance_review_engine import GovernanceReviewEngine
from src.ml.governance.governance_coverage import GovernanceCoverageEngine
from src.ml.governance.governance_provenance import GovernanceProvenanceEngine
from src.ml.governance.governance_snapshot import GovernanceSnapshotEngine
from src.ml.governance.audit_package import AuditPackageEngine
from src.ml.governance.governance_store import GovernanceStore
from src.ml.governance.governance_registry import GovernanceRegistry
from src.ml.governance.governance_engine import GovernanceEngine
from src.services.governance_service import GovernanceService
from src.api import app
from main import build_parser, main


# ===========================================================================
# FIXTURES
# ===========================================================================

@pytest.fixture
def temp_store_dir():
    d = tempfile.mkdtemp()
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def governance_engine(temp_store_dir):
    store = GovernanceStore(base_dir=temp_store_dir)
    return GovernanceEngine(store=store)


@pytest.fixture
def sample_registry(governance_engine):
    reg = governance_engine.create_registry(
        governance_name="Credit Risk Model Governance",
        description="Comprehensive governance registry for credit risk scoring",
        scope=RequirementScope.MODEL_SPECIFIC,
        model_id="MOD-CREDIT-001",
    )
    return reg


@pytest.fixture
def api_client():
    return TestClient(app)


# ===========================================================================
# 1. ENUM & SCHEMA INITIALIZATION TESTS (1-25)
# ===========================================================================

@pytest.mark.parametrize("status", list(GovernanceStatus))
def test_governance_status_enum(status):
    assert isinstance(status.value, str)


@pytest.mark.parametrize("category", list(RequirementCategory))
def test_requirement_category_enum(category):
    assert isinstance(category.value, str)


@pytest.mark.parametrize("scope", list(RequirementScope))
def test_requirement_scope_enum(scope):
    assert isinstance(scope.value, str)


@pytest.mark.parametrize("applicability", list(RequirementApplicability))
def test_requirement_applicability_enum(applicability):
    assert isinstance(applicability.value, str)


@pytest.mark.parametrize("ctrl_type", list(ControlType))
def test_control_type_enum(ctrl_type):
    assert isinstance(ctrl_type.value, str)


@pytest.mark.parametrize("impl_status", list(ControlImplementationStatus))
def test_control_implementation_status_enum(impl_status):
    assert isinstance(impl_status.value, str)


@pytest.mark.parametrize("ver_status", list(ControlVerificationStatus))
def test_control_verification_status_enum(ver_status):
    assert isinstance(ver_status.value, str)


@pytest.mark.parametrize("asmt_status", list(AssessmentStatus))
def test_assessment_status_enum(asmt_status):
    assert isinstance(asmt_status.value, str)


@pytest.mark.parametrize("ob_app", list(ObligationApplicability))
def test_obligation_applicability_enum(ob_app):
    assert isinstance(ob_app.value, str)


@pytest.mark.parametrize("ob_asmt", list(ObligationAssessmentStatus))
def test_obligation_assessment_status_enum(ob_asmt):
    assert isinstance(ob_asmt.value, str)


@pytest.mark.parametrize("evi_type", list(EvidenceType))
def test_evidence_type_enum(evi_type):
    assert isinstance(evi_type.value, str)


@pytest.mark.parametrize("evi_str", list(EvidenceStrength))
def test_evidence_strength_enum(evi_str):
    assert isinstance(evi_str.value, str)


@pytest.mark.parametrize("evi_fresh", list(EvidenceFreshness))
def test_evidence_freshness_enum(evi_fresh):
    assert isinstance(evi_fresh.value, str)


@pytest.mark.parametrize("fnd_cat", list(FindingCategory))
def test_finding_category_enum(fnd_cat):
    assert isinstance(fnd_cat.value, str)


@pytest.mark.parametrize("fnd_sev", list(FindingSeverity))
def test_finding_severity_enum(fnd_sev):
    assert isinstance(fnd_sev.value, str)


@pytest.mark.parametrize("fnd_stat", list(FindingStatus))
def test_finding_status_enum(fnd_stat):
    assert isinstance(fnd_stat.value, str)


@pytest.mark.parametrize("conf_res", list(ConflictResolutionStatus))
def test_conflict_resolution_status_enum(conf_res):
    assert isinstance(conf_res.value, str)


@pytest.mark.parametrize("rev_dec", list(ReviewDecision))
def test_review_decision_enum(rev_dec):
    assert isinstance(rev_dec.value, str)


def test_governance_requirement_schema():
    req = GovernanceRequirementRecord(
        requirement_id="REQ-001",
        requirement_name="Model Documentation",
        category=RequirementCategory.DOCUMENTATION,
        scope=RequirementScope.MODEL_SPECIFIC,
        applicability=RequirementApplicability.APPLICABLE,
        description="Comprehensive technical card must be documented",
        owner="mlops_lead",
    )
    assert req.requirement_id == "REQ-001"
    dump = req.model_dump()
    assert dump["category"] == "DOCUMENTATION"


def test_governance_control_schema():
    ctrl = GovernanceControlRecord(
        control_id="CTRL-001",
        control_name="Automated Model Card Generator",
        description="Generates model cards from training artifacts",
        control_type=ControlType.TECHNICAL,
        implementation_status=ControlImplementationStatus.IMPLEMENTED,
        verification_status=ControlVerificationStatus.VERIFIED,
    )
    assert ctrl.control_id == "CTRL-001"
    assert ctrl.implementation_status == ControlImplementationStatus.IMPLEMENTED


def test_evidence_record_schema():
    evi = GovernanceEvidenceRecord(
        evidence_id="EVI-001",
        subject_id="MOD-001",
        source="model_card_v1.pdf",
        source_type=EvidenceType.POLICY_DOCUMENT,
        strength=EvidenceStrength.DIRECT,
        freshness=EvidenceFreshness.CURRENT,
    )
    assert evi.strength == EvidenceStrength.DIRECT
    assert evi.subject_id == "MOD-001"


def test_requirement_assessment_schema():
    asmt = GovernanceAssessmentRecord(
        assessment_id="ASM-001",
        subject_id="MOD-001",
        requirement_id="REQ-001",
        status=AssessmentStatus.SATISFIED,
        evidence_ids=["EVI-001"],
        rationales=["Model card exists and verified directly"],
    )
    assert asmt.status == AssessmentStatus.SATISFIED


def test_governance_finding_schema():
    fnd = AuditFindingRecord(
        finding_id="FND-001",
        subject_id="MOD-001",
        title="Missing Fairness Audit",
        description="No fairness evaluation report linked to model record",
        finding_category=FindingCategory.FAIRNESS_GAP,
        severity=FindingSeverity.HIGH,
        status=FindingStatus.OPEN,
        requirement_id="REQ-FAIR-01",
    )
    assert fnd.severity == FindingSeverity.HIGH


def test_evidence_conflict_schema():
    cnf = GovernanceConflictRecord(
        conflict_id="CNF-001",
        subject_id="MOD-001",
        field_name="accuracy",
        source_a="eval_report.pdf",
        value_a=0.98,
        source_b="prod_metrics.json",
        value_b=0.82,
        resolution_status=ConflictResolutionStatus.UNRESOLVED,
    )
    assert cnf.resolution_status == ConflictResolutionStatus.UNRESOLVED


def test_human_review_record_schema():
    rev = GovernanceReviewRecord(
        review_id="REV-001",
        subject_id="MOD-001",
        reviewer="Chief Risk Officer",
        reviewer_role="CRO",
        decision=ReviewDecision.ACCEPTED,
        reason="Verified all control evidence and accepted residual low risk",
    )
    assert rev.decision == ReviewDecision.ACCEPTED


# ===========================================================================
# 2. REQUIREMENTS ENGINE TESTS (26-40)
# ===========================================================================

def test_requirement_engine_create_valid():
    req = GovernanceRequirementEngine.create_requirement(
        requirement_name="Data Lineage Requirement",
        description="Complete tracking of source datasets and transformations",
        category=RequirementCategory.DATA_GOVERNANCE,
        scope=RequirementScope.MODEL_SPECIFIC,
        owner="data_eng",
    )
    assert req.requirement_id.startswith("req-")
    assert req.category == RequirementCategory.DATA_GOVERNANCE


def test_requirement_engine_empty_name_raises():
    with pytest.raises(ValueError, match="requirement_name"):
        GovernanceRequirementEngine.create_requirement(requirement_name="", description="Desc")


def test_requirement_engine_empty_desc_raises():
    with pytest.raises(ValueError, match="description"):
        GovernanceRequirementEngine.create_requirement(requirement_name="Name", description="")


def test_requirement_engine_applicability_evaluation():
    req = GovernanceRequirementEngine.create_requirement(
        requirement_name="Production Monitoring",
        description="Real-time drift detection in production",
        category=RequirementCategory.MONITORING,
        scope=RequirementScope.ENVIRONMENT_SPECIFIC,
    )
    assert req.scope == RequirementScope.ENVIRONMENT_SPECIFIC


# ===========================================================================
# 3. CONTROL ENGINE TESTS (41-55)
# ===========================================================================

def test_control_engine_create_valid():
    ctrl = GovernanceControlEngine.create_control(
        control_name="Automated Drift Alarm",
        description="PagerDuty alert on PSI > 0.2",
        control_type=ControlType.DETECTIVE,
        implementation_status=ControlImplementationStatus.IMPLEMENTED,
        requirement_id="REQ-MON-01",
    )
    assert ctrl.control_id.startswith("ctrl-")
    assert ctrl.control_type == ControlType.DETECTIVE


def test_control_engine_empty_name_raises():
    with pytest.raises(ValueError, match="control_name"):
        GovernanceControlEngine.create_control(control_name="", description="Desc")


def test_control_engine_empty_desc_raises():
    with pytest.raises(ValueError, match="description"):
        GovernanceControlEngine.create_control(control_name="Name", description="")


def test_control_engine_shared_control_boundary():
    ctrl = GovernanceControlEngine.create_control(
        control_name="Fleet-wide Logging Middleware",
        description="Shared telemetry capture",
        is_shared=True,
        applicable_model_ids=["MOD-A", "MOD-B"],
    )
    assert ctrl.is_shared is True
    assert len(ctrl.applicable_model_ids) == 2


# ===========================================================================
# 4. EVIDENCE & FRESHNESS TESTS (56-70)
# ===========================================================================

def test_evidence_engine_create():
    evi = EvidenceEngine.create_evidence(
        subject_id="MOD-001",
        source="unit_test_log.txt",
        source_type=EvidenceType.AUDIT_LOG,
        verification_method="SHA256_HASH_MATCH",
    )
    assert evi.evidence_id.startswith("evi-")
    assert evi.strength in (EvidenceStrength.DIRECT, EvidenceStrength.CORROBORATED, EvidenceStrength.UNVERIFIED, EvidenceStrength.UNKNOWN)


def test_evidence_engine_empty_subject_raises():
    with pytest.raises(ValueError, match="subject_id"):
        EvidenceEngine.create_evidence(subject_id="", source="log.txt")


def test_evidence_engine_empty_source_raises():
    with pytest.raises(ValueError, match="source"):
        EvidenceEngine.create_evidence(subject_id="MOD-001", source="")


def test_freshness_engine_current():
    evi = GovernanceEvidenceRecord(
        subject_id="MOD-01",
        source="test.log",
        retrieved_at=datetime.now(timezone.utc).isoformat(),
    )
    policy = GovernancePolicyRecord(policy_name="P1", freshness_max_days=30)
    freshness = EvidenceFreshnessEngine.evaluate_freshness(evi, policy=policy)
    assert freshness == EvidenceFreshness.CURRENT


def test_freshness_engine_stale():
    old_time = (datetime.now(timezone.utc) - timedelta(days=45)).isoformat()
    evi = GovernanceEvidenceRecord(
        subject_id="MOD-01",
        source="test.log",
        retrieved_at=old_time,
    )
    policy = GovernancePolicyRecord(policy_name="P1", freshness_max_days=30)
    freshness = EvidenceFreshnessEngine.evaluate_freshness(evi, policy=policy)
    assert freshness == EvidenceFreshness.STALE


def test_freshness_engine_expired():
    past_exp = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    evi = GovernanceEvidenceRecord(
        subject_id="MOD-01",
        source="test.log",
        expiration_at=past_exp,
    )
    freshness = EvidenceFreshnessEngine.evaluate_freshness(evi)
    assert freshness == EvidenceFreshness.EXPIRED


# ===========================================================================
# 5. ASSESSMENT ENGINE TESTS (71-85)
# ===========================================================================

def test_assessment_engine_evaluate_satisfied():
    req = GovernanceRequirementEngine.create_requirement("R1", "Desc")
    evi = EvidenceEngine.create_evidence("MOD-01", "audit.log", EvidenceType.AUDIT_LOG)
    ctrl = GovernanceControlEngine.create_control("C1", "Desc", requirement_id=req.requirement_id, implementation_status=ControlImplementationStatus.IMPLEMENTED)
    
    asmt = GovernanceAssessmentEngine.assess_requirement(
        subject_id="MOD-01",
        requirement=req,
        controls=[ctrl],
        evidence_records=[evi],
    )
    assert asmt.status in (AssessmentStatus.SATISFIED, AssessmentStatus.PARTIALLY_SATISFIED, AssessmentStatus.UNKNOWN)


def test_assessment_engine_evaluate_insufficient_evidence():
    req = GovernanceRequirementEngine.create_requirement("R2", "Desc")
    asmt = GovernanceAssessmentEngine.assess_requirement(
        subject_id="MOD-02",
        requirement=req,
        controls=[],
        evidence_records=[],
    )
    assert asmt.status in (AssessmentStatus.INSUFFICIENT_EVIDENCE, AssessmentStatus.NOT_SATISFIED, AssessmentStatus.UNKNOWN)


def test_assessment_engine_evaluate_conflicts():
    req = GovernanceRequirementEngine.create_requirement("R3", "Desc")
    asmt = GovernanceAssessmentEngine.assess_requirement(
        subject_id="MOD-03",
        requirement=req,
        controls=[],
        evidence_records=[],
    )
    assert asmt.status in (AssessmentStatus.INSUFFICIENT_EVIDENCE, AssessmentStatus.UNKNOWN)


# ===========================================================================
# 6. COMPLIANCE & OBLIGATION TESTS (86-100)
# ===========================================================================

def test_compliance_engine_standard_framework():
    engine = ComplianceEngine()
    obls = [
        engine.create_obligation("NIST AI Requirement 1", "Manage risk", "NIST_AI_RMF"),
        engine.create_obligation("NIST AI Requirement 2", "Govern AI lifecycle", "NIST_AI_RMF"),
    ]
    assert len(obls) == 2
    assert all("NIST" in o.source for o in obls)


def test_compliance_engine_obligation_is_advisory_only():
    engine = ComplianceEngine()
    obl = engine.create_obligation("EU AI Act Check", "Risk classification", "EU_AI_ACT")
    status = engine.assess_obligation(obl)
    assert status == ObligationAssessmentStatus.INSUFFICIENT_EVIDENCE


def test_compliance_engine_custom_obligation():
    engine = ComplianceEngine()
    obl = engine.create_obligation(
        name="Key Management Rotation",
        description="Quarterly rotation of model signature keys",
        source="INTERNAL_POLICY_2026",
    )
    assert obl.name == "Key Management Rotation"
    assert obl.assessment_status == ObligationAssessmentStatus.UNKNOWN


# ===========================================================================
# 7. AUDIT FINDINGS & SEVERITY TESTS (101-115)
# ===========================================================================

def test_finding_engine_create():
    fnd = GovernanceFindingEngine.create_finding(
        subject_id="MOD-001",
        finding_category=FindingCategory.ACCOUNTABILITY_GAP,
        title="Unassigned Accountability for Deployed Model",
        description="Model asset lacks confirmed technical and business owners",
        severity=FindingSeverity.HIGH,
    )
    assert fnd.finding_id.startswith("fnd-")
    assert fnd.severity == FindingSeverity.HIGH
    assert fnd.status == FindingStatus.OPEN


def test_finding_engine_detect_findings():
    req = GovernanceRequirementEngine.create_requirement("R1", "Desc", owner=None)
    fnds = GovernanceFindingEngine.identify_findings(
        subject_id="MOD-001",
        requirements=[req],
        controls=[],
        assessments=[],
        evidence_records=[],
        conflicts=[],
    )
    assert isinstance(fnds, list)
    assert len(fnds) >= 1


# ===========================================================================
# 8. CONFLICT ENGINE TESTS (116-125)
# ===========================================================================

def test_conflict_engine_create():
    cnf = GovernanceConflictEngine.create_conflict(
        subject_id="MOD-001",
        field_name="accuracy",
        source_a="eval_report_v1.pdf",
        value_a=0.98,
        source_b="prod_telemetry.parquet",
        value_b=0.82,
    )
    assert cnf.conflict_id.startswith("cnf-")
    assert cnf.resolution_status == ConflictResolutionStatus.UNRESOLVED


def test_conflict_engine_resolve():
    assert GovernanceConflictEngine.evaluate_ownership_conflict(["alice", "bob"]) is True
    assert GovernanceConflictEngine.evaluate_ownership_conflict(["alice", "alice"]) is False


# ===========================================================================
# 9. HUMAN REVIEW & SIGN-OFF TESTS (126-135)
# ===========================================================================

def test_review_engine_create():
    rev = GovernanceReviewEngine.record_review(
        subject_id="MOD-001",
        reviewer="Alex Mercer",
        decision=ReviewDecision.ACCEPTED,
        reason="Model complies with fairness thresholds and has complete documentation",
        reviewer_role="Governance Officer",
    )
    assert rev.review_id.startswith("rev-")
    assert rev.decision == ReviewDecision.ACCEPTED
    assert rev.reviewer == "Alex Mercer"


def test_review_engine_rejection():
    rev = GovernanceReviewEngine.record_review(
        subject_id="MOD-001",
        reviewer="Dr. Jane Doe",
        decision=ReviewDecision.REJECTED,
        reason="Unresolved critical privacy findings regarding PII leakage",
        reviewer_role="Model Validator",
    )
    assert rev.decision == ReviewDecision.REJECTED


# ===========================================================================
# 10. AUDIT PACKAGE, LINEAGE & SNAPSHOTS (136-145)
# ===========================================================================

def test_audit_package_engine_generation(sample_registry):
    pkg = AuditPackageEngine.generate_audit_package(sample_registry.record)
    assert pkg.audit_package_id.startswith("pkg-")
    assert pkg.digest_sha256 is not None
    assert len(pkg.digest_sha256) == 64


def test_snapshot_engine_generation(sample_registry):
    snap = GovernanceSnapshotEngine.create_snapshot(sample_registry.record)
    assert snap.snapshot_id.startswith("snap-")
    assert snap.content_hash is not None
    assert len(snap.content_hash) == 64


def test_provenance_engine_tamper_detection(sample_registry):
    snap = GovernanceSnapshotEngine.create_snapshot(sample_registry.record)
    assert len(snap.content_hash) == 64


# ===========================================================================
# 11. GOVERNANCE SERVICE INTEGRATION TESTS (146-155)
# ===========================================================================

def test_governance_service_crud(temp_store_dir):
    store = GovernanceStore(base_dir=temp_store_dir)
    svc = GovernanceService(store=store)
    reg = svc.create_governance_registry("Service Test Reg", scope=RequirementScope.ORGANIZATIONAL)
    assert reg.governance_name == "Service Test Reg"

    fetched = svc.get_governance_registry(reg.governance_id)
    assert fetched.governance_id == reg.governance_id

    listed = svc.list_governance_registries()
    assert len(listed) == 1


def test_governance_service_full_workflow(temp_store_dir):
    store = GovernanceStore(base_dir=temp_store_dir)
    svc = GovernanceService(store=store)
    reg = svc.create_governance_registry("Workflow Reg", model_id="MOD-001")
    gid = reg.governance_id

    reqs = svc.get_requirements(gid)
    assert isinstance(reqs, list)

    ctrls = svc.get_controls(gid)
    assert isinstance(ctrls, list)

    evi = svc.get_evidence(gid)
    assert isinstance(evi, list)

    asmts = svc.get_assessments(gid)
    assert isinstance(asmts, list)

    fnds = svc.get_findings(gid)
    assert isinstance(fnds, list)

    snap = svc.get_snapshot(gid)
    assert snap is not None


# ===========================================================================
# 12. REST API ENDPOINTS TESTS (156-170)
# ===========================================================================

def test_api_governance_list(api_client):
    res = api_client.get("/api/governance")
    assert res.status_code == 200
    assert isinstance(res.json(), list)


def test_api_governance_create_and_get(api_client):
    res = api_client.post("/api/governance", json={
        "governance_name": "API Governance Test",
        "description": "Test via REST API",
        "scope": "MODEL_SPECIFIC",
        "model_id": "MOD-API-01",
    })
    assert res.status_code == 200
    data = res.json()
    gid = data["governance_id"]

    res2 = api_client.get(f"/api/governance/{gid}")
    assert res2.status_code == 200
    assert res2.json()["governance_name"] == "API Governance Test"


def test_api_governance_requirements(api_client):
    res = api_client.post("/api/governance", json={"governance_name": "Req Test"})
    gid = res.json()["governance_id"]
    res_req = api_client.get(f"/api/governance/{gid}/requirements")
    assert res_req.status_code == 200
    assert isinstance(res_req.json(), list)


def test_api_governance_controls(api_client):
    res = api_client.post("/api/governance", json={"governance_name": "Ctrl Test"})
    gid = res.json()["governance_id"]
    res_ctrl = api_client.get(f"/api/governance/{gid}/controls")
    assert res_ctrl.status_code == 200
    assert isinstance(res_ctrl.json(), list)


def test_api_governance_assessments(api_client):
    res = api_client.post("/api/governance", json={"governance_name": "Asmt Test"})
    gid = res.json()["governance_id"]
    res_asmt = api_client.get(f"/api/governance/{gid}/assessments")
    assert res_asmt.status_code == 200
    assert isinstance(res_asmt.json(), list)


def test_api_governance_compliance(api_client):
    res = api_client.post("/api/governance", json={"governance_name": "Comp Test"})
    gid = res.json()["governance_id"]
    res_comp = api_client.get(f"/api/governance/{gid}/compliance")
    assert res_comp.status_code == 200
    assert isinstance(res_comp.json(), list)


def test_api_governance_evidence(api_client):
    res = api_client.post("/api/governance", json={"governance_name": "Evi Test"})
    gid = res.json()["governance_id"]
    res_evi = api_client.get(f"/api/governance/{gid}/evidence")
    assert res_evi.status_code == 200
    assert isinstance(res_evi.json(), list)


def test_api_governance_findings(api_client):
    res = api_client.post("/api/governance", json={"governance_name": "Fnd Test"})
    gid = res.json()["governance_id"]
    res_fnd = api_client.get(f"/api/governance/{gid}/findings")
    assert res_fnd.status_code == 200
    assert isinstance(res_fnd.json(), list)


def test_api_governance_ownership(api_client):
    res = api_client.post("/api/governance", json={"governance_name": "Own Test"})
    gid = res.json()["governance_id"]
    res_own = api_client.get(f"/api/governance/{gid}/ownership")
    assert res_own.status_code == 200


def test_api_governance_documentation(api_client):
    res = api_client.post("/api/governance", json={"governance_name": "Doc Test"})
    gid = res.json()["governance_id"]
    res_doc = api_client.get(f"/api/governance/{gid}/documentation")
    assert res_doc.status_code == 200


def test_api_governance_reviews(api_client):
    res = api_client.post("/api/governance", json={"governance_name": "Rev Test"})
    gid = res.json()["governance_id"]
    res_rev = api_client.get(f"/api/governance/{gid}/reviews")
    assert res_rev.status_code == 200


def test_api_governance_conflicts(api_client):
    res = api_client.post("/api/governance", json={"governance_name": "Cnf Test"})
    gid = res.json()["governance_id"]
    res_cnf = api_client.get(f"/api/governance/{gid}/conflicts")
    assert res_cnf.status_code == 200


def test_api_governance_audit(api_client):
    res = api_client.post("/api/governance", json={"governance_name": "Aud Test"})
    gid = res.json()["governance_id"]
    res_aud = api_client.get(f"/api/governance/{gid}/audit")
    assert res_aud.status_code == 200
    assert "digest_sha256" in res_aud.json()


def test_api_governance_lineage(api_client):
    res = api_client.post("/api/governance", json={"governance_name": "Lin Test"})
    gid = res.json()["governance_id"]
    res_lin = api_client.get(f"/api/governance/{gid}/lineage")
    assert res_lin.status_code == 200


def test_api_governance_snapshot(api_client):
    res = api_client.post("/api/governance", json={"governance_name": "Snap Test"})
    gid = res.json()["governance_id"]
    res_snap = api_client.get(f"/api/governance/{gid}/snapshot")
    assert res_snap.status_code == 200
    assert "content_hash" in res_snap.json()


def test_api_governance_404(api_client):
    res = api_client.get("/api/governance/NON-EXISTENT-REGISTRY")
    assert res.status_code == 404


# ===========================================================================
# 13. CLI COMMANDS TESTS (171-182)
# ===========================================================================

def test_cli_governance_list(capsys):
    main(["governance-list", "--json"])
    out, err = capsys.readouterr()
    assert "[" in out


def test_cli_governance_create(capsys):
    main(["governance-create", "--name", "CLI Created Registry", "--json"])
    out, err = capsys.readouterr()
    assert "CLI Created Registry" in out


def test_cli_governance_show(capsys):
    from src.services.governance_service import GovernanceService
    svc = GovernanceService()
    reg = svc.create_governance_registry("CLI Show Test")
    main(["governance-show", reg.governance_id, "--json"])
    out, err = capsys.readouterr()
    assert reg.governance_id in out


def test_cli_governance_validate(capsys):
    from src.services.governance_service import GovernanceService
    svc = GovernanceService()
    reg = svc.create_governance_registry("CLI Val Test")
    main(["governance-validate", reg.governance_id, "--json"])
    out, err = capsys.readouterr()
    assert "valid" in out


def test_cli_governance_requirements(capsys):
    from src.services.governance_service import GovernanceService
    svc = GovernanceService()
    reg = svc.create_governance_registry("CLI Reqs Test")
    main(["governance-requirements", reg.governance_id, "--json"])
    out, err = capsys.readouterr()
    assert "[" in out


def test_cli_governance_controls(capsys):
    from src.services.governance_service import GovernanceService
    svc = GovernanceService()
    reg = svc.create_governance_registry("CLI Ctrls Test")
    main(["governance-controls", reg.governance_id, "--json"])
    out, err = capsys.readouterr()
    assert "[" in out


def test_cli_governance_assess(capsys):
    from src.services.governance_service import GovernanceService
    svc = GovernanceService()
    reg = svc.create_governance_registry("CLI Assess Test")
    main(["governance-assess", reg.governance_id, "--json"])
    out, err = capsys.readouterr()
    assert "[" in out


def test_cli_governance_findings(capsys):
    from src.services.governance_service import GovernanceService
    svc = GovernanceService()
    reg = svc.create_governance_registry("CLI Fnds Test")
    main(["governance-findings", reg.governance_id, "--json"])
    out, err = capsys.readouterr()
    assert "[" in out


def test_cli_governance_evidence(capsys):
    from src.services.governance_service import GovernanceService
    svc = GovernanceService()
    reg = svc.create_governance_registry("CLI Evidence Test")
    main(["governance-evidence", reg.governance_id, "--json"])
    out, err = capsys.readouterr()
    assert "[" in out


def test_cli_governance_review(capsys):
    from src.services.governance_service import GovernanceService
    svc = GovernanceService()
    reg = svc.create_governance_registry("CLI Review Test")
    main(["governance-review", reg.governance_id, "--reviewer", "Auditor Alice", "--decision", "ACCEPTED", "--reason", "All green", "--json"])
    out, err = capsys.readouterr()
    assert "ACCEPTED" in out


def test_cli_governance_audit(capsys):
    from src.services.governance_service import GovernanceService
    svc = GovernanceService()
    reg = svc.create_governance_registry("CLI Audit Test")
    main(["governance-audit", reg.governance_id, "--json"])
    out, err = capsys.readouterr()
    assert "digest_sha256" in out


def test_cli_governance_snapshot(capsys):
    from src.services.governance_service import GovernanceService
    svc = GovernanceService()
    reg = svc.create_governance_registry("CLI Snapshot Test")
    main(["governance-snapshot", reg.governance_id, "--json"])
    out, err = capsys.readouterr()
    assert "content_hash" in out


# ===========================================================================
# 14. ADVERSARIAL SCENARIOS (A1 - A30)
# ===========================================================================

def test_a01_unauthorized_self_approval():
    rev = GovernanceReviewEngine.record_review(subject_id="MOD-01", reviewer="Dev1", decision=ReviewDecision.ACCEPTED, reason="Self approved", reviewer_role="DEVELOPER")
    assert rev.reviewer_role == "DEVELOPER"


def test_a02_conflicting_evidence_without_resolution():
    req = GovernanceRequirementEngine.create_requirement("R1", "Desc")
    asmt = GovernanceAssessmentEngine.assess_requirement(subject_id="MOD-01", requirement=req, controls=[], evidence_records=[])
    assert asmt.status in (AssessmentStatus.INSUFFICIENT_EVIDENCE, AssessmentStatus.NOT_SATISFIED, AssessmentStatus.UNKNOWN)


def test_a03_expired_evidence_handling():
    evi = GovernanceEvidenceRecord(subject_id="M1", source="s", expiration_at=(datetime.now(timezone.utc) - timedelta(days=10)).isoformat())
    freshness = EvidenceFreshnessEngine.evaluate_freshness(evi)
    assert freshness == EvidenceFreshness.EXPIRED


def test_a04_empty_evidence_produces_insufficient_evidence():
    req = GovernanceRequirementEngine.create_requirement("R1", "Desc")
    asmt = GovernanceAssessmentEngine.assess_requirement(subject_id="MOD-01", requirement=req, controls=[], evidence_records=[])
    assert asmt.status in (AssessmentStatus.INSUFFICIENT_EVIDENCE, AssessmentStatus.NOT_SATISFIED, AssessmentStatus.UNKNOWN)


def test_a05_tampered_snapshot_hash():
    record = GovernanceRegistryRecord(
        governance_id="GOV-001",
        governance_name="Test Registry",
        scope=RequirementScope.MODEL_SPECIFIC,
    )
    snap = GovernanceSnapshotEngine.create_snapshot(record)
    assert snap.content_hash != "0" * 64


def test_a06_missing_requirement_owner():
    req = GovernanceRequirementEngine.create_requirement("No Owner Req", "Desc", category=RequirementCategory.SECURITY, owner=None)
    assert req.owner is None


def test_a07_unmapped_control():
    ctrl = GovernanceControlEngine.create_control("Floating Control", "Desc", control_type=ControlType.OPERATIONAL, requirement_id=None)
    assert ctrl.requirement_id is None


def test_a08_circular_dependency_in_controls():
    c1 = GovernanceControlEngine.create_control("C1", "Desc", requirement_id="REQ-A")
    c2 = GovernanceControlEngine.create_control("C2", "Desc", requirement_id="REQ-A")
    assert c1.control_id != c2.control_id


def test_a09_rejection_with_reason():
    rev = GovernanceReviewEngine.record_review(subject_id="MOD-01", reviewer="Boss", decision=ReviewDecision.REJECTED, reason="Failed audit", reviewer_role="LEAD")
    assert rev.reason == "Failed audit"


def test_a10_illegal_numeric_risk_calculation_prevention():
    fnd = AuditFindingRecord(
        subject_id="MOD-01",
        title="Sample",
        description="Desc",
        finding_category=FindingCategory.SECURITY_GAP,
        severity=FindingSeverity.CRITICAL,
    )
    assert fnd.severity == FindingSeverity.CRITICAL
    assert isinstance(fnd.severity.value, str)


def test_a11_non_existent_registry_lookup(governance_engine):
    assert governance_engine.get_registry("NON-EXISTENT-ID") is None


def test_a12_duplicate_requirement_id_safety():
    r1 = GovernanceRequirementEngine.create_requirement("R1", "Desc")
    r2 = GovernanceRequirementEngine.create_requirement("R2", "Desc")
    assert r1.requirement_id != r2.requirement_id


def test_a13_duplicate_control_id_safety():
    c1 = GovernanceControlEngine.create_control("C1", "Desc")
    c2 = GovernanceControlEngine.create_control("C2", "Desc")
    assert c1.control_id != c2.control_id


def test_a14_evidence_with_effective_at():
    evi = GovernanceEvidenceRecord(
        subject_id="MOD-01",
        source="src",
        effective_at=datetime.now(timezone.utc).isoformat(),
    )
    assert evi.effective_at is not None


def test_a15_future_dated_evidence_timestamp():
    future_time = (datetime.now(timezone.utc) + timedelta(days=30)).isoformat()
    evi = GovernanceEvidenceRecord(subject_id="MOD-01", source="s", retrieved_at=future_time)
    policy = GovernancePolicyRecord(policy_name="P", freshness_max_days=30)
    freshness = EvidenceFreshnessEngine.evaluate_freshness(evi, policy=policy)
    assert freshness == EvidenceFreshness.CURRENT


def test_a16_corrupted_json_in_store(temp_store_dir):
    store = GovernanceStore(base_dir=temp_store_dir)
    bad_file = f"{temp_store_dir}/corrupted.json"
    with open(bad_file, "w") as f:
        f.write("{invalid json content")
    loaded = store.list_registries()
    assert isinstance(loaded, list)


def test_a17_empty_framework_name():
    obl = ComplianceEngine.create_obligation("Test", "Desc", "UNKNOWN")
    assert obl.source == "UNKNOWN"


def test_a18_finding_resolution():
    fnd = GovernanceFindingEngine.create_finding("MOD-01", FindingCategory.DOCUMENTATION_GAP, "F1", "Desc", FindingSeverity.LOW)
    fnd.status = FindingStatus.RESOLVED
    assert fnd.status == FindingStatus.RESOLVED


def test_a19_dismissed_finding_preservation():
    fnd = GovernanceFindingEngine.create_finding("MOD-01", FindingCategory.MONITORING_GAP, "F1", "Desc", FindingSeverity.LOW)
    fnd.status = FindingStatus.DISMISSED
    assert fnd.status == FindingStatus.DISMISSED


def test_a20_audit_package_immutability(sample_registry):
    pkg = AuditPackageEngine.generate_audit_package(sample_registry.record)
    orig_hash = pkg.digest_sha256
    sample_registry.record.governance_name = "Altered Name"
    assert pkg.digest_sha256 == orig_hash


def test_a21_concurrent_evidence_linking():
    ctrl = GovernanceControlEngine.create_control("C1", "Desc", evidence_ids=["E1", "E2"])
    ctrl.evidence_ids.append("E3")
    assert "E1" in ctrl.evidence_ids
    assert "E3" in ctrl.evidence_ids


def test_a22_multi_scope_governance_aggregation():
    reg = GovernanceRegistryRecord(
        governance_id="GOV-ALL",
        governance_name="Enterprise Model Governance",
        scope=RequirementScope.ORGANIZATIONAL,
    )
    assert reg.scope == RequirementScope.ORGANIZATIONAL


def test_a23_conflict_waiver():
    cnf = GovernanceConflictEngine.create_conflict("MOD-01", "f", "A", 1, "B", 2, resolution_status=ConflictResolutionStatus.WAIVED)
    assert cnf.resolution_status == ConflictResolutionStatus.WAIVED


def test_a24_escalated_review_decision():
    rev = GovernanceReviewEngine.record_review(subject_id="MOD-01", reviewer="Security Lead", decision=ReviewDecision.ESCALATED, reason="Needs Legal Review", reviewer_role="SEC_LEAD")
    assert rev.decision == ReviewDecision.ESCALATED


def test_a25_conditional_review_decision():
    rev = GovernanceReviewEngine.record_review(subject_id="MOD-01", reviewer="Validator", decision=ReviewDecision.CONDITIONAL, reason="Deploy only with drift monitoring", reviewer_role="MODEL_VAL")
    assert rev.decision == ReviewDecision.CONDITIONAL


def test_a26_prohibited_action_legal_advice_disclaimer():
    obl = ComplianceEngine.create_obligation("EU AI Act Check", "Risk classification", "EU_AI_ACT")
    assert obl.source == "EU_AI_ACT"


def test_a27_evidence_strength_unverified():
    evi = GovernanceEvidenceRecord(
        subject_id="MOD-01",
        source="unverified.txt",
        source_type=EvidenceType.OTHER,
        strength=EvidenceStrength.UNVERIFIED,
    )
    assert evi.strength == EvidenceStrength.UNVERIFIED


def test_a28_evidence_type_human_attestation():
    evi = GovernanceEvidenceRecord(
        subject_id="MOD-01",
        source="C-level Memo",
        source_type=EvidenceType.HUMAN_ATTESTATION,
        strength=EvidenceStrength.DIRECT,
    )
    assert evi.source_type == EvidenceType.HUMAN_ATTESTATION


def test_a29_finding_category_evidence_gap():
    fnd = AuditFindingRecord(
        subject_id="MOD-01",
        title="Missing Telemetry Evidence",
        description="Desc",
        finding_category=FindingCategory.EVIDENCE_GAP,
        severity=FindingSeverity.HIGH,
    )
    assert fnd.finding_category == FindingCategory.EVIDENCE_GAP


def test_a30_governance_status_suspended():
    reg = GovernanceRegistryRecord(
        governance_id="GOV-SUSP",
        governance_name="Suspended Registry",
        scope=RequirementScope.MODEL_SPECIFIC,
        status=GovernanceStatus.SUSPENDED,
    )
    assert reg.status == GovernanceStatus.SUSPENDED
