"""Phase 36 dedicated contract suite: evidence-first risk intelligence."""
import hashlib
import json
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from src.api import app

from src.ml.model_risk.risk_enums import *
from src.ml.model_risk.risk_definition_engine import RiskDefinitionEngine
from src.ml.model_risk.risk_assessment_engine import RiskAssessmentEngine
from src.ml.model_risk.risk_registry import RiskRegistry
from src.ml.model_risk.risk_store import RiskStore
from src.ml.model_risk.risk_snapshot import RiskSnapshotEngine
from src.ml.model_risk.risk_policy import FormalRiskPolicy
from src.ml.model_risk.risk_service import ModelRiskService
from src.ml.model_risk.fairness_engine import FairnessEngine
from src.ml.model_risk.risk_finding_engine import RiskFindingEngine
from src.services.risk_service import RiskService as DatasetRiskService
from src.ml.model_fleet.fleet_enums import FindingSeverity, FindingType, PortfolioRiskCategory
from src.ml.model_fleet.fleet_schemas import PortfolioGovernanceFinding, PortfolioRiskRecord


@pytest.mark.parametrize("enum_value", [*RiskCategory, *RiskState, *LikelihoodLevel, *ImpactSeverity,
    *ConfidenceLevel, *ImpactDomain, *PartyCertainty, *ResponsibleAIDimension, *FairnessState,
    *SecurityFindingState, *HumanOversightState, *ControlState, *RiskTreatmentOption,
    *RiskAcceptanceState, *ResidualRiskLevel, *RiskFindingCategory, *RiskFindingSeverity,
    *RiskEvidenceStrength, *RiskScope])
def test_p36_enum_values_are_explicit_strings(enum_value):
    assert isinstance(enum_value.value, str) and enum_value.value


@pytest.mark.parametrize("category", list(RiskCategory))
def test_definition_preserves_each_explicit_category(category):
    risk = RiskDefinitionEngine.define_risk("Evidence-bound risk", category, "Potential condition")
    assert risk.category is category
    assert risk.status is RiskState.IDENTIFIED


@pytest.mark.parametrize("category", list(RiskCategory))
def test_registry_preserves_category_without_inference(category):
    registry = RiskRegistry.create("Risk", category, "No population inferred", model_id="MODEL-1")
    assert registry.definition.category is category
    assert registry.definition.model_id == "MODEL-1"


@pytest.mark.parametrize("category", list(RiskCategory))
def test_store_roundtrip_preserves_category(category):
    with tempfile.TemporaryDirectory() as directory:
        store = RiskStore(directory)
        registry = RiskRegistry.create("Stored", category, "Evidence-first")
        store.save(registry)
        assert store.get(registry.definition.risk_id).definition.category is category


def test_unknown_is_never_low_or_safe():
    assessment = RiskAssessmentEngine.assess_risk("RSK-1")
    assert assessment.likelihood is LikelihoodLevel.UNKNOWN
    assert assessment.impact is ImpactSeverity.UNKNOWN
    assert assessment.impact is not ImpactSeverity.LOW
    assert "SAFE" not in {state.value for state in RiskState}
    assert "LOW_RISK" not in {state.value for state in RiskState}


def test_missing_evidence_is_not_no_risk():
    registry = RiskRegistry.create("Evidence gap", RiskCategory.UNKNOWN, "No evidence")
    assessment = registry.add_assessment(likelihood=LikelihoodLevel.LIKELY)
    assert assessment.likelihood is LikelihoodLevel.LIKELY
    assert assessment.unknowns
    assert assessment.confidence is not ConfidenceLevel.HIGH
    assert not registry.evidence
    assert registry.definition.status is RiskState.ASSESSED


def test_potential_harm_is_not_confirmed_harm():
    registry = RiskRegistry.create("Potential harm", RiskCategory.SAFETY, "Potential consequence")
    impact = registry.add_impact("Possible downstream consequence")
    assert impact.observed_harm_confirmed is False


def test_risk_signal_is_not_confirmed_risk_or_incident():
    registry = RiskRegistry.create("Signal", RiskCategory.SECURITY, "Signal only")
    evidence = registry.add_evidence("scanner", "SECURITY_TEST", "attack_surface", {"finding": "signal"})
    assert evidence.verified is False
    assert registry.definition.status is RiskState.IDENTIFIED


def test_fairness_difference_is_not_discrimination():
    result = FairnessEngine.evaluate_fairness_disparity(
        {"selection_rate": {"group_a": 0.95, "group_b": 0.8}}
    )
    assert result["fairness_state"] is FairnessState.OBSERVED_DIFFERENCE
    assert result["disparities_observed"]
    assert result["is_discrimination_determined"] is False


def test_risk_record_is_not_an_incident():
    registry = RiskRegistry.create("Potential incident", RiskCategory.OPERATIONAL, "Unconfirmed event")
    assert registry.definition.status is RiskState.IDENTIFIED
    assert "INCIDENT" not in {state.value for state in RiskState}


def test_security_signal_is_not_confirmed_attack():
    registry = RiskRegistry.create("Security", RiskCategory.SECURITY, "Signal")
    review = registry.record_review("Reviewer", RiskAcceptanceState.DEFERRED, "Security signal requires review")
    assert review.security_state is SecurityFindingState.UNKNOWN


def test_sensitive_data_presence_is_not_privacy_violation():
    registry = RiskRegistry.create("Privacy", RiskCategory.PRIVACY, "Sensitive data may be present")
    evidence = registry.add_evidence("catalog", "DATASET_METADATA", "sensitive_data_presence", {"present": True})
    assert evidence.observed_content["present"] is True
    assert registry.definition.status is RiskState.IDENTIFIED


def test_control_existence_is_not_control_effectiveness():
    registry = RiskRegistry.create("Control", RiskCategory.ROBUSTNESS, "Control evidence needed")
    control = registry.add_control("Monitoring", "MONITOR", "Observe drift", ControlState.IMPLEMENTED)
    residual = registry.evaluate_residual()
    assert control.effectiveness_evaluated is False
    assert residual.residual_level is ResidualRiskLevel.UNKNOWN


def test_governance_control_does_not_eliminate_risk():
    registry = RiskRegistry.create("Governance", RiskCategory.COMPLIANCE, "Control is present")
    registry.add_control("Review", "GOVERNANCE", "Periodic human review", ControlState.IMPLEMENTED)
    assert registry.definition.status is RiskState.IDENTIFIED
    assert registry.controls[0].effectiveness_evaluated is False


def test_portfolio_risk_and_shared_dependency_are_not_p36_confirmations():
    portfolio_risk = PortfolioRiskRecord(
        fleet_id="FLEET-1",
        risk_category=PortfolioRiskCategory.DEPENDENCY_CONCENTRATION,
        claim="Several models use a shared dependency",
    )
    portfolio_finding = PortfolioGovernanceFinding(
        fleet_id="FLEET-1",
        finding_type=FindingType.SHARED_DEPENDENCY_CONCENTRATION,
        severity=FindingSeverity.MEDIUM,
        claim="Shared dependency observed",
        evidence="Dependency inventory",
        affected_dependencies=["DEP-1"],
    )
    registry = RiskRegistry.create(
        "Model-specific assessment", RiskCategory.DEPENDENCY, "Requires evidence",
        scope=RiskScope.FLEET_WIDE, fleet_id="FLEET-1",
    )
    assert isinstance(portfolio_risk, PortfolioRiskRecord)
    assert portfolio_finding.finding_type is FindingType.SHARED_DEPENDENCY_CONCENTRATION
    assert registry.assessment is None
    assert registry.definition.status is RiskState.IDENTIFIED


def test_residual_risk_is_unknown_without_effectiveness_evidence():
    registry = RiskRegistry.create("Residual", RiskCategory.ROBUSTNESS, "No effectiveness proof")
    registry.add_assessment(LikelihoodLevel.LIKELY, ImpactSeverity.HIGH)
    residual = registry.evaluate_residual()
    assert residual.is_unknown is True
    assert residual.residual_level is ResidualRiskLevel.UNKNOWN


def test_assessment_is_not_acceptance_and_acceptance_is_human_only():
    registry = RiskRegistry.create("Review", RiskCategory.OPERATIONAL, "Review boundary")
    registry.add_assessment(evidence_ids=["E-1"])
    assert not registry.reviews
    with pytest.raises(ValueError): registry.record_review("", RiskAcceptanceState.ACCEPTED, "valid reason")
    review = registry.record_review("Human Reviewer", RiskAcceptanceState.ACCEPTED, "Explicit human acceptance reason")
    assert review.reviewer == "Human Reviewer"
    assert registry.definition.status is RiskState.ACCEPTED


def test_conflict_is_preserved_not_silently_resolved():
    registry = RiskRegistry.create("Conflict", RiskCategory.ROBUSTNESS, "Conflicting evidence")
    conflict = registry.add_conflict("IMPACT", "P31", "P36", "HIGH", "LOW")
    assert conflict.resolved is False
    assert registry.definition.status is RiskState.CONFLICTING


def test_evidence_provenance_lineage_and_snapshot_reproducibility():
    registry = RiskRegistry.create("Trace", RiskCategory.ROBUSTNESS, "Traceability", model_id="MODEL-1", provenance={"source_id":"P31-1"})
    evidence = registry.add_evidence("P31", "MONITORING", "distribution_shift", {"psi": .3}, verified=True)
    registry.add_assessment(evidence_ids=[evidence.evidence_id], provenance={"source_id":"P31-1"})
    lineage = registry.get_lineage()
    assert lineage["risk_id"] == registry.definition.risk_id
    first, second = registry.create_snapshot(), registry.create_snapshot()
    assert first.content_hash == second.content_hash
    assert RiskSnapshotEngine.verify_snapshot_integrity(first)


def test_snapshot_detects_tampering():
    snapshot = RiskSnapshotEngine.create_snapshot("RSK-1", evidence_snapshot=[{"id":"E1"}])
    tampered = snapshot.model_copy(update={"evidence_snapshot": [{"id":"CHANGED"}]})
    assert RiskSnapshotEngine.verify_snapshot_integrity(snapshot)
    assert not RiskSnapshotEngine.verify_snapshot_integrity(tampered)


def test_dataset_risk_is_isolated_from_p36_model_risk():
    dataset_cards = DatasetRiskService.evaluate_risks({"missing_percentage": 20})
    registry = RiskRegistry.create("Model risk", RiskCategory.MODEL_DRIFT, "Lifecycle risk")
    assert len(dataset_cards) == 6
    assert "level" in dataset_cards[0]
    assert registry.definition.category is RiskCategory.MODEL_DRIFT
    assert not hasattr(registry, "evaluate_risks")


def test_no_hidden_matrix_without_explicit_policy():
    registry = RiskRegistry.create("Policy", RiskCategory.RELIABILITY, "No policy supplied")
    registry.add_assessment(LikelihoodLevel.LIKELY, ImpactSeverity.SEVERE, evidence_ids=["E1"])
    registry.add_evidence("test", "TEST", "reliability", {}, verified=True)
    registry.add_control("Control", "MONITOR", "Control", ControlState.IMPLEMENTED, True, ["E1"])
    residual = registry.evaluate_residual()
    assert residual.policy_id is None
    assert residual.residual_level is ResidualRiskLevel.UNKNOWN


def test_explicit_policy_is_required_for_matrix_evaluation():
    policy = FormalRiskPolicy(policy_id="POL-1", policy_version="1", name="Test policy", authority="Risk committee", effective_date="2026-01-01T00:00:00Z", matrix_definition={"LIKELY":{"HIGH":"RESIDUAL_RISK"}})
    registry = RiskRegistry.create("Policy", RiskCategory.RELIABILITY, "Policy supplied")
    registry.add_assessment(LikelihoodLevel.LIKELY, ImpactSeverity.HIGH, evidence_ids=["E1"])
    registry.add_evidence("test", "TEST", "reliability", {}, verified=True)
    registry.add_control("Control", "MONITOR", "Control", ControlState.IMPLEMENTED, True, ["E1"])
    assert registry.evaluate_residual(policy).policy_id == "POL-1"


def test_all_responsible_ai_dimensions_are_independent():
    from src.ml.model_risk.responsible_ai_engine import ResponsibleAIEngine

    review = ResponsibleAIEngine.evaluate_responsible_ai(
        risk_id="RSK-RAI",
        reviewer="Reviewer",
        decision=RiskAcceptanceState.DEFERRED,
        decision_reason="Review dimensions independently",
        dimensions_data={ResponsibleAIDimension.FAIRNESS: {"status": "OBSERVED_DIFFERENCE"}},
    )
    assert set(ResponsibleAIDimension).issuperset(set(review.dimensions_evaluated.keys()))
    assert review.dimensions_evaluated[ResponsibleAIDimension.FAIRNESS]["status"] == "OBSERVED_DIFFERENCE"
    assert all(
        review.dimensions_evaluated[dimension]["status"] == "UNKNOWN"
        for dimension in set(ResponsibleAIDimension) - {ResponsibleAIDimension.FAIRNESS}
    )
    assert not hasattr(review, "responsible_ai_score")


def test_risk_finding_is_advisory_not_automatic_remediation():
    finding = RiskFindingEngine.create_finding(
        "RSK-1", RiskFindingCategory.CONTROL_GAP, RiskFindingSeverity.MEDIUM,
        "Control review required", "Effectiveness evidence is missing",
        remediation_guidance="Review control evidence",
    )
    service = ModelRiskService()
    assert finding.remediation_guidance == "Review control evidence"
    assert not any(hasattr(service, action) for action in ("remediate", "apply_remediation", "execute_treatment"))


def test_service_store_does_not_mutate_upstream_records():
    with tempfile.TemporaryDirectory() as directory:
        service = ModelRiskService(store=RiskStore(directory))
        reg = service.create_risk_registry("Immutable upstream", RiskCategory.DATA_DRIFT, "P31 evidence reference", model_id="M1")
        assert service.get_risk_registry(reg.definition.risk_id).definition.model_id == "M1"


def test_canonical_api_has_15_get_endpoints_and_extensions_are_separate():
    from src.api import app
    from src.ml.model_risk.risk_routes import router as model_risk_router
    client = TestClient(app)
    risk_id = "MISSING-RISK"
    expected = {
        ("GET", "/api/risks"),
        *(("GET", f"/api/risks/{{risk_id}}{suffix}") for suffix in (
            "", "/assessment", "/impact", "/scenarios", "/affected-parties", "/evidence",
            "/controls", "/treatment", "/residual-risk", "/responsible-ai", "/findings",
            "/reviews", "/lineage", "/snapshot",
        )),
    }
    actual = {
        (method, route.path)
        for route in model_risk_router.routes
        for method in getattr(route, "methods", set())
        if method == "GET" and not route.path.endswith("/validate")
    }
    assert actual == expected
    assert len(actual) == 15
    all_routes = {
        (method, route.path)
        for route in model_risk_router.routes
        for method in getattr(route, "methods", set())
    }
    assert ("GET", "/api/risks/{risk_id}/validate") in all_routes
    assert client.get("/api/risks").status_code == 200
    assert all(client.get(path.replace("{risk_id}", risk_id)).status_code == 404 for _, path in expected if "{risk_id}" in path)


def test_all_12_canonical_cli_commands_are_registered():
    from main import build_parser
    parser = build_parser()
    command_action = next(a for a in parser._actions if isinstance(a, __import__("argparse")._SubParsersAction))
    expected = {"risk-list","risk-show","risk-create","risk-validate","risk-assess","risk-impact","risk-scenarios","risk-evidence","risk-controls","risk-treatment","risk-review","risk-snapshot"}
    actual = {name for name in command_action.choices if name.startswith("risk-")}
    assert actual == expected
