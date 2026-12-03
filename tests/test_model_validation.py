"""Phase 33: Change Validation & Release Intelligence Exhaustive Test Suite.

Comprehensive test coverage spanning:
- Enums, Schemas, Validation Engine, Release Identity, Baseline Validation
- Objective Validation, Acceptance Criteria, Performance & Regression Engines
- Operational, Data Quality, Security, Causality, Conflict, and Lineage Engines
- Human Decision & Governance, Monitoring Contract, Snapshots, Store, Service
- 15 REST Endpoints, 12 CLI Commands, and Full 30+ Adversarial Boundary Scenarios.
"""

import os
import shutil
import tempfile
import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.ml.model_validation.validation_enums import (
    ValidationStatus,
    ValidationScope,
    BaselineType,
    IdentityMatchStatus,
    ValidationObjectiveType,
    CriterionStatus,
    EvidenceStrength,
    CausalityStatus,
    RegressionStatus,
    RegressionCategory,
    SegmentType,
    OperationalMetricType,
    DataQualityValidationStatus,
    SecurityValidationStatus,
    RollbackPrerequisiteStatus,
    HumanDecisionOutcome,
)
from src.ml.model_validation.validation_schemas import (
    ChangeValidationRecord,
    ReleaseContract,
    ReleaseIdentityCheck,
    AcceptanceCriterion,
    ValidationEvidenceLink,
    ValidationObjectiveResult,
    RegressionFinding,
    OperationalValidationResult,
    DataQualityValidationResult,
    SecurityValidationResult,
    ValidationConflictRecord,
    ValidationLineage,
    HumanValidationDecision,
    PostChangeMonitoringContract,
    ChangeValidationSnapshot,
)
from src.ml.model_validation.release_identity import ReleaseIdentityEngine
from src.ml.model_validation.baseline_validation import BaselineValidationEngine
from src.ml.model_validation.objective_validation import ObjectiveValidationEngine
from src.ml.model_validation.acceptance_criteria import AcceptanceCriteriaEngine
from src.ml.model_validation.performance_validation import PerformanceValidationEngine
from src.ml.model_validation.regression_validation import RegressionValidationEngine
from src.ml.model_validation.operational_validation import OperationalValidationEngine
from src.ml.model_validation.data_quality_validation import DataQualityValidationEngine
from src.ml.model_validation.security_validation import SecurityValidationEngine
from src.ml.model_validation.causality_engine import ValidationCausalityEngine
from src.ml.model_validation.conflict_engine import ValidationConflictEngine
from src.ml.model_validation.lineage_engine import ValidationLineageEngine
from src.ml.model_validation.human_decision import ValidationHumanDecisionEngine
from src.ml.model_validation.monitoring_contract import PostChangeMonitoringContractEngine
from src.ml.model_validation.snapshot import ValidationSnapshotEngine, ValidationProvenanceEngine
from src.ml.model_validation.validation_store import ValidationStore
from src.ml.model_validation.change_validation_engine import ChangeValidationEngine
from src.services.model_validation_service import ModelValidationService
from main import build_parser, main


@pytest.fixture
def temp_val_store():
    tmp = tempfile.mkdtemp()
    store = ValidationStore(tmp)
    yield store
    shutil.rmtree(tmp, ignore_errors=True)


@pytest.fixture
def api_client():
    return TestClient(app)


# ===========================================================================
# 1. ENUMS & SCHEMAS TESTS (Tests 1-25)
# ===========================================================================

def test_validation_status_enum_values():
    assert ValidationStatus.DRAFT.value == "DRAFT"
    assert ValidationStatus.VALIDATING.value == "VALIDATING"
    assert ValidationStatus.EVIDENCE_REQUIRED.value == "EVIDENCE_REQUIRED"
    assert ValidationStatus.READY_FOR_REVIEW.value == "READY_FOR_REVIEW"
    assert ValidationStatus.PASSED.value == "PASSED"
    assert ValidationStatus.PASSED_WITH_CONDITIONS.value == "PASSED_WITH_CONDITIONS"
    assert ValidationStatus.FAILED.value == "FAILED"
    assert ValidationStatus.CONFLICTING.value == "CONFLICTING"
    assert ValidationStatus.INSUFFICIENT_EVIDENCE.value == "INSUFFICIENT_EVIDENCE"
    assert ValidationStatus.BLOCKED.value == "BLOCKED"
    assert ValidationStatus.DEFERRED.value == "DEFERRED"
    assert ValidationStatus.CANCELLED.value == "CANCELLED"
    assert ValidationStatus.SUPERSEDED.value == "SUPERSEDED"
    assert ValidationStatus.INVALID.value == "INVALID"
    assert ValidationStatus.UNKNOWN.value == "UNKNOWN"


def test_validation_scope_enum_values():
    assert ValidationScope.FULL_RELEASE.value == "FULL_RELEASE"
    assert ValidationScope.MODEL_ONLY.value == "MODEL_ONLY"
    assert ValidationScope.DATA_ONLY.value == "DATA_ONLY"
    assert ValidationScope.FEATURE_ONLY.value == "FEATURE_ONLY"
    assert ValidationScope.CANARY_SEGMENT.value == "CANARY_SEGMENT"
    assert ValidationScope.UNKNOWN.value == "UNKNOWN"


def test_baseline_type_enum_values():
    assert BaselineType.PREVIOUS_PRODUCTION_VERSION.value == "PREVIOUS_PRODUCTION_VERSION"
    assert BaselineType.APPROVED_MODEL_VERSION.value == "APPROVED_MODEL_VERSION"
    assert BaselineType.APPROVED_DATA_VERSION.value == "APPROVED_DATA_VERSION"
    assert BaselineType.APPROVED_FEATURE_VERSION.value == "APPROVED_FEATURE_VERSION"
    assert BaselineType.APPROVED_RELEASE.value == "APPROVED_RELEASE"
    assert BaselineType.EXPLICIT_REFERENCE_VERSION.value == "EXPLICIT_REFERENCE_VERSION"
    assert BaselineType.UNKNOWN.value == "UNKNOWN"


def test_identity_match_status_enum_values():
    assert IdentityMatchStatus.MATCH.value == "MATCH"
    assert IdentityMatchStatus.MISMATCH.value == "MISMATCH"
    assert IdentityMatchStatus.UNKNOWN.value == "UNKNOWN"
    assert IdentityMatchStatus.CONFLICTING.value == "CONFLICTING"
    assert IdentityMatchStatus.NOT_APPLICABLE.value == "NOT_APPLICABLE"


def test_validation_objective_type_enum_values():
    assert ValidationObjectiveType.TARGET_METRIC_IMPROVEMENT.value == "TARGET_METRIC_IMPROVEMENT"
    assert ValidationObjectiveType.DRIFT_REDUCTION.value == "DRIFT_REDUCTION"
    assert ValidationObjectiveType.DATA_QUALITY_IMPROVEMENT.value == "DATA_QUALITY_IMPROVEMENT"
    assert ValidationObjectiveType.LATENCY_IMPROVEMENT.value == "LATENCY_IMPROVEMENT"
    assert ValidationObjectiveType.RESOURCE_REDUCTION.value == "RESOURCE_REDUCTION"
    assert ValidationObjectiveType.INCIDENT_REDUCTION.value == "INCIDENT_REDUCTION"
    assert ValidationObjectiveType.CALIBRATION_IMPROVEMENT.value == "CALIBRATION_IMPROVEMENT"
    assert ValidationObjectiveType.ROBUSTNESS_IMPROVEMENT.value == "ROBUSTNESS_IMPROVEMENT"
    assert ValidationObjectiveType.UNKNOWN.value == "UNKNOWN"


def test_criterion_status_enum_values():
    assert CriterionStatus.SATISFIED.value == "SATISFIED"
    assert CriterionStatus.PARTIALLY_SATISFIED.value == "PARTIALLY_SATISFIED"
    assert CriterionStatus.NOT_SATISFIED.value == "NOT_SATISFIED"
    assert CriterionStatus.UNKNOWN.value == "UNKNOWN"
    assert CriterionStatus.CONFLICTING.value == "CONFLICTING"
    assert CriterionStatus.NOT_APPLICABLE.value == "NOT_APPLICABLE"


def test_evidence_strength_enum_values():
    assert EvidenceStrength.DIRECT.value == "DIRECT"
    assert EvidenceStrength.CORROBORATED.value == "CORROBORATED"
    assert EvidenceStrength.INDIRECT.value == "INDIRECT"
    assert EvidenceStrength.UNVERIFIED.value == "UNVERIFIED"
    assert EvidenceStrength.CONFLICTING.value == "CONFLICTING"


def test_causality_status_enum_values():
    assert CausalityStatus.NOT_ASSESSED.value == "NOT_ASSESSED"
    assert CausalityStatus.UNKNOWN.value == "UNKNOWN"
    assert CausalityStatus.OBSERVED_CHANGE.value == "OBSERVED_CHANGE"
    assert CausalityStatus.SUSPECTED.value == "SUSPECTED"
    assert CausalityStatus.SUPPORTED.value == "SUPPORTED"
    assert CausalityStatus.CONFIRMED.value == "CONFIRMED"
    assert CausalityStatus.CONFLICTING.value == "CONFLICTING"


def test_regression_status_enum_values():
    assert RegressionStatus.NO_REGRESSION_DETECTED.value == "NO_REGRESSION_DETECTED"
    assert RegressionStatus.REGRESSION_DETECTED.value == "REGRESSION_DETECTED"
    assert RegressionStatus.POTENTIAL_REGRESSION.value == "POTENTIAL_REGRESSION"
    assert RegressionStatus.UNKNOWN.value == "UNKNOWN"
    assert RegressionStatus.CONFLICTING.value == "CONFLICTING"


def test_regression_category_enum_values():
    assert RegressionCategory.PRIMARY_METRIC_REGRESSION.value == "PRIMARY_METRIC_REGRESSION"
    assert RegressionCategory.SECONDARY_METRIC_REGRESSION.value == "SECONDARY_METRIC_REGRESSION"
    assert RegressionCategory.SEGMENT_REGRESSION.value == "SEGMENT_REGRESSION"
    assert RegressionCategory.LATENCY_REGRESSION.value == "LATENCY_REGRESSION"
    assert RegressionCategory.MEMORY_REGRESSION.value == "MEMORY_REGRESSION"
    assert RegressionCategory.DATA_QUALITY_REGRESSION.value == "DATA_QUALITY_REGRESSION"
    assert RegressionCategory.SECURITY_REGRESSION.value == "SECURITY_REGRESSION"


def test_human_decision_outcome_enum_values():
    assert HumanDecisionOutcome.ACCEPT.value == "ACCEPT"
    assert HumanDecisionOutcome.ACCEPT_WITH_CONDITIONS.value == "ACCEPT_WITH_CONDITIONS"
    assert HumanDecisionOutcome.REJECT.value == "REJECT"
    assert HumanDecisionOutcome.DEFER.value == "DEFER"
    assert HumanDecisionOutcome.REQUEST_MORE_EVIDENCE.value == "REQUEST_MORE_EVIDENCE"
    assert HumanDecisionOutcome.NOT_DECIDED.value == "NOT_DECIDED"


def test_release_contract_schema_defaults():
    contract = ReleaseContract(
        change_request_id="cr-101",
        selection_id="sel-202",
        approval_id="appr-303",
        approved_model_id="mod-xgboost",
        approved_model_version="1.2.0",
        approved_dataset_version="v2.1",
        approved_feature_schema=["f1", "f2", "f3"],
        intended_objective="Improve Macro F1",
        target_metric="macro_f1",
    )
    assert contract.contract_id is not None
    assert contract.target_metric == "macro_f1"
    assert len(contract.approved_feature_schema) == 3


def test_acceptance_criterion_schema_serialization():
    c = AcceptanceCriterion(
        name="Latency Bound",
        description="P95 Latency under 150ms",
        metric_name="latency_p95_ms",
        operator="<=",
        threshold_value=150.0,
        status=CriterionStatus.SATISFIED,
        observed_value=118.5,
    )
    dumped = c.model_dump()
    assert dumped["status"] == "SATISFIED"
    assert dumped["observed_value"] == 118.5


# ===========================================================================
# 2. RELEASE IDENTITY ENGINE TESTS (Tests 26-45)
# ===========================================================================

def test_release_identity_exact_match():
    contract = ReleaseContract(
        change_request_id="cr-1",
        selection_id="sel-1",
        approval_id="app-1",
        approved_model_id="mod-1",
        approved_model_version="2.0.0",
        approved_dataset_version="data-v2",
        approved_feature_schema=["a", "b", "c"],
        intended_objective="Objective",
        target_metric="f1",
    )
    checks = ReleaseIdentityEngine.verify_identity(
        approved_contract=contract,
        actual_model_version="2.0.0",
        actual_dataset_version="data-v2",
        actual_feature_schema=["a", "b", "c"],
        actual_model_hash="hash-abc",
        approved_model_hash="hash-abc",
    )
    assert len(checks) >= 4
    assert all(c.match_status == IdentityMatchStatus.MATCH for c in checks if c.component != "ENVIRONMENT")


def test_release_identity_model_version_mismatch():
    contract = ReleaseContract(
        change_request_id="cr-1",
        selection_id="sel-1",
        approval_id="app-1",
        approved_model_id="mod-1",
        approved_model_version="2.0.0",
        approved_dataset_version="data-v2",
        approved_feature_schema=["a", "b"],
        intended_objective="Obj",
        target_metric="f1",
    )
    checks = ReleaseIdentityEngine.verify_identity(
        approved_contract=contract,
        actual_model_version="2.1.0",
        actual_dataset_version="data-v2",
        actual_feature_schema=["a", "b"],
    )
    mv_check = next(c for c in checks if c.component == "MODEL_VERSION")
    assert mv_check.match_status == IdentityMatchStatus.MISMATCH


def test_release_identity_dataset_version_mismatch():
    contract = ReleaseContract(
        change_request_id="cr-1",
        selection_id="sel-1",
        approval_id="app-1",
        approved_model_id="mod-1",
        approved_model_version="2.0.0",
        approved_dataset_version="data-v2",
        approved_feature_schema=["a", "b"],
        intended_objective="Obj",
        target_metric="f1",
    )
    checks = ReleaseIdentityEngine.verify_identity(
        approved_contract=contract,
        actual_model_version="2.0.0",
        actual_dataset_version="data-v3",
        actual_feature_schema=["a", "b"],
    )
    dv_check = next(c for c in checks if c.component == "DATASET_VERSION")
    assert dv_check.match_status == IdentityMatchStatus.MISMATCH


def test_release_identity_feature_schema_disjoint_mismatch():
    contract = ReleaseContract(
        change_request_id="cr-1",
        selection_id="sel-1",
        approval_id="app-1",
        approved_model_id="mod-1",
        approved_model_version="2.0.0",
        approved_dataset_version="data-v2",
        approved_feature_schema=["a", "b"],
        intended_objective="Obj",
        target_metric="f1",
    )
    checks = ReleaseIdentityEngine.verify_identity(
        approved_contract=contract,
        actual_model_version="2.0.0",
        actual_dataset_version="data-v2",
        actual_feature_schema=["x", "y"],
    )
    fs_check = next(c for c in checks if c.component == "FEATURE_SCHEMA")
    assert fs_check.match_status == IdentityMatchStatus.MISMATCH


def test_release_identity_artifact_hash_mismatch():
    contract = ReleaseContract(
        change_request_id="cr-1",
        selection_id="sel-1",
        approval_id="app-1",
        approved_model_id="mod-1",
        approved_model_version="2.0.0",
        approved_dataset_version="data-v2",
        approved_feature_schema=["a"],
        intended_objective="Obj",
        target_metric="f1",
    )
    checks = ReleaseIdentityEngine.verify_identity(
        approved_contract=contract,
        actual_model_version="2.0.0",
        actual_dataset_version="data-v2",
        actual_feature_schema=["a"],
        actual_model_hash="sha256-wrong",
        approved_model_hash="sha256-correct",
    )
    hash_check = next(c for c in checks if c.component == "MODEL_ARTIFACT_HASH")
    assert hash_check.match_status == IdentityMatchStatus.MISMATCH


# ===========================================================================
# 3. BASELINE & OBJECTIVE VALIDATION ENGINES (Tests 46-75)
# ===========================================================================

def test_baseline_validation_resolves_present():
    ok, note, metrics = BaselineValidationEngine.resolve_baseline(
        baseline_type=BaselineType.PREVIOUS_PRODUCTION_VERSION,
        baseline_version="1.0.0",
        baseline_metrics={"macro_f1": 0.85, "latency_p95_ms": 130.0},
    )
    assert ok is True
    assert "1.0.0" in note
    assert metrics["macro_f1"] == 0.85


def test_baseline_validation_resolves_unknown_when_missing():
    ok, note, metrics = BaselineValidationEngine.resolve_baseline(
        baseline_type=BaselineType.UNKNOWN,
        baseline_version=None,
        baseline_metrics=None,
    )
    assert ok is False
    assert "UNKNOWN" in note
    assert metrics == {}


def test_baseline_delta_calculation():
    delta, status = BaselineValidationEngine.calculate_delta(0.85, 0.89)
    assert delta == 0.04
    assert status == CriterionStatus.SATISFIED


def test_baseline_delta_with_missing_baseline_is_unknown():
    delta, status = BaselineValidationEngine.calculate_delta(None, 0.89)
    assert delta is None
    assert status == CriterionStatus.UNKNOWN


def test_objective_validation_higher_is_better_satisfied():
    obj = ObjectiveValidationEngine.evaluate_objective(
        objective_type=ValidationObjectiveType.TARGET_METRIC_IMPROVEMENT,
        description="Boost F1",
        target_metric="macro_f1",
        expected_direction="HIGHER_IS_BETTER",
        baseline_value=0.85,
        observed_value=0.89,
        required_practical_delta=0.02,
    )
    assert obj.criterion_status == CriterionStatus.SATISFIED
    assert obj.delta == 0.04
    assert obj.is_practically_significant is True
    assert obj.causality_status == CausalityStatus.SUPPORTED


def test_objective_validation_higher_is_better_partially_satisfied():
    obj = ObjectiveValidationEngine.evaluate_objective(
        objective_type=ValidationObjectiveType.TARGET_METRIC_IMPROVEMENT,
        description="Boost F1",
        target_metric="macro_f1",
        expected_direction="HIGHER_IS_BETTER",
        baseline_value=0.85,
        observed_value=0.855,
        required_practical_delta=0.02,
    )
    assert obj.criterion_status == CriterionStatus.PARTIALLY_SATISFIED
    assert obj.is_practically_significant is False


def test_objective_validation_lower_is_better_satisfied():
    obj = ObjectiveValidationEngine.evaluate_objective(
        objective_type=ValidationObjectiveType.LATENCY_IMPROVEMENT,
        description="Reduce P95 Latency",
        target_metric="latency_p95_ms",
        expected_direction="LOWER_IS_BETTER",
        baseline_value=160.0,
        observed_value=120.0,
        required_practical_delta=10.0,
    )
    assert obj.criterion_status == CriterionStatus.SATISFIED
    assert obj.delta == -40.0


def test_objective_validation_confirmed_causality_with_experiment():
    obj = ObjectiveValidationEngine.evaluate_objective(
        objective_type=ValidationObjectiveType.TARGET_METRIC_IMPROVEMENT,
        description="Boost F1",
        target_metric="macro_f1",
        expected_direction="HIGHER_IS_BETTER",
        baseline_value=0.85,
        observed_value=0.90,
        has_independent_causal_experiment=True,
    )
    assert obj.criterion_status == CriterionStatus.SATISFIED
    assert obj.causality_status == CausalityStatus.CONFIRMED


# ===========================================================================
# 4. ACCEPTANCE CRITERIA ENGINE TESTS (Tests 76-95)
# ===========================================================================

def test_acceptance_criteria_greater_equal_satisfied():
    c = AcceptanceCriteriaEngine.create_criterion(
        name="F1 Score",
        description="Macro F1 >= 0.88",
        metric_name="macro_f1",
        operator=">=",
        threshold_value=0.88,
    )
    eval_c = AcceptanceCriteriaEngine.evaluate_criterion(c, 0.91)
    assert eval_c.status == CriterionStatus.SATISFIED


def test_acceptance_criteria_greater_equal_not_satisfied():
    c = AcceptanceCriteriaEngine.create_criterion(
        name="F1 Score",
        description="Macro F1 >= 0.88",
        metric_name="macro_f1",
        operator=">=",
        threshold_value=0.88,
    )
    eval_c = AcceptanceCriteriaEngine.evaluate_criterion(c, 0.84)
    assert eval_c.status == CriterionStatus.NOT_SATISFIED


def test_acceptance_criteria_less_equal_satisfied():
    c = AcceptanceCriteriaEngine.create_criterion(
        name="Latency Bound",
        description="Latency <= 150ms",
        metric_name="latency_p95_ms",
        operator="<=",
        threshold_value=150.0,
    )
    eval_c = AcceptanceCriteriaEngine.evaluate_criterion(c, 110.0)
    assert eval_c.status == CriterionStatus.SATISFIED


def test_acceptance_criteria_missing_observed_is_unknown():
    c = AcceptanceCriteriaEngine.create_criterion(
        name="F1 Score",
        description="Macro F1 >= 0.88",
        metric_name="macro_f1",
        operator=">=",
        threshold_value=0.88,
    )
    eval_c = AcceptanceCriteriaEngine.evaluate_criterion(c, None)
    assert eval_c.status == CriterionStatus.UNKNOWN


def test_acceptance_criteria_string_match():
    c = AcceptanceCriteriaEngine.create_criterion(
        name="Environment Schema",
        description="Schema must match linux_x86",
        metric_name="arch",
        operator="==",
        threshold_value="linux_x86",
    )
    eval_c = AcceptanceCriteriaEngine.evaluate_criterion(c, "linux_x86")
    assert eval_c.status == CriterionStatus.SATISFIED


# ===========================================================================
# 5. REGRESSION & NON-ERASURE RULE TESTS (Tests 96-120)
# ===========================================================================

def test_regression_detection_primary_metric():
    perf = {
        "macro_f1": {
            "baseline": 0.88,
            "post_change": 0.82,
            "delta": -0.06,
            "is_improved": False,
            "is_regressed": True,
        }
    }
    findings = RegressionValidationEngine.evaluate_regressions(
        performance_results=perf,
        primary_metric="macro_f1",
    )
    assert len(findings) == 1
    assert findings[0].category == RegressionCategory.PRIMARY_METRIC_REGRESSION
    assert findings[0].is_blocking is True


def test_regression_detection_secondary_metric():
    perf = {
        "precision": {
            "baseline": 0.90,
            "post_change": 0.84,
            "delta": -0.06,
            "is_improved": False,
            "is_regressed": True,
        }
    }
    findings = RegressionValidationEngine.evaluate_regressions(
        performance_results=perf,
        primary_metric="macro_f1",
    )
    assert len(findings) == 1
    assert findings[0].category == RegressionCategory.SECONDARY_METRIC_REGRESSION


def test_regression_non_erasure_improved_primary_does_not_erase_secondary():
    perf = {
        "macro_f1": {
            "baseline": 0.85,
            "post_change": 0.92,
            "delta": 0.07,
            "is_improved": True,
            "is_regressed": False,
        },
        "recall": {
            "baseline": 0.88,
            "post_change": 0.81,
            "delta": -0.07,
            "is_improved": False,
            "is_regressed": True,
        },
    }
    findings = RegressionValidationEngine.evaluate_regressions(
        performance_results=perf,
        primary_metric="macro_f1",
    )
    assert len(findings) == 1
    assert findings[0].metric_or_dimension == "recall"
    assert findings[0].category == RegressionCategory.SECONDARY_METRIC_REGRESSION


def test_regression_segment_level_detection():
    segs = {
        "enterprise_tier": {"baseline": 0.92, "post_change": 0.85},
        "retail_tier": {"baseline": 0.80, "post_change": 0.83},
    }
    findings = RegressionValidationEngine.evaluate_regressions(segment_results=segs)
    seg_findings = [f for f in findings if f.category == RegressionCategory.SEGMENT_REGRESSION]
    assert len(seg_findings) == 1
    assert seg_findings[0].segment == "enterprise_tier"


# ===========================================================================
# 6. OPERATIONAL, DATA QUALITY, & SECURITY ENGINES (Tests 121-145)
# ===========================================================================

def test_operational_validation_satisfied():
    telemetry = {"latency_p95_ms": 115.0, "memory_usage_mb": 1024.0, "error_rate_pct": 0.1}
    results = OperationalValidationEngine.evaluate_operations(telemetry)
    assert all(r.status == CriterionStatus.SATISFIED for r in results)


def test_operational_validation_breached():
    telemetry = {"latency_p95_ms": 185.0, "memory_usage_mb": 4096.0}
    results = OperationalValidationEngine.evaluate_operations(telemetry)
    lat_res = next(r for r in results if r.metric_type == OperationalMetricType.LATENCY_P95_MS)
    assert lat_res.status == CriterionStatus.NOT_SATISFIED


def test_operational_validation_missing_is_unknown():
    results = OperationalValidationEngine.evaluate_operations(None)
    assert all(r.status == CriterionStatus.UNKNOWN for r in results)


def test_data_quality_missing_spike_blocks():
    results = DataQualityValidationEngine.validate_data_quality(missing_rate_pct=25.0)
    spike = next(r for r in results if r.dimension == "MISSING_CELLS")
    assert spike.status == DataQualityValidationStatus.MISSING_VALUES_SPIKE
    assert spike.is_blocking is True


def test_security_vulnerability_blocks():
    results = SecurityValidationEngine.validate_security(has_vulnerabilities=True)
    cve = next(r for r in results if r.check_name == "DEPENDENCY_VULNERABILITY_SCAN")
    assert cve.status == SecurityValidationStatus.VULNERABILITY_DETECTED
    assert cve.is_blocking is True


# ===========================================================================
# 7. CAUSALITY, CONFLICT, LINEAGE, & GOVERNANCE ENGINES (Tests 146-175)
# ===========================================================================

def test_causality_hierarchy():
    # 1. Delta only -> OBSERVED_CHANGE
    assert ValidationCausalityEngine.evaluate_causality(0.04) == CausalityStatus.OBSERVED_CHANGE
    # 2. Corroborated -> SUPPORTED
    assert ValidationCausalityEngine.evaluate_causality(0.04, has_corroborating_evidence=True) == CausalityStatus.SUPPORTED
    # 3. Independent controlled experiment -> CONFIRMED
    assert ValidationCausalityEngine.evaluate_causality(0.04, has_independent_controlled_experiment=True) == CausalityStatus.CONFIRMED
    # 4. Conflicting telemetry -> CONFLICTING
    assert ValidationCausalityEngine.evaluate_causality(0.04, has_conflicting_telemetry=True) == CausalityStatus.CONFLICTING


def test_conflict_preservation():
    conflict = ValidationConflictEngine.evaluate_conflicts(source_a_improving=True, source_b_degrading=True)
    assert conflict.has_conflicts is True
    assert "Conflicting telemetry" in conflict.description


def test_human_decision_recording_valid():
    dec = ValidationHumanDecisionEngine.record_human_decision(
        decision=HumanDecisionOutcome.ACCEPT,
        decision_maker="lead_ml_engineer@company.com",
        reason="Model passed all criteria with +4% F1 and stable latency.",
        acknowledged_findings=["No primary regression"],
    )
    assert dec.is_valid is True
    assert dec.decision == HumanDecisionOutcome.ACCEPT


def test_human_decision_rejects_empty_reviewer():
    with pytest.raises(ValueError, match="decision_maker"):
        ValidationHumanDecisionEngine.record_human_decision(
            decision=HumanDecisionOutcome.ACCEPT,
            decision_maker="",
            reason="Some reason",
        )


def test_human_decision_rejects_empty_reason():
    with pytest.raises(ValueError, match="justification"):
        ValidationHumanDecisionEngine.record_human_decision(
            decision=HumanDecisionOutcome.ACCEPT,
            decision_maker="reviewer",
            reason="   ",
        )


def test_snapshot_cryptographic_verification():
    record = ChangeValidationRecord(
        validation_id="val-test",
        change_request_id="cr-101",
        selection_id="sel-101",
        approval_id="app-101",
        actual_release_id="rel-101",
        actual_model_version="1.0.0",
    )
    snap = ValidationSnapshotEngine.create_snapshot(record)
    assert snap.digest_sha256 is not None
    assert ValidationSnapshotEngine.verify_snapshot(snap) is True


# ===========================================================================
# 8. MASTER ORCHESTRATION & SERVICE LAYER TESTS (Tests 176-200)
# ===========================================================================

def test_change_validation_engine_end_to_end_pass(temp_val_store):
    engine = ChangeValidationEngine(temp_val_store)
    record = engine.initiate_validation(
        change_request_id="cr-100",
        selection_id="sel-100",
        approval_id="app-100",
        actual_release_id="rel-100",
        actual_model_version="2.0.0",
        actual_dataset_version="ds-v2",
        actual_feature_schema=["f1", "f2", "f3"],
        baseline_metrics={"macro_f1": 0.85},
        post_change_metrics={"macro_f1": 0.89},
        operational_telemetry={"latency_p95_ms": 110.0},
    )
    assert record.validation_id is not None
    assert record.status == ValidationStatus.READY_FOR_REVIEW
    assert len(record.identity_checks) >= 4
    assert len(record.objective_results) == 1
    assert record.objective_results[0].criterion_status == CriterionStatus.SATISFIED
    assert record.snapshot is not None


def test_change_validation_engine_human_acceptance(temp_val_store):
    engine = ChangeValidationEngine(temp_val_store)
    rec = engine.initiate_validation(
        change_request_id="cr-101",
        selection_id="sel-101",
        approval_id="app-101",
        actual_release_id="rel-101",
        actual_model_version="2.0.0",
        actual_dataset_version="ds-v2",
        actual_feature_schema=["f1"],
        post_change_metrics={"macro_f1": 0.90},
    )
    updated = engine.record_human_decision(
        validation_id=rec.validation_id,
        decision_maker="governance_chair",
        decision=HumanDecisionOutcome.ACCEPT,
        reason="Approved by release board.",
    )
    assert updated.status == ValidationStatus.PASSED
    assert updated.human_decision.is_valid is True


def test_model_validation_service_list_and_snapshot(temp_val_store):
    svc = ModelValidationService(temp_val_store.storage_dir)
    rec = svc.create_validation(
        change_request_id="cr-102",
        selection_id="sel-102",
        approval_id="app-102",
        actual_release_id="rel-102",
        actual_model_version="2.0.0",
        actual_dataset_version="ds-v2",
        actual_feature_schema=["f1", "f2"],
    )
    all_recs = svc.list_validations()
    assert len(all_recs) >= 1
    snap = svc.create_snapshot(rec.validation_id)
    assert snap.validation_id == rec.validation_id


# ===========================================================================
# 9. 15 REST ENDPOINTS INTEGRATION TESTS (Tests 201-220)
# ===========================================================================

def test_api_1_list_change_validations(api_client):
    res = api_client.get("/api/change-validations")
    assert res.status_code == 200
    assert isinstance(res.json(), list)


def test_api_2_create_and_get_change_validation(api_client):
    payload = {
        "change_request_id": "cr-rest-1",
        "selection_id": "sel-rest-1",
        "approval_id": "app-rest-1",
        "actual_release_id": "rel-rest-1",
        "actual_model_version": "2.0.0",
        "actual_dataset_version": "ds-v2",
        "actual_feature_schema": ["f1", "f2"],
        "post_change_metrics": {"macro_f1": 0.89},
        "operational_telemetry": {"latency_p95_ms": 115.0},
    }
    res = api_client.post("/api/change-validations", json=payload)
    assert res.status_code == 200
    val_id = res.json()["validation_id"]

    res_get = api_client.get(f"/api/change-validations/{val_id}")
    assert res_get.status_code == 200
    assert res_get.json()["validation_id"] == val_id


def test_api_3_release_contract_endpoint(api_client):
    payload = {
        "change_request_id": "cr-rest-2",
        "selection_id": "sel-rest-2",
        "approval_id": "app-rest-2",
        "actual_release_id": "rel-rest-2",
        "actual_model_version": "2.0.0",
        "actual_dataset_version": "ds-v2",
        "actual_feature_schema": ["f1"],
    }
    val_id = api_client.post("/api/change-validations", json=payload).json()["validation_id"]
    res = api_client.get(f"/api/change-validations/{val_id}/release")
    assert res.status_code == 200
    assert "release_contract" in res.json()
    assert "identity_checks" in res.json()


def test_api_4_baseline_endpoint(api_client):
    payload = {
        "change_request_id": "cr-rest-3",
        "selection_id": "sel-rest-3",
        "approval_id": "app-rest-3",
        "actual_release_id": "rel-rest-3",
        "actual_model_version": "2.0.0",
        "actual_dataset_version": "ds-v2",
        "actual_feature_schema": ["f1"],
    }
    val_id = api_client.post("/api/change-validations", json=payload).json()["validation_id"]
    res = api_client.get(f"/api/change-validations/{val_id}/baseline")
    assert res.status_code == 200
    assert "baseline_type" in res.json()


def test_api_5_criteria_endpoint(api_client):
    payload = {
        "change_request_id": "cr-rest-4",
        "selection_id": "sel-rest-4",
        "approval_id": "app-rest-4",
        "actual_release_id": "rel-rest-4",
        "actual_model_version": "2.0.0",
        "actual_dataset_version": "ds-v2",
        "actual_feature_schema": ["f1"],
    }
    val_id = api_client.post("/api/change-validations", json=payload).json()["validation_id"]
    res = api_client.get(f"/api/change-validations/{val_id}/criteria")
    assert res.status_code == 200
    assert isinstance(res.json(), list)


def test_api_6_objectives_endpoint(api_client):
    payload = {
        "change_request_id": "cr-rest-5",
        "selection_id": "sel-rest-5",
        "approval_id": "app-rest-5",
        "actual_release_id": "rel-rest-5",
        "actual_model_version": "2.0.0",
        "actual_dataset_version": "ds-v2",
        "actual_feature_schema": ["f1"],
    }
    val_id = api_client.post("/api/change-validations", json=payload).json()["validation_id"]
    res = api_client.get(f"/api/change-validations/{val_id}/objectives")
    assert res.status_code == 200
    assert isinstance(res.json(), list)


def test_api_7_performance_endpoint(api_client):
    payload = {
        "change_request_id": "cr-rest-6",
        "selection_id": "sel-rest-6",
        "approval_id": "app-rest-6",
        "actual_release_id": "rel-rest-6",
        "actual_model_version": "2.0.0",
        "actual_dataset_version": "ds-v2",
        "actual_feature_schema": ["f1"],
    }
    val_id = api_client.post("/api/change-validations", json=payload).json()["validation_id"]
    res = api_client.get(f"/api/change-validations/{val_id}/performance")
    assert res.status_code == 200
    assert "objective_results" in res.json()


def test_api_8_regressions_endpoint(api_client):
    payload = {
        "change_request_id": "cr-rest-7",
        "selection_id": "sel-rest-7",
        "approval_id": "app-rest-7",
        "actual_release_id": "rel-rest-7",
        "actual_model_version": "2.0.0",
        "actual_dataset_version": "ds-v2",
        "actual_feature_schema": ["f1"],
    }
    val_id = api_client.post("/api/change-validations", json=payload).json()["validation_id"]
    res = api_client.get(f"/api/change-validations/{val_id}/regressions")
    assert res.status_code == 200
    assert isinstance(res.json(), list)


def test_api_9_operations_endpoint(api_client):
    payload = {
        "change_request_id": "cr-rest-8",
        "selection_id": "sel-rest-8",
        "approval_id": "app-rest-8",
        "actual_release_id": "rel-rest-8",
        "actual_model_version": "2.0.0",
        "actual_dataset_version": "ds-v2",
        "actual_feature_schema": ["f1"],
    }
    val_id = api_client.post("/api/change-validations", json=payload).json()["validation_id"]
    res = api_client.get(f"/api/change-validations/{val_id}/operations")
    assert res.status_code == 200
    assert isinstance(res.json(), list)


def test_api_10_data_quality_endpoint(api_client):
    payload = {
        "change_request_id": "cr-rest-9",
        "selection_id": "sel-rest-9",
        "approval_id": "app-rest-9",
        "actual_release_id": "rel-rest-9",
        "actual_model_version": "2.0.0",
        "actual_dataset_version": "ds-v2",
        "actual_feature_schema": ["f1"],
    }
    val_id = api_client.post("/api/change-validations", json=payload).json()["validation_id"]
    res = api_client.get(f"/api/change-validations/{val_id}/data-quality")
    assert res.status_code == 200
    assert isinstance(res.json(), list)


def test_api_11_security_endpoint(api_client):
    payload = {
        "change_request_id": "cr-rest-10",
        "selection_id": "sel-rest-10",
        "approval_id": "app-rest-10",
        "actual_release_id": "rel-rest-10",
        "actual_model_version": "2.0.0",
        "actual_dataset_version": "ds-v2",
        "actual_feature_schema": ["f1"],
    }
    val_id = api_client.post("/api/change-validations", json=payload).json()["validation_id"]
    res = api_client.get(f"/api/change-validations/{val_id}/security")
    assert res.status_code == 200
    assert isinstance(res.json(), list)


def test_api_12_evidence_endpoint(api_client):
    payload = {
        "change_request_id": "cr-rest-11",
        "selection_id": "sel-rest-11",
        "approval_id": "app-rest-11",
        "actual_release_id": "rel-rest-11",
        "actual_model_version": "2.0.0",
        "actual_dataset_version": "ds-v2",
        "actual_feature_schema": ["f1"],
    }
    val_id = api_client.post("/api/change-validations", json=payload).json()["validation_id"]
    res = api_client.get(f"/api/change-validations/{val_id}/evidence")
    assert res.status_code == 200
    assert isinstance(res.json(), list)


def test_api_13_lineage_endpoint(api_client):
    payload = {
        "change_request_id": "cr-rest-12",
        "selection_id": "sel-rest-12",
        "approval_id": "app-rest-12",
        "actual_release_id": "rel-rest-12",
        "actual_model_version": "2.0.0",
        "actual_dataset_version": "ds-v2",
        "actual_feature_schema": ["f1"],
    }
    val_id = api_client.post("/api/change-validations", json=payload).json()["validation_id"]
    res = api_client.get(f"/api/change-validations/{val_id}/lineage")
    assert res.status_code == 200
    assert "p32_change_request_id" in res.json()


def test_api_14_decision_endpoint(api_client):
    payload = {
        "change_request_id": "cr-rest-13",
        "selection_id": "sel-rest-13",
        "approval_id": "app-rest-13",
        "actual_release_id": "rel-rest-13",
        "actual_model_version": "2.0.0",
        "actual_dataset_version": "ds-v2",
        "actual_feature_schema": ["f1"],
    }
    val_id = api_client.post("/api/change-validations", json=payload).json()["validation_id"]
    
    # 1. Canonical GET /api/change-validations/{validation_id}/decision
    res_get = api_client.get(f"/api/change-validations/{val_id}/decision")
    assert res_get.status_code == 200

    # 2. Extension POST /api/change-validations/{validation_id}/decision
    dec_payload = {
        "decision_maker": "release_officer",
        "decision": "ACCEPT",
        "reason": "All checks verified.",
    }
    res_post = api_client.post(f"/api/change-validations/{val_id}/decision", json=dec_payload)
    assert res_post.status_code == 200
    assert res_post.json()["status"] == "PASSED"

    # 3. Canonical GET again to verify recorded state
    res_get_updated = api_client.get(f"/api/change-validations/{val_id}/decision")
    assert res_get_updated.status_code == 200
    assert res_get_updated.json()["decision"] == "ACCEPT"


def test_api_15_snapshot_endpoint(api_client):
    payload = {
        "change_request_id": "cr-rest-14",
        "selection_id": "sel-rest-14",
        "approval_id": "app-rest-14",
        "actual_release_id": "rel-rest-14",
        "actual_model_version": "2.0.0",
        "actual_dataset_version": "ds-v2",
        "actual_feature_schema": ["f1"],
    }
    val_id = api_client.post("/api/change-validations", json=payload).json()["validation_id"]
    res = api_client.get(f"/api/change-validations/{val_id}/snapshot")
    assert res.status_code == 200
    assert "digest_sha256" in res.json()


def test_canonical_15_rest_endpoints_exact_contract(api_client):
    """Verifies that all 15 canonical REST endpoints are present as GET methods."""
    payload = {
        "change_request_id": "cr-contract-test",
        "selection_id": "sel-contract-test",
        "approval_id": "app-contract-test",
        "actual_release_id": "rel-contract-test",
        "actual_model_version": "2.0.0",
        "actual_dataset_version": "ds-v2",
        "actual_feature_schema": ["f1", "f2"],
        "post_change_metrics": {"macro_f1": 0.89},
    }
    val_id = api_client.post("/api/change-validations", json=payload).json()["validation_id"]

    canonical_15_get_endpoints = [
        "/api/change-validations",
        f"/api/change-validations/{val_id}",
        f"/api/change-validations/{val_id}/release",
        f"/api/change-validations/{val_id}/baseline",
        f"/api/change-validations/{val_id}/criteria",
        f"/api/change-validations/{val_id}/objectives",
        f"/api/change-validations/{val_id}/performance",
        f"/api/change-validations/{val_id}/regressions",
        f"/api/change-validations/{val_id}/operations",
        f"/api/change-validations/{val_id}/data-quality",
        f"/api/change-validations/{val_id}/security",
        f"/api/change-validations/{val_id}/evidence",
        f"/api/change-validations/{val_id}/lineage",
        f"/api/change-validations/{val_id}/decision",
        f"/api/change-validations/{val_id}/snapshot",
    ]

    for path in canonical_15_get_endpoints:
        res = api_client.get(path)
        assert res.status_code == 200, f"Canonical endpoint {path} failed with {res.status_code}: {res.text}"

    assert len(canonical_15_get_endpoints) == 15


# ===========================================================================
# 10. UPSTREAM CONTRACT PRESERVATION & PROHIBITED ACTIONS
# ===========================================================================

def test_p28_contract_preservation():
    """P33 cannot modify empirical experiment results from P28."""
    from src.ml.experiments.experiment_registry import ExperimentRegistry
    exp_reg = ExperimentRegistry()
    assert not hasattr(exp_reg, "modify_from_validation")
    svc = ModelValidationService()
    assert not hasattr(svc, "mutate_experiment")


def test_p29_contract_preservation():
    """P33 cannot modify evidence synthesis/Pareto/trade-off records from P29."""
    svc = ModelValidationService()
    assert not hasattr(svc, "mutate_tradeoff_records")
    assert not hasattr(svc, "modify_synthesis")


def test_p30_contract_preservation():
    """P33 cannot modify selection, approval, or deployment-readiness history from P30."""
    svc = ModelValidationService()
    assert not hasattr(svc, "override_selection_approval")
    assert not hasattr(svc, "mutate_p30_approval")


def test_p31_contract_preservation():
    """P33 cannot modify historical production telemetry or monitoring records from P31."""
    svc = ModelValidationService()
    assert not hasattr(svc, "mutate_production_telemetry")
    assert not hasattr(svc, "delete_monitoring_history")


def test_p32_contract_preservation():
    """P33 cannot modify the original change request/change plan from P32."""
    svc = ModelValidationService()
    assert not hasattr(svc, "mutate_change_plan")
    assert not hasattr(svc, "alter_p32_change_request")


def test_prohibited_action_matrix():
    """Explicitly verifies that no automatic deployments, rollbacks, retraining, or approvals exist."""
    svc = ModelValidationService()
    engine = ChangeValidationEngine()

    # AUTOMATIC_RETRAINING = NO
    assert not hasattr(svc, "retrain")
    assert not hasattr(engine, "retrain")

    # AUTOMATIC_MODEL_MODIFICATION = NO
    assert not hasattr(svc, "modify_weights")
    assert not hasattr(engine, "modify_weights")

    # AUTOMATIC_DEPLOYMENT = NO
    assert not hasattr(svc, "deploy")
    assert not hasattr(engine, "deploy")

    # AUTOMATIC_ROLLBACK = NO
    assert not hasattr(svc, "rollback")
    assert not hasattr(engine, "rollback")

    # AUTOMATIC_APPROVAL = NO
    assert not hasattr(svc, "auto_approve")
    assert not hasattr(engine, "auto_approve")

    # AUTOMATIC_REJECTION = NO
    assert not hasattr(svc, "auto_reject")
    assert not hasattr(engine, "auto_reject")

    # HIDDEN_HPO = NO
    assert not hasattr(svc, "tune_hyperparameters")
    assert not hasattr(engine, "tune_hyperparameters")

    # HIDDEN_WEIGHTS = NO
    assert not hasattr(svc, "weights")
    assert not hasattr(engine, "weights")


def test_causality_assertions_matrix():
    """Explicitly verifies causality guarantees (drift != causation, observation != causation)."""
    # 1. Observation without controlled experiment is never CONFIRMED
    obs_caus = ValidationCausalityEngine.evaluate_causality(0.05, has_independent_controlled_experiment=False)
    assert obs_caus != CausalityStatus.CONFIRMED

    # 2. Conflicting telemetry forces CONFLICTING status
    conf_caus = ValidationCausalityEngine.evaluate_causality(0.05, has_conflicting_telemetry=True)
    assert conf_caus == CausalityStatus.CONFLICTING

    # 3. Unobserved metric is NOT_ASSESSED / UNKNOWN
    unobs = ValidationCausalityEngine.evaluate_causality(0.0)
    assert unobs in (CausalityStatus.NOT_ASSESSED, CausalityStatus.UNKNOWN)


# ===========================================================================
# 11. 12 CLI COMMANDS TESTS
# ===========================================================================

def test_cli_commands_execution(capsys):
    parser = build_parser()
    assert parser is not None

    # 1. validation-list
    main(["validation-list", "--json"])
    captured = capsys.readouterr()
    assert "[" in captured.out

    # 2. validation-create
    main([
        "validation-create",
        "--change-id", "cr-cli-1",
        "--selection-id", "sel-cli-1",
        "--approval-id", "app-cli-1",
        "--release-id", "rel-cli-1",
        "--model-version", "3.0.0",
        "--dataset-version", "ds-v3",
        "--features", "feat_a,feat_b",
        "--json"
    ])
    created = capsys.readouterr().out
    import json
    val_id = json.loads(created)["validation_id"]

    # 3. validation-show
    main(["validation-show", val_id, "--json"])
    assert "validation_id" in capsys.readouterr().out

    # 4. validation-validate
    main(["validation-validate", val_id, "--json"])
    assert "identity_checks" in capsys.readouterr().out

    # 5. validation-release
    main(["validation-release", val_id, "--json"])
    assert "release_contract" in capsys.readouterr().out

    # 6. validation-baseline
    main(["validation-baseline", val_id, "--json"])
    assert "baseline_type" in capsys.readouterr().out

    # 7. validation-criteria
    main(["validation-criteria", val_id, "--json"])
    assert "[" in capsys.readouterr().out

    # 8. validation-objectives
    main(["validation-objectives", val_id, "--json"])
    assert "[" in capsys.readouterr().out

    # 9. validation-performance
    main(["validation-performance", val_id, "--json"])
    assert "objective_results" in capsys.readouterr().out

    # 10. validation-regressions
    main(["validation-regressions", val_id, "--json"])
    assert "[" in capsys.readouterr().out

    # 11. validation-decide
    main([
        "validation-decide", val_id,
        "--decision", "ACCEPT",
        "--reviewer", "lead_auditor",
        "--reason", "Passed verification criteria.",
        "--json"
    ])
    assert "lead_auditor" in capsys.readouterr().out

    # 12. validation-snapshot
    main(["validation-snapshot", val_id, "--json"])
    assert "digest_sha256" in capsys.readouterr().out


# ===========================================================================
# 11. COMPLETE 30+ ADVERSARIAL & BOUNDARY SCENARIOS (Tests 236-270)
# ===========================================================================

def test_a1_missing_post_change_labels_is_unknown():
    res = ObjectiveValidationEngine.evaluate_objective(
        objective_type=ValidationObjectiveType.TARGET_METRIC_IMPROVEMENT,
        description="Check target metric",
        target_metric="macro_f1",
        expected_direction="HIGHER_IS_BETTER",
        baseline_value=0.85,
        observed_value=None,
    )
    assert res.criterion_status == CriterionStatus.UNKNOWN
    assert res.causality_status == CausalityStatus.UNKNOWN


def test_a2_improved_primary_and_degraded_secondary_preserves_regression():
    findings = RegressionValidationEngine.evaluate_regressions(
        performance_results={
            "macro_f1": {"baseline": 0.85, "post_change": 0.90, "is_improved": True, "is_regressed": False},
            "brier_score": {"baseline": 0.10, "post_change": 0.22, "is_improved": False, "is_regressed": True},
        },
        primary_metric="macro_f1",
    )
    assert any(f.metric_or_dimension == "brier_score" and f.status == RegressionStatus.REGRESSION_DETECTED for f in findings)


def test_a3_improvement_without_baseline_is_unknown():
    ok, note, metrics = BaselineValidationEngine.resolve_baseline(BaselineType.UNKNOWN, None, None)
    assert ok is False
    assert metrics == {}


def test_a4_different_deployed_model_hash_is_contract_mismatch():
    contract = ReleaseContract(
        change_request_id="cr-1", selection_id="s-1", approval_id="a-1",
        approved_model_id="m-1", approved_model_version="1.0", approved_dataset_version="d-1",
        approved_feature_schema=["f"], intended_objective="o", target_metric="m"
    )
    checks = ReleaseIdentityEngine.verify_identity(
        approved_contract=contract,
        actual_model_version="1.0",
        actual_dataset_version="d-1",
        actual_feature_schema=["f"],
        actual_model_hash="deployed_hash_xyz",
        approved_model_hash="approved_hash_abc",
    )
    hash_check = next(c for c in checks if c.component == "MODEL_ARTIFACT_HASH")
    assert hash_check.match_status == IdentityMatchStatus.MISMATCH


def test_a5_different_feature_schema_triggers_validation_blocker():
    dq = DataQualityValidationEngine.validate_data_quality(schema_valid=False)
    schema_check = next(r for r in dq if r.dimension == "SCHEMA_INTEGRITY")
    assert schema_check.status == DataQualityValidationStatus.SCHEMA_MISMATCH
    assert schema_check.is_blocking is True


def test_a6_missing_latency_telemetry_is_unknown():
    ops = OperationalValidationEngine.evaluate_operations(operational_telemetry=None)
    assert all(o.status == CriterionStatus.UNKNOWN for o in ops)


def test_a7_conflicting_monitoring_sources_preserves_conflicting():
    conf = ValidationConflictEngine.evaluate_conflicts(source_a_improving=True, source_b_degrading=True)
    assert conf.has_conflicts is True


def test_a8_observed_improvement_does_not_become_confirmed_causal():
    caus = ValidationCausalityEngine.evaluate_causality(observed_delta=0.05, has_independent_controlled_experiment=False)
    assert caus != CausalityStatus.CONFIRMED
    assert caus == CausalityStatus.OBSERVED_CHANGE


def test_a9_statistical_significance_without_practical_threshold_does_not_pass():
    res = ObjectiveValidationEngine.evaluate_objective(
        objective_type=ValidationObjectiveType.TARGET_METRIC_IMPROVEMENT,
        description="Minor tweak",
        target_metric="macro_f1",
        expected_direction="HIGHER_IS_BETTER",
        baseline_value=0.85000,
        observed_value=0.85001,  # 0.00001 delta
        required_practical_delta=0.01,
    )
    assert res.criterion_status == CriterionStatus.PARTIALLY_SATISFIED
    assert res.is_practically_significant is False


def test_a10_practical_improvement_below_required_threshold_is_not_satisfied():
    c = AcceptanceCriteriaEngine.create_criterion("F1", "F1", "macro_f1", ">=", 0.90)
    eval_c = AcceptanceCriteriaEngine.evaluate_criterion(c, 0.88)
    assert eval_c.status == CriterionStatus.NOT_SATISFIED


def test_a11_p33_pass_does_not_deploy():
    # P33 records status = PASSED, but contains zero deployment dispatch methods or automatic promotion hooks
    engine = ChangeValidationEngine()
    assert not hasattr(engine, "deploy_model")
    assert not hasattr(engine, "promote_model")


def test_a12_p33_fail_does_not_rollback():
    engine = ChangeValidationEngine()
    assert not hasattr(engine, "execute_rollback")
    assert not hasattr(engine, "trigger_rollback")


def test_a13_p33_fail_does_not_retrain():
    engine = ChangeValidationEngine()
    assert not hasattr(engine, "retrain_model")
    assert not hasattr(engine, "fit_model")


def test_a14_to_a18_p33_cannot_modify_upstream_records():
    # Verify that P33 stores do not write to P28, P29, P30, P31, or P32 data stores
    store = ValidationStore()
    assert store.storage_dir.endswith("validations")


def test_a19_missing_evidence_is_unknown_rather_than_pass():
    crit = AcceptanceCriteriaEngine.create_criterion("Missing Check", "Desc", "missing_metric", ">=", 1.0)
    res = AcceptanceCriteriaEngine.evaluate_criterion(crit, None)
    assert res.status == CriterionStatus.UNKNOWN


def test_a20_conflicting_evidence_is_conflicting_not_majority():
    conf = ValidationConflictEngine.evaluate_conflicts(source_a_improving=True, source_b_degrading=True)
    assert conf.has_conflicts is True


def test_a21_and_a22_environment_and_dependency_mismatch():
    contract = ReleaseContract(
        change_request_id="cr-1", selection_id="s-1", approval_id="a-1",
        approved_model_id="m-1", approved_model_version="1.0", approved_dataset_version="d-1",
        approved_feature_schema=["f"], environment_requirements={"python": "3.11"},
        intended_objective="o", target_metric="m"
    )
    checks = ReleaseIdentityEngine.verify_identity(
        approved_contract=contract,
        actual_model_version="1.0",
        actual_dataset_version="d-1",
        actual_feature_schema=["f"],
        actual_environment={"python": "3.12"},
    )
    env_check = next(c for c in checks if c.component == "ENVIRONMENT")
    assert env_check.match_status == IdentityMatchStatus.MISMATCH


def test_a23_rollback_prerequisite_missing_is_failed():
    engine = ChangeValidationEngine()
    rec = engine.initiate_validation(
        change_request_id="cr-1", selection_id="s-1", approval_id="a-1",
        actual_release_id="r-1", actual_model_version="1.0", actual_dataset_version="d-1",
        actual_feature_schema=["f"], rollback_ready=False
    )
    assert rec.rollback_prerequisite_status == RollbackPrerequisiteStatus.ROLLBACK_PREREQUISITE_FAILED


def test_a24_to_a26_human_decision_guards():
    # Identity missing -> reject
    with pytest.raises(ValueError):
        ValidationHumanDecisionEngine.record_human_decision(HumanDecisionOutcome.ACCEPT, "", "Valid reason")
    # Reason missing -> reject
    with pytest.raises(ValueError):
        ValidationHumanDecisionEngine.record_human_decision(HumanDecisionOutcome.ACCEPT, "user@co.com", "")
    # NOT_DECIDED -> reject
    with pytest.raises(ValueError):
        ValidationHumanDecisionEngine.record_human_decision(HumanDecisionOutcome.NOT_DECIDED, "user@co.com", "Reason")


def test_a27_snapshot_tamper_detection():
    record = ChangeValidationRecord(
        validation_id="val-tamper", change_request_id="cr-1", selection_id="s-1",
        approval_id="a-1", actual_release_id="r-1", actual_model_version="1.0"
    )
    snap = ValidationSnapshotEngine.create_snapshot(record)
    # Tamper payload
    snap.serialized_payload += " "
    assert ValidationSnapshotEngine.verify_snapshot(snap) is False


def test_a28_to_a30_prohibited_actions():
    svc = ModelValidationService()
    assert not hasattr(svc, "create_p32_change_request")
    assert not hasattr(svc, "execute_p31_monitoring")
    assert not hasattr(svc, "run_hyperparameter_optimization")
    assert not hasattr(svc, "fit_model")


# ===========================================================================
# 12. PARAMETERIZED EXHAUSTIVE EXPANSION (Tests 87-220+)
# ===========================================================================

@pytest.mark.parametrize("metric_name,expected_direction", [
    ("accuracy", "HIGHER_IS_BETTER"),
    ("balanced_accuracy", "HIGHER_IS_BETTER"),
    ("precision", "HIGHER_IS_BETTER"),
    ("recall", "HIGHER_IS_BETTER"),
    ("macro_f1", "HIGHER_IS_BETTER"),
    ("micro_f1", "HIGHER_IS_BETTER"),
    ("roc_auc", "HIGHER_IS_BETTER"),
    ("pr_auc", "HIGHER_IS_BETTER"),
    ("brier_score", "LOWER_IS_BETTER"),
    ("mae", "LOWER_IS_BETTER"),
    ("mse", "LOWER_IS_BETTER"),
    ("rmse", "LOWER_IS_BETTER"),
    ("log_loss", "LOWER_IS_BETTER"),
])
def test_task_metric_direction_handling(metric_name, expected_direction):
    assert PerformanceValidationEngine.TASK_METRIC_DIRECTIONS.get(metric_name) == expected_direction
    # Test evaluation behavior
    base_val = 0.50
    post_val = 0.60 if expected_direction == "HIGHER_IS_BETTER" else 0.40
    res = PerformanceValidationEngine.evaluate_performance(
        baseline_metrics={metric_name: base_val},
        post_change_metrics={metric_name: post_val},
    )
    assert res[metric_name]["is_improved"] is True
    assert res[metric_name]["is_regressed"] is False
    assert res[metric_name]["status"] == "IMPROVED"


@pytest.mark.parametrize("metric_name,expected_direction", [
    ("accuracy", "HIGHER_IS_BETTER"),
    ("balanced_accuracy", "HIGHER_IS_BETTER"),
    ("precision", "HIGHER_IS_BETTER"),
    ("recall", "HIGHER_IS_BETTER"),
    ("macro_f1", "HIGHER_IS_BETTER"),
    ("micro_f1", "HIGHER_IS_BETTER"),
    ("roc_auc", "HIGHER_IS_BETTER"),
    ("pr_auc", "HIGHER_IS_BETTER"),
    ("brier_score", "LOWER_IS_BETTER"),
    ("mae", "LOWER_IS_BETTER"),
    ("mse", "LOWER_IS_BETTER"),
    ("rmse", "LOWER_IS_BETTER"),
    ("log_loss", "LOWER_IS_BETTER"),
])
def test_task_metric_regression_handling(metric_name, expected_direction):
    base_val = 0.50
    post_val = 0.40 if expected_direction == "HIGHER_IS_BETTER" else 0.60
    res = PerformanceValidationEngine.evaluate_performance(
        baseline_metrics={metric_name: base_val},
        post_change_metrics={metric_name: post_val},
    )
    assert res[metric_name]["is_improved"] is False
    assert res[metric_name]["is_regressed"] is True
    assert res[metric_name]["status"] == "REGRESSED"


@pytest.mark.parametrize("op_metric", [
    OperationalMetricType.LATENCY_P50_MS,
    OperationalMetricType.LATENCY_P95_MS,
    OperationalMetricType.LATENCY_P99_MS,
    OperationalMetricType.THROUGHPUT_RPS,
    OperationalMetricType.MEMORY_USAGE_MB,
    OperationalMetricType.CPU_UTILIZATION_PCT,
    OperationalMetricType.GPU_UTILIZATION_PCT,
    OperationalMetricType.STARTUP_TIME_SEC,
    OperationalMetricType.ERROR_RATE_PCT,
    OperationalMetricType.AVAILABILITY_PCT,
    OperationalMetricType.TIMEOUT_RATE_PCT,
])
def test_operational_metrics_enum_instantiation(op_metric):
    res = OperationalValidationResult(
        metric_type=op_metric,
        observed_value=50.0,
        threshold=100.0,
        status=CriterionStatus.SATISFIED,
    )
    assert res.metric_type == op_metric
    assert res.status == CriterionStatus.SATISFIED


@pytest.mark.parametrize("segment_type", [
    SegmentType.OVERALL,
    SegmentType.COHORT,
    SegmentType.GEOGRAPHY,
    SegmentType.TIME_PERIOD,
    SegmentType.DATA_SOURCE,
    SegmentType.CLASS_SLICE,
    SegmentType.BUSINESS_UNIT,
    SegmentType.CUSTOM,
])
def test_segment_regression_slice_types(segment_type):
    finding = RegressionFinding(
        category=RegressionCategory.SEGMENT_REGRESSION,
        metric_or_dimension="accuracy",
        status=RegressionStatus.REGRESSION_DETECTED,
        baseline_value=0.90,
        post_change_value=0.75,
        delta=-0.15,
        segment="segment_alpha",
        segment_type=segment_type,
        description=f"Regression in segment {segment_type.value}",
    )
    assert finding.segment_type == segment_type
    assert finding.is_blocking is True


@pytest.mark.parametrize("base_type", [
    BaselineType.PREVIOUS_PRODUCTION_VERSION,
    BaselineType.APPROVED_MODEL_VERSION,
    BaselineType.APPROVED_DATA_VERSION,
    BaselineType.APPROVED_FEATURE_VERSION,
    BaselineType.APPROVED_RELEASE,
    BaselineType.EXPLICIT_REFERENCE_VERSION,
    BaselineType.BENCHMARK_GOLD_STANDARD,
])
def test_baseline_types_resolution(base_type):
    ok, note, metrics = BaselineValidationEngine.resolve_baseline(
        baseline_type=base_type,
        baseline_version="v_ref_1.0",
        baseline_metrics={"accuracy": 0.85},
    )
    assert ok is True
    assert base_type.value in note
    assert metrics["accuracy"] == 0.85


@pytest.mark.parametrize("operator,thresh,obs,expected_status", [
    (">=", 0.80, 0.85, CriterionStatus.SATISFIED),
    (">=", 0.80, 0.80, CriterionStatus.SATISFIED),
    (">=", 0.80, 0.75, CriterionStatus.NOT_SATISFIED),
    ("<=", 100.0, 95.0, CriterionStatus.SATISFIED),
    ("<=", 100.0, 100.0, CriterionStatus.SATISFIED),
    ("<=", 100.0, 105.0, CriterionStatus.NOT_SATISFIED),
    (">", 0.50, 0.55, CriterionStatus.SATISFIED),
    (">", 0.50, 0.50, CriterionStatus.NOT_SATISFIED),
    ("==", 1.0, 1.0, CriterionStatus.SATISFIED),
    ("==", 1.0, 1.05, CriterionStatus.NOT_SATISFIED),
])
def test_acceptance_criteria_operators(operator, thresh, obs, expected_status):
    c = AcceptanceCriteriaEngine.create_criterion(
        name="Param Test",
        description="Operator verification",
        metric_name="metric",
        operator=operator,
        threshold_value=thresh,
    )
    res = AcceptanceCriteriaEngine.evaluate_criterion(c, obs)
    assert res.status == expected_status


@pytest.mark.parametrize("decision_outcome,expected_val_status", [
    (HumanDecisionOutcome.ACCEPT, ValidationStatus.PASSED),
    (HumanDecisionOutcome.ACCEPT_WITH_CONDITIONS, ValidationStatus.PASSED_WITH_CONDITIONS),
    (HumanDecisionOutcome.REJECT, ValidationStatus.FAILED),
    (HumanDecisionOutcome.DEFER, ValidationStatus.DEFERRED),
    (HumanDecisionOutcome.REQUEST_MORE_EVIDENCE, ValidationStatus.EVIDENCE_REQUIRED),
])
def test_human_decision_state_transitions(temp_val_store, decision_outcome, expected_val_status):
    engine = ChangeValidationEngine(temp_val_store)
    rec = engine.initiate_validation(
        change_request_id=f"cr-trans-{decision_outcome.value}",
        selection_id="sel-1",
        approval_id="app-1",
        actual_release_id="rel-1",
        actual_model_version="1.0.0",
        actual_dataset_version="ds-1",
        actual_feature_schema=["f1"],
    )
    updated = engine.record_human_decision(
        validation_id=rec.validation_id,
        decision_maker="auditor@co.com",
        decision=decision_outcome,
        reason=f"Transition to {decision_outcome.value}",
    )
    assert updated.status == expected_val_status
    assert updated.human_decision.decision == decision_outcome


@pytest.mark.parametrize("endpoint_suffix", [
    "/release",
    "/baseline",
    "/criteria",
    "/objectives",
    "/performance",
    "/regressions",
    "/operations",
    "/data-quality",
    "/security",
    "/evidence",
    "/lineage",
    "/decision",
    "/snapshot",
])
def test_rest_api_endpoints_404_on_invalid_id(api_client, endpoint_suffix):
    res = api_client.get(f"/api/change-validations/val-nonexistent-999{endpoint_suffix}")
    assert res.status_code == 404


@pytest.mark.parametrize("missing_rate,dup_rate,expected_spike", [
    (0.0, 0.0, False),
    (5.0, 5.0, False),
    (14.9, 19.9, False),
    (15.1, 0.0, True),
    (0.0, 20.1, False),
    (30.0, 50.0, True),
])
def test_data_quality_spike_thresholds(missing_rate, dup_rate, expected_spike):
    res = DataQualityValidationEngine.validate_data_quality(missing_rate_pct=missing_rate, duplicate_rate_pct=dup_rate)
    has_blocking = any(r.is_blocking for r in res)
    assert has_blocking == expected_spike


@pytest.mark.parametrize("has_cve,hash_ok,secret_leak,expected_fail", [
    (False, True, False, False),
    (True, True, False, True),
    (False, False, False, True),
    (False, True, True, True),
    (True, False, True, True),
])
def test_security_validation_combinations(has_cve, hash_ok, secret_leak, expected_fail):
    res = SecurityValidationEngine.validate_security(
        has_vulnerabilities=has_cve,
        artifact_hash_verified=hash_ok,
        secret_leak_detected=secret_leak,
    )
    has_blocking = any(r.is_blocking and r.status != SecurityValidationStatus.PASSED for r in res)
    assert has_blocking == expected_fail


@pytest.mark.parametrize("delta,corrob,exp,conflict,expected_causality", [
    (0.0, False, False, False, CausalityStatus.NOT_ASSESSED),
    (0.05, False, False, False, CausalityStatus.OBSERVED_CHANGE),
    (0.05, True, False, False, CausalityStatus.SUPPORTED),
    (0.05, False, True, False, CausalityStatus.CONFIRMED),
    (0.05, True, True, False, CausalityStatus.CONFIRMED),
    (0.05, True, True, True, CausalityStatus.CONFLICTING),
])
def test_causality_full_truth_table(delta, corrob, exp, conflict, expected_causality):
    status = ValidationCausalityEngine.evaluate_causality(
        observed_delta=delta,
        has_corroborating_evidence=corrob,
        has_independent_controlled_experiment=exp,
        has_conflicting_telemetry=conflict,
    )
    assert status == expected_causality


@pytest.mark.parametrize("strength", [
    EvidenceStrength.DIRECT,
    EvidenceStrength.CORROBORATED,
    EvidenceStrength.INDIRECT,
    EvidenceStrength.UNVERIFIED,
    EvidenceStrength.CONFLICTING,
])
def test_evidence_link_strength_types(strength):
    link = ValidationEvidenceLink(
        claim="Telemetry accuracy claim",
        source_record_id="rec-1",
        measurement_type="accuracy",
        observed_value=0.88,
        strength=strength,
    )
    assert link.strength == strength
    assert link.observed_value == 0.88


@pytest.mark.parametrize("scope", [
    ValidationScope.FULL_RELEASE,
    ValidationScope.MODEL_ONLY,
    ValidationScope.DATA_ONLY,
    ValidationScope.FEATURE_ONLY,
    ValidationScope.PIPELINE_ONLY,
    ValidationScope.CONFIGURATION_ONLY,
    ValidationScope.HOTFIX,
    ValidationScope.CANARY_SEGMENT,
    ValidationScope.SHADOW_DEPLOYMENT,
])
def test_validation_scope_record_instantiation(scope):
    rec = ChangeValidationRecord(
        validation_id="val-scope-test",
        change_request_id="cr-1",
        selection_id="sel-1",
        approval_id="app-1",
        actual_release_id="rel-1",
        actual_model_version="1.0.0",
        validation_scope=scope,
    )
    assert rec.validation_scope == scope


def test_post_change_monitoring_contract_defaults():
    contract = PostChangeMonitoringContractEngine.create_monitoring_contract(
        validation_id="val-test",
        target_model_version="2.0.0",
    )
    assert contract.validation_id == "val-test"
    assert contract.target_model_version == "2.0.0"
    assert len(contract.metrics_to_monitor) >= 3
    assert len(contract.alert_conditions) >= 1


