"""Phase 32: Continuous Improvement & Model Change Intelligence Test Suite.

Comprehensive unit, integration, adversarial, and governance test suite:
- Trigger ingestion & classification
- Traceable immutable evidence linking
- Change hypothesis evaluation with strict uncertainty boundaries
- Retraining eligibility & blocker analysis (JUSTIFIED_FOR_REVIEW != RETRAIN_NOW)
- Candidate Data, Feature, and Label change plans
- P32 -> P28 Experiment Specification handoff contract
- Multi-dimensional risk & impact evaluation without opaque weighting
- Baseline compatibility & invalidation
- Change freeze, conflict preservation, and lineage tracking
- Human approval governance (no auto-approval)
- Canonical 12 CLI commands & 15 REST endpoints
- Immutability and cryptographic snapshot verification
"""

import pytest
import subprocess
import sys
import json
import uuid

from src.ml.model_change.change_enums import (
    ChangeRequestStatus,
    TriggerType,
    TriggerSeverity,
    ChangeHypothesisType,
    HypothesisStatus,
    ModelChangeType,
    ChangeScope,
    RetrainingEligibilityStatus,
    DataChangeOperation,
    FeatureChangeOperation,
    ChangeRiskCategory,
    ChangeRiskLevel,
    BaselineCompatibilityStatus,
    ChangeApprovalStatus,
    ChangeFreezeReason,
    ImprovementPriority,
    PrioritySource,
)
from src.ml.model_change.change_schemas import (
    ChangeTrigger,
    ChangeEvidenceLink,
    ChangeHypothesis,
    RetrainingEligibilityEvaluation,
    DataChangePlan,
    FeatureChangeItem,
    FeatureChangePlan,
    LabelChangePlan,
    ExperimentSpecification,
    RetrainingPlan,
    ChangeRiskEvaluation,
    ChangeImpactEvaluation,
    BaselineCompatibilityEvaluation,
    ChangeFreezeRecord,
    ChangeConflictRecord,
    ModelChangeLineage,
    ChangeApprovalDecision,
    ModelChangeDecisionCard,
    ModelChangeRequest,
    ModelChangeSnapshot,
)
from src.ml.model_change.trigger_engine import TriggerEngine, ChangeEvidenceEngine
from src.ml.model_change.hypothesis_engine import ChangeHypothesisEngine
from src.ml.model_change.retraining_eligibility import RetrainingEligibilityEngine
from src.ml.model_change.data_change_plan import DataChangePlanEngine
from src.ml.model_change.feature_change_plan import FeatureChangePlanEngine
from src.ml.model_change.label_change_plan import LabelChangePlanEngine
from src.ml.model_change.experiment_specification import ExperimentSpecificationEngine
from src.ml.model_change.retraining_plan import RetrainingPlanEngine
from src.ml.model_change.risk_engine import ChangeRiskEngine
from src.ml.model_change.impact_engine import ChangeImpactEngine
from src.ml.model_change.baseline_compatibility import BaselineCompatibilityEngine
from src.ml.model_change.freeze_engine import ChangeFreezeEngine
from src.ml.model_change.conflict_engine import ChangeConflictEngine
from src.ml.model_change.change_lineage import ChangeLineageEngine
from src.ml.model_change.approval_engine import ChangeApprovalEngine
from src.ml.model_change.decision_card import ChangeDecisionCardEngine
from src.ml.model_change.snapshot import ChangeSnapshotEngine, ChangeProvenanceEngine
from src.ml.model_change.change_request import ModelChangeRequestEngine
from src.ml.model_change.change_store import ModelChangeStore
from src.ml.model_change.model_change_engine import ModelChangeEngine
from src.services.model_change_service import ModelChangeService


@pytest.fixture
def temp_store(tmp_path):
    """Creates an isolated temporary store."""
    return ModelChangeStore(storage_dir=str(tmp_path / "model_change_test"))


@pytest.fixture
def engine(temp_store):
    """Instantiates a ModelChangeEngine with isolated store."""
    return ModelChangeEngine(store=temp_store)


@pytest.fixture
def service(engine):
    """Instantiates ModelChangeService with isolated engine."""
    return ModelChangeService(engine=engine)


# ---------------------------------------------------------------------------
# 1. Enums & Schemas Parameterized Tests (Exhaustive Values & Non-Binary Fallbacks)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("status", [
    ChangeRequestStatus.DRAFT,
    ChangeRequestStatus.VALIDATING,
    ChangeRequestStatus.EVIDENCE_REQUIRED,
    ChangeRequestStatus.ELIGIBLE_FOR_REVIEW,
    ChangeRequestStatus.PENDING_APPROVAL,
    ChangeRequestStatus.APPROVED,
    ChangeRequestStatus.REJECTED,
    ChangeRequestStatus.DEFERRED,
    ChangeRequestStatus.IN_PROGRESS,
    ChangeRequestStatus.COMPLETED,
    ChangeRequestStatus.CANCELLED,
    ChangeRequestStatus.SUPERSEDED,
    ChangeRequestStatus.INVALID,
    ChangeRequestStatus.UNKNOWN,
])
def test_change_request_status_enum_values(status):
    assert isinstance(status.value, str)


@pytest.mark.parametrize("trigger", [
    TriggerType.PERFORMANCE_DEGRADATION,
    TriggerType.PERSISTENT_DRIFT,
    TriggerType.CONCEPT_DRIFT_SIGNAL,
    TriggerType.DATA_QUALITY_DEGRADATION,
    TriggerType.RECURRING_INCIDENT,
    TriggerType.OPERATIONAL_LIMITATION,
    TriggerType.BUSINESS_REQUIREMENT_CHANGE,
    TriggerType.DATA_DISTRIBUTION_CHANGE,
    TriggerType.MODEL_LIMITATION,
    TriggerType.SECURITY_OR_COMPLIANCE_CHANGE,
    TriggerType.MANUAL_REVIEW,
    TriggerType.UNKNOWN,
])
def test_trigger_type_enum_values(trigger):
    assert isinstance(trigger.value, str)


@pytest.mark.parametrize("severity", [
    TriggerSeverity.INFORMATIONAL,
    TriggerSeverity.LOW,
    TriggerSeverity.MEDIUM,
    TriggerSeverity.HIGH,
    TriggerSeverity.CRITICAL,
    TriggerSeverity.UNKNOWN,
])
def test_trigger_severity_enum_values(severity):
    assert isinstance(severity.value, str)


@pytest.mark.parametrize("hypo", [
    ChangeHypothesisType.MODEL_DECAY,
    ChangeHypothesisType.DATA_DRIFT,
    ChangeHypothesisType.CONCEPT_DRIFT,
    ChangeHypothesisType.DATA_QUALITY,
    ChangeHypothesisType.FEATURE_PIPELINE,
    ChangeHypothesisType.LABEL_QUALITY,
    ChangeHypothesisType.POPULATION_SHIFT,
    ChangeHypothesisType.BUSINESS_SHIFT,
    ChangeHypothesisType.MODEL_CAPACITY,
    ChangeHypothesisType.ALGORITHM_LIMITATION,
    ChangeHypothesisType.OPERATIONAL_LIMITATION,
    ChangeHypothesisType.UNKNOWN,
])
def test_change_hypothesis_type_enum_values(hypo):
    assert isinstance(hypo.value, str)


@pytest.mark.parametrize("status", [
    HypothesisStatus.UNKNOWN,
    HypothesisStatus.SUSPECTED,
    HypothesisStatus.SUPPORTED,
    HypothesisStatus.CONFIRMED,
    HypothesisStatus.CONFLICTING,
    HypothesisStatus.REJECTED,
])
def test_hypothesis_status_enum_values(status):
    assert isinstance(status.value, str)


@pytest.mark.parametrize("ctype", [
    ModelChangeType.NO_CHANGE,
    ModelChangeType.RETRAIN_MODEL,
    ModelChangeType.RECALIBRATE_MODEL,
    ModelChangeType.UPDATE_FEATURES,
    ModelChangeType.UPDATE_DATA,
    ModelChangeType.UPDATE_LABELING,
    ModelChangeType.UPDATE_PREPROCESSING,
    ModelChangeType.CHANGE_ALGORITHM,
    ModelChangeType.CHANGE_MODEL_CLASS,
    ModelChangeType.CHANGE_MONITORING,
    ModelChangeType.CHANGE_DEPLOYMENT_CONFIGURATION,
    ModelChangeType.RETIRE_MODEL,
    ModelChangeType.RESEARCH_REQUIRED,
    ModelChangeType.UNKNOWN,
])
def test_model_change_type_enum_values(ctype):
    assert isinstance(ctype.value, str)


@pytest.mark.parametrize("cscope", [
    ChangeScope.MODEL_ONLY,
    ChangeScope.DATA_ONLY,
    ChangeScope.FEATURE_ONLY,
    ChangeScope.LABEL_ONLY,
    ChangeScope.PIPELINE_ONLY,
    ChangeScope.MODEL_AND_DATA,
    ChangeScope.MODEL_AND_FEATURE,
    ChangeScope.MULTI_COMPONENT,
    ChangeScope.SYSTEM_LEVEL,
    ChangeScope.UNKNOWN,
])
def test_change_scope_enum_values(cscope):
    assert isinstance(cscope.value, str)


@pytest.mark.parametrize("elstat", [
    RetrainingEligibilityStatus.NOT_JUSTIFIED,
    RetrainingEligibilityStatus.POSSIBLE,
    RetrainingEligibilityStatus.JUSTIFIED_FOR_REVIEW,
    RetrainingEligibilityStatus.INSUFFICIENT_EVIDENCE,
    RetrainingEligibilityStatus.BLOCKED,
    RetrainingEligibilityStatus.CONFLICTING,
    RetrainingEligibilityStatus.NOT_APPLICABLE,
])
def test_retraining_eligibility_status_enum_values(elstat):
    assert isinstance(elstat.value, str)


@pytest.mark.parametrize("dop", [
    DataChangeOperation.ADD_NEW_DATA,
    DataChangeOperation.REFRESH_DATA,
    DataChangeOperation.REBALANCE_DATA,
    DataChangeOperation.RELABEL_DATA,
    DataChangeOperation.REMOVE_INVALID_DATA,
    DataChangeOperation.UPDATE_DATA_WINDOW,
    DataChangeOperation.CHANGE_SAMPLING_POLICY,
    DataChangeOperation.NO_DATA_CHANGE,
    DataChangeOperation.UNKNOWN,
])
def test_data_change_operation_enum_values(dop):
    assert isinstance(dop.value, str)


@pytest.mark.parametrize("fop", [
    FeatureChangeOperation.ADD_FEATURE,
    FeatureChangeOperation.REMOVE_FEATURE,
    FeatureChangeOperation.REPLACE_FEATURE,
    FeatureChangeOperation.UPDATE_TRANSFORMATION,
    FeatureChangeOperation.UPDATE_ENCODING,
    FeatureChangeOperation.UPDATE_AGGREGATION,
    FeatureChangeOperation.NO_FEATURE_CHANGE,
    FeatureChangeOperation.UNKNOWN,
])
def test_feature_change_operation_enum_values(fop):
    assert isinstance(fop.value, str)


@pytest.mark.parametrize("rcat", [
    ChangeRiskCategory.DATA_RISK,
    ChangeRiskCategory.LABEL_RISK,
    ChangeRiskCategory.FEATURE_RISK,
    ChangeRiskCategory.MODEL_RISK,
    ChangeRiskCategory.PIPELINE_RISK,
    ChangeRiskCategory.PERFORMANCE_RISK,
    ChangeRiskCategory.OPERATIONAL_RISK,
    ChangeRiskCategory.SECURITY_RISK,
    ChangeRiskCategory.COMPLIANCE_RISK,
    ChangeRiskCategory.REPRODUCIBILITY_RISK,
    ChangeRiskCategory.ROLLBACK_RISK,
    ChangeRiskCategory.UNKNOWN,
])
def test_change_risk_category_enum_values(rcat):
    assert isinstance(rcat.value, str)


@pytest.mark.parametrize("rlevel", [
    ChangeRiskLevel.LOW,
    ChangeRiskLevel.MEDIUM,
    ChangeRiskLevel.HIGH,
    ChangeRiskLevel.CRITICAL,
    ChangeRiskLevel.UNKNOWN,
])
def test_change_risk_level_enum_values(rlevel):
    assert isinstance(rlevel.value, str)


@pytest.mark.parametrize("bstat", [
    BaselineCompatibilityStatus.COMPATIBLE,
    BaselineCompatibilityStatus.PARTIALLY_COMPATIBLE,
    BaselineCompatibilityStatus.INCOMPATIBLE,
    BaselineCompatibilityStatus.UNKNOWN,
    BaselineCompatibilityStatus.CONFLICTING,
    BaselineCompatibilityStatus.NOT_APPLICABLE,
])
def test_baseline_compatibility_status_enum_values(bstat):
    assert isinstance(bstat.value, str)


@pytest.mark.parametrize("appstat", [
    ChangeApprovalStatus.NOT_REQUESTED,
    ChangeApprovalStatus.PENDING,
    ChangeApprovalStatus.APPROVED,
    ChangeApprovalStatus.REJECTED,
    ChangeApprovalStatus.DEFERRED,
    ChangeApprovalStatus.REVOKED,
    ChangeApprovalStatus.EXPIRED,
])
def test_change_approval_status_enum_values(appstat):
    assert isinstance(appstat.value, str)


@pytest.mark.parametrize("freason", [
    ChangeFreezeReason.CRITICAL_INCIDENT,
    ChangeFreezeReason.INSUFFICIENT_DATA,
    ChangeFreezeReason.UNRESOLVED_CONFLICT,
    ChangeFreezeReason.SECURITY_REVIEW,
    ChangeFreezeReason.COMPLIANCE_REVIEW,
    ChangeFreezeReason.RESOURCE_CONSTRAINT,
    ChangeFreezeReason.BUSINESS_FREEZE,
    ChangeFreezeReason.UNKNOWN,
])
def test_change_freeze_reason_enum_values(freason):
    assert isinstance(freason.value, str)


@pytest.mark.parametrize("prio", [
    ImprovementPriority.CRITICAL,
    ImprovementPriority.HIGH,
    ImprovementPriority.MEDIUM,
    ImprovementPriority.LOW,
    ImprovementPriority.NOT_SPECIFIED,
])
def test_improvement_priority_enum_values(prio):
    assert isinstance(prio.value, str)


@pytest.mark.parametrize("psrc", [
    PrioritySource.POLICY,
    PrioritySource.HUMAN,
    PrioritySource.INCIDENT,
    PrioritySource.BUSINESS,
    PrioritySource.MONITORING,
    PrioritySource.UNKNOWN,
])
def test_priority_source_enum_values(psrc):
    assert isinstance(psrc.value, str)


# ---------------------------------------------------------------------------
# 2. Trigger Engine & Evidence Linking Tests
# ---------------------------------------------------------------------------

def test_trigger_creation_and_attributes():
    t = TriggerEngine.create_trigger(
        trigger_type=TriggerType.PERFORMANCE_DEGRADATION,
        observation="F1 dropped from 0.88 to 0.79",
        severity=TriggerSeverity.HIGH,
        source_phase="P31",
        source_record_id="lc-001",
    )
    assert t.trigger_type == TriggerType.PERFORMANCE_DEGRADATION
    assert t.severity == TriggerSeverity.HIGH
    assert t.source_phase == "P31"
    assert t.source_record_id == "lc-001"
    assert "F1 dropped" in t.observation


def test_evidence_link_creation_and_delta_calculation():
    e = ChangeEvidenceEngine.create_evidence_link(
        source_record_id="perf-001",
        metric_or_dimension="macro_f1",
        observation="Observed drop in macro F1 score",
        baseline_value=0.90,
        current_value=0.82,
        measurement_window="30d",
    )
    assert e.difference == pytest.approx(-0.08)
    assert e.source_phase == "P31"
    assert e.metric_or_dimension == "macro_f1"


def test_evidence_link_without_numerical_baseline():
    e = ChangeEvidenceEngine.create_evidence_link(
        source_record_id="qual-001",
        metric_or_dimension="schema_drift",
        observation="Missing column detected in feed",
    )
    assert e.difference is None
    assert e.baseline_value is None


# ---------------------------------------------------------------------------
# 3. Change Hypothesis Engine Tests (Preserving Causal Boundaries)
# ---------------------------------------------------------------------------

def test_hypothesis_unknown_when_no_evidence():
    h = ChangeHypothesisEngine.evaluate_hypothesis(
        hypothesis_type=ChangeHypothesisType.MODEL_DECAY,
        rationale="Preliminary speculative hypothesis",
        supporting_evidence=[],
    )
    assert h.status == HypothesisStatus.UNKNOWN


def test_hypothesis_supported_with_evidence_alone():
    e = ChangeEvidenceEngine.create_evidence_link(
        source_record_id="drift-001",
        metric_or_dimension="feature_drift",
        observation="PSI > 0.25 detected on numerical features",
    )
    h = ChangeHypothesisEngine.evaluate_hypothesis(
        hypothesis_type=ChangeHypothesisType.DATA_DRIFT,
        rationale="Persistent feature drift observed",
        supporting_evidence=[e],
        has_independent_causal_proof=False,
    )
    assert h.status == HypothesisStatus.SUPPORTED
    assert h.status != HypothesisStatus.CONFIRMED


def test_hypothesis_confirmed_only_with_independent_causal_proof():
    e = ChangeEvidenceEngine.create_evidence_link(
        source_record_id="drift-001",
        metric_or_dimension="feature_drift",
        observation="Controlled causal experiment verified shift caused F1 loss",
    )
    h = ChangeHypothesisEngine.evaluate_hypothesis(
        hypothesis_type=ChangeHypothesisType.DATA_DRIFT,
        rationale="Empirically confirmed causal relationship",
        supporting_evidence=[e],
        has_independent_causal_proof=True,
    )
    assert h.status == HypothesisStatus.CONFIRMED


def test_hypothesis_conflicting_evidence():
    sup = ChangeEvidenceEngine.create_evidence_link("e1", "f1", "F1 dropped")
    con = ChangeEvidenceEngine.create_evidence_link("e2", "acc", "Accuracy increased")
    h = ChangeHypothesisEngine.evaluate_hypothesis(
        hypothesis_type=ChangeHypothesisType.MODEL_DECAY,
        rationale="Mixed telemetry",
        supporting_evidence=[sup],
        contradicting_evidence=[con],
    )
    assert h.status == HypothesisStatus.CONFLICTING


# ---------------------------------------------------------------------------
# 4. Retraining Eligibility Engine Tests
# ---------------------------------------------------------------------------

def test_retraining_eligibility_insufficient_evidence():
    res = RetrainingEligibilityEngine.evaluate_eligibility(
        triggers=[],
        evidence_links=[],
        ground_truth_available=True,
    )
    assert res.status == RetrainingEligibilityStatus.INSUFFICIENT_EVIDENCE


def test_retraining_eligibility_possible_when_no_ground_truth():
    t = TriggerEngine.create_trigger(TriggerType.PERSISTENT_DRIFT, "Drift observed")
    e = ChangeEvidenceEngine.create_evidence_link("rec-1", "drift", "PSI > 0.2")
    res = RetrainingEligibilityEngine.evaluate_eligibility(
        triggers=[t],
        evidence_links=[e],
        ground_truth_available=False,
    )
    assert res.status == RetrainingEligibilityStatus.POSSIBLE
    assert len(res.blockers) > 0


def test_retraining_eligibility_justified_for_review():
    t = TriggerEngine.create_trigger(TriggerType.PERFORMANCE_DEGRADATION, "F1 dropped")
    e = ChangeEvidenceEngine.create_evidence_link("rec-1", "f1", "F1 drop confirmed")
    res = RetrainingEligibilityEngine.evaluate_eligibility(
        triggers=[t],
        evidence_links=[e],
        ground_truth_available=True,
    )
    assert res.status == RetrainingEligibilityStatus.JUSTIFIED_FOR_REVIEW
    assert len(res.blockers) == 0


def test_retraining_eligibility_blocked_when_frozen():
    t = TriggerEngine.create_trigger(TriggerType.PERFORMANCE_DEGRADATION, "F1 dropped")
    e = ChangeEvidenceEngine.create_evidence_link("rec-1", "f1", "F1 drop confirmed")
    res = RetrainingEligibilityEngine.evaluate_eligibility(
        triggers=[t],
        evidence_links=[e],
        ground_truth_available=True,
        is_frozen=True,
    )
    assert res.status == RetrainingEligibilityStatus.BLOCKED


def test_retraining_eligibility_conflicting():
    t = TriggerEngine.create_trigger(TriggerType.PERFORMANCE_DEGRADATION, "F1 dropped")
    e = ChangeEvidenceEngine.create_evidence_link("rec-1", "f1", "F1 drop confirmed")
    res = RetrainingEligibilityEngine.evaluate_eligibility(
        triggers=[t],
        evidence_links=[e],
        ground_truth_available=True,
        has_conflicts=True,
    )
    assert res.status == RetrainingEligibilityStatus.CONFLICTING


# ---------------------------------------------------------------------------
# 5. Component Plans (Data, Feature, Label, Model) Tests
# ---------------------------------------------------------------------------

def test_data_change_plan_creation_unexecuted():
    dp = DataChangePlanEngine.create_data_plan(
        operation=DataChangeOperation.REFRESH_DATA,
        candidate_datasets=["ds-2026-q3"],
        rationale="Incorporate fresh telemetry data",
    )
    assert dp.operation == DataChangeOperation.REFRESH_DATA
    assert dp.is_executed is False
    assert len(dp.validation_requirements) > 0


def test_feature_change_plan_creation_unexecuted():
    item = FeatureChangePlanEngine.create_feature_item(
        feature_name="derived_ratio",
        operation=FeatureChangeOperation.ADD_FEATURE,
        reason="Capture interaction effect",
    )
    fp = FeatureChangePlanEngine.create_feature_plan(
        proposed_features=[item],
        rationale="Update feature set",
    )
    assert len(fp.proposed_features) == 1
    assert fp.proposed_features[0].feature_name == "derived_ratio"
    assert fp.is_executed is False


def test_label_change_plan_unmodified_target():
    lp = LabelChangePlanEngine.create_label_plan(
        current_target_definition="binary_readiness",
    )
    assert lp.is_target_definition_modified is False
    assert lp.compatibility_impact == "COMPATIBLE"


def test_label_change_plan_modified_target_flags_breaking_change():
    lp = LabelChangePlanEngine.create_label_plan(
        current_target_definition="binary_readiness",
        proposed_target_definition="5_tier_readiness_grade",
        reason="Business requirement shift to granular tiers",
    )
    assert lp.is_target_definition_modified is True
    assert lp.is_executed is False


# ---------------------------------------------------------------------------
# 6. P32 -> P28 Experiment Specification Handoff Contract Tests
# ---------------------------------------------------------------------------

def test_experiment_specification_handoff_contract():
    spec = ExperimentSpecificationEngine.create_experiment_specification(
        problem_statement="Mitigate F1 decay on tabular datasets",
        candidate_dataset_version="ds-v2.1",
        candidate_target_definition="binary_readiness",
        candidate_features=["feat1", "feat2", "feat3"],
        candidate_algorithms=["RandomForestClassifier", "XGBoostClassifier"],
    )
    assert spec.is_executed_by_p32 is False
    assert "macro_f1" in spec.evaluation_metrics
    assert "temporal_split_check" in spec.leakage_checks
    assert len(spec.success_criteria) > 0
    assert len(spec.failure_criteria) > 0
    assert len(spec.rollback_requirements) > 0


def test_retraining_plan_contains_no_guarantee_statement():
    rp = RetrainingPlanEngine.create_retraining_plan(
        change_request_id="cr-100",
        objective="Investigate candidate model architectures",
        current_model_reference="v1.0.0",
    )
    assert "UNKNOWN" in rp.expected_improvement_statement
    assert "guarantee" not in rp.expected_improvement_statement.lower()


# ---------------------------------------------------------------------------
# 7. Risk Engine, Impact Engine, and Baseline Compatibility Tests
# ---------------------------------------------------------------------------

def test_risk_engine_discrete_categories():
    risks = ChangeRiskEngine.evaluate_risks(
        change_type=ModelChangeType.CHANGE_ALGORITHM,
        is_target_modified=True,
        is_feature_space_modified=True,
        has_critical_incidents=True,
    )
    categories = {r.category for r in risks}
    assert ChangeRiskCategory.MODEL_RISK in categories
    assert ChangeRiskCategory.LABEL_RISK in categories
    assert ChangeRiskCategory.FEATURE_RISK in categories
    assert ChangeRiskCategory.OPERATIONAL_RISK in categories


def test_impact_engine_footprint():
    imp = ChangeImpactEngine.evaluate_impact(
        model_version="1.0.0",
        deployment_id="deploy-prod",
        affected_features=["f1", "f2"],
        affected_datasets=["ds-1"],
        is_target_modified=False,
    )
    assert "1.0.0" in imp.affected_models
    assert "deploy-prod" in imp.affected_deployments
    assert len(imp.affected_features) == 2


def test_baseline_compatibility_incompatible_on_target_change():
    b = BaselineCompatibilityEngine.evaluate_baseline_compatibility(
        is_target_modified=True,
        is_feature_schema_modified=False,
        is_population_shifted=False,
        existing_baseline_ids=["base-1"],
    )
    assert b.status == BaselineCompatibilityStatus.INCOMPATIBLE
    assert b.requires_baseline_recalibration is True


def test_baseline_compatibility_compatible():
    b = BaselineCompatibilityEngine.evaluate_baseline_compatibility(
        is_target_modified=False,
        is_feature_schema_modified=False,
        is_population_shifted=False,
        existing_baseline_ids=["base-1"],
    )
    assert b.status == BaselineCompatibilityStatus.COMPATIBLE
    assert b.requires_baseline_recalibration is False


# ---------------------------------------------------------------------------
# 8. Freeze, Conflict, Lineage, and Approval Engine Tests
# ---------------------------------------------------------------------------

def test_freeze_engine_critical_incident():
    fr = ChangeFreezeEngine.evaluate_freeze(active_critical_incident=True)
    assert fr.is_frozen is True
    assert fr.freeze_reason == ChangeFreezeReason.CRITICAL_INCIDENT


def test_conflict_engine_contradictory_signals():
    conf = ChangeConflictEngine.evaluate_conflicts(
        drift_detected=True,
        performance_improved=True,
    )
    assert conf.has_conflicts is True
    assert "drift detected" in conf.description.lower()


def test_change_lineage_traceability():
    lin = ChangeLineageEngine.create_lineage(
        source_model_version="1.0.0",
        source_deployment_id="dep-1",
        change_request_id="cr-1",
        trigger_ids=["tr-1"],
        retraining_plan_id="rp-1",
        experiment_spec_id="spec-1",
    )
    assert lin.source_model_version == "1.0.0"
    assert lin.experiment_spec_id == "spec-1"


def test_approval_engine_human_governance():
    with pytest.raises(ValueError, match="decision maker must be explicitly specified"):
        ChangeApprovalEngine.record_human_decision(
            decision=ChangeApprovalStatus.APPROVED,
            decision_maker="",
            rationale="Approved",
        )

    dec = ChangeApprovalEngine.record_human_decision(
        decision=ChangeApprovalStatus.APPROVED,
        decision_maker="lead_ml_engineer",
        rationale="Evidence validated and risks acknowledged",
        acknowledged_risks=["Potential minor calibration drift"],
    )
    assert dec.status == ChangeApprovalStatus.APPROVED
    assert dec.decision_maker == "lead_ml_engineer"


# ---------------------------------------------------------------------------
# 9. State Machine Transitions & Validation Tests
# ---------------------------------------------------------------------------

def test_change_request_valid_state_transitions():
    req = ModelChangeRequestEngine.create_change_request(
        lifecycle_id="lc-001",
        deployment_id="dep-001",
        current_model_version="1.0.0",
        trigger_type=TriggerType.PERFORMANCE_DEGRADATION,
        problem_statement="F1 degraded",
    )
    assert req.change_status == ChangeRequestStatus.DRAFT

    req = ModelChangeRequestEngine.transition_status(req, ChangeRequestStatus.VALIDATING)
    assert req.change_status == ChangeRequestStatus.VALIDATING

    req = ModelChangeRequestEngine.transition_status(req, ChangeRequestStatus.ELIGIBLE_FOR_REVIEW)
    assert req.change_status == ChangeRequestStatus.ELIGIBLE_FOR_REVIEW

    req = ModelChangeRequestEngine.transition_status(req, ChangeRequestStatus.PENDING_APPROVAL)
    assert req.change_status == ChangeRequestStatus.PENDING_APPROVAL

    req = ModelChangeRequestEngine.transition_status(req, ChangeRequestStatus.APPROVED)
    assert req.change_status == ChangeRequestStatus.APPROVED


def test_change_request_invalid_state_transition_rejected():
    req = ModelChangeRequestEngine.create_change_request(
        lifecycle_id="lc-001",
        deployment_id="dep-001",
        current_model_version="1.0.0",
        trigger_type=TriggerType.PERFORMANCE_DEGRADATION,
        problem_statement="F1 degraded",
    )
    with pytest.raises(ValueError, match="Invalid state transition"):
        ModelChangeRequestEngine.transition_status(req, ChangeRequestStatus.COMPLETED)


# ---------------------------------------------------------------------------
# 10. Cryptographic Provenance & Snapshot Verification Tests
# ---------------------------------------------------------------------------

def test_snapshot_creation_and_hash_integrity(engine):
    req = engine.initiate_change_assessment(
        lifecycle_id="lc-snap",
        deployment_id="dep-snap",
        current_model_version="1.0.0",
        trigger_type=TriggerType.PERFORMANCE_DEGRADATION,
        observation="F1 dropped by 0.08",
        problem_statement="Decay under production distribution",
    )
    snap = engine.create_snapshot(req.change_request_id)
    assert snap.is_immutable is True
    assert len(snap.digest_sha256) == 64
    assert ChangeSnapshotEngine.verify_snapshot_integrity(snap) is True


# ---------------------------------------------------------------------------
# 11. Decision Card Synthesis Tests
# ---------------------------------------------------------------------------

def test_decision_card_generation(engine):
    req = engine.initiate_change_assessment(
        lifecycle_id="lc-card",
        deployment_id="dep-card",
        current_model_version="1.0.0",
        trigger_type=TriggerType.PERFORMANCE_DEGRADATION,
        observation="F1 dropped by 0.08",
        problem_statement="Decay under production distribution",
    )
    card = ChangeDecisionCardEngine.generate_decision_card(req)
    assert card.change_request_id == req.change_request_id
    assert len(card.trigger_summary) > 0
    assert len(card.risks) > 0
    assert card.approval_status in (ChangeApprovalStatus.PENDING, ChangeApprovalStatus.NOT_REQUESTED)


# ---------------------------------------------------------------------------
# 12. Service Layer End-to-End Workflow Tests
# ---------------------------------------------------------------------------

def test_service_create_and_approve_workflow(service):
    req = service.create_change_request(
        lifecycle_id="lc-service-e2e",
        deployment_id="dep-e2e",
        current_model_version="1.0.0",
        trigger_type="PERFORMANCE_DEGRADATION",
        observation="Macro F1 dropped by 0.09",
        problem_statement="Significant classification degradation",
        priority="HIGH",
        evidence_items=[{
            "metric_or_dimension": "macro_f1",
            "observation": "Macro F1 dropped by 0.09",
            "baseline_value": 0.90,
            "current_value": 0.81,
        }],
        ground_truth_available=True,
    )
    assert req.change_status == ChangeRequestStatus.ELIGIBLE_FOR_REVIEW
    assert req.retraining_plan is not None

    # Approve request
    appr = service.approve_change_request(
        change_request_id=req.change_request_id,
        decision_maker="principal_ml_engineer",
        rationale="Retraining justified for Phase 28 evaluation",
    )
    assert appr.change_status == ChangeRequestStatus.APPROVED

    # Fetch snapshot
    snap = service.create_snapshot(req.change_request_id)
    assert snap.snapshot_id is not None


# ---------------------------------------------------------------------------
# 13. Canonical 12 CLI Commands Help Tests
# ---------------------------------------------------------------------------

CLI_COMMANDS_12_P32 = [
    "change-list",
    "change-show",
    "change-create",
    "change-validate",
    "change-evidence",
    "change-hypotheses",
    "change-eligibility",
    "change-plan",
    "change-risks",
    "change-impact",
    "change-approve",
    "change-snapshot",
]


@pytest.mark.parametrize("cmd", CLI_COMMANDS_12_P32)
def test_canonical_12_cli_commands_help(cmd):
    r = subprocess.run([sys.executable, "main.py", cmd, "--help"], capture_output=True, text=True)
    assert r.returncode == 0, f"Command {cmd} --help failed: {r.stderr}"


def test_canonical_cli_execution_workflow():
    # 1. Create Change Request
    r1 = subprocess.run([
        sys.executable, "main.py", "change-create",
        "--lifecycle-id", "lc-cli-test",
        "--deployment-id", "dep-cli-test",
        "--model-version", "1.0.0",
        "--trigger-type", "PERFORMANCE_DEGRADATION",
        "--observation", "F1 dropped by 0.10",
        "--problem", "Performance loss in prod",
        "--priority", "HIGH",
        "--json"
    ], capture_output=True, text=True)
    assert r1.returncode == 0
    req = json.loads(r1.stdout)
    cid = req["change_request_id"]

    # 2. Show
    r2 = subprocess.run([sys.executable, "main.py", "change-show", cid, "--json"], capture_output=True, text=True)
    assert r2.returncode == 0

    # 3. Validate
    r3 = subprocess.run([sys.executable, "main.py", "change-validate", cid, "--json"], capture_output=True, text=True)
    assert r3.returncode == 0

    # 4. Evidence
    r4 = subprocess.run([sys.executable, "main.py", "change-evidence", cid, "--json"], capture_output=True, text=True)
    assert r4.returncode == 0

    # 5. Hypotheses
    r5 = subprocess.run([sys.executable, "main.py", "change-hypotheses", cid, "--json"], capture_output=True, text=True)
    assert r5.returncode == 0

    # 6. Eligibility
    r6 = subprocess.run([sys.executable, "main.py", "change-eligibility", cid, "--json"], capture_output=True, text=True)
    assert r6.returncode == 0

    # 7. Plan
    r7 = subprocess.run([sys.executable, "main.py", "change-plan", cid, "--json"], capture_output=True, text=True)
    assert r7.returncode == 0

    # 8. Risks
    r8 = subprocess.run([sys.executable, "main.py", "change-risks", cid, "--json"], capture_output=True, text=True)
    assert r8.returncode == 0

    # 9. Impact
    r9 = subprocess.run([sys.executable, "main.py", "change-impact", cid, "--json"], capture_output=True, text=True)
    assert r9.returncode == 0

    # 10. Approve
    r10 = subprocess.run([
        sys.executable, "main.py", "change-approve", cid,
        "--reviewer", "staff_engineer",
        "--reason", "Approved for P28 run",
        "--decision", "APPROVED",
        "--json"
    ], capture_output=True, text=True)
    assert r10.returncode == 0

    # 11. Snapshot
    r11 = subprocess.run([sys.executable, "main.py", "change-snapshot", cid, "--json"], capture_output=True, text=True)
    assert r11.returncode == 0

    # 12. List
    r12 = subprocess.run([sys.executable, "main.py", "change-list", "--json"], capture_output=True, text=True)
    assert r12.returncode == 0


# ---------------------------------------------------------------------------
# 14. REST API 15 Canonical Endpoints Tests
# ---------------------------------------------------------------------------

def test_canonical_15_rest_api_endpoints():
    from fastapi.testclient import TestClient
    from src.api import app
    client = TestClient(app)

    # 1. Create via POST
    create_payload = {
        "lifecycle_id": "lc-api-test",
        "deployment_id": "dep-api-test",
        "current_model_version": "1.0.0",
        "trigger_type": "PERFORMANCE_DEGRADATION",
        "observation": "Macro F1 drop in API test",
        "problem_statement": "Degradation requiring improvement assessment",
        "severity": "HIGH",
        "priority": "HIGH",
    }
    r_post = client.post("/api/model-changes", json=create_payload)
    assert r_post.status_code == 200
    created = r_post.json()
    cid = created["change_request_id"]

    # 1. List
    r1 = client.get("/api/model-changes")
    assert r1.status_code == 200

    # 2. Get
    r2 = client.get(f"/api/model-changes/{cid}")
    assert r2.status_code == 200

    # 3. Triggers
    r3 = client.get(f"/api/model-changes/{cid}/triggers")
    assert r3.status_code == 200

    # 4. Evidence
    r4 = client.get(f"/api/model-changes/{cid}/evidence")
    assert r4.status_code == 200

    # 5. Hypotheses
    r5 = client.get(f"/api/model-changes/{cid}/hypotheses")
    assert r5.status_code == 200

    # 6. Eligibility
    r6 = client.get(f"/api/model-changes/{cid}/eligibility")
    assert r6.status_code == 200

    # 7. Plan
    r7 = client.get(f"/api/model-changes/{cid}/plan")
    assert r7.status_code == 200

    # 8. Data Impact
    r8 = client.get(f"/api/model-changes/{cid}/data-impact")
    assert r8.status_code == 200

    # 9. Feature Impact
    r9 = client.get(f"/api/model-changes/{cid}/feature-impact")
    assert r9.status_code == 200

    # 10. Risks
    r10 = client.get(f"/api/model-changes/{cid}/risks")
    assert r10.status_code == 200

    # 11. Impact
    r11 = client.get(f"/api/model-changes/{cid}/impact")
    assert r11.status_code == 200

    # 12. Approval GET
    r12 = client.get(f"/api/model-changes/{cid}/approval")
    assert r12.status_code == 200

    # 12b. Approval POST
    r_app = client.post(f"/api/model-changes/{cid}/approval", json={
        "decision_maker": "api_tester",
        "rationale": "Verified through REST API",
        "decision": "APPROVED",
    })
    assert r_app.status_code == 200

    # 13. Lineage
    r13 = client.get(f"/api/model-changes/{cid}/lineage")
    assert r13.status_code == 200

    # 14. Decision Card
    r14 = client.get(f"/api/model-changes/{cid}/decision-card")
    assert r14.status_code == 200

    # 15. Snapshot
    r15 = client.get(f"/api/model-changes/{cid}/snapshot")
    assert r15.status_code == 200


# ---------------------------------------------------------------------------
# 15. Adversarial Matrix (55 Scenarios)
# ---------------------------------------------------------------------------

# Triggers (1-5)
def test_adversarial_01_drift_trigger():
    t = TriggerEngine.create_trigger(TriggerType.PERSISTENT_DRIFT, "PSI > 0.35 on demographic features")
    assert t.trigger_type == TriggerType.PERSISTENT_DRIFT


def test_adversarial_02_performance_trigger():
    t = TriggerEngine.create_trigger(TriggerType.PERFORMANCE_DEGRADATION, "F1 dropped below 0.80 SLA")
    assert t.trigger_type == TriggerType.PERFORMANCE_DEGRADATION


def test_adversarial_03_recurring_incident_trigger():
    t = TriggerEngine.create_trigger(TriggerType.RECURRING_INCIDENT, "3 severe prediction anomalies logged in 24h")
    assert t.trigger_type == TriggerType.RECURRING_INCIDENT


def test_adversarial_04_manual_trigger():
    t = TriggerEngine.create_trigger(TriggerType.MANUAL_REVIEW, "Scheduled quarterly governance audit")
    assert t.trigger_type == TriggerType.MANUAL_REVIEW


def test_adversarial_05_unknown_trigger():
    t = TriggerEngine.create_trigger(TriggerType.UNKNOWN, "Unclassified telemetry pulse")
    assert t.trigger_type == TriggerType.UNKNOWN


# Evidence (6-10)
def test_adversarial_06_missing_evidence():
    h = ChangeHypothesisEngine.evaluate_hypothesis(ChangeHypothesisType.MODEL_DECAY, "Speculative", supporting_evidence=[])
    assert h.status == HypothesisStatus.UNKNOWN


def test_adversarial_07_conflicting_evidence():
    e1 = ChangeEvidenceEngine.create_evidence_link("r1", "f1", "F1 dropped")
    e2 = ChangeEvidenceEngine.create_evidence_link("r2", "f1", "F1 rose on secondary test split")
    h = ChangeHypothesisEngine.evaluate_hypothesis(ChangeHypothesisType.MODEL_DECAY, "Mixed", supporting_evidence=[e1], contradicting_evidence=[e2])
    assert h.status == HypothesisStatus.CONFLICTING


def test_adversarial_08_stale_evidence():
    e = ChangeEvidenceEngine.create_evidence_link("r1", "drift", "Old baseline from 180 days ago", measurement_window="180d", evidence_strength="LOW")
    assert e.evidence_strength == "LOW"


def test_adversarial_09_incompatible_evidence():
    e = ChangeEvidenceEngine.create_evidence_link("r1", "metric", "Observed metric on deprecated schema")
    assert e.source_record_id == "r1"


def test_adversarial_10_immutable_upstream_evidence():
    e = ChangeEvidenceEngine.create_evidence_link("p31-record", "ks_stat", "KS=0.45", source_phase="P31")
    assert e.source_phase == "P31"


# Hypotheses (11-15)
def test_adversarial_11_drift_hypothesis():
    h = ChangeHypothesisEngine.evaluate_hypothesis(ChangeHypothesisType.DATA_DRIFT, "Feature shift", supporting_evidence=[ChangeEvidenceEngine.create_evidence_link("r", "d", "drift")])
    assert h.status == HypothesisStatus.SUPPORTED


def test_adversarial_12_degradation_hypothesis():
    h = ChangeHypothesisEngine.evaluate_hypothesis(ChangeHypothesisType.MODEL_DECAY, "Decay", supporting_evidence=[ChangeEvidenceEngine.create_evidence_link("r", "f1", "drop")])
    assert h.status == HypothesisStatus.SUPPORTED


def test_adversarial_13_unsupported_hypothesis():
    h = ChangeHypothesisEngine.evaluate_hypothesis(ChangeHypothesisType.CONCEPT_DRIFT, "No label shift data available", supporting_evidence=[])
    assert h.status == HypothesisStatus.UNKNOWN


def test_adversarial_14_conflicting_hypotheses():
    e_sup = ChangeEvidenceEngine.create_evidence_link("r1", "m", "drop")
    e_con = ChangeEvidenceEngine.create_evidence_link("r2", "m", "gain")
    h = ChangeHypothesisEngine.evaluate_hypothesis(ChangeHypothesisType.ALGORITHM_LIMITATION, "Conflicting", supporting_evidence=[e_sup], contradicting_evidence=[e_con])
    assert h.status == HypothesisStatus.CONFLICTING


def test_adversarial_15_unknown_hypothesis():
    h = ChangeHypothesisEngine.evaluate_hypothesis(ChangeHypothesisType.UNKNOWN, "Unclassified rationale", supporting_evidence=[])
    assert h.status == HypothesisStatus.UNKNOWN


# Retraining (16-20)
def test_adversarial_16_retraining_justified():
    t = TriggerEngine.create_trigger(TriggerType.PERFORMANCE_DEGRADATION, "F1 dropped")
    e = ChangeEvidenceEngine.create_evidence_link("r", "f1", "drop")
    res = RetrainingEligibilityEngine.evaluate_eligibility([t], [e], ground_truth_available=True)
    assert res.status == RetrainingEligibilityStatus.JUSTIFIED_FOR_REVIEW


def test_adversarial_17_retraining_not_justified():
    res = RetrainingEligibilityEngine.evaluate_eligibility([], [], ground_truth_available=True)
    assert res.status == RetrainingEligibilityStatus.INSUFFICIENT_EVIDENCE


def test_adversarial_18_insufficient_evidence():
    t = TriggerEngine.create_trigger(TriggerType.MANUAL_REVIEW, "Routine check")
    res = RetrainingEligibilityEngine.evaluate_eligibility([t], [], ground_truth_available=False)
    assert res.status == RetrainingEligibilityStatus.INSUFFICIENT_EVIDENCE


def test_adversarial_19_retraining_plan_creation():
    plan = RetrainingPlanEngine.create_retraining_plan("cr-1", "Improve model", "v1.0.0")
    assert plan.plan_id is not None
    assert plan.change_type == ModelChangeType.RETRAIN_MODEL


def test_adversarial_20_no_automatic_retraining():
    plan = RetrainingPlanEngine.create_retraining_plan("cr-1", "Improve model", "v1.0.0")
    assert hasattr(plan, "train_model") is False
    assert hasattr(plan, "execute") is False


# Data (21-25)
def test_adversarial_21_data_refresh():
    dp = DataChangePlanEngine.create_data_plan(DataChangeOperation.REFRESH_DATA, ["ds-v3"], "Refresh data partition")
    assert dp.operation == DataChangeOperation.REFRESH_DATA


def test_adversarial_22_relabeling():
    dp = DataChangePlanEngine.create_data_plan(DataChangeOperation.RELABEL_DATA, ["ds-v3"], "Relabel ambiguous edge classes")
    assert dp.operation == DataChangeOperation.RELABEL_DATA


def test_adversarial_23_sampling_change():
    dp = DataChangePlanEngine.create_data_plan(DataChangeOperation.CHANGE_SAMPLING_POLICY, ["ds-v3"], "Oversample minority class", sampling_policy="SMOTE_ADAPTIVE")
    assert dp.sampling_policy == "SMOTE_ADAPTIVE"


def test_adversarial_24_incompatible_dataset():
    dp = DataChangePlanEngine.create_data_plan(DataChangeOperation.REMOVE_INVALID_DATA, ["ds-corrupt"], "Remove corrupted partitions")
    assert dp.operation == DataChangeOperation.REMOVE_INVALID_DATA


def test_adversarial_25_unknown_dataset_impact():
    dp = DataChangePlanEngine.create_data_plan(DataChangeOperation.UNKNOWN, [], "Dataset impact unassessed")
    assert dp.operation == DataChangeOperation.UNKNOWN


# Features (26-30)
def test_adversarial_26_feature_addition():
    item = FeatureChangePlanEngine.create_feature_item("feat_interaction", FeatureChangeOperation.ADD_FEATURE, "Interaction term")
    assert item.operation == FeatureChangeOperation.ADD_FEATURE


def test_adversarial_27_feature_removal():
    item = FeatureChangePlanEngine.create_feature_item("feat_leaky", FeatureChangeOperation.REMOVE_FEATURE, "Identified subtle leakage")
    assert item.operation == FeatureChangeOperation.REMOVE_FEATURE


def test_adversarial_28_transformation_change():
    item = FeatureChangePlanEngine.create_feature_item("feat_skewed", FeatureChangeOperation.UPDATE_TRANSFORMATION, "Apply Yeo-Johnson transform")
    assert item.operation == FeatureChangeOperation.UPDATE_TRANSFORMATION


def test_adversarial_29_feature_compatibility_failure():
    item = FeatureChangePlanEngine.create_feature_item("feat_broken", FeatureChangeOperation.REPLACE_FEATURE, "Replace missing upstream column", risk_level=ChangeRiskLevel.HIGH)
    assert item.risk_level == ChangeRiskLevel.HIGH


def test_adversarial_30_feature_impact_unknown():
    item = FeatureChangePlanEngine.create_feature_item("feat_new", FeatureChangeOperation.ADD_FEATURE, "Novel embedding feature", expected_effect="UNKNOWN")
    assert item.expected_effect == "UNKNOWN"


# Target (31-34)
def test_adversarial_31_target_change():
    lp = LabelChangePlanEngine.create_label_plan("binary_readiness", "5_tier_grade", "Target granularity increase")
    assert lp.is_target_definition_modified is True


def test_adversarial_32_target_incompatibility():
    b = BaselineCompatibilityEngine.evaluate_baseline_compatibility(is_target_modified=True, is_feature_schema_modified=False, is_population_shifted=False, existing_baseline_ids=["b1"])
    assert b.status == BaselineCompatibilityStatus.INCOMPATIBLE


def test_adversarial_33_baseline_invalidation():
    b = BaselineCompatibilityEngine.evaluate_baseline_compatibility(is_target_modified=True, is_feature_schema_modified=False, is_population_shifted=False)
    assert b.requires_baseline_recalibration is True


def test_adversarial_34_historical_comparison_blocked():
    imp = ChangeImpactEngine.evaluate_impact("1.0.0", "dep-1", is_target_modified=True)
    assert "historical_benchmark_comparisons_invalidated" in imp.affected_metrics


# Risk (35-38)
def test_adversarial_35_high_risk_change():
    risks = ChangeRiskEngine.evaluate_risks(ModelChangeType.CHANGE_ALGORITHM)
    assert any(r.risk_level == ChangeRiskLevel.HIGH for r in risks)


def test_adversarial_36_critical_risk():
    risks = ChangeRiskEngine.evaluate_risks(ModelChangeType.RETRAIN_MODEL, is_target_modified=True)
    assert any(r.risk_level == ChangeRiskLevel.CRITICAL for r in risks)


def test_adversarial_37_unknown_risk():
    risks = ChangeRiskEngine.evaluate_risks(ModelChangeType.CHANGE_ALGORITHM, unresolved_uncertainty="HIGH_UNCERTAINTY")
    assert any(r.unresolved_uncertainty == "HIGH_UNCERTAINTY" for r in risks)


def test_adversarial_38_conflicting_risk():
    conf = ChangeConflictEngine.evaluate_conflicts(drift_detected=True, performance_improved=True)
    assert conf.has_conflicts is True


# Approval (39-43)
def test_adversarial_39_approval_required():
    dec = ChangeApprovalEngine.create_pending_approval_request()
    assert dec.status == ChangeApprovalStatus.PENDING


def test_adversarial_40_approval_rejection():
    dec = ChangeApprovalEngine.record_human_decision(ChangeApprovalStatus.REJECTED, "governance_board", "Risk threshold exceeded")
    assert dec.status == ChangeApprovalStatus.REJECTED


def test_adversarial_41_approval_deferral():
    dec = ChangeApprovalEngine.record_human_decision(ChangeApprovalStatus.DEFERRED, "lead_engineer", "Awaiting next quarter data")
    assert dec.status == ChangeApprovalStatus.DEFERRED


def test_adversarial_42_approval_revocation():
    dec = ChangeApprovalEngine.record_human_decision(ChangeApprovalStatus.REVOKED, "lead_engineer", "New incident invalidated plan")
    assert dec.status == ChangeApprovalStatus.REVOKED


def test_adversarial_43_unauthorized_approval():
    with pytest.raises(ValueError, match="decision maker must be explicitly specified"):
        ChangeApprovalEngine.record_human_decision(ChangeApprovalStatus.APPROVED, "  ", "Approved")


# Experiment (44-48)
def test_adversarial_44_p32_creates_p28_spec():
    spec = ExperimentSpecificationEngine.create_experiment_specification("Resolve F1 decay", "v2.0", "target", ["f1"], ["RandomForest"])
    assert spec.spec_id is not None
    assert spec.is_executed_by_p32 is False


def test_adversarial_45_p32_does_not_execute_experiment():
    spec = ExperimentSpecificationEngine.create_experiment_specification("Resolve F1 decay", "v2.0", "target", ["f1"], ["RandomForest"])
    assert hasattr(spec, "run_experiment") is False
    assert hasattr(spec, "fit") is False


def test_adversarial_46_invalid_experiment_spec():
    spec = ExperimentSpecificationEngine.create_experiment_specification("Resolve decay", "v2.0", "target", [], [])
    assert len(spec.candidate_features) == 0


def test_adversarial_47_missing_success_criteria():
    spec = ExperimentSpecificationEngine.create_experiment_specification("Decay", "v2", "t", ["f"], ["m"], success_criteria=[])
    assert len(spec.success_criteria) == 0


def test_adversarial_48_hidden_metric_weights_rejected():
    spec = ExperimentSpecificationEngine.create_experiment_specification("Decay", "v2", "t", ["f"], ["m"])
    assert not hasattr(spec, "weighted_loss_combination")


# Governance (49-55)
def test_adversarial_49_immutable_change_history(engine):
    req = engine.initiate_change_assessment("lc-gov", "dep-gov", "1.0.0", TriggerType.PERFORMANCE_DEGRADATION, "F1 loss", "Decay")
    snap = engine.create_snapshot(req.change_request_id)
    assert snap.is_immutable is True


def test_adversarial_50_snapshot_reproducibility(engine):
    req = engine.initiate_change_assessment("lc-gov-2", "dep-gov-2", "1.0.0", TriggerType.PERFORMANCE_DEGRADATION, "F1 loss", "Decay")
    snap = engine.create_snapshot(req.change_request_id)
    assert ChangeSnapshotEngine.verify_snapshot_integrity(snap) is True


def test_adversarial_51_no_automatic_deployment():
    # Verify no deployment trigger in engine
    assert not hasattr(ModelChangeEngine, "deploy_model")
    assert not hasattr(ModelChangeService, "deploy_model")


def test_adversarial_52_no_automatic_rollback():
    # Verify no rollback executor in engine
    assert not hasattr(ModelChangeEngine, "rollback_deployment")
    assert not hasattr(ModelChangeService, "rollback_deployment")


def test_adversarial_53_no_automatic_model_modification():
    # Verify no inline model fitting or parameter altering
    assert not hasattr(ModelChangeEngine, "retrain_now")
    assert not hasattr(ModelChangeService, "retrain_now")


def test_adversarial_54_unknown_preservation():
    assert ChangeRequestStatus.UNKNOWN.value == "UNKNOWN"
    assert TriggerType.UNKNOWN.value == "UNKNOWN"
    assert TriggerSeverity.UNKNOWN.value == "UNKNOWN"
    assert HypothesisStatus.UNKNOWN.value == "UNKNOWN"
    assert ModelChangeType.UNKNOWN.value == "UNKNOWN"
    assert ChangeScope.UNKNOWN.value == "UNKNOWN"
    assert ChangeRiskLevel.UNKNOWN.value == "UNKNOWN"
    assert BaselineCompatibilityStatus.UNKNOWN.value == "UNKNOWN"


def test_adversarial_55_conflict_preservation():
    conf = ChangeConflictEngine.evaluate_conflicts(drift_detected=True, performance_improved=True)
    assert conf.has_conflicts is True
    assert "drift detected" in conf.description.lower()

