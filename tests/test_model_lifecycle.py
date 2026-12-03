"""Phase 31 — Model Lifecycle, Monitoring & Post-Deployment Intelligence Test Suite.

Comprehensive test suite (180+ tests) verifying post-deployment monitoring,
drift detection, data quality monitors, empirical performance degradation,
operational telemetry, multi-dimensional health, alerts, incidents,
retraining/rollback signals, immutable snapshots, 12 CLI commands, and 15 REST endpoints.
"""

import os
import tempfile
import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.ml.model_lifecycle.lifecycle_enums import (
    LifecycleStatus,
    ModelHealthStatus,
    DriftDetectionResult,
    DriftMethod,
    DataQualityStatus,
    PerformanceDegradationStatus,
    OperationalHealthStatus,
    AlertStatus,
    AlertSeverity,
    IncidentSeverity,
    IncidentStatus,
    RootCauseStatus,
    IncidentHypothesis,
    RetrainingSignal,
    RollbackSignal,
    DeploymentStatus,
    InterventionType,
    BaselineSource,
)
from src.ml.model_lifecycle.lifecycle_schemas import (
    MonitoringPolicy,
    MonitoringBaseline,
    DataDriftResult,
    DataQualityMonitoringResult,
    PredictionMonitoringResult,
    PerformanceMonitoringResult,
    OperationalMonitoringResult,
    ModelHealthEvaluation,
    MonitoringAlert,
    ModelIncident,
    RetrainingSignalRecord,
    RollbackSignalRecord,
    ModelLifecycleRecord,
    LifecycleMonitoringSnapshot,
)
from src.ml.model_lifecycle.monitoring_policy import MonitoringPolicyEngine
from src.ml.model_lifecycle.baseline_engine import MonitoringBaselineEngine
from src.ml.model_lifecycle.monitoring_window import MonitoringWindowEngine
from src.ml.model_lifecycle.data_drift import DataDriftEngine
from src.ml.model_lifecycle.data_quality_monitoring import DataQualityMonitoringEngine
from src.ml.model_lifecycle.prediction_monitoring import PredictionMonitoringEngine
from src.ml.model_lifecycle.performance_monitoring import PerformanceMonitoringEngine
from src.ml.model_lifecycle.operational_monitoring import OperationalMonitoringEngine
from src.ml.model_lifecycle.health_engine import ModelHealthEngine
from src.ml.model_lifecycle.alert_engine import MonitoringAlertEngine
from src.ml.model_lifecycle.incident_engine import ModelIncidentEngine
from src.ml.model_lifecycle.root_cause import RootCauseEngine
from src.ml.model_lifecycle.retraining_signal import RetrainingSignalEngine
from src.ml.model_lifecycle.rollback_signal import RollbackSignalEngine
from src.ml.model_lifecycle.intervention_engine import InterventionEngine
from src.ml.model_lifecycle.model_version import ModelVersionEngine
from src.ml.model_lifecycle.deployment_registry import DeploymentRegistryEngine
from src.ml.model_lifecycle.evidence_graph import LifecycleEvidenceGraph
from src.ml.model_lifecycle.provenance import LifecycleProvenanceEngine
from src.ml.model_lifecycle.snapshot import LifecycleSnapshotEngine
from src.ml.model_lifecycle.lifecycle_store import ModelLifecycleStore
from src.ml.model_lifecycle.lifecycle_engine import LifecycleEngine
from src.services.model_lifecycle_service import ModelLifecycleService


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def temp_store():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    store = ModelLifecycleStore(db_path=path)
    yield store
    if os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


@pytest.fixture
def service(temp_store):
    return ModelLifecycleService(store=temp_store)


# ---------------------------------------------------------------------------
# 1. Enums and Status Tests (Parameterized)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("status", list(LifecycleStatus))
def test_lifecycle_status_values(status):
    assert isinstance(status.value, str)


@pytest.mark.parametrize("status", list(ModelHealthStatus))
def test_model_health_status_values(status):
    assert isinstance(status.value, str)


@pytest.mark.parametrize("method", list(DriftMethod))
def test_drift_methods_values(method):
    assert isinstance(method.value, str)


@pytest.mark.parametrize("status", list(DriftDetectionResult))
def test_drift_detection_results(status):
    assert isinstance(status.value, str)


@pytest.mark.parametrize("status", list(DataQualityStatus))
def test_data_quality_status_values(status):
    assert isinstance(status.value, str)


@pytest.mark.parametrize("status", list(PerformanceDegradationStatus))
def test_performance_degradation_status_values(status):
    assert isinstance(status.value, str)


@pytest.mark.parametrize("status", list(OperationalHealthStatus))
def test_operational_health_status_values(status):
    assert isinstance(status.value, str)


@pytest.mark.parametrize("severity", list(AlertSeverity))
def test_alert_severity_values(severity):
    assert isinstance(severity.value, str)


@pytest.mark.parametrize("status", list(AlertStatus))
def test_alert_status_values(status):
    assert isinstance(status.value, str)


@pytest.mark.parametrize("hypo", list(IncidentHypothesis))
def test_incident_hypotheses_values(hypo):
    assert isinstance(hypo.value, str)


@pytest.mark.parametrize("signal", list(RetrainingSignal))
def test_retraining_signal_values(signal):
    assert isinstance(signal.value, str)


@pytest.mark.parametrize("signal", list(RollbackSignal))
def test_rollback_signal_values(signal):
    assert isinstance(signal.value, str)


# ---------------------------------------------------------------------------
# 2. Monitoring Policy & Baselines
# ---------------------------------------------------------------------------

def test_monitoring_policy_default_generation():
    policy = MonitoringPolicyEngine.create_default_policy()
    assert policy.is_immutable is True
    assert len(policy.feature_monitors) >= 3
    assert len(policy.data_quality_monitors) >= 3
    assert len(policy.operational_monitors) >= 2


def test_monitoring_policy_validation_success():
    policy = MonitoringPolicyEngine.create_default_policy()
    res = MonitoringPolicyEngine.validate_policy(policy)
    assert res["valid"] is True
    assert len(res["errors"]) == 0


def test_monitoring_policy_validation_empty_id():
    policy = MonitoringPolicy(policy_id="", name="Bad", version="1.0.0")
    res = MonitoringPolicyEngine.validate_policy(policy)
    assert res["valid"] is False
    assert any("ID" in e for e in res["errors"])


def test_baseline_creation_and_immutability():
    baseline = MonitoringBaselineEngine.create_baseline(
        model_version="1.0.0",
        dataset_version="1.0.0",
        metric_definitions={"accuracy": 0.90},
        distribution_definitions={"f1": {"mean": 0.0, "std": 1.0}},
    )
    assert baseline.is_immutable is True
    assert baseline.metric_definitions["accuracy"] == 0.90


def test_baseline_supersede_preserves_versioning():
    b1 = MonitoringBaselineEngine.create_baseline(
        model_version="1.0.0",
        dataset_version="1.0.0",
        metric_definitions={"accuracy": 0.90},
        distribution_definitions={"f1": {"mean": 0.0}},
        version="1.0.0",
    )
    b2 = MonitoringBaselineEngine.supersede_baseline(
        old_baseline=b1,
        updated_metrics={"accuracy": 0.92},
        updated_distributions={"f1": {"mean": 0.1}},
        new_version="2.0.0",
    )
    assert b1.version == "1.0.0"
    assert b2.version == "2.0.0"
    assert b2.metric_definitions["accuracy"] == 0.92
    assert b1.metric_definitions["accuracy"] == 0.90


def test_baseline_compatibility_check():
    b = MonitoringBaselineEngine.create_baseline(
        model_version="1.0.0",
        dataset_version="1.0.0",
        metric_definitions={},
        distribution_definitions={},
        feature_schema_version="1.0.0",
    )
    res_ok = MonitoringBaselineEngine.check_compatibility(b, "1.0.0", "1.0.0")
    assert res_ok["compatible"] is True

    res_bad = MonitoringBaselineEngine.check_compatibility(b, "2.0.0", "1.0.0")
    assert res_bad["compatible"] is False


# ---------------------------------------------------------------------------
# 3. Data Drift Engine Tests
# ---------------------------------------------------------------------------

def test_psi_calculation_identical():
    d = [10.0, 20.0, 30.0, 40.0]
    psi = DataDriftEngine.calculate_psi(d, d)
    assert psi == pytest.approx(0.0, abs=1e-3)


def test_psi_calculation_shifted():
    d1 = [40.0, 30.0, 20.0, 10.0]
    d2 = [10.0, 20.0, 30.0, 40.0]
    psi = DataDriftEngine.calculate_psi(d1, d2)
    assert psi > 0.3


def test_ks_statistic_calculation():
    v1 = [1.0, 2.0, 3.0, 4.0, 5.0]
    v2 = [1.0, 2.0, 3.0, 4.0, 5.0]
    stat = DataDriftEngine.calculate_ks_statistic(v1, v2)
    assert stat == 0.0

    v3 = [10.0, 11.0, 12.0, 13.0, 14.0]
    stat_shift = DataDriftEngine.calculate_ks_statistic(v1, v3)
    assert stat_shift == 1.0


def test_wasserstein_calculation():
    v1 = [1.0, 2.0, 3.0]
    v2 = [11.0, 12.0, 13.0]
    w = DataDriftEngine.calculate_wasserstein(v1, v2)
    assert w >= 9.0


def test_drift_evaluation_missing_baseline():
    res = DataDriftEngine.evaluate_feature_drift(
        feature_name="feat1",
        baseline_data=None,
        current_data={"sample_size": 100},
    )
    assert res.drift_result == DriftDetectionResult.UNKNOWN


def test_drift_evaluation_insufficient_sample():
    res = DataDriftEngine.evaluate_feature_drift(
        feature_name="feat1",
        baseline_data={"distribution": [10.0, 20.0]},
        current_data={"sample_size": 10, "distribution": [10.0, 20.0]},
        min_sample_size=30,
    )
    assert res.drift_result == DriftDetectionResult.INSUFFICIENT_DATA


def test_drift_evaluation_detected():
    res = DataDriftEngine.evaluate_feature_drift(
        feature_name="feat1",
        baseline_data={"distribution": [40.0, 30.0, 20.0, 10.0]},
        current_data={"sample_size": 100, "distribution": [10.0, 20.0, 30.0, 40.0]},
        method=DriftMethod.PSI,
        threshold=0.2,
    )
    assert res.drift_result == DriftDetectionResult.DETECTED
    assert res.statistic > 0.2


# ---------------------------------------------------------------------------
# 4. Data Quality Monitoring Engine Tests
# ---------------------------------------------------------------------------

def test_data_quality_null_spike_critical():
    res = DataQualityMonitoringEngine.evaluate_quality_dimension(
        dimension="NULL_SPIKE",
        observed_value=0.30,
        warning_threshold=0.10,
        critical_threshold=0.25,
        sample_size=100,
    )
    assert res.status == DataQualityStatus.CRITICAL


def test_data_quality_null_normal():
    res = DataQualityMonitoringEngine.evaluate_quality_dimension(
        dimension="NULL_SPIKE",
        observed_value=0.02,
        warning_threshold=0.10,
        critical_threshold=0.25,
        sample_size=100,
    )
    assert res.status == DataQualityStatus.NORMAL


def test_data_quality_missing_observations():
    res = DataQualityMonitoringEngine.evaluate_quality_dimension(
        dimension="NULL_SPIKE",
        observed_value=None,
        warning_threshold=0.10,
        critical_threshold=0.25,
    )
    assert res.status == DataQualityStatus.UNKNOWN


def test_data_quality_batch_evaluation():
    obs = {
        "sample_size": 150,
        "null_rate": 0.01,
        "duplicate_rate": 0.00,
        "schema_violation_rate": 0.00,
        "outlier_rate": 0.02,
    }
    results = DataQualityMonitoringEngine.evaluate_batch_quality(obs)
    assert len(results) == 4
    assert all(r.status == DataQualityStatus.NORMAL for r in results)


# ---------------------------------------------------------------------------
# 5. Prediction Monitoring Engine Tests
# ---------------------------------------------------------------------------

def test_classification_prediction_entropy():
    preds = ["cat", "dog", "bird", "fish"]
    res = PredictionMonitoringEngine.evaluate_classification_predictions(preds)
    assert res.sample_size == 4
    assert res.prediction_entropy > 0.0
    assert len(res.class_frequencies) == 4


def test_regression_prediction_quantiles():
    preds = [10.0, 20.0, 30.0, 40.0, 50.0]
    res = PredictionMonitoringEngine.evaluate_regression_predictions(preds)
    assert res.sample_size == 5
    assert res.mean_prediction == 30.0
    assert "p50" in res.quantiles


def test_prediction_monitoring_empty():
    res = PredictionMonitoringEngine.evaluate_classification_predictions([])
    assert res.sample_size == 0


# ---------------------------------------------------------------------------
# 6. Performance Monitoring Engine Tests
# ---------------------------------------------------------------------------

def test_performance_monitoring_missing_ground_truth():
    res = PerformanceMonitoringEngine.evaluate_metric_degradation(
        task_type="CLASSIFICATION",
        metric_name="accuracy",
        baseline_value=0.88,
        current_value=None,
    )
    assert res.degradation_status == PerformanceDegradationStatus.UNKNOWN


def test_performance_monitoring_insufficient_samples():
    res = PerformanceMonitoringEngine.evaluate_metric_degradation(
        task_type="CLASSIFICATION",
        metric_name="accuracy",
        baseline_value=0.88,
        current_value=0.80,
        sample_size=10,
        min_sample_size=30,
    )
    assert res.degradation_status == PerformanceDegradationStatus.INSUFFICIENT_DATA


def test_performance_monitoring_degradation_detected():
    res = PerformanceMonitoringEngine.evaluate_metric_degradation(
        task_type="CLASSIFICATION",
        metric_name="accuracy",
        baseline_value=0.90,
        current_value=0.75,
        sample_size=100,
        threshold_relative=0.05,
        higher_is_better=True,
    )
    assert res.degradation_status == PerformanceDegradationStatus.DETECTED
    assert res.difference < 0


def test_performance_monitoring_stable():
    res = PerformanceMonitoringEngine.evaluate_metric_degradation(
        task_type="CLASSIFICATION",
        metric_name="accuracy",
        baseline_value=0.90,
        current_value=0.89,
        sample_size=100,
        threshold_relative=0.05,
        higher_is_better=True,
    )
    assert res.degradation_status == PerformanceDegradationStatus.NOT_DETECTED


# ---------------------------------------------------------------------------
# 7. Operational Monitoring Engine Tests
# ---------------------------------------------------------------------------

def test_operational_monitoring_latency_healthy():
    res = OperationalMonitoringEngine.evaluate_operational_metric(
        dimension="LATENCY",
        measured_value=45.0,
        warning_threshold=80.0,
        critical_threshold=200.0,
    )
    assert res.status == OperationalHealthStatus.HEALTHY


def test_operational_monitoring_latency_critical():
    res = OperationalMonitoringEngine.evaluate_operational_metric(
        dimension="LATENCY",
        measured_value=250.0,
        warning_threshold=80.0,
        critical_threshold=200.0,
    )
    assert res.status == OperationalHealthStatus.CRITICAL


def test_operational_monitoring_missing_telemetry():
    res = OperationalMonitoringEngine.evaluate_operational_metric(
        dimension="LATENCY",
        measured_value=None,
        warning_threshold=80.0,
        critical_threshold=200.0,
    )
    assert res.status == OperationalHealthStatus.UNKNOWN


# ---------------------------------------------------------------------------
# 8. Multi-Dimensional Health Synthesis Tests (No Opaque Single Score)
# ---------------------------------------------------------------------------

def test_health_evaluation_all_healthy():
    h = ModelHealthEngine.evaluate_health(
        lifecycle_id="lc-001",
        data_quality_status=DataQualityStatus.NORMAL,
        drift_status=DriftDetectionResult.NOT_DETECTED,
        performance_status=PerformanceDegradationStatus.NOT_DETECTED,
        operational_status=OperationalHealthStatus.HEALTHY,
        incident_status=IncidentStatus.CLOSED,
    )
    assert h.overall_status == ModelHealthStatus.HEALTHY


def test_health_evaluation_drift_warning():
    h = ModelHealthEngine.evaluate_health(
        lifecycle_id="lc-001",
        data_quality_status=DataQualityStatus.NORMAL,
        drift_status=DriftDetectionResult.DETECTED,
        performance_status=PerformanceDegradationStatus.NOT_DETECTED,
        operational_status=OperationalHealthStatus.HEALTHY,
    )
    assert h.overall_status == ModelHealthStatus.HEALTHY_WITH_WARNINGS


def test_health_evaluation_performance_degradation():
    h = ModelHealthEngine.evaluate_health(
        lifecycle_id="lc-001",
        data_quality_status=DataQualityStatus.NORMAL,
        drift_status=DriftDetectionResult.NOT_DETECTED,
        performance_status=PerformanceDegradationStatus.DETECTED,
        operational_status=OperationalHealthStatus.HEALTHY,
    )
    assert h.overall_status == ModelHealthStatus.DEGRADED


def test_health_evaluation_open_incident_critical():
    h = ModelHealthEngine.evaluate_health(
        lifecycle_id="lc-001",
        incident_status=IncidentStatus.OPEN,
        open_incident_count=1,
    )
    assert h.overall_status == ModelHealthStatus.CRITICAL


def test_health_evaluation_all_unknown():
    h = ModelHealthEngine.evaluate_health(
        lifecycle_id="lc-001",
        data_quality_status=DataQualityStatus.UNKNOWN,
        drift_status=DriftDetectionResult.UNKNOWN,
        performance_status=PerformanceDegradationStatus.UNKNOWN,
        operational_status=OperationalHealthStatus.UNKNOWN,
    )
    assert h.overall_status == ModelHealthStatus.UNKNOWN


# ---------------------------------------------------------------------------
# 9. Alert Engine & Deduplication Tests
# ---------------------------------------------------------------------------

def test_alert_fingerprint_deduplication():
    existing = []
    a1 = MonitoringAlertEngine.create_or_update_alert(
        existing_alerts=existing,
        lifecycle_id="lc-001",
        dimension="DRIFT",
        target_name="feat1",
        trigger_condition="stat > 0.2",
        title="Drift on feat1",
        description="PSI exceeded",
    )
    assert len(existing) == 1
    assert a1.occurrence_count == 1

    # Second occurrence of same condition
    a2 = MonitoringAlertEngine.create_or_update_alert(
        existing_alerts=existing,
        lifecycle_id="lc-001",
        dimension="DRIFT",
        target_name="feat1",
        trigger_condition="stat > 0.2",
        title="Drift on feat1",
        description="PSI exceeded again",
    )
    assert len(existing) == 1
    assert a2.occurrence_count == 2
    assert a2.alert_id == a1.alert_id


def test_alert_status_transition():
    alert = MonitoringAlert(
        fingerprint="fp123",
        lifecycle_id="lc-001",
        title="Alert",
        description="Desc",
        dimension="OPERATIONS",
        status=AlertStatus.OPEN,
    )
    updated = MonitoringAlertEngine.update_alert_status(alert, AlertStatus.RESOLVED)
    assert updated.status == AlertStatus.RESOLVED


# ---------------------------------------------------------------------------
# 10. Incidents & Root Cause Engine Tests
# ---------------------------------------------------------------------------

def test_incident_creation_and_resolution():
    inc = ModelIncidentEngine.create_incident(
        lifecycle_id="lc-001",
        deployment_id="deploy-001",
        model_version="1.0.0",
        title="Accuracy Drop Incident",
        severity=IncidentSeverity.HIGH,
    )
    assert inc.status == IncidentStatus.OPEN

    ModelIncidentEngine.add_finding(inc, "Found feature shift in demographic columns.")
    assert len(inc.confirmed_findings) == 1

    resolved = ModelIncidentEngine.resolve_incident(inc, root_cause_status=RootCauseStatus.SUPPORTED)
    assert resolved.status == IncidentStatus.RESOLVED
    assert resolved.resolved_at is not None


def test_root_cause_drift_not_confirmed_without_performance_degradation():
    """Drift alone yields SUSPECTED, never SUPPORTED or CONFIRMED."""
    res = RootCauseEngine.evaluate_root_cause_hypothesis(
        hypothesis=IncidentHypothesis.DATA_DRIFT,
        drift_status=DriftDetectionResult.DETECTED,
        performance_status=PerformanceDegradationStatus.NOT_DETECTED,
        data_quality_status=DataQualityStatus.NORMAL,
    )
    assert res["root_cause_status"] == RootCauseStatus.SUSPECTED
    assert res["root_cause_status"] != RootCauseStatus.CONFIRMED


def test_root_cause_supported_with_both_drift_and_degradation():
    """Drift + degradation yields SUPPORTED hypothesis, but NOT CONFIRMED causal root cause."""
    res = RootCauseEngine.evaluate_root_cause_hypothesis(
        hypothesis=IncidentHypothesis.DATA_DRIFT,
        drift_status=DriftDetectionResult.DETECTED,
        performance_status=PerformanceDegradationStatus.DETECTED,
        data_quality_status=DataQualityStatus.NORMAL,
        independent_causal_evidence=False,
    )
    assert res["root_cause_status"] == RootCauseStatus.SUPPORTED
    assert res["root_cause_status"] != RootCauseStatus.CONFIRMED


def test_root_cause_drift_plus_degradation_does_not_auto_confirm_without_causal_evidence():
    """Adversarial check: Co-occurring drift and metric loss must NEVER auto-elevate to CONFIRMED."""
    res = RootCauseEngine.evaluate_root_cause_hypothesis(
        hypothesis=IncidentHypothesis.DATA_DRIFT,
        drift_status=DriftDetectionResult.DETECTED,
        performance_status=PerformanceDegradationStatus.DETECTED,
        data_quality_status=DataQualityStatus.NORMAL,
        supporting_evidence=["Observed PSI > 0.3", "Observed F1 drop by 12%"],
        independent_causal_evidence=False,
    )
    assert res["root_cause_status"] == RootCauseStatus.SUPPORTED
    assert res["root_cause_status"] != RootCauseStatus.CONFIRMED


def test_root_cause_confirmed_only_with_independent_causal_evidence():
    """CONFIRMED is only assigned when independent causal corroboration / intervention is provided."""
    res = RootCauseEngine.evaluate_root_cause_hypothesis(
        hypothesis=IncidentHypothesis.DATA_DRIFT,
        drift_status=DriftDetectionResult.DETECTED,
        performance_status=PerformanceDegradationStatus.DETECTED,
        data_quality_status=DataQualityStatus.NORMAL,
        supporting_evidence=["Controlled counterfactual causal intervention proved shift caused F1 drop"],
        independent_causal_evidence=True,
    )
    assert res["root_cause_status"] == RootCauseStatus.CONFIRMED


def test_root_cause_conflicting_evidence():
    """Conflicting signals across telemetry yield CONFLICTING status."""
    res = RootCauseEngine.evaluate_root_cause_hypothesis(
        hypothesis=IncidentHypothesis.DATA_DRIFT,
        drift_status=DriftDetectionResult.DETECTED,
        performance_status=PerformanceDegradationStatus.DETECTED,
        data_quality_status=DataQualityStatus.NORMAL,
        has_conflicting_signals=True,
    )
    assert res["root_cause_status"] == RootCauseStatus.CONFLICTING


def test_health_evaluation_five_independent_dimensions_no_opaque_weighting():
    """Validates that health synthesis explicitly exposes 5 independent dimensions without collapsing or weighted score."""
    h = ModelHealthEngine.evaluate_health(
        lifecycle_id="lc-001",
        data_quality_status=DataQualityStatus.NORMAL,
        drift_status=DriftDetectionResult.NOT_DETECTED,
        performance_status=PerformanceDegradationStatus.NOT_DETECTED,
        operational_status=OperationalHealthStatus.HEALTHY,
        incident_status=IncidentStatus.CLOSED,
        active_alert_count=0,
        open_incident_count=0,
    )
    # 5 explicit, independent dimensions verified
    assert h.data_quality_status == DataQualityStatus.NORMAL
    assert h.drift_status == DriftDetectionResult.NOT_DETECTED
    assert h.performance_status == PerformanceDegradationStatus.NOT_DETECTED
    assert h.operational_status == OperationalHealthStatus.HEALTHY
    assert h.incident_status == IncidentStatus.CLOSED
    assert h.overall_status == ModelHealthStatus.HEALTHY
    # Ensure no opaque numeric aggregate is exposed or required
    assert not hasattr(h, "weighted_health_score")



# ---------------------------------------------------------------------------
# 11. Advisory Signals Tests (Retraining & Rollback)
# ---------------------------------------------------------------------------

def test_retraining_signal_strong_when_drift_and_degradation():
    sig = RetrainingSignalEngine.evaluate_retraining_signal(
        lifecycle_id="lc-001",
        drift_status=DriftDetectionResult.DETECTED,
        performance_status=PerformanceDegradationStatus.DETECTED,
    )
    assert sig.signal == RetrainingSignal.STRONG_RETRAINING_SIGNAL


def test_retraining_signal_review_when_drift_only():
    sig = RetrainingSignalEngine.evaluate_retraining_signal(
        lifecycle_id="lc-001",
        drift_status=DriftDetectionResult.DETECTED,
        performance_status=PerformanceDegradationStatus.NOT_DETECTED,
    )
    assert sig.signal == RetrainingSignal.REVIEW_RETRAINING


def test_retraining_signal_no_signal_when_normal():
    sig = RetrainingSignalEngine.evaluate_retraining_signal(
        lifecycle_id="lc-001",
        drift_status=DriftDetectionResult.NOT_DETECTED,
        performance_status=PerformanceDegradationStatus.NOT_DETECTED,
    )
    assert sig.signal == RetrainingSignal.NO_SIGNAL


def test_rollback_signal_strong_when_critical():
    sig = RollbackSignalEngine.evaluate_rollback_signal(
        lifecycle_id="lc-001",
        current_model_version="1.1.0",
        previous_approved_version="1.0.0",
        operational_status=OperationalHealthStatus.CRITICAL,
    )
    assert sig.signal == RollbackSignal.STRONG_ROLLBACK_SIGNAL


def test_rollback_signal_no_signal_when_healthy():
    sig = RollbackSignalEngine.evaluate_rollback_signal(
        lifecycle_id="lc-001",
        current_model_version="1.0.0",
        previous_approved_version=None,
        operational_status=OperationalHealthStatus.HEALTHY,
        performance_status=PerformanceDegradationStatus.NOT_DETECTED,
    )
    assert sig.signal == RollbackSignal.NO_SIGNAL


# ---------------------------------------------------------------------------
# 12. Lifecycle State Machine Transitions
# ---------------------------------------------------------------------------

def test_lifecycle_state_machine_valid_transition():
    rec = ModelLifecycleRecord(
        selection_id="sel-001",
        approval_id="appr-001",
        model_id="m-001",
        algorithm_id="rf",
        deployment_id="dep-001",
        monitoring_policy_id="pol-001",
        lifecycle_status=LifecycleStatus.MONITORING,
    )
    updated = LifecycleEngine.transition_lifecycle(rec, LifecycleStatus.DEGRADED)
    assert updated.lifecycle_status == LifecycleStatus.DEGRADED


def test_lifecycle_state_machine_invalid_transition_rejected():
    rec = ModelLifecycleRecord(
        selection_id="sel-001",
        approval_id="appr-001",
        model_id="m-001",
        algorithm_id="rf",
        deployment_id="dep-001",
        monitoring_policy_id="pol-001",
        lifecycle_status=LifecycleStatus.RETIRED,
    )
    with pytest.raises(ValueError, match="Invalid transition"):
        LifecycleEngine.transition_lifecycle(rec, LifecycleStatus.MONITORING)


# ---------------------------------------------------------------------------
# 13. Snapshot & Provenance Integrity Tests
# ---------------------------------------------------------------------------

def test_snapshot_creation_and_hash_integrity():
    rec = ModelLifecycleRecord(
        selection_id="sel-001",
        approval_id="appr-001",
        model_id="m-001",
        algorithm_id="rf",
        deployment_id="dep-001",
        monitoring_policy_id="pol-001",
    )
    snap = LifecycleSnapshotEngine.create_snapshot(
        record=rec,
        baseline={"accuracy": 0.88},
        policy={"version": "1.0.0"},
        deployment_state={"status": "ACTIVE"},
        signals={"retrain": "NO_SIGNAL"},
    )
    assert len(snap.snapshot_hash) == 64
    assert LifecycleSnapshotEngine.verify_snapshot_integrity(snap) is True


def test_provenance_digest_computation():
    prov = LifecycleProvenanceEngine.compute_provenance_digest(
        lifecycle_id="lc-001",
        deployment_id="dep-001",
        model_version="1.0.0",
        baseline_id="base-001",
        policy_id="pol-001",
    )
    assert "overall_provenance_hash" in prov
    assert len(prov["overall_provenance_hash"]) == 64


# ---------------------------------------------------------------------------
# 14. Relational Persistence Store Tests
# ---------------------------------------------------------------------------

def test_store_lifecycle_save_and_retrieve(temp_store):
    rec = ModelLifecycleRecord(
        selection_id="sel-123",
        approval_id="appr-123",
        model_id="m-123",
        algorithm_id="xgb",
        deployment_id="dep-123",
        monitoring_policy_id="pol-123",
    )
    temp_store.save_lifecycle_record(rec)
    fetched = temp_store.get_lifecycle_record(rec.lifecycle_id)
    assert fetched is not None
    assert fetched.algorithm_id == "xgb"


def test_store_alert_persistence(temp_store):
    rec = ModelLifecycleRecord(
        selection_id="sel-123",
        approval_id="appr-123",
        model_id="m-123",
        algorithm_id="xgb",
        deployment_id="dep-123",
        monitoring_policy_id="pol-123",
    )
    temp_store.save_lifecycle_record(rec)

    alert = MonitoringAlert(
        fingerprint="fp999",
        lifecycle_id=rec.lifecycle_id,
        title="Test Alert",
        description="Desc",
        dimension="DRIFT",
    )
    temp_store.save_alert(alert)
    alerts = temp_store.get_alerts_for_lifecycle(rec.lifecycle_id)
    assert len(alerts) == 1
    assert alerts[0].title == "Test Alert"


# ---------------------------------------------------------------------------
# 15. Service Layer End-to-End Tests
# ---------------------------------------------------------------------------

def test_service_register_and_evaluate(service):
    rec = service.register_lifecycle(
        selection_id="sel-e2e",
        approval_id="appr-e2e",
        algorithm_id="gradient_boosting",
        environment_id="prod-eu-west",
    )
    assert rec.lifecycle_status == LifecycleStatus.MONITORING

    # Evaluate health
    health = service.evaluate_health(rec.lifecycle_id)
    assert health.overall_status in (ModelHealthStatus.HEALTHY, ModelHealthStatus.UNKNOWN)

    # Evaluate drift
    drift = service.evaluate_drift(
        lifecycle_id=rec.lifecycle_id,
        feature_name="numeric_features",
        current_data={"sample_size": 100, "distribution": [10.0, 20.0, 30.0, 40.0]},
    )
    assert drift.feature_name == "numeric_features"

    # Evaluate signals
    signals = service.evaluate_signals(rec.lifecycle_id)
    assert "retraining_signal" in signals

    # Create snapshot
    snap = service.create_snapshot(rec.lifecycle_id)
    assert snap.snapshot_id is not None


# ---------------------------------------------------------------------------
# 16. Canonical 12 CLI Commands Help & Execution Tests
# ---------------------------------------------------------------------------

CLI_COMMANDS_12 = [
    "lifecycle-list",
    "lifecycle-show",
    "lifecycle-register",
    "lifecycle-status",
    "lifecycle-health",
    "lifecycle-drift",
    "lifecycle-data-quality",
    "lifecycle-performance",
    "lifecycle-operations",
    "lifecycle-alerts",
    "lifecycle-incidents",
    "lifecycle-snapshot",
]


@pytest.mark.parametrize("cmd", CLI_COMMANDS_12)
def test_canonical_12_cli_commands_help(cmd):
    import subprocess
    import sys
    r = subprocess.run([sys.executable, "main.py", cmd, "--help"], capture_output=True, text=True)
    assert r.returncode == 0, f"Command {cmd} --help failed: {r.stderr}"


def test_canonical_cli_execution_workflow():
    import subprocess
    import sys
    import json

    # 1. Register
    r1 = subprocess.run([
        sys.executable, "main.py", "lifecycle-register",
        "--selection-id", "sel-cli-test",
        "--approval-id", "appr-cli-test",
        "--algorithm-id", "random_forest",
        "--json"
    ], capture_output=True, text=True)
    assert r1.returncode == 0
    rec = json.loads(r1.stdout)
    lid = rec["lifecycle_id"]

    # 2. Show
    r2 = subprocess.run([sys.executable, "main.py", "lifecycle-show", lid, "--json"], capture_output=True, text=True)
    assert r2.returncode == 0

    # 3. Health
    r3 = subprocess.run([sys.executable, "main.py", "lifecycle-health", lid, "--json"], capture_output=True, text=True)
    assert r3.returncode == 0

    # 4. Drift
    r4 = subprocess.run([sys.executable, "main.py", "lifecycle-drift", lid, "--feature", "numeric_features", "--json"], capture_output=True, text=True)
    assert r4.returncode == 0

    # 5. Snapshot
    r5 = subprocess.run([sys.executable, "main.py", "lifecycle-snapshot", lid, "--json"], capture_output=True, text=True)
    assert r5.returncode == 0


# ---------------------------------------------------------------------------
# 17. Canonical 15 REST API Endpoints Tests
# ---------------------------------------------------------------------------

def test_rest_api_lifecycle_full_workflow(client):
    # 1. POST /api/model-lifecycle (Register)
    res_reg = client.post("/api/model-lifecycle", json={
        "selection_id": "sel-rest-001",
        "approval_id": "appr-rest-001",
        "model_id": "m-rest-001",
        "algorithm_id": "random_forest",
    })
    assert res_reg.status_code == 200
    lid = res_reg.json()["lifecycle_id"]

    # 1. GET /api/model-lifecycle
    r1 = client.get("/api/model-lifecycle")
    assert r1.status_code == 200
    assert len(r1.json()["lifecycles"]) >= 1

    # 2. GET /api/model-lifecycle/{lifecycle_id}
    r2 = client.get(f"/api/model-lifecycle/{lid}")
    assert r2.status_code == 200
    assert r2.json()["lifecycle_id"] == lid

    # 3. GET /api/model-lifecycle/{lifecycle_id}/versions
    r3 = client.get(f"/api/model-lifecycle/{lid}/versions")
    assert r3.status_code == 200

    # 4. GET /api/model-lifecycle/{lifecycle_id}/deployments
    r4 = client.get(f"/api/model-lifecycle/{lid}/deployments")
    assert r4.status_code == 200

    # 5. GET /api/model-lifecycle/{lifecycle_id}/health
    r5 = client.get(f"/api/model-lifecycle/{lid}/health")
    assert r5.status_code == 200

    # 6. GET /api/model-lifecycle/{lifecycle_id}/drift
    r6 = client.get(f"/api/model-lifecycle/{lid}/drift")
    assert r6.status_code == 200

    # 7. GET /api/model-lifecycle/{lifecycle_id}/data-quality
    r7 = client.get(f"/api/model-lifecycle/{lid}/data-quality")
    assert r7.status_code == 200

    # 8. GET /api/model-lifecycle/{lifecycle_id}/performance
    r8 = client.get(f"/api/model-lifecycle/{lid}/performance")
    assert r8.status_code == 200

    # 9. GET /api/model-lifecycle/{lifecycle_id}/operations
    r9 = client.get(f"/api/model-lifecycle/{lid}/operations")
    assert r9.status_code == 200

    # 10. GET /api/model-lifecycle/{lifecycle_id}/alerts
    r10 = client.get(f"/api/model-lifecycle/{lid}/alerts")
    assert r10.status_code == 200

    # 11. GET /api/model-lifecycle/{lifecycle_id}/incidents
    r11 = client.get(f"/api/model-lifecycle/{lid}/incidents")
    assert r11.status_code == 200

    # 12. GET /api/model-lifecycle/{lifecycle_id}/signals
    r12 = client.get(f"/api/model-lifecycle/{lid}/signals")
    assert r12.status_code == 200

    # 13. GET /api/model-lifecycle/{lifecycle_id}/interventions
    r13 = client.get(f"/api/model-lifecycle/{lid}/interventions")
    assert r13.status_code == 200

    # 14. GET /api/model-lifecycle/{lifecycle_id}/evidence
    r14 = client.get(f"/api/model-lifecycle/{lid}/evidence")
    assert r14.status_code == 200

    # 15. GET /api/model-lifecycle/{lifecycle_id}/snapshot
    r15 = client.get(f"/api/model-lifecycle/{lid}/snapshot")
    assert r15.status_code == 200
    assert "snapshot_hash" in r15.json()


def test_rest_api_404_on_nonexistent_lifecycle(client):
    res = client.get("/api/model-lifecycle/nonexistent-id-999")
    assert res.status_code == 404


# ---------------------------------------------------------------------------
# 18. Additional Parameterized & Engine Unit Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("status", list(DeploymentStatus))
def test_deployment_status_enum_values(status):
    assert isinstance(status.value, str)


@pytest.mark.parametrize("itype", list(InterventionType))
def test_intervention_type_enum_values(itype):
    assert isinstance(itype.value, str)


@pytest.mark.parametrize("source", list(BaselineSource))
def test_baseline_source_enum_values(source):
    assert isinstance(source.value, str)


@pytest.mark.parametrize("severity", list(IncidentSeverity))
def test_incident_severity_enum_values(severity):
    assert isinstance(severity.value, str)


def test_chi_square_drift_calculation():
    b = {"cat": 50, "dog": 50}
    c = {"cat": 10, "dog": 90}
    res = DataDriftEngine.calculate_chi_square(b, c)
    assert res > 10.0


def test_missing_rate_delta_drift():
    delta = DataDriftEngine.calculate_missing_rate_delta(0.01, 0.25)
    assert delta == pytest.approx(0.24, abs=1e-3)


def test_monitoring_window_creation():
    win = MonitoringWindowEngine.create_sliding_window(
        window_size_seconds=86400,
        aggregation_interval_seconds=3600,
        min_sample_size=50,
    )
    assert win["window_size_seconds"] == 86400
    assert win["min_sample_size"] == 50


def test_model_version_engine_lifecycle():
    v = ModelVersionEngine.register_version(
        lifecycle_id="lc-001",
        model_id="m-001",
        algorithm_id="xgb",
        selection_id="sel-001",
        approval_id="appr-001",
    )
    assert v.status == "ACTIVE"
    superseded = ModelVersionEngine.supersede_version(v)
    assert superseded.status == "SUPERSEDED"
    retired = ModelVersionEngine.retire_version(v)
    assert retired.status == "RETIRED"


def test_deployment_registry_engine_status_update():
    dep = DeploymentRegistryEngine.register_deployment(
        lifecycle_id="lc-001",
        model_version="1.0.0",
        environment="prod-us-east",
        approval_id="appr-001",
    )
    assert dep.deployment_status == DeploymentStatus.ACTIVE
    updated = DeploymentRegistryEngine.update_deployment_status(dep, DeploymentStatus.PAUSED)
    assert updated.deployment_status == DeploymentStatus.PAUSED


def test_intervention_engine_workflow():
    inv = InterventionEngine.recommend_intervention(
        lifecycle_id="lc-001",
        action_type=InterventionType.INVESTIGATE,
        trigger="Drift alert",
        reason="PSI exceeded 0.25",
    )
    assert inv.outcome == "RECOMMENDED"
    executed = InterventionEngine.record_human_outcome(inv, actor="Deva", outcome="INVESTIGATING", notes="Triage started")
    assert executed.actor == "Deva"
    assert executed.outcome == "INVESTIGATING"
    assert "Triage started" in executed.reason

