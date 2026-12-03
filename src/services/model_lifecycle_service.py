"""Model Lifecycle Service Facade.

Integrates P30 selection & approval records into post-deployment monitoring,
evaluates health, records telemetry, manages alerts & incidents,
generates advisory signals, and creates immutable snapshots.
"""

from typing import Any, Dict, List, Optional
from src.ml.model_lifecycle.lifecycle_enums import (
    LifecycleStatus,
    ModelHealthStatus,
    DriftDetectionResult,
    DriftMethod,
    DataQualityStatus,
    PerformanceDegradationStatus,
    OperationalHealthStatus,
    AlertSeverity,
    AlertStatus,
    IncidentSeverity,
    IncidentStatus,
    RootCauseStatus,
    IncidentHypothesis,
    RetrainingSignal,
    RollbackSignal,
    DeploymentStatus,
    InterventionType,
)
from src.ml.model_lifecycle.lifecycle_schemas import (
    ModelLifecycleRecord,
    MonitoringPolicy,
    MonitoringBaseline,
    DataDriftResult,
    DataQualityMonitoringResult,
    OperationalMonitoringResult,
    PerformanceMonitoringResult,
    PredictionMonitoringResult,
    ModelHealthEvaluation,
    MonitoringAlert,
    ModelIncident,
    InterventionRecord,
    RetrainingSignalRecord,
    RollbackSignalRecord,
    LifecycleMonitoringSnapshot,
)
from src.ml.model_lifecycle.monitoring_policy import MonitoringPolicyEngine
from src.ml.model_lifecycle.baseline_engine import MonitoringBaselineEngine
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


class ModelLifecycleService:
    """Service facade coordinating Phase 31 monitoring intelligence."""

    def __init__(self, store: Optional[ModelLifecycleStore] = None):
        self.store = store or ModelLifecycleStore()

    def register_lifecycle(
        self,
        selection_id: str,
        approval_id: str,
        model_id: str = "model-001",
        algorithm_id: str = "random_forest",
        algorithm_version: str = "1.0.0",
        implementation_id: str = "default",
        deployment_id: str = "deploy-001",
        deployment_version: str = "1.0.0",
        environment_id: str = "prod-us-east",
        policy: Optional[MonitoringPolicy] = None,
        baseline: Optional[MonitoringBaseline] = None,
    ) -> ModelLifecycleRecord:
        """Registers an approved deployment into active monitoring."""
        mon_policy = policy or MonitoringPolicyEngine.create_default_policy()
        self.store.save_policy(mon_policy)

        mon_baseline = baseline or MonitoringBaselineEngine.create_baseline(
            model_version=algorithm_version,
            dataset_version="1.0.0",
            metric_definitions={"accuracy": 0.88, "f1": 0.85},
            distribution_definitions={"numeric_features": {"mean": 0.5, "std": 1.0}},
        )
        self.store.save_baseline(mon_baseline)

        record = ModelLifecycleRecord(
            selection_id=selection_id,
            approval_id=approval_id,
            model_id=model_id,
            algorithm_id=algorithm_id,
            algorithm_version=algorithm_version,
            implementation_id=implementation_id,
            deployment_id=deployment_id,
            deployment_version=deployment_version,
            environment_id=environment_id,
            lifecycle_status=LifecycleStatus.MONITORING,
            health_status=ModelHealthStatus.HEALTHY,
            monitoring_policy_id=mon_policy.policy_id,
            baseline_snapshot_id=mon_baseline.baseline_id,
            current_metrics=[{"name": "accuracy", "baseline": 0.88}],
            current_drift=[],
            current_data_quality=[],
            current_operational_health=[],
            alerts=[],
            incidents=[],
            interventions=[],
            evidence_links=[f"evidence://selection/{selection_id}", f"evidence://approval/{approval_id}"],
            provenance_links=[f"prov://policy/{mon_policy.policy_id}", f"prov://baseline/{mon_baseline.baseline_id}"],
        )

        self.store.save_lifecycle_record(record)
        self.store.append_audit_entry(
            audit_id=f"audit-{record.lifecycle_id[:8]}",
            lifecycle_id=record.lifecycle_id,
            action="REGISTER_LIFECYCLE",
            actor="System Deployer",
            reason=f"Registered approved model {algorithm_id} (v{algorithm_version}) into monitoring.",
        )
        return record

    def get_lifecycle(self, lifecycle_id: str) -> Optional[ModelLifecycleRecord]:
        return self.store.get_lifecycle_record(lifecycle_id)

    def list_lifecycles(self) -> List[ModelLifecycleRecord]:
        return self.store.list_lifecycles()

    def evaluate_drift(
        self,
        lifecycle_id: str,
        feature_name: str,
        current_data: Dict[str, Any],
        method: DriftMethod = DriftMethod.PSI,
        threshold: float = 0.2,
    ) -> DataDriftResult:
        """Runs drift evaluation and records result on lifecycle."""
        rec = self.get_lifecycle(lifecycle_id)
        if not rec:
            raise ValueError(f"Lifecycle record {lifecycle_id} not found.")

        baseline = self.store.get_baseline(rec.baseline_snapshot_id) if rec.baseline_snapshot_id else None
        b_data = baseline.distribution_definitions.get(feature_name) if baseline else None

        result = DataDriftEngine.evaluate_feature_drift(
            feature_name=feature_name,
            baseline_data=b_data,
            current_data=current_data,
            method=method,
            threshold=threshold,
        )

        # Update in-memory record drift list
        rec.current_drift = [d for d in rec.current_drift if d.feature_name != feature_name] + [result]
        self.store.save_lifecycle_record(rec)

        if result.drift_result == DriftDetectionResult.DETECTED:
            self.create_alert(
                lifecycle_id=lifecycle_id,
                dimension="DRIFT",
                target_name=feature_name,
                trigger_condition=f"statistic > {threshold}",
                title=f"Drift Detected on {feature_name}",
                description=result.details,
                severity=AlertSeverity.MEDIUM,
            )

        return result

    def evaluate_quality(
        self,
        lifecycle_id: str,
        observations: Dict[str, Any],
    ) -> List[DataQualityMonitoringResult]:
        """Runs batch data quality checks."""
        rec = self.get_lifecycle(lifecycle_id)
        if not rec:
            raise ValueError(f"Lifecycle record {lifecycle_id} not found.")

        results = DataQualityMonitoringEngine.evaluate_batch_quality(observations)
        rec.current_data_quality = results
        self.store.save_lifecycle_record(rec)

        for q in results:
            if q.status in (DataQualityStatus.DEGRADED, DataQualityStatus.CRITICAL):
                self.create_alert(
                    lifecycle_id=lifecycle_id,
                    dimension="DATA_QUALITY",
                    target_name=q.dimension,
                    trigger_condition=f"status == {q.status.value}",
                    title=f"Data Quality Alert: {q.dimension}",
                    description=q.details,
                    severity=AlertSeverity.HIGH if q.status == DataQualityStatus.CRITICAL else AlertSeverity.MEDIUM,
                )

        return results

    def evaluate_operational_telemetry(
        self,
        lifecycle_id: str,
        telemetry: Dict[str, Any],
    ) -> List[OperationalMonitoringResult]:
        """Evaluates operational telemetry."""
        rec = self.get_lifecycle(lifecycle_id)
        if not rec:
            raise ValueError(f"Lifecycle record {lifecycle_id} not found.")

        results = OperationalMonitoringEngine.evaluate_operational_telemetry(telemetry)
        rec.current_operational_health = results
        self.store.save_lifecycle_record(rec)

        for o in results:
            if o.status in (OperationalHealthStatus.DEGRADED, OperationalHealthStatus.CRITICAL):
                self.create_alert(
                    lifecycle_id=lifecycle_id,
                    dimension="OPERATIONS",
                    target_name=o.dimension,
                    trigger_condition=f"status == {o.status.value}",
                    title=f"Operational Telemetry Alert: {o.dimension}",
                    description=o.details,
                    severity=AlertSeverity.HIGH if o.status == OperationalHealthStatus.CRITICAL else AlertSeverity.MEDIUM,
                )

        return results

    def evaluate_performance(
        self,
        lifecycle_id: str,
        task_type: str,
        metric_name: str,
        current_value: Optional[float],
        sample_size: int = 0,
        threshold_relative: float = 0.05,
        higher_is_better: bool = True,
    ) -> PerformanceMonitoringResult:
        """Evaluates ground-truth performance against baseline."""
        rec = self.get_lifecycle(lifecycle_id)
        if not rec:
            raise ValueError(f"Lifecycle record {lifecycle_id} not found.")

        baseline = self.store.get_baseline(rec.baseline_snapshot_id) if rec.baseline_snapshot_id else None
        b_val = baseline.metric_definitions.get(metric_name) if baseline else None

        result = PerformanceMonitoringEngine.evaluate_metric_degradation(
            task_type=task_type,
            metric_name=metric_name,
            baseline_value=b_val,
            current_value=current_value,
            threshold_relative=threshold_relative,
            higher_is_better=higher_is_better,
            sample_size=sample_size,
        )

        if result.degradation_status == PerformanceDegradationStatus.DETECTED:
            self.create_alert(
                lifecycle_id=lifecycle_id,
                dimension="PERFORMANCE",
                target_name=metric_name,
                trigger_condition=f"relative_drop > {threshold_relative}",
                title=f"Performance Degradation Alert: {metric_name}",
                description=result.details,
                severity=AlertSeverity.HIGH,
            )

        return result

    def create_alert(
        self,
        lifecycle_id: str,
        dimension: str,
        target_name: str,
        trigger_condition: str,
        title: str,
        description: str,
        severity: AlertSeverity = AlertSeverity.MEDIUM,
    ) -> MonitoringAlert:
        """Creates or updates a deduplicated monitoring alert."""
        rec = self.get_lifecycle(lifecycle_id)
        if not rec:
            raise ValueError(f"Lifecycle record {lifecycle_id} not found.")

        existing = rec.alerts
        alert = MonitoringAlertEngine.create_or_update_alert(
            existing_alerts=existing,
            lifecycle_id=lifecycle_id,
            dimension=dimension,
            target_name=target_name,
            trigger_condition=trigger_condition,
            title=title,
            description=description,
            severity=severity,
        )
        rec.alerts = existing
        self.store.save_lifecycle_record(rec)
        self.store.save_alert(alert)
        return alert

    def create_incident(
        self,
        lifecycle_id: str,
        title: str,
        severity: IncidentSeverity = IncidentSeverity.MEDIUM,
        trigger_alert_ids: Optional[List[str]] = None,
        initial_observations: Optional[List[str]] = None,
        initial_hypotheses: Optional[List[IncidentHypothesis]] = None,
    ) -> ModelIncident:
        """Opens a production model incident."""
        rec = self.get_lifecycle(lifecycle_id)
        if not rec:
            raise ValueError(f"Lifecycle record {lifecycle_id} not found.")

        incident = ModelIncidentEngine.create_incident(
            lifecycle_id=lifecycle_id,
            deployment_id=rec.deployment_id,
            model_version=rec.algorithm_version,
            title=title,
            severity=severity,
            trigger_alert_ids=trigger_alert_ids,
            initial_observations=initial_observations,
            initial_hypotheses=initial_hypotheses,
        )

        rec.incidents.append(incident)
        rec.lifecycle_status = LifecycleStatus.INCIDENT
        self.store.save_lifecycle_record(rec)
        self.store.save_incident(incident)

        self.store.append_audit_entry(
            audit_id=f"audit-{incident.incident_id[:8]}",
            lifecycle_id=lifecycle_id,
            action="OPEN_INCIDENT",
            actor="Monitoring Engine",
            reason=f"Incident {incident.incident_id[:8]} opened: {title}",
        )
        return incident

    def evaluate_health(self, lifecycle_id: str) -> ModelHealthEvaluation:
        """Synthesizes health state across 5 explicit dimensions."""
        rec = self.get_lifecycle(lifecycle_id)
        if not rec:
            raise ValueError(f"Lifecycle record {lifecycle_id} not found.")

        # 1. Data quality status
        if any(q.status == DataQualityStatus.CRITICAL for q in rec.current_data_quality):
            q_status = DataQualityStatus.CRITICAL
        elif any(q.status in (DataQualityStatus.DEGRADED, DataQualityStatus.WARNING) for q in rec.current_data_quality):
            q_status = DataQualityStatus.WARNING
        elif rec.current_data_quality:
            q_status = DataQualityStatus.NORMAL
        else:
            q_status = DataQualityStatus.UNKNOWN

        # 2. Drift status
        if any(d.drift_result == DriftDetectionResult.DETECTED for d in rec.current_drift):
            d_status = DriftDetectionResult.DETECTED
        elif rec.current_drift:
            d_status = DriftDetectionResult.NOT_DETECTED
        else:
            d_status = DriftDetectionResult.UNKNOWN

        # 3. Operational status
        if any(o.status == OperationalHealthStatus.CRITICAL for o in rec.current_operational_health):
            o_status = OperationalHealthStatus.CRITICAL
        elif any(o.status in (OperationalHealthStatus.DEGRADED, OperationalHealthStatus.WARNING) for o in rec.current_operational_health):
            o_status = OperationalHealthStatus.WARNING
        elif rec.current_operational_health:
            o_status = OperationalHealthStatus.HEALTHY
        else:
            o_status = OperationalHealthStatus.UNKNOWN

        # 4. Open incidents
        open_inc = [i for i in rec.incidents if i.status == IncidentStatus.OPEN]
        inc_status = IncidentStatus.OPEN if open_inc else IncidentStatus.CLOSED

        active_alerts = [a for a in rec.alerts if a.status in (AlertStatus.OPEN, AlertStatus.ACKNOWLEDGED)]

        health_eval = ModelHealthEngine.evaluate_health(
            lifecycle_id=lifecycle_id,
            data_quality_status=q_status,
            drift_status=d_status,
            performance_status=PerformanceDegradationStatus.NOT_DETECTED if not active_alerts else PerformanceDegradationStatus.UNKNOWN,
            operational_status=o_status,
            incident_status=inc_status,
            active_alert_count=len(active_alerts),
            open_incident_count=len(open_inc),
        )

        rec.health_status = health_eval.overall_status
        self.store.save_lifecycle_record(rec)
        return health_eval

    def evaluate_signals(self, lifecycle_id: str) -> Dict[str, Any]:
        """Computes advisory retraining and rollback signals."""
        rec = self.get_lifecycle(lifecycle_id)
        if not rec:
            raise ValueError(f"Lifecycle record {lifecycle_id} not found.")

        d_detected = any(d.drift_result == DriftDetectionResult.DETECTED for d in rec.current_drift)
        d_status = DriftDetectionResult.DETECTED if d_detected else DriftDetectionResult.NOT_DETECTED

        retrain_signal = RetrainingSignalEngine.evaluate_retraining_signal(
            lifecycle_id=lifecycle_id,
            drift_status=d_status,
            performance_status=PerformanceDegradationStatus.UNKNOWN,
            incident_count=len(rec.incidents),
        )

        rollback_signal = RollbackSignalEngine.evaluate_rollback_signal(
            lifecycle_id=lifecycle_id,
            current_model_version=rec.algorithm_version,
            previous_approved_version="0.9.0",
        )

        return {
            "retraining_signal": retrain_signal.model_dump(),
            "rollback_signal": rollback_signal.model_dump(),
        }

    def record_intervention(
        self,
        lifecycle_id: str,
        action_type: InterventionType,
        trigger: str,
        reason: str,
        actor: str = "",
        outcome: str = "RECOMMENDED",
    ) -> InterventionRecord:
        """Records a human intervention recommendation or execution log."""
        rec = self.get_lifecycle(lifecycle_id)
        if not rec:
            raise ValueError(f"Lifecycle record {lifecycle_id} not found.")

        record = InterventionEngine.recommend_intervention(
            lifecycle_id=lifecycle_id,
            action_type=action_type,
            trigger=trigger,
            reason=reason,
        )
        if actor:
            record = InterventionEngine.record_human_outcome(record, actor=actor, outcome=outcome)

        rec.interventions.append(record)
        self.store.save_lifecycle_record(rec)
        return record

    def create_snapshot(self, lifecycle_id: str) -> LifecycleMonitoringSnapshot:
        """Creates an immutable point-in-time snapshot of monitoring state."""
        rec = self.get_lifecycle(lifecycle_id)
        if not rec:
            raise ValueError(f"Lifecycle record {lifecycle_id} not found.")

        policy = self.store.get_policy(rec.monitoring_policy_id)
        baseline = self.store.get_baseline(rec.baseline_snapshot_id) if rec.baseline_snapshot_id else None
        signals = self.evaluate_signals(lifecycle_id)

        snapshot = LifecycleSnapshotEngine.create_snapshot(
            record=rec,
            baseline=baseline.model_dump() if baseline else {},
            policy=policy.model_dump() if policy else {},
            deployment_state={"deployment_id": rec.deployment_id, "status": rec.lifecycle_status.value},
            signals=signals,
        )

        self.store.save_snapshot(snapshot)
        rec.snapshot_id = snapshot.snapshot_id
        self.store.save_lifecycle_record(rec)
        return snapshot
