"""Lifecycle Monitoring Snapshot Engine.

Generates immutable, reproducible point-in-time snapshots of model lifecycle,
monitoring telemetry, drift findings, alerts, incidents, and signals.
"""

import hashlib
import json
from typing import Any, Dict
from src.ml.model_lifecycle.lifecycle_schemas import (
    ModelLifecycleRecord,
    LifecycleMonitoringSnapshot,
    MonitoringBaseline,
    MonitoringPolicy,
)


class LifecycleSnapshotEngine:
    """Creates and verifies immutable point-in-time monitoring snapshots."""

    @staticmethod
    def create_snapshot(
        record: ModelLifecycleRecord,
        baseline: Dict[str, Any],
        policy: Dict[str, Any],
        deployment_state: Dict[str, Any],
        signals: Dict[str, Any],
    ) -> LifecycleMonitoringSnapshot:
        """Constructs an immutable snapshot with cryptographic content hash."""
        drift_data = [d.model_dump() for d in record.current_drift]
        quality_data = [q.model_dump() for q in record.current_data_quality]
        operational_data = [o.model_dump() for o in record.current_operational_health]
        alerts_data = [a.model_dump() for a in record.alerts]
        incidents_data = [i.model_dump() for i in record.incidents]

        content_block = {
            "lifecycle_id": record.lifecycle_id,
            "selection_id": record.selection_id,
            "approval_id": record.approval_id,
            "model_version": record.algorithm_version,
            "deployment_state": deployment_state,
            "baseline": baseline,
            "policy": policy,
            "drift_results": drift_data,
            "quality_results": quality_data,
            "operational_results": operational_data,
            "alerts": alerts_data,
            "incidents": incidents_data,
            "signals": signals,
        }

        canonical_json = json.dumps(content_block, sort_keys=True)
        content_hash = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()

        return LifecycleMonitoringSnapshot(
            lifecycle_id=record.lifecycle_id,
            selection_id=record.selection_id,
            approval_id=record.approval_id,
            model_version=record.algorithm_version,
            deployment_state=deployment_state,
            baseline=baseline,
            monitoring_policy=policy,
            current_observations=content_block,
            drift_results=drift_data,
            data_quality_results=quality_data,
            prediction_results=[],
            performance_results=[],
            operational_results=operational_data,
            health_state={"health_status": record.health_status.value},
            alerts=alerts_data,
            incidents=incidents_data,
            signals=signals,
            snapshot_hash=content_hash,
        )

    @staticmethod
    def verify_snapshot_integrity(snapshot: LifecycleMonitoringSnapshot) -> bool:
        """Verifies that the snapshot content matches its cryptographic SHA-256 hash."""
        content_block = {
            "lifecycle_id": snapshot.lifecycle_id,
            "selection_id": snapshot.selection_id,
            "approval_id": snapshot.approval_id,
            "model_version": snapshot.model_version,
            "deployment_state": snapshot.deployment_state,
            "baseline": snapshot.baseline,
            "policy": snapshot.monitoring_policy,
            "drift_results": snapshot.drift_results,
            "quality_results": snapshot.data_quality_results,
            "operational_results": snapshot.operational_results,
            "alerts": snapshot.alerts,
            "incidents": snapshot.incidents,
            "signals": snapshot.signals,
        }
        canonical_json = json.dumps(content_block, sort_keys=True)
        computed_hash = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
        return computed_hash == snapshot.snapshot_hash
