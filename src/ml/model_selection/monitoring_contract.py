"""
Phase 30: Monitoring Contract Engine.

Defines and verifies monitoring contracts (data drift, prediction drift, latency, alerts).
"""

from typing import Dict, Any, Optional
import uuid

from src.ml.model_selection.selection_enums import (
    ReadinessEvaluation,
    ReadinessDimension,
)
from src.ml.model_selection.selection_schemas import (
    MonitoringContract,
    DeploymentReadinessCheck,
)


class MonitoringContractEngine:
    """
    Constructs and evaluates monitoring contracts.
    """

    @staticmethod
    def create_contract(
        performance_monitoring: bool = True,
        data_drift: bool = True,
        feature_drift: bool = True,
        prediction_drift: bool = True,
        error_rate: bool = True,
        latency_monitoring: bool = True,
        alert_thresholds: Optional[Dict[str, float]] = None,
        monitoring_frequency: str = "HOURLY",
    ) -> MonitoringContract:
        """
        Constructs an explicit MonitoringContract.
        """
        thresholds = alert_thresholds or {
            "drift_p_value_threshold": 0.05,
            "max_latency_ms": 100.0,
            "max_error_rate": 0.05,
        }
        return MonitoringContract(
            contract_id=str(uuid.uuid4()),
            performance_monitoring=performance_monitoring,
            data_drift=data_drift,
            feature_drift=feature_drift,
            prediction_drift=prediction_drift,
            error_rate=error_rate,
            latency_monitoring=latency_monitoring,
            resource_monitoring=True,
            alert_thresholds=thresholds,
            alert_destination="system_monitoring",
            monitoring_frequency=monitoring_frequency,
            status=ReadinessEvaluation.PASS,
        )

    @staticmethod
    def evaluate_monitoring(contract: Optional[MonitoringContract]) -> DeploymentReadinessCheck:
        """
        Evaluates monitoring readiness.
        """
        if not contract:
            return DeploymentReadinessCheck(
                dimension=ReadinessDimension.MONITORING,
                evaluation=ReadinessEvaluation.UNKNOWN,
                details="No monitoring contract specified.",
                blockers=["MISSING_MONITORING: Production drift & latency monitoring is UNKNOWN."],
            )

        return DeploymentReadinessCheck(
            dimension=ReadinessDimension.MONITORING,
            evaluation=ReadinessEvaluation.PASS,
            details=f"Monitoring contract active: frequency={contract.monitoring_frequency}, {len(contract.alert_thresholds)} alert rules",
            blockers=[],
        )
