"""Phase 33: Post-Change Monitoring Contract Engine.

Assembles the declarative handoff contract for Phase 31 post-deployment monitoring.
"""

from typing import Dict, List, Optional
import uuid

from src.ml.model_validation.validation_schemas import PostChangeMonitoringContract


class PostChangeMonitoringContractEngine:
    """Constructs declarative post-change monitoring specifications for P31."""

    @staticmethod
    def create_monitoring_contract(
        validation_id: str,
        target_model_version: str,
        metrics_to_monitor: Optional[List[str]] = None,
        established_baseline_values: Optional[Dict[str, float]] = None,
        monitoring_window: str = "30d",
        alert_conditions: Optional[List[str]] = None,
        known_unknowns: Optional[List[str]] = None,
        regression_watchlist: Optional[List[str]] = None,
    ) -> PostChangeMonitoringContract:
        """Constructs an explicit monitoring contract."""
        metrics = metrics_to_monitor or ["macro_f1", "brier_score", "latency_p95_ms"]
        baselines = established_baseline_values or {"macro_f1": 0.88, "latency_p95_ms": 120.0}
        alerts = alert_conditions or [
            "Trigger advisory when Macro F1 drops > 0.03 from validated baseline",
            "Trigger critical incident if P95 latency exceeds 150ms for 3 consecutive windows",
            "Trigger drift alert if feature PSI > 0.25",
        ]
        unknowns = known_unknowns or ["Long-tail niche domain slice distribution"]
        watchlist = regression_watchlist or ["secondary_brier_score", "p99_latency_spike"]

        return PostChangeMonitoringContract(
            contract_id=str(uuid.uuid4()),
            validation_id=validation_id,
            target_model_version=target_model_version,
            metrics_to_monitor=metrics,
            established_baseline_values=baselines,
            monitoring_window=monitoring_window,
            alert_conditions=alerts,
            known_unknowns=unknowns,
            regression_watchlist=watchlist,
        )
