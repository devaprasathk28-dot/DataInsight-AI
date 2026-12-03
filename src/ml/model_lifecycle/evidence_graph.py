"""Evidence Graph Engine.

Builds and traverses the post-deployment monitoring evidence chain:
Deployment -> Model Version -> Monitoring Window -> Observation -> Statistic -> Detection -> Alert -> Incident -> Hypothesis -> Intervention Signal.
"""

from typing import Any, Dict, List, Optional


class LifecycleEvidenceGraph:
    """Constructs and queries the monitoring evidence graph."""

    @staticmethod
    def build_evidence_chain(
        deployment_id: str,
        model_version: str,
        window_id: str,
        drift_results: List[Dict[str, Any]],
        quality_results: List[Dict[str, Any]],
        operational_results: List[Dict[str, Any]],
        alert_ids: List[str],
        incident_ids: List[str],
        signal_ids: List[str],
    ) -> List[Dict[str, Any]]:
        """Constructs an auditable list of linked evidence records."""
        nodes: List[Dict[str, Any]] = [
            {"node_type": "DEPLOYMENT", "node_id": deployment_id},
            {"node_type": "MODEL_VERSION", "node_id": model_version},
            {"node_type": "MONITORING_WINDOW", "node_id": window_id},
        ]

        for d in drift_results:
            nodes.append({
                "node_type": "DRIFT_DETECTION",
                "target": d.get("feature_name"),
                "status": d.get("drift_result"),
                "statistic": d.get("statistic"),
            })

        for q in quality_results:
            nodes.append({
                "node_type": "QUALITY_CHECK",
                "dimension": q.get("dimension"),
                "status": q.get("status"),
            })

        for o in operational_results:
            nodes.append({
                "node_type": "OPERATIONAL_TELEMETRY",
                "dimension": o.get("dimension"),
                "status": o.get("status"),
            })

        for a_id in alert_ids:
            nodes.append({"node_type": "ALERT", "node_id": a_id})

        for inc_id in incident_ids:
            nodes.append({"node_type": "INCIDENT", "node_id": inc_id})

        for sig_id in signal_ids:
            nodes.append({"node_type": "INTERVENTION_SIGNAL", "node_id": sig_id})

        return nodes
