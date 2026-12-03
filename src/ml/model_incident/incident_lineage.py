"""
Phase 37: Incident Lineage Engine.

Maintains multi-phase lineage across P31 (Lifecycle/Monitoring), P33 (Release/Change),
P34 (Fleet), P35 (Governance), P36 (Risk), and P37 (Incident & Harm).
"""

from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field
from src.ml.model_incident.incident_schemas import IncidentRecord, utc_now_iso


class LineageNode(BaseModel):
    """Represents an integrated node in the multi-phase incident lineage graph."""
    node_id: str
    node_type: str = "INCIDENT"
    upstream_ids: List[str] = Field(default_factory=list)
    downstream_ids: List[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class IncidentLineageEngine:
    """Computes, inspects, and validates end-to-end incident intelligence lineage."""

    def __init__(self):
        self._nodes: Dict[str, LineageNode] = {}

    def register_node(
        self,
        node_id: str,
        node_type: str = "INCIDENT",
        upstream_ids: Optional[List[str]] = None,
        downstream_ids: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> LineageNode:
        """Registers a node into the active lineage graph."""
        node = LineageNode(
            node_id=node_id,
            node_type=node_type,
            upstream_ids=upstream_ids or [],
            downstream_ids=downstream_ids or [],
            metadata=metadata or {},
        )
        self._nodes[node_id] = node
        return node

    def get_node(self, node_id: str) -> Optional[LineageNode]:
        return self._nodes.get(node_id)

    @staticmethod
    def build_lineage_graph(incident: IncidentRecord) -> Dict[str, Any]:
        """Constructs an explicit graph mapping incident to upstream and downstream entities."""
        prov = incident.provenance
        return {
            "incident_id": incident.incident_id,
            "model_id": incident.model_id,
            "fleet_id": incident.fleet_id,
            "incident_type": incident.incident_type.value if hasattr(incident.incident_type, "value") else str(incident.incident_type),
            "upstream_links": {
                "lifecycle_observations": prov.upstream_lifecycle_ids if prov else [],
                "change_releases": prov.upstream_change_ids if prov else [],
                "fleet_nodes": prov.upstream_fleet_ids if prov else [],
                "governance_records": prov.upstream_governance_ids if prov else [],
                "risk_scenarios": prov.upstream_risk_ids if prov else incident.risk_ids,
            },
            "internal_links": {
                "signals": incident.signal_ids,
                "evidence": incident.evidence_ids,
                "safety_events": incident.safety_event_ids,
                "impacts": incident.impact_ids,
                "affected_parties": incident.affected_party_ids,
                "investigation_id": incident.investigation_id,
            },
            "snapshot_id": incident.snapshot_id,
        }

    @staticmethod
    def verify_lineage_integrity(incident: IncidentRecord) -> bool:
        """Verifies that the incident record has valid provenance structure and identifiers."""
        if not incident.incident_id or not incident.model_id:
            return False
        if incident.provenance is None:
            return False
        return bool(incident.provenance.provenance_id and incident.provenance.content_hash)
