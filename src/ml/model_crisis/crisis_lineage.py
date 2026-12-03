"""Phase 39: Crisis Decision Lineage Engine."""

from typing import Dict, List, Any


class CrisisLineageEngine:
    """Constructs auditable DAG lineages from signals to options, decisions, and execution."""

    @staticmethod
    def build_lineage_graph(
        crisis_id: str,
        signals: List[str],
        assessments: List[str],
        options: List[str],
        decisions: List[str],
        executions: List[str],
        reviews: List[str],
    ) -> Dict[str, Any]:
        """Builds an auditable DAG graph of crisis decision progression."""
        nodes = []
        edges = []

        # Root crisis node
        nodes.append({"id": crisis_id, "type": "CRISIS", "label": f"Crisis: {crisis_id}"})

        # Signal nodes & edges
        for s in signals:
            nodes.append({"id": s, "type": "SIGNAL", "label": f"Signal: {s}"})
            edges.append({"source": s, "target": crisis_id, "relation": "TRIGGERED_OR_REPORTED"})

        # Assessment nodes
        for a in assessments:
            nodes.append({"id": a, "type": "ASSESSMENT", "label": f"Assessment: {a}"})
            edges.append({"source": crisis_id, "target": a, "relation": "ASSESSED_BY"})

        # Option nodes
        for o in options:
            nodes.append({"id": o, "type": "OPTION", "label": f"Option: {o}"})
            for a in assessments:
                edges.append({"source": a, "target": o, "relation": "GENERATED_OPTION"})

        # Decision nodes
        for d in decisions:
            nodes.append({"id": d, "type": "DECISION", "label": f"Decision: {d}"})
            for o in options:
                edges.append({"source": o, "target": d, "relation": "CONSIDERED_OPTION"})

        # Execution nodes
        for e in executions:
            nodes.append({"id": e, "type": "EXECUTION", "label": f"Execution: {e}"})
            for d in decisions:
                edges.append({"source": d, "target": e, "relation": "EXECUTED_DECISION"})

        # Review nodes
        for r in reviews:
            nodes.append({"id": r, "type": "REVIEW", "label": f"Review: {r}"})
            edges.append({"source": crisis_id, "target": r, "relation": "GOVERNANCE_REVIEWED"})

        return {
            "crisis_id": crisis_id,
            "node_count": len(nodes),
            "edge_count": len(edges),
            "nodes": nodes,
            "edges": edges,
        }
