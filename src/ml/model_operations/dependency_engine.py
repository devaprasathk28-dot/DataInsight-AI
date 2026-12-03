"""Phase 40: Task Dependency Engine."""

from typing import List, Optional, Dict, Any
from src.ml.model_operations.operation_enums import TaskDependencyType, DependencyState
from src.ml.model_operations.operation_schemas import TaskDependencyRecord


class TaskDependencyEngine:
    """Manages task dependency DAGs with explicit evidence and failure isolation semantics."""

    @staticmethod
    def declare_dependency(
        plan_id: str,
        source_task_id: str,
        target_task_id: str,
        dependency_type: TaskDependencyType = TaskDependencyType.DEPENDS_ON,
        state: DependencyState = DependencyState.CONFIRMED,
        rationale: str = "",
        evidence_ids: Optional[List[str]] = None,
    ) -> TaskDependencyRecord:
        return TaskDependencyRecord(
            plan_id=plan_id,
            source_task_id=source_task_id,
            target_task_id=target_task_id,
            dependency_type=dependency_type,
            state=state,
            rationale=rationale,
            evidence_ids=evidence_ids or [],
        )

    @staticmethod
    def build_dependency_graph(dependencies: List[TaskDependencyRecord]) -> Dict[str, Any]:
        """Constructs adjacency list and edge definitions for operational dependencies."""
        nodes = set()
        edges = []
        for dep in dependencies:
            nodes.add(dep.source_task_id)
            nodes.add(dep.target_task_id)
            edges.append({
                "dependency_id": dep.dependency_id,
                "source": dep.source_task_id,
                "target": dep.target_task_id,
                "type": dep.dependency_type.value,
                "state": dep.state.value,
                "rationale": dep.rationale,
            })
        return {
            "nodes": list(nodes),
            "edges": edges,
            "dependency_count": len(edges),
        }
