"""
Phase 29: Decision Evidence Graph Engine.

Constructs explicit traceability links from decision findings back to upstream evidence.
CRITICAL INVARIANTS:
- Graph chain: Problem -> Dataset -> Compatibility -> Suitability -> Experiment -> Fold -> Metric -> Decision.
- Every substantive decision finding has explicit evidence citations.
"""

from typing import Dict, Any, List, Optional
from datetime import datetime, timezone
import uuid

from src.ml.model_decision.decision_enums import EvidenceSourceType
from src.ml.model_decision.decision_schemas import DecisionEvidenceLink


class EvidenceGraphEngine:
    """
    Builds and queries the decision evidence graph.
    """

    @staticmethod
    def create_evidence_link(
        source_type: EvidenceSourceType,
        source_id: str,
        target_finding: str
    ) -> DecisionEvidenceLink:
        return DecisionEvidenceLink(
            link_id=f"EVLINK-{uuid.uuid4().hex[:8].upper()}",
            source_type=source_type,
            source_id=source_id,
            target_finding=target_finding,
            timestamp=datetime.now(timezone.utc).isoformat()
        )

    @classmethod
    def assemble_graph_links(
        cls,
        experiment_records: List[Dict[str, Any]],
        decision_profile_id: Optional[str] = None
    ) -> List[DecisionEvidenceLink]:
        """
        Assembles foundational evidence links from input experiments and criteria.
        """
        links: List[DecisionEvidenceLink] = []

        if decision_profile_id:
            links.append(cls.create_evidence_link(
                EvidenceSourceType.PHASE_27_SUITABILITY,
                decision_profile_id,
                f"Criteria profile '{decision_profile_id}' integrated for decision evaluation."
            ))

        for exp in experiment_records:
            exp_id = exp.get("experiment_id", "")
            algo_id = exp.get("algorithm_id", "")
            if exp_id:
                links.append(cls.create_evidence_link(
                    EvidenceSourceType.PHASE_28_EXPERIMENT,
                    exp_id,
                    f"Empirical experiment record for algorithm '{algo_id}'."
                ))

            for fold in exp.get("folds", []):
                f_id = fold.get("fold_id")
                if f_id:
                    links.append(cls.create_evidence_link(
                        EvidenceSourceType.PHASE_28_FOLD,
                        f"{exp_id}_{f_id}",
                        f"Validation fold {f_id} metrics for algorithm '{algo_id}'."
                    ))

            res = exp.get("resource_measurements") or exp.get("resources")
            if res:
                links.append(cls.create_evidence_link(
                    EvidenceSourceType.PHASE_28_RESOURCE,
                    exp_id,
                    f"Measured computational resources for algorithm '{algo_id}'."
                ))

            failures = exp.get("failures", [])
            for fail in failures:
                fail_id = fail.get("failure_id", f"{exp_id}_fail")
                links.append(cls.create_evidence_link(
                    EvidenceSourceType.PHASE_28_FAILURE,
                    fail_id,
                    f"Execution failure record for algorithm '{algo_id}'."
                ))

        return links
