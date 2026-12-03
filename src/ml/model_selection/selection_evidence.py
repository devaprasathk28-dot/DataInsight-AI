"""
Phase 30: Selection Evidence Linker.

Maintains bidirectional traceability between model selection claims, decisions,
and underlying empirical evidence from P28/P29.
"""

from typing import Dict, Any, List, Optional
import uuid


class SelectionEvidenceLinker:
    """
    Constructs and verifies evidence links for model selections.
    """

    @staticmethod
    def build_evidence_links(
        selection_id: str,
        decision_analysis_id: str,
        experiment_ids: Optional[List[str]] = None,
        tradeoff_ids: Optional[List[str]] = None,
    ) -> List[str]:
        """
        Creates canonical evidence URI links.
        """
        links = [
            f"evidence://p29/decision-analysis/{decision_analysis_id}",
        ]
        if experiment_ids:
            for exp_id in experiment_ids:
                links.append(f"evidence://p28/experiment/{exp_id}")
        if tradeoff_ids:
            for t_id in tradeoff_ids:
                links.append(f"evidence://p29/tradeoff/{t_id}")

        return links
