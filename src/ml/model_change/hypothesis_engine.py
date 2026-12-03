"""Phase 32: Change Hypothesis Engine.

Evaluates working hypotheses explaining model inadequacy while strictly
preserving uncertainty (SUSPECTED vs SUPPORTED vs CONFIRMED).
"""

from typing import List, Optional
import uuid

from src.ml.model_change.change_enums import (
    ChangeHypothesisType,
    HypothesisStatus,
)
from src.ml.model_change.change_schemas import (
    ChangeHypothesis,
    ChangeEvidenceLink,
)


class ChangeHypothesisEngine:
    """Evaluates candidate hypotheses against compiled empirical evidence."""

    @staticmethod
    def evaluate_hypothesis(
        hypothesis_type: ChangeHypothesisType,
        rationale: str,
        supporting_evidence: Optional[List[ChangeEvidenceLink]] = None,
        contradicting_evidence: Optional[List[ChangeEvidenceLink]] = None,
        has_independent_causal_proof: bool = False,
        unresolved_questions: Optional[List[str]] = None,
    ) -> ChangeHypothesis:
        """Evaluates hypothesis status following the strict evidence hierarchy."""
        sup_ids = [e.evidence_id for e in (supporting_evidence or [])]
        con_ids = [e.evidence_id for e in (contradicting_evidence or [])]
        questions = unresolved_questions or []

        if len(con_ids) > 0 and len(sup_ids) > 0:
            status = HypothesisStatus.CONFLICTING
        elif len(sup_ids) == 0:
            status = HypothesisStatus.UNKNOWN
        elif has_independent_causal_proof:
            status = HypothesisStatus.CONFIRMED
        elif len(sup_ids) >= 1:
            status = HypothesisStatus.SUPPORTED
        else:
            status = HypothesisStatus.SUSPECTED

        return ChangeHypothesis(
            hypothesis_id=str(uuid.uuid4()),
            hypothesis_type=hypothesis_type,
            status=status,
            rationale=rationale,
            supporting_evidence_ids=sup_ids,
            contradicting_evidence_ids=con_ids,
            unresolved_questions=questions,
        )
