"""Phase 39: Crisis Assessment Engine - Evidence-First Assessment."""

import uuid
from typing import Dict, List, Optional
from src.ml.model_crisis.crisis_enums import CrisisAssessmentStatus, CrisisPostureState
from src.ml.model_crisis.crisis_schemas import CrisisAssessmentRecord
from src.ml.model_crisis.crisis_posture_engine import CrisisPostureEngine


class CrisisAssessmentEngine:
    """Orchestrates evidence-backed crisis assessment without automated severity scores."""

    @staticmethod
    def create_assessment(
        crisis_id: str,
        assessor: str,
        rationale: str,
        status: CrisisAssessmentStatus = CrisisAssessmentStatus.UNDER_ASSESSMENT if hasattr(CrisisAssessmentStatus, "UNDER_ASSESSMENT") else CrisisAssessmentStatus.INCONCLUSIVE,
        supporting_evidence: Optional[List[str]] = None,
        contradictory_evidence: Optional[List[str]] = None,
        unknowns: Optional[List[str]] = None,
        alternative_explanations: Optional[List[str]] = None,
        limitations: Optional[List[str]] = None,
        posture_dimensions: Optional[Dict[str, CrisisPostureState]] = None,
    ) -> CrisisAssessmentRecord:
        """Constructs an immutable assessment evaluation."""
        assessment_id = f"asm-cr-{uuid.uuid4().hex[:8]}"
        computed_posture = CrisisPostureEngine.evaluate_posture(
            custom_dimensions=posture_dimensions,
            has_incidents=bool(supporting_evidence),
            has_impacts=bool(supporting_evidence),
            has_recovery_evidence=bool(supporting_evidence),
            has_governance_constraints=True,
        )

        return CrisisAssessmentRecord(
            assessment_id=assessment_id,
            crisis_id=crisis_id,
            assessment_status=status,
            supporting_evidence_ids=supporting_evidence or [],
            contradictory_evidence_ids=contradictory_evidence or [],
            unknown_factors=unknowns or [],
            alternative_explanations=alternative_explanations or [],
            limitations=limitations or [],
            posture_dimensions=computed_posture,
            assessor=assessor,
            rationale=rationale,
        )
