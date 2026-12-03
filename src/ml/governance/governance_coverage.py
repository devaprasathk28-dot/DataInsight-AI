"""Phase 35: Governance Coverage Engine.

Calculates independent, discrete multidimensional governance coverage indicators.
Strict Architectural Boundary:
  No single composite percentage or score is computed.
  No hidden compliance or risk weights are applied.
"""

from typing import Dict, List, Optional, Any
from datetime import datetime, timezone

from src.ml.governance.governance_enums import (
    RequirementCategory,
    ControlImplementationStatus,
    AssessmentStatus,
)
from src.ml.governance.governance_schemas import (
    GovernanceRequirementRecord,
    GovernanceControlRecord,
    GovernanceAssessmentRecord,
    GovernanceEvidenceRecord,
    GovernanceCoverageRecord,
)


class GovernanceCoverageEngine:
    """Calculates independent multidimensional governance indicators."""

    @staticmethod
    def calculate_coverage(
        subject_id: str,
        requirements: List[GovernanceRequirementRecord],
        controls: List[GovernanceControlRecord],
        assessments: List[GovernanceAssessmentRecord],
        evidence_records: List[GovernanceEvidenceRecord],
    ) -> GovernanceCoverageRecord:
        """Evaluates independent governance dimensions without single-score collapse."""
        if not subject_id:
            raise ValueError("subject_id must be provided.")

        def _count_categories(category: RequirementCategory) -> Dict[str, int]:
            matched_reqs = [r for r in requirements if r.category == category]
            req_ids = {r.requirement_id for r in matched_reqs}
            matched_asmts = [a for a in assessments if a.requirement_id in req_ids]
            satisfied = sum(1 for a in matched_asmts if a.status == AssessmentStatus.SATISFIED)
            partial = sum(1 for a in matched_asmts if a.status == AssessmentStatus.PARTIALLY_SATISFIED)
            unknown = sum(1 for a in matched_asmts if a.status in (AssessmentStatus.UNKNOWN, AssessmentStatus.INSUFFICIENT_EVIDENCE))

            return {
                "total_requirements": len(matched_reqs),
                "satisfied": satisfied,
                "partial": partial,
                "unknown": unknown,
            }

        # Independent coverage dimensions:
        req_cov = {
            "total": len(requirements),
            "mandatory": sum(1 for r in requirements if r.mandatory),
            "with_owner": sum(1 for r in requirements if r.owner),
        }

        ctrl_cov = {
            "total": len(controls),
            "implemented": sum(1 for c in controls if c.implementation_status == ControlImplementationStatus.IMPLEMENTED),
            "partially_implemented": sum(1 for c in controls if c.implementation_status == ControlImplementationStatus.PARTIALLY_IMPLEMENTED),
            "not_implemented": sum(1 for c in controls if c.implementation_status == ControlImplementationStatus.NOT_IMPLEMENTED),
            "unknown": sum(1 for c in controls if c.implementation_status == ControlImplementationStatus.UNKNOWN),
        }

        evi_cov = {
            "total": len(evidence_records),
            "direct": sum(1 for e in evidence_records if e.strength.value == "DIRECT"),
            "corroborated": sum(1 for e in evidence_records if e.strength.value == "CORROBORATED"),
            "indirect": sum(1 for e in evidence_records if e.strength.value == "INDIRECT"),
            "unknown": sum(1 for e in evidence_records if e.strength.value == "UNKNOWN"),
        }

        return GovernanceCoverageRecord(
            subject_id=subject_id,
            requirement_coverage=req_cov,
            control_coverage=ctrl_cov,
            evidence_coverage=evi_cov,
            ownership_coverage=_count_categories(RequirementCategory.OWNERSHIP),
            documentation_coverage=_count_categories(RequirementCategory.DOCUMENTATION),
            approval_coverage=_count_categories(RequirementCategory.MODEL_GOVERNANCE),
            validation_coverage=_count_categories(RequirementCategory.VALIDATION),
            monitoring_coverage=_count_categories(RequirementCategory.MONITORING),
            incident_coverage=_count_categories(RequirementCategory.INCIDENT_MANAGEMENT),
            change_coverage=_count_categories(RequirementCategory.CHANGE_MANAGEMENT),
            security_coverage=_count_categories(RequirementCategory.SECURITY),
            privacy_coverage=_count_categories(RequirementCategory.PRIVACY),
            auditability_coverage=_count_categories(RequirementCategory.AUDITABILITY),
            human_oversight_coverage=_count_categories(RequirementCategory.HUMAN_OVERSIGHT),
            evaluated_at=datetime.now(timezone.utc).isoformat(),
        )
