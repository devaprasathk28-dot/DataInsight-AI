"""
Phase 36: Risk Evidence Engine.

Collects, normalizes, and manages empirical evidence records supporting risk assessments.
CRITICAL INVARIANTS:
- Missing evidence remains UNKNOWN / INSUFFICIENT_EVIDENCE (never assumed SAFE or LOW_RISK).
- Epistemic strength is verified and explicit.
"""

import uuid
from typing import Dict, Any, List, Optional
from datetime import datetime, timezone

from src.ml.model_risk.risk_enums import RiskEvidenceStrength
from src.ml.model_risk.risk_schemas import RiskEvidenceRecord


class RiskEvidenceEngine:
    """
    Manages empirical and observational risk evidence.
    """

    @classmethod
    def create_evidence(
        cls,
        risk_id: str,
        source: str,
        source_type: str,
        dimension: str,
        observed_content: Dict[str, Any],
        strength: RiskEvidenceStrength = RiskEvidenceStrength.UNKNOWN,
        verified: bool = False,
        notes: Optional[str] = None
    ) -> RiskEvidenceRecord:
        """
        Creates a validated RiskEvidenceRecord.
        """
        evidence_id = f"EVI-RSK-{uuid.uuid4().hex[:8].upper()}"
        return RiskEvidenceRecord(
            evidence_id=evidence_id,
            risk_id=risk_id,
            source=source,
            source_type=source_type,
            dimension=dimension,
            observed_content=observed_content,
            strength=strength,
            collected_at=datetime.now(timezone.utc).isoformat(),
            verified=verified,
            notes=notes
        )

    @classmethod
    def filter_evidence_by_dimension(
        cls,
        evidence_list: List[RiskEvidenceRecord],
        dimension: str
    ) -> List[RiskEvidenceRecord]:
        """
        Filters evidence records matching a given dimension name.
        """
        return [e for e in evidence_list if e.dimension.lower() == dimension.lower()]

    @classmethod
    def compute_aggregate_evidence_strength(
        cls,
        evidence_list: List[RiskEvidenceRecord]
    ) -> RiskEvidenceStrength:
        """
        Synthesizes the aggregate epistemic strength of available evidence.
        If no evidence exists, returns UNKNOWN.
        """
        if not evidence_list:
            return RiskEvidenceStrength.UNKNOWN

        strengths = {e.strength for e in evidence_list}
        if RiskEvidenceStrength.CONFLICTING in strengths:
            return RiskEvidenceStrength.CONFLICTING
        if RiskEvidenceStrength.DIRECT_OBSERVATION in strengths:
            return RiskEvidenceStrength.DIRECT_OBSERVATION
        if RiskEvidenceStrength.EMPIRICAL_BENCHMARK in strengths:
            return RiskEvidenceStrength.EMPIRICAL_BENCHMARK
        if RiskEvidenceStrength.STATISTICAL_TEST in strengths:
            return RiskEvidenceStrength.STATISTICAL_TEST
        if RiskEvidenceStrength.AUDIT_LOG in strengths:
            return RiskEvidenceStrength.AUDIT_LOG
        if RiskEvidenceStrength.EXPERT_OPINION in strengths:
            return RiskEvidenceStrength.EXPERT_OPINION
        if RiskEvidenceStrength.ANECDOTAL in strengths:
            return RiskEvidenceStrength.ANECDOTAL

        return RiskEvidenceStrength.UNKNOWN
