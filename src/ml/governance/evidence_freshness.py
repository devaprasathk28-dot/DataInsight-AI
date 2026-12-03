"""Phase 35: Evidence Freshness Engine.

Evaluates evidence timeliness against explicit governance policy rules
and validity dates. Avoids arbitrary global hardcoded expiration thresholds.
"""

from typing import Optional
from datetime import datetime, timezone

from src.ml.governance.governance_enums import EvidenceFreshness
from src.ml.governance.governance_schemas import (
    GovernanceEvidenceRecord,
    GovernancePolicyRecord,
)


class EvidenceFreshnessEngine:
    """Evaluates evidence freshness using explicit policies and timestamps."""

    @staticmethod
    def evaluate_freshness(
        evidence: GovernanceEvidenceRecord,
        policy: Optional[GovernancePolicyRecord] = None,
        now_iso: Optional[str] = None,
    ) -> EvidenceFreshness:
        """Evaluates whether evidence is CURRENT, AGING, STALE, EXPIRED, or UNKNOWN."""
        # 1. If explicit expiration date exists on the evidence itself:
        current_time = datetime.fromisoformat(now_iso) if now_iso else datetime.now(timezone.utc)

        if evidence.expiration_at:
            try:
                exp_dt = datetime.fromisoformat(evidence.expiration_at)
                if exp_dt.tzinfo is None:
                    exp_dt = exp_dt.replace(tzinfo=timezone.utc)
                if current_time > exp_dt:
                    return EvidenceFreshness.EXPIRED
            except Exception:
                return EvidenceFreshness.UNKNOWN

        # 2. If explicit policy defines freshness_max_days:
        ref_time_str = evidence.effective_at or evidence.retrieved_at
        if policy and policy.freshness_max_days and ref_time_str:
            try:
                ref_dt = datetime.fromisoformat(ref_time_str)
                if ref_dt.tzinfo is None:
                    ref_dt = ref_dt.replace(tzinfo=timezone.utc)
                age_days = (current_time - ref_dt).total_seconds() / 86400.0

                if age_days < 0:
                    return EvidenceFreshness.CURRENT
                if age_days > policy.freshness_max_days:
                    return EvidenceFreshness.STALE
                elif age_days > (policy.freshness_max_days * 0.75):
                    return EvidenceFreshness.AGING
                else:
                    return EvidenceFreshness.CURRENT
            except Exception:
                return EvidenceFreshness.UNKNOWN

        # 3. If no policy max days and no expiration, but retrieved_at is present:
        if ref_time_str:
            return EvidenceFreshness.CURRENT

        # 4. In the absence of timestamps or policy, status is UNKNOWN (never automatically stale)
        return EvidenceFreshness.UNKNOWN
