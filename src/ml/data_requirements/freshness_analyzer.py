"""
Phase 20: Data Freshness Analyzer.
Extracts temporal recency and update frequency expectations without assuming real-time requirements.
"""

from typing import Any
from src.ml.data_requirements.requirement_schema import (
    DataFreshnessRequirement, Requiredness, RequirementEvidence
)


class FreshnessAnalyzer:
    """Analyzes data freshness expectations based on ProblemSpecification deployment context."""

    @classmethod
    def analyze_freshness(cls, spec_obj: Any) -> DataFreshnessRequirement:
        deploy_ctx = (getattr(spec_obj, "deployment_context", "BATCH") or "BATCH").upper()
        p19_temp = getattr(spec_obj, "temporal_requirements", None)
        sampling_freq = getattr(p19_temp, "sampling_frequency", None) if p19_temp else None

        if deploy_ctx == "REAL_TIME":
            return DataFreshnessRequirement(
                freshness_required=Requiredness.REQUIRED.value,
                maximum_age="< 1 hour",
                update_frequency="STREAMING_OR_HOURLY",
                snapshot_vs_stream="STREAMING",
                recency_requirement="REAL_TIME_STREAM",
                evidence=[
                    RequirementEvidence(
                        source="problem_specification",
                        field="deployment_context",
                        span=deploy_ctx,
                        reasoning="Real-time deployment context requires streaming or high-frequency data freshness"
                    )
                ]
            )

        if sampling_freq:
            return DataFreshnessRequirement(
                freshness_required=Requiredness.REQUIRED.value,
                maximum_age=f"Within {sampling_freq}",
                update_frequency=sampling_freq,
                snapshot_vs_stream="PERIODIC_BATCH",
                recency_requirement=f"Aligned with {sampling_freq} sampling frequency",
                evidence=[
                    RequirementEvidence(
                        source="problem_specification",
                        field="temporal_requirements.sampling_frequency",
                        span=sampling_freq,
                        reasoning=f"Freshness aligned with sampling frequency {sampling_freq}"
                    )
                ]
            )

        # Default static historical snapshot
        return DataFreshnessRequirement(
            freshness_required=Requiredness.USEFUL.value,
            maximum_age="< 12 months",
            update_frequency="PERIODIC_BATCH_OR_STATIC",
            snapshot_vs_stream="STATIC_SNAPSHOT",
            recency_requirement="REPRESENTATIVE_HISTORICAL_REGIME",
            evidence=[
                RequirementEvidence(
                    source="problem_specification",
                    field="deployment_context",
                    span=deploy_ctx,
                    reasoning=f"Standard batch deployment permits static historical snapshot ({deploy_ctx})"
                )
            ]
        )
