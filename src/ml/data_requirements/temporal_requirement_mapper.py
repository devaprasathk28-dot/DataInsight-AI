"""
Phase 20: Temporal Requirement Mapper.
Carries forward Phase 19 temporal semantics with strict decoupling from data modality.
A temporal horizon (e.g. 'within 30 days') or historical window does NOT convert modality to TIME_SERIES.
"""

from typing import Any
from src.ml.data_requirements.requirement_schema import (
    TemporalRequirementSpec, RequirementEvidence
)


class TemporalRequirementMapper:
    """Maps ProblemSpecification temporal attributes into dataset requirement temporal specifications."""

    @classmethod
    def map_temporal_requirements(cls, spec_obj: Any) -> TemporalRequirementSpec:
        p19_temp = getattr(spec_obj, "temporal_requirements", None)
        horizon = getattr(spec_obj, "expected_prediction_horizon", None)

        if not p19_temp:
            return TemporalRequirementSpec(
                has_temporal_component=bool(horizon),
                prediction_horizon=horizon,
                confidence=0.5,
                evidence=[
                    RequirementEvidence(
                        source="problem_specification",
                        field="expected_prediction_horizon",
                        span=horizon or "",
                        reasoning="Inferred from expected prediction horizon"
                    )
                ]
            )

        has_temporal = getattr(p19_temp, "has_temporal_component", False) or bool(horizon)
        temporal_type = getattr(p19_temp, "temporal_type", "STATIC")
        hist_window = getattr(p19_temp, "historical_window", None)
        forecast_horizon = getattr(p19_temp, "forecast_horizon", None) or horizon
        sampling_freq = getattr(p19_temp, "sampling_frequency", None)
        timestamp_req = getattr(p19_temp, "timestamp_requirement", False)
        time_order_req = getattr(p19_temp, "time_order_required", False)

        evidence = [
            RequirementEvidence(
                source="problem_specification",
                field="temporal_requirements.has_temporal_component",
                span=str(has_temporal),
                reasoning=f"Temporal component presence: {has_temporal} (Temporal Type: {temporal_type})"
            )
        ]
        if forecast_horizon:
            evidence.append(
                RequirementEvidence(
                    source="problem_specification",
                    field="temporal_requirements.forecast_horizon",
                    span=str(forecast_horizon),
                    reasoning=f"Forecast/prediction horizon constraint: {forecast_horizon}"
                )
            )

        return TemporalRequirementSpec(
            has_temporal_component=has_temporal,
            temporal_type=temporal_type,
            historical_window=hist_window,
            prediction_horizon=forecast_horizon,
            sampling_frequency=sampling_freq,
            timestamp_requirement=timestamp_req,
            time_order_required=time_order_req,
            temporal_granularity=sampling_freq or "OBSERVATION_TIMESTAMP",
            temporal_coverage="SUFFICIENT_FOR_HORIZON_AND_LOOKBACK" if has_temporal else "NOT_APPLICABLE",
            future_information_constraint="STRICT_NO_DATA_LEAKAGE (Features strictly prior to prediction cutoff)",
            confidence=0.9 if has_temporal else 0.8,
            evidence=evidence
        )
