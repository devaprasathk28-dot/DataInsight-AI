"""Phase 33: Causality Attribution Engine.

Preserves the strict causal hierarchy:
OBSERVED_CHANGE -> SUPPORTED -> CONFIRMED -> CONFLICTING.
Never assumes post-change improvement implies causal proof without controlled validation.
"""

from src.ml.model_validation.validation_enums import CausalityStatus


class ValidationCausalityEngine:
    """Enforces rigorous non-speculative causal claims."""

    @staticmethod
    def evaluate_causality(
        observed_delta: float,
        has_corroborating_evidence: bool = False,
        has_independent_controlled_experiment: bool = False,
        has_conflicting_telemetry: bool = False,
    ) -> CausalityStatus:
        """Determines causal status according to strict hierarchy."""
        if has_conflicting_telemetry:
            return CausalityStatus.CONFLICTING

        if observed_delta == 0.0:
            return CausalityStatus.NOT_ASSESSED

        if not has_corroborating_evidence and not has_independent_controlled_experiment:
            return CausalityStatus.OBSERVED_CHANGE

        if has_independent_controlled_experiment:
            return CausalityStatus.CONFIRMED

        if has_corroborating_evidence:
            return CausalityStatus.SUPPORTED

        return CausalityStatus.UNKNOWN
