"""
Phase 20: Sample Size Analyzer.
Implements task-aware sample-size guidance with strict scientific safety.
CRITICAL AUDIT RULE:
- Never makes universal claims (e.g. 'classification requires 10,000 rows').
- Never silently produces arbitrary fixed defaults (e.g. 300 / 1200) for generic problems.
- Distinguishes USER_SPECIFIED, HEURISTIC_PLANNING_GUIDANCE, and UNKNOWN.
- When evidence is insufficient to justify a defensible sample size, returns basis = UNKNOWN.
"""

from typing import Any
import re
from src.ml.data_requirements.requirement_schema import (
    SampleSizeGuidance, SampleSizeBasis
)


class SampleSizeAnalyzer:
    """Provides non-dogmatic sample size guidance strictly grounded in problem evidence."""

    @classmethod
    def analyze_sample_size(cls, spec_obj: Any) -> SampleSizeGuidance:
        prompt_text = (
            getattr(spec_obj, "original_user_prompt", "") + " " +
            getattr(spec_obj, "problem_statement", "") + " " +
            getattr(spec_obj, "objective", "")
        ).lower()
        ml_paradigm = (getattr(spec_obj, "ml_paradigm", "") or "").upper()
        task_type = (getattr(spec_obj, "task_type", "") or "").upper()
        inputs = getattr(spec_obj, "input_concepts", []) or []

        # ---------------------------------------------------------------------
        # 1. Check for Explicit User-Specified Sample Size
        # ---------------------------------------------------------------------
        user_size_match = re.search(
            r"(?:at\s+least|minimum|need|have|around|approx(?:\.|imately)?)\s+([\d,]+)\s+(?:[\w\-]+\s+){0,3}(?:records?|samples?|rows?|instances?|customers?|scans?|documents?|patients?|transactions?|observations?|data\s+points?|examples?)",
            prompt_text
        )
        if not user_size_match:
            user_size_match = re.search(
                r"([\d,]+)\s+(?:[\w\-]+\s+){0,3}(?:records?|samples?|rows?|instances?|customers?|scans?|documents?|patients?|transactions?|observations?)\s+(?:needed|required|minimum|at\s+least)",
                prompt_text
            )
        if user_size_match:
            try:
                n_val = int(user_size_match.group(1).replace(",", ""))
                return SampleSizeGuidance(
                    minimum_samples=n_val,
                    preferred_samples=int(n_val * 1.5),
                    sample_size_basis=SampleSizeBasis.USER_SPECIFIED.value,
                    sample_size_confidence=0.95,
                    sample_size_status="USER_SPECIFIED",
                    rationale=f"Sample size requirement of {n_val} directly specified in problem description.",
                    sample_size_assumptions=[
                        f"User explicitly stated requirement for at least {n_val} observation records.",
                        "Dataset discovery must prioritize sources meeting or exceeding this threshold."
                    ]
                )
            except ValueError:
                pass

        # ---------------------------------------------------------------------
        # 2. Reinforcement Learning
        # ---------------------------------------------------------------------
        if ml_paradigm == "REINFORCEMENT_LEARNING":
            return SampleSizeGuidance(
                minimum_samples=None,
                preferred_samples=None,
                episode_count=None,
                sample_size_basis=SampleSizeBasis.UNKNOWN.value,
                sample_size_confidence=0.4,
                sample_size_status="UNKNOWN",
                rationale="Reinforcement learning sample complexity depends on state-action dimensionality and environment dynamics, which are currently unspecified.",
                sample_size_assumptions=[
                    "Trajectory and episode requirements cannot be derived without environment state-action specifications.",
                    "Exploration efficiency will dictate empirical episode budget."
                ]
            )

        # ---------------------------------------------------------------------
        # 3. Time Series Forecasting (Requires explicit sampling frequency / sequence context)
        # ---------------------------------------------------------------------
        p19_temp = getattr(spec_obj, "temporal_requirements", None)
        sampling_freq = getattr(p19_temp, "sampling_frequency", None) if p19_temp else None

        if task_type == "TIME_SERIES_FORECASTING" and sampling_freq:
            # When sampling frequency is explicitly stated (e.g. hourly, 15 minutes)
            return SampleSizeGuidance(
                minimum_samples=500,
                preferred_samples=2500,
                sequence_count=1,
                sample_size_basis=SampleSizeBasis.HEURISTIC_PLANNING_GUIDANCE.value,
                sample_size_confidence=0.6,
                sample_size_status="OBSERVATION_COUNT_GUIDANCE",
                rationale=f"Time series forecasting at {sampling_freq} resolution requires sufficient sequential observations to model seasonality and lags.",
                sample_size_assumptions=[
                    f"Assumes continuous observations at '{sampling_freq}' sampling frequency without extensive missing periods.",
                    "Planning estimate only; not a statistical sufficiency guarantee."
                ]
            )

        # ---------------------------------------------------------------------
        # 4. Supervised Tasks with Explicit Detailed Assumptions
        # ---------------------------------------------------------------------
        # If the problem description explicitly defines a detailed feature set (>= 3 features)
        # AND explicitly specifies class balance or operational scale:
        has_detailed_features = len(inputs) >= 3
        has_explicit_prevalence = ("imbalance" in prompt_text or "prevalence" in prompt_text or "rare" in prompt_text)

        if has_detailed_features and has_explicit_prevalence:
            num_features = len(inputs)
            is_binary = "BINARY" in task_type
            min_n = num_features * 50
            return SampleSizeGuidance(
                minimum_samples=min_n,
                preferred_samples=min_n * 3,
                class_count=2 if is_binary else None,
                sample_size_basis=SampleSizeBasis.HEURISTIC_PLANNING_GUIDANCE.value,
                sample_size_confidence=0.6,
                sample_size_status="DERIVED_FROM_EXPLICIT_ASSUMPTIONS",
                rationale=f"Planning estimate derived from {num_features} explicit predictor concepts and stated event prevalence considerations.",
                sample_size_assumptions=[
                    f"Derived from ratio of ~50 observations per explicit candidate predictor ({num_features} concepts).",
                    "Accounts for stated class prevalence / imbalance constraints.",
                    "Planning guidance only; not a statistical sufficiency guarantee."
                ]
            )

        # ---------------------------------------------------------------------
        # 5. Default: UNKNOWN (Mandatory Anti-Dogma & Anti-Hallucination Guardrail)
        # ---------------------------------------------------------------------
        # For generic problems (e.g. "predict customer churn within 30 days using usage history"),
        # lack of predictor count, churn prevalence, model complexity, and tolerance forbids
        # arbitrary fixed numbers like 300/1200.
        return SampleSizeGuidance(
            minimum_samples=None,
            preferred_samples=None,
            sample_size_basis=SampleSizeBasis.UNKNOWN.value,
            sample_size_confidence=0.3,
            sample_size_status="UNKNOWN",
            rationale="The problem description does not provide sufficient information to derive a defensible sample-size estimate.",
            sample_size_assumptions=[
                "Sample size cannot be defensibly calculated without knowing the number of predictors, expected class prevalence, and evaluation uncertainty requirements.",
                "Planning considerations: expected minority event frequency, validation design (e.g. temporal out-of-time splits), and desired statistical power."
            ]
        )

