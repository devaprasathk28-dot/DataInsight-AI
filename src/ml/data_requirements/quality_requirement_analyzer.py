"""
Phase 20: Data Quality Requirement Analyzer.
Extracts hygiene, completeness, validity, and noise tolerance expectations.
"""

from typing import Any, List
from src.ml.data_requirements.requirement_schema import (
    DataQualityRequirements, QualityRequirementItem, SeverityLevel, RequirementEvidence
)


class QualityRequirementAnalyzer:
    """Extracts data quality requirements from ProblemSpecification."""

    @classmethod
    def analyze_quality_requirements(cls, spec_obj: Any) -> DataQualityRequirements:
        risk_sensitive = getattr(spec_obj, "risk_sensitivity", False)
        risk_ctx = (getattr(spec_obj, "risk_context", "LOW") or "LOW").upper()
        p19_temp = getattr(spec_obj, "temporal_requirements", None)
        has_temporal = getattr(p19_temp, "has_temporal_component", False) if p19_temp else False

        is_high_risk = risk_sensitive or risk_ctx == "HIGH"
        items: List[QualityRequirementItem] = []

        # 1. Missingness
        items.append(
            QualityRequirementItem(
                requirement_name="Missing Value Tolerance",
                severity=SeverityLevel.HIGH.value if is_high_risk else SeverityLevel.MEDIUM.value,
                tolerance="< 5% per column" if is_high_risk else "< 15% per column",
                rationale="Excessive missingness in critical predictors compromises model generalization.",
                confidence=0.9
            )
        )

        # 2. Primary Key Uniqueness
        items.append(
            QualityRequirementItem(
                requirement_name="Primary Key Integrity",
                severity=SeverityLevel.CRITICAL.value,
                tolerance="0% duplicates on entity identifier",
                rationale="Duplicate primary keys invalidate sample independence and induce data leakage.",
                confidence=1.0
            )
        )

        # 3. Label Noise
        items.append(
            QualityRequirementItem(
                requirement_name="Target / Label Noise",
                severity=SeverityLevel.CRITICAL.value if is_high_risk else SeverityLevel.HIGH.value,
                tolerance="< 1% mislabeled instances" if is_high_risk else "< 5% mislabeled instances",
                rationale="Target noise places an upper bound on achievable predictive reliability.",
                confidence=0.85
            )
        )

        # 4. Temporal Chronology
        if has_temporal:
            items.append(
                QualityRequirementItem(
                    requirement_name="Timestamp Validity & Monotonicity",
                    severity=SeverityLevel.HIGH.value,
                    tolerance="Zero future-leakage; valid ISO timestamps",
                    rationale="Temporal predictive modeling requires strict historical ordering before prediction cutoff.",
                    confidence=0.95
                )
            )

        return DataQualityRequirements(
            missingness_tolerance="< 5% missingness" if is_high_risk else "< 15% missingness",
            duplicate_tolerance="ZERO_TOLERANCE_ON_PRIMARY_KEYS",
            invalid_record_tolerance="< 0.5% invalid records" if is_high_risk else "< 2% invalid records",
            outlier_expectation="ROBUST_HANDLING_REQUIRED",
            label_noise_tolerance="< 1% noise" if is_high_risk else "< 5% noise",
            class_imbalance_tolerance="MODERATE (UP_TO_1:10_BEFORE_RESAMPLING)",
            schema_consistency="STRICT",
            timestamp_validity="STRICT_CHRONOLOGICAL" if has_temporal else "NOT_APPLICABLE",
            items=items
        )
