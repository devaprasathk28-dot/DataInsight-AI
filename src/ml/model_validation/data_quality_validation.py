"""Phase 33: Data Quality Validation Engine.

Evaluates post-change schema compatibility, null spikes, and distribution consistency.
"""

from typing import Dict, List, Optional
import uuid

from src.ml.model_validation.validation_enums import DataQualityValidationStatus
from src.ml.model_validation.validation_schemas import DataQualityValidationResult


class DataQualityValidationEngine:
    """Evaluates data quality, missingness, and drift on post-change feeds."""

    @staticmethod
    def validate_data_quality(
        missing_rate_pct: float = 0.0,
        duplicate_rate_pct: float = 0.0,
        schema_valid: bool = True,
        drift_psi: Optional[float] = None,
    ) -> List[DataQualityValidationResult]:
        """Runs data quality sanity checks."""
        results: List[DataQualityValidationResult] = []

        # 1. Schema check
        results.append(DataQualityValidationResult(
            dimension="SCHEMA_INTEGRITY",
            status=DataQualityValidationStatus.PASSED if schema_valid else DataQualityValidationStatus.SCHEMA_MISMATCH,
            details="Schema aligns with expected columns." if schema_valid else "Schema mismatch detected on input features.",
            is_blocking=not schema_valid,
        ))

        # 2. Missing rate check
        if missing_rate_pct > 15.0:
            results.append(DataQualityValidationResult(
                dimension="MISSING_CELLS",
                status=DataQualityValidationStatus.MISSING_VALUES_SPIKE,
                details=f"Severe missing value spike: {missing_rate_pct:.2f}%",
                is_blocking=True,
            ))
        else:
            results.append(DataQualityValidationResult(
                dimension="MISSING_CELLS",
                status=DataQualityValidationStatus.PASSED,
                details=f"Missing cell rate normal: {missing_rate_pct:.2f}%",
                is_blocking=False,
            ))

        # 3. Duplicate rate check
        if duplicate_rate_pct > 20.0:
            results.append(DataQualityValidationResult(
                dimension="DUPLICATE_ROWS",
                status=DataQualityValidationStatus.DUPLICATE_RATE_SPIKE,
                details=f"Abnormal duplicate row spike: {duplicate_rate_pct:.2f}%",
                is_blocking=False,
            ))
        else:
            results.append(DataQualityValidationResult(
                dimension="DUPLICATE_ROWS",
                status=DataQualityValidationStatus.PASSED,
                details=f"Duplicate row rate normal: {duplicate_rate_pct:.2f}%",
                is_blocking=False,
            ))

        # 4. Drift check
        if drift_psi is not None and drift_psi > 0.30:
            results.append(DataQualityValidationResult(
                dimension="DISTRIBUTION_DRIFT",
                status=DataQualityValidationStatus.DISTRIBUTION_SHIFT,
                details=f"Significant distribution shift observed (PSI={drift_psi:.3f}). Note: Drift != automatic failure.",
                is_blocking=False,
            ))

        return results
