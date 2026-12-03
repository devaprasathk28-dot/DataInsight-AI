"""Phase 28 — Structured Failure Intelligence Engine.

Classifies, records, and preserves experiment failures across stages:
- Pre-validation, splitting, preprocessing, fit, prediction, metric calculation.
- Failed algorithms are NEVER hidden from registry or comparison views.
"""

from typing import Any, Dict, Optional
import uuid
import traceback

from src.ml.algorithm_evaluation.evaluation_enums import FailureCategory
from src.ml.algorithm_evaluation.evaluation_schemas import ExperimentFailure


class FailureEngine:
    """Manages classification and recording of experiment failures."""

    @staticmethod
    def classify_exception(exc: Exception, stage: str) -> FailureCategory:
        """Categorizes an exception into a controlled FailureCategory."""
        name = type(exc).__name__
        msg = str(exc).lower()

        if "split" in msg or "fold" in msg or "stratifi" in msg:
            return FailureCategory.SPLIT_ERROR
        elif "target" in msg or "class count" in msg:
            return FailureCategory.TARGET_ERROR
        elif "memory" in msg or isinstance(exc, MemoryError):
            return FailureCategory.MEMORY_ERROR
        elif "timeout" in msg or isinstance(exc, TimeoutError):
            return FailureCategory.TIMEOUT
        elif "schema" in msg or "column" in msg:
            return FailureCategory.SCHEMA_ERROR
        elif "nan" in msg or "inf" in msg or "numerical" in msg or isinstance(exc, FloatingPointError):
            return FailureCategory.NUMERICAL_ERROR
        elif "imput" in msg or "scal" in msg or "encod" in msg or stage == "PREPROCESSING":
            return FailureCategory.PREPROCESSING_ERROR
        elif "fit" in msg or "converge" in msg or stage == "FIT":
            return FailureCategory.TRAINING_ERROR
        elif isinstance(exc, (ImportError, ModuleNotFoundError)):
            return FailureCategory.DEPENDENCY_ERROR
        elif stage == "PRE_VALIDATION":
            return FailureCategory.DATA_ERROR
        else:
            return FailureCategory.UNKNOWN_ERROR

    @classmethod
    def record_failure(
        cls,
        experiment_id: str,
        exc: Exception,
        stage: str,
        category: Optional[FailureCategory] = None,
        recoverable: bool = False,
    ) -> ExperimentFailure:
        """Creates a structured ExperimentFailure record."""
        cat = category or cls.classify_exception(exc, stage)
        return ExperimentFailure(
            failure_id=f"FAIL-{uuid.uuid4().hex[:8].upper()}",
            experiment_id=experiment_id,
            category=cat,
            stage=stage,
            message=str(exc),
            exception_type=type(exc).__name__,
            recoverable=recoverable,
        )
