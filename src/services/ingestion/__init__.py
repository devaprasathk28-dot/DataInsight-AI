"""
Shared Multi-Format Ingestion Engine Module for DataInsight AI (Phase C).
"""

from src.services.ingestion.schemas import (
    IngestionFormat,
    IngestionStatus,
    InferredDataType,
    IngestionErrorCode,
    IngestionFinding,
    ColumnSchemaAssessment,
    IngestionLimits,
    IngestionConfig,
    IngestionResult
)
from src.services.ingestion.detector import FormatDetector
from src.services.ingestion.inspector import SchemaInspector
from src.services.ingestion.engine import MultiFormatIngestionEngine

__all__ = [
    "IngestionFormat",
    "IngestionStatus",
    "InferredDataType",
    "IngestionErrorCode",
    "IngestionFinding",
    "ColumnSchemaAssessment",
    "IngestionLimits",
    "IngestionConfig",
    "IngestionResult",
    "FormatDetector",
    "SchemaInspector",
    "MultiFormatIngestionEngine"
]
