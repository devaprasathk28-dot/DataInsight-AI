"""
Base Interface for Format Parsers in DataInsight AI (Phase C).
"""

import abc
import os
import hashlib
from typing import Dict, Any, List, Optional, Union
from datetime import datetime, timezone
import uuid

from src.services.ingestion.schemas import (
    IngestionFormat,
    IngestionStatus,
    IngestionConfig,
    IngestionLimits,
    IngestionResult,
    IngestionFinding,
    IngestionErrorCode
)


class BaseFormatParser(abc.ABC):
    """Abstract base class for format-specific dataset parsers."""

    @property
    @abc.abstractmethod
    def supported_format(self) -> IngestionFormat:
        """Returns the IngestionFormat handled by this parser."""
        pass

    @abc.abstractmethod
    def parse(
        self,
        file_path: str,
        filename: str,
        config: IngestionConfig,
        limits: IngestionLimits
    ) -> IngestionResult:
        """
        Parses the dataset file according to configuration and safety limits.
        Must NOT mutate persistent database or guess target columns.
        """
        pass

    @staticmethod
    def compute_sha256(file_path_or_bytes: Union[str, bytes], chunk_size: int = 65536) -> str:
        """Computes SHA-256 hash of file content in streaming chunks or directly from bytes."""
        hasher = hashlib.sha256()
        if isinstance(file_path_or_bytes, bytes):
            hasher.update(file_path_or_bytes)
        else:
            with open(file_path_or_bytes, "rb") as f:
                while chunk := f.read(chunk_size):
                    hasher.update(chunk)
        return hasher.hexdigest()

    @staticmethod
    def generate_ingestion_id() -> str:
        """Generates unique ingestion assessment ID."""
        return f"ingest-{uuid.uuid4().hex[:12]}"
