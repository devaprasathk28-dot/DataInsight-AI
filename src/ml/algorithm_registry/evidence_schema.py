"""
Phase 25: Algorithm Evidence Schema.
Provides verifiable, auditable citations for all capability claims.
"""

from typing import Optional, Dict, Any
from pydantic import BaseModel, Field, ConfigDict
from datetime import datetime, timezone

from src.ml.algorithm_registry.base_enums import EvidenceStrength, SourceType


class AlgorithmEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    evidence_id: str = Field(..., description="Unique evidence ID, e.g. EVI-ALG-001")
    algorithm_id: str = Field(..., description="Referenced algorithm ID")
    implementation_id: Optional[str] = Field(default=None, description="Optional implementation ID")
    claim_type: str = Field(..., max_length=100, description="Category of claim, e.g. CATEGORICAL_SUPPORT")
    claim_key: str = Field(..., max_length=100, description="Specific attribute key")
    observed_value: str = Field(..., max_length=500, description="Raw statement or value observed in source")
    normalized_value: str = Field(..., max_length=500, description="Normalized representation in registry")
    source_type: SourceType = Field(default=SourceType.OFFICIAL_LIBRARY_DOCUMENTATION)
    source_url: Optional[str] = Field(default=None, max_length=500)
    source_title: str = Field(default="Official Library Reference", max_length=300)
    source_version: Optional[str] = Field(default=None, max_length=50)
    retrieved_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Timestamp evidence was extracted"
    )
    evidence_strength: EvidenceStrength = Field(default=EvidenceStrength.DIRECT)
    notes: Optional[str] = Field(default=None, max_length=1000)
