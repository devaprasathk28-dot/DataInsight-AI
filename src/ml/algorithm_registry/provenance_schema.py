"""
Phase 25: Algorithm Provenance and Conflict Schemas.
Tracks publisher/author lineage and captures disagreements across multiple evidence sources.
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, ConfigDict
from datetime import datetime, timezone


class AlgorithmProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provenance_id: str = Field(..., description="Unique provenance record ID, e.g. PROV-ALG-001")
    algorithm_id: Optional[str] = Field(default=None, description="Referenced algorithm ID")
    source: str = Field(..., max_length=200, description="Name of source repository, paper, or library")
    provider: str = Field(default="scikit-learn", max_length=100)
    author: Optional[str] = Field(default=None, max_length=200)
    publication: Optional[str] = Field(default=None, max_length=300)
    implementation: Optional[str] = Field(default=None, max_length=150)
    library: Optional[str] = Field(default=None, max_length=100)
    version: Optional[str] = Field(default=None, max_length=50)
    license: Optional[str] = Field(default=None, max_length=100)
    documentation_url: Optional[str] = Field(default=None, max_length=500)
    retrieved_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Lineage extraction timestamp"
    )


class AlgorithmConflict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    conflict_id: str = Field(..., description="Unique conflict ID, e.g. CONF-ALG-001")
    algorithm_id: str = Field(..., description="Algorithm with conflicting evidence")
    claim_type: str = Field(..., max_length=100, description="Attribute with conflicting claims")
    claim_key: str = Field(..., max_length=100)
    source_a_id: str = Field(..., max_length=100)
    source_a_claim: str = Field(..., max_length=500)
    source_b_id: str = Field(..., max_length=100)
    source_b_claim: str = Field(..., max_length=500)
    conflict_status: str = Field(default="CONFLICTING", max_length=50)
    notes: Optional[str] = Field(default=None, max_length=1000)
