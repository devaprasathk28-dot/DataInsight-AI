"""
Phase 25: Algorithm Limitation Schema.
Defines documented limitations, assumptions, and known caveats.
"""

from typing import List, Optional
from pydantic import BaseModel, Field, ConfigDict
from src.ml.algorithm_registry.constraint_schema import ConstraintCategory, ConstraintSeverity


class AlgorithmLimitation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    limitation_id: str = Field(..., description="Unique limitation ID, e.g. LIM-OOM-LARGE-N")
    category: ConstraintCategory = Field(default=ConstraintCategory.SCALABILITY)
    description: str = Field(..., max_length=1000, description="Description of the documented limitation")
    severity: ConstraintSeverity = Field(default=ConstraintSeverity.IMPORTANT)
    mitigation_strategy: Optional[str] = Field(default=None, max_length=1000)
    evidence_ids: List[str] = Field(default_factory=list)
