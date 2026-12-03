"""
Phase 25: Algorithm Constraint and Contraindication Schema.
Defines explicit constraints, limitations, and contraindications.
"""

from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field, ConfigDict


class ConstraintSeverity(str, Enum):
    INFORMATIONAL = "INFORMATIONAL"
    IMPORTANT = "IMPORTANT"
    CRITICAL = "CRITICAL"
    UNKNOWN = "UNKNOWN"


class ConstraintCategory(str, Enum):
    DATA_REQUIREMENT = "DATA_REQUIREMENT"
    COMPUTATIONAL = "COMPUTATIONAL"
    INTERPRETABILITY = "INTERPRETABILITY"
    SCALABILITY = "SCALABILITY"
    ASSUMPTION = "ASSUMPTION"
    OUTPUT = "OUTPUT"
    IMPLEMENTATION = "IMPLEMENTATION"
    DEPLOYMENT = "DEPLOYMENT"
    TEMPORAL = "TEMPORAL"
    SPATIAL = "SPATIAL"
    HYPERPARAMETER = "HYPERPARAMETER"
    RESOURCE = "RESOURCE"
    GOVERNANCE = "GOVERNANCE"
    OTHER = "OTHER"


class AlgorithmConstraint(BaseModel):
    model_config = ConfigDict(extra="forbid")
    constraint_id: str = Field(..., description="Unique constraint ID, e.g. CON-NO-SPARSE")
    category: ConstraintCategory = Field(..., description="Category of constraint")
    description: str = Field(..., max_length=1000, description="Description of the constraint")
    severity: ConstraintSeverity = Field(default=ConstraintSeverity.IMPORTANT)
    is_blocking: bool = Field(default=False)
    evidence_ids: List[str] = Field(default_factory=list)


class AlgorithmContraindication(BaseModel):
    model_config = ConfigDict(extra="forbid")
    contraindication_id: str = Field(..., description="Unique contraindication ID, e.g. CTRA-REQUIRES-LABELED")
    condition: str = Field(..., max_length=200, description="The condition under which the algorithm cannot operate")
    rationale: str = Field(..., max_length=1000, description="Why this condition is unsupported or invalid")
    category: ConstraintCategory = Field(default=ConstraintCategory.DATA_REQUIREMENT)
    severity: ConstraintSeverity = Field(default=ConstraintSeverity.CRITICAL)
    evidence_ids: List[str] = Field(default_factory=list)
