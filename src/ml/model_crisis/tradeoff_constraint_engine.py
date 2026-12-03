"""Phase 39: Trade-offs, Dependencies, Constraints & Assumptions Engines."""

import uuid
from typing import List, Optional
from src.ml.model_crisis.crisis_enums import (
    TradeoffType,
    ConstraintType,
    AssumptionStatus,
)
from src.ml.model_crisis.crisis_schemas import (
    CrisisTradeoffRecord,
    CrisisDependencyRecord,
    CrisisConstraintRecord,
    CrisisAssumptionRecord,
)


class CrisisTradeoffEngine:
    """Explicitly documents trade-offs without automated optimization."""

    @staticmethod
    def record_tradeoff(
        crisis_id: str,
        tradeoff_type: TradeoffType,
        option_a_id: str,
        dimension_a: str,
        dimension_b: str,
        analysis: str,
        option_b_id: Optional[str] = None,
        resolution_notes: Optional[str] = None,
    ) -> CrisisTradeoffRecord:
        """Records an explicit trade-off."""
        tradeoff_id = f"trd-cr-{uuid.uuid4().hex[:8]}"
        return CrisisTradeoffRecord(
            tradeoff_id=tradeoff_id,
            crisis_id=crisis_id,
            tradeoff_type=tradeoff_type,
            option_a_id=option_a_id,
            option_b_id=option_b_id,
            dimension_a=dimension_a,
            dimension_b=dimension_b,
            analysis=analysis,
            resolution_notes=resolution_notes,
        )


class CrisisDependencyEngine:
    """Tracks dependencies affecting crisis continuity."""

    @staticmethod
    def record_dependency(
        crisis_id: str,
        name: str,
        dependency_type: str = "TECHNICAL",
        criticality: str = "HIGH",
        is_compromised: bool = False,
        substitute_available: bool = False,
        evidence_ids: Optional[List[str]] = None,
    ) -> CrisisDependencyRecord:
        """Records a crisis dependency."""
        dep_id = f"dep-cr-{uuid.uuid4().hex[:8]}"
        return CrisisDependencyRecord(
            dependency_id=dep_id,
            crisis_id=crisis_id,
            name=name,
            dependency_type=dependency_type,
            criticality=criticality,
            is_compromised=is_compromised,
            substitute_available=substitute_available,
            evidence_ids=evidence_ids or [],
        )


class CrisisConstraintEngine:
    """Tracks technical and policy constraints."""

    @staticmethod
    def record_constraint(
        crisis_id: str,
        constraint_type: ConstraintType,
        description: str,
        enforcement_level: str = "MANDATORY",
        is_satisfied: bool = False,
        evidence_ids: Optional[List[str]] = None,
    ) -> CrisisConstraintRecord:
        """Records a constraint."""
        con_id = f"cst-cr-{uuid.uuid4().hex[:8]}"
        return CrisisConstraintRecord(
            constraint_id=con_id,
            crisis_id=crisis_id,
            constraint_type=constraint_type,
            description=description,
            enforcement_level=enforcement_level,
            is_satisfied=is_satisfied,
            evidence_ids=evidence_ids or [],
        )


class CrisisAssumptionEngine:
    """Tracks explicit assumptions separately from facts."""

    @staticmethod
    def record_assumption(
        crisis_id: str,
        statement: str,
        basis: str,
        status: AssumptionStatus = AssumptionStatus.PROPOSED,
        validation_evidence_ids: Optional[List[str]] = None,
    ) -> CrisisAssumptionRecord:
        """Records an explicit operational assumption."""
        asm_id = f"asmp-cr-{uuid.uuid4().hex[:8]}"
        return CrisisAssumptionRecord(
            assumption_id=asm_id,
            crisis_id=crisis_id,
            statement=statement,
            status=status,
            basis=basis,
            validation_evidence_ids=validation_evidence_ids or [],
        )
