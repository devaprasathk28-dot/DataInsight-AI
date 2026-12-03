"""
Phase 27: Algorithm Suitability & Decision Intelligence - Standard Criteria Registry.
Defines catalog of recognized standard decision criteria, default descriptions,
category assignments, and utility builders for creating valid user criteria profiles.
"""

from typing import Dict, Any, List, Optional
from src.ml.algorithm_decision.decision_enums import (
    CriterionCategory,
    CriterionDirection,
    CriterionPriority,
)
from src.ml.algorithm_decision.decision_schemas import DecisionCriterion, DecisionCriteriaProfile


STANDARD_CRITERIA_CATALOG: Dict[str, Dict[str, Any]] = {
    "interpretability": {
        "category": CriterionCategory.INTERPRETABILITY,
        "description": "Intrinsic interpretability and transparent feature attribution characteristics.",
    },
    "computational_cost": {
        "category": CriterionCategory.COMPUTATIONAL_COST,
        "description": "Training and inference computational resource requirements.",
    },
    "deployment_constraints": {
        "category": CriterionCategory.DEPLOYMENT,
        "description": "Operational deployment, serialization, and runtime environment constraints.",
    },
    "probability_output": {
        "category": CriterionCategory.OUTPUT_CAPABILITIES,
        "description": "Ability to output well-defined class probability or likelihood distributions.",
    },
    "calibration_support": {
        "category": CriterionCategory.OUTPUT_CAPABILITIES,
        "description": "Support for verified probability calibration methods (e.g. Platt scaling, isotonic).",
    },
    "missing_value_handling": {
        "category": CriterionCategory.DATA_HANDLING,
        "description": "Ability to operate on missing values with or without mandatory imputation preprocessing.",
    },
    "categorical_feature_handling": {
        "category": CriterionCategory.DATA_HANDLING,
        "description": "Native or encoded categorical feature support.",
    },
    "scaling_requirements": {
        "category": CriterionCategory.DATA_HANDLING,
        "description": "Sensitivity to feature scaling (e.g. mandatory normalization/standardization vs invariant).",
    },
    "training_complexity": {
        "category": CriterionCategory.COMPUTATIONAL_COST,
        "description": "Theoretical asymptotic training time and memory complexity.",
    },
    "inference_complexity": {
        "category": CriterionCategory.COMPUTATIONAL_COST,
        "description": "Theoretical and empirical per-sample inference latency characteristics.",
    },
    "temporal_support": {
        "category": CriterionCategory.DATA_HANDLING,
        "description": "Native support for time-series auto-correlation or sequential order dependencies.",
    },
    "spatial_support": {
        "category": CriterionCategory.DATA_HANDLING,
        "description": "Native support for geo-spatial coordinates, topology, or spatial auto-correlation.",
    },
    "multiclass_support": {
        "category": CriterionCategory.OUTPUT_CAPABILITIES,
        "description": "Direct native support for multiclass classification (>2 discrete classes).",
    },
    "multilabel_support": {
        "category": CriterionCategory.OUTPUT_CAPABILITIES,
        "description": "Native or reduction-based support for multilabel classification.",
    },
    "multioutput_support": {
        "category": CriterionCategory.OUTPUT_CAPABILITIES,
        "description": "Simultaneous prediction of multiple target columns.",
    },
    "explainability": {
        "category": CriterionCategory.INTERPRETABILITY,
        "description": "Post-hoc explainability framework compatibility (e.g. TreeSHAP, KernelSHAP, LIME).",
    },
    "robustness": {
        "category": CriterionCategory.ROBUSTNESS,
        "description": "Documented stability against outliers, covariate shifts, and adversarial perturbations.",
    },
    "implementation_availability": {
        "category": CriterionCategory.DEPLOYMENT,
        "description": "Availability of mature, production-grade library implementations.",
    },
    "licensing": {
        "category": CriterionCategory.GOVERNANCE_LICENSING,
        "description": "Open source and commercial licensing compliance.",
    },
    "operational_constraints": {
        "category": CriterionCategory.OPERATIONAL_CONSTRAINTS,
        "description": "General operational constraints such as maximum disk footprint or memory ceiling.",
    },
    "latency_requirements": {
        "category": CriterionCategory.OPERATIONAL_CONSTRAINTS,
        "description": "Strict service-level agreement latency thresholds (e.g. p99 < 50ms).",
    },
    "memory_constraints": {
        "category": CriterionCategory.OPERATIONAL_CONSTRAINTS,
        "description": "Strict RAM limits for model loading and batch inference.",
    },
}


class CriteriaRegistry:
    """Registry providing standard criteria metadata and builders."""

    @classmethod
    def get_criterion(cls, name: str) -> Optional[Dict[str, Any]]:
        """Returns standard metadata for a criterion name if present in catalog."""
        clean_name = name.strip().lower()
        return STANDARD_CRITERIA_CATALOG.get(clean_name)

    @classmethod
    def list_standard_criteria(cls) -> List[Dict[str, Any]]:
        """Returns catalog of all supported standard criteria."""
        return [
            {
                "name": name,
                "category": meta["category"].value,
                "description": meta["description"],
            }
            for name, meta in STANDARD_CRITERIA_CATALOG.items()
        ]

    @classmethod
    def create_criterion(
        cls,
        criterion_id: str,
        name: str,
        priority: CriterionPriority = CriterionPriority.MEDIUM,
        direction: CriterionDirection = CriterionDirection.PREFERRED,
        hard_constraint: bool = False,
        category: Optional[CriterionCategory] = None,
        description: Optional[str] = None,
        target_value: Optional[Any] = None,
        unit: Optional[str] = None,
        user_defined: bool = True,
    ) -> DecisionCriterion:
        """Constructs a validated DecisionCriterion."""
        clean_name = name.strip().lower()
        if clean_name in STANDARD_CRITERIA_CATALOG:
            cat = category or STANDARD_CRITERIA_CATALOG[clean_name]["category"]
            desc = description or STANDARD_CRITERIA_CATALOG[clean_name]["description"]
        else:
            cat = category or CriterionCategory.CUSTOM
            desc = description or f"Custom decision criterion: {name}"

        return DecisionCriterion(
            criterion_id=criterion_id,
            name=clean_name,
            category=cat,
            direction=direction,
            priority=priority,
            hard_constraint=hard_constraint,
            user_defined=user_defined,
            description=desc,
            target_value=target_value,
            unit=unit,
            source="USER_SPECIFIED" if user_defined else "SYSTEM_CATALOG",
        )
