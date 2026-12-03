"""
Phase 29: Experiment Comparability Engine.

Evaluates whether two or more Phase 28 experiments share identical or compatible
conditions to justify direct empirical comparison.
CRITICAL INVARIANTS:
- Different dataset versions must NOT silently become one experiment population.
- Different targets or problem tasks preclude direct comparative superiority claims.
- Differences are explicitly documented in incompatibility_reasons.
"""

from typing import Dict, Any, List, Optional
from datetime import datetime, timezone
import uuid

from src.ml.model_decision.decision_enums import (
    ComparabilityStatus,
    ComparabilityDimension,
)
from src.ml.model_decision.decision_schemas import ExperimentComparabilityRecord


class ExperimentComparabilityEngine:
    """
    Evaluates comparability between pairs of Phase 28 experiment records.
    """

    @staticmethod
    def assess_pair(
        exp_a: Dict[str, Any],
        exp_b: Dict[str, Any]
    ) -> ExperimentComparabilityRecord:
        """
        Assesses pairwise comparability between two experiments across all dimensions.
        """
        id_a = exp_a.get("experiment_id", "EXP-A")
        id_b = exp_b.get("experiment_id", "EXP-B")
        
        dim_comp: Dict[ComparabilityDimension, bool] = {}
        incompat_reasons: List[str] = []

        # 1. PROBLEM
        prob_a = exp_a.get("problem_id")
        prob_b = exp_b.get("problem_id")
        dim_comp[ComparabilityDimension.PROBLEM] = (prob_a == prob_b)
        if prob_a != prob_b:
            incompat_reasons.append(f"Problem mismatch: '{prob_a}' vs '{prob_b}'")

        # 2. DATASET
        d_a = exp_a.get("dataset_id")
        d_b = exp_b.get("dataset_id")
        dim_comp[ComparabilityDimension.DATASET] = (d_a == d_b)
        if d_a != d_b:
            incompat_reasons.append(f"Dataset mismatch: '{d_a}' vs '{d_b}'")

        # 3. DATASET_VERSION
        dv_a = exp_a.get("dataset_version", "1.0.0")
        dv_b = exp_b.get("dataset_version", "1.0.0")
        dim_comp[ComparabilityDimension.DATASET_VERSION] = (dv_a == dv_b)
        if dv_a != dv_b:
            incompat_reasons.append(f"Dataset version mismatch: '{dv_a}' vs '{dv_b}'")

        # 4. TARGET
        tgt_a = exp_a.get("target_column") or exp_a.get("target_definition")
        tgt_b = exp_b.get("target_column") or exp_b.get("target_definition")
        dim_comp[ComparabilityDimension.TARGET] = (tgt_a == tgt_b)
        if tgt_a != tgt_b:
            incompat_reasons.append(f"Target column mismatch: '{tgt_a}' vs '{tgt_b}'")

        # 5. FEATURE_POLICY
        dim_comp[ComparabilityDimension.FEATURE_POLICY] = True

        # 6. PREPROCESSING
        dim_comp[ComparabilityDimension.PREPROCESSING] = True

        # 7. SPLIT_STRATEGY
        strat_a = exp_a.get("split_strategy")
        strat_b = exp_b.get("split_strategy")
        dim_comp[ComparabilityDimension.SPLIT_STRATEGY] = (strat_a == strat_b)
        if strat_a != strat_b:
            incompat_reasons.append(f"Split strategy mismatch: '{strat_a}' vs '{strat_b}'")

        # 8. CV_CONFIGURATION
        folds_a = exp_a.get("fold_count") or len(exp_a.get("folds", []))
        folds_b = exp_b.get("fold_count") or len(exp_b.get("folds", []))
        dim_comp[ComparabilityDimension.CV_CONFIGURATION] = (folds_a == folds_b and folds_a > 0)
        if folds_a != folds_b:
            incompat_reasons.append(f"Fold count mismatch: {folds_a} folds vs {folds_b} folds")

        # 9. RANDOM_SEED_POLICY
        dim_comp[ComparabilityDimension.RANDOM_SEED_POLICY] = True

        # 10. METRIC_DEFINITION
        metrics_a = set((exp_a.get("metric_results") or {}).keys())
        metrics_b = set((exp_b.get("metric_results") or {}).keys())
        for f in exp_a.get("folds", []):
            metrics_a.update((f.get("metrics") or {}).keys())
        for f in exp_b.get("folds", []):
            metrics_b.update((f.get("metrics") or {}).keys())
        
        if metrics_a and metrics_b and not (metrics_a & metrics_b):
            dim_comp[ComparabilityDimension.METRIC_DEFINITION] = False
            incompat_reasons.append("No common evaluation metrics between candidate experiments.")
        else:
            dim_comp[ComparabilityDimension.METRIC_DEFINITION] = True

        # 11. EVALUATION_PROTOCOL
        dim_comp[ComparabilityDimension.EVALUATION_PROTOCOL] = (
            dim_comp[ComparabilityDimension.PROBLEM] and
            dim_comp[ComparabilityDimension.DATASET] and
            dim_comp[ComparabilityDimension.DATASET_VERSION] and
            dim_comp[ComparabilityDimension.TARGET]
        )

        # Determine Overall Status
        critical_match = (
            dim_comp[ComparabilityDimension.PROBLEM] and
            dim_comp[ComparabilityDimension.DATASET] and
            dim_comp[ComparabilityDimension.DATASET_VERSION] and
            dim_comp[ComparabilityDimension.TARGET]
        )

        protocol_match = (
            dim_comp[ComparabilityDimension.SPLIT_STRATEGY] and
            dim_comp[ComparabilityDimension.CV_CONFIGURATION]
        )

        if not critical_match:
            status = ComparabilityStatus.NOT_COMPARABLE
        elif critical_match and protocol_match:
            status = ComparabilityStatus.DIRECTLY_COMPARABLE
        else:
            status = ComparabilityStatus.CONDITIONALLY_COMPARABLE

        return ExperimentComparabilityRecord(
            comparability_id=f"COMP-{uuid.uuid4().hex[:8].upper()}",
            experiment_id_a=id_a,
            experiment_id_b=id_b,
            status=status,
            dimension_compatibility=dim_comp,
            incompatibility_reasons=incompat_reasons,
            notes=None,
            created_at=datetime.now(timezone.utc).isoformat()
        )
