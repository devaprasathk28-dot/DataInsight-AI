"""
Phase 29: Robustness Synthesis Engine.

Synthesizes empirical robustness and stability evidence from Phase 28 experiments.
CRITICAL INVARIANTS:
- Missing robustness evidence remains UNKNOWN (never assumed to be robust).
- Dimensions: seed stability, fold stability, perturbation, noise sensitivity.
- Retains explicit evidence descriptions.
"""

from typing import Dict, Any, List, Optional
import numpy as np
import uuid

from src.ml.model_decision.decision_enums import RobustnessDimension
from src.ml.model_decision.decision_schemas import RobustnessSummaryItem


class RobustnessSynthesisEngine:
    """
    Synthesizes empirical robustness characteristics from experimental variance and stability checks.
    """

    @classmethod
    def synthesize_robustness(
        cls,
        algorithm_id: str,
        dimension: RobustnessDimension,
        experiment_records: List[Dict[str, Any]]
    ) -> RobustnessSummaryItem:
        """
        Synthesizes a specific robustness dimension from fold dispersion or repeated runs.
        """
        source_exp_ids: List[str] = []
        scores: List[float] = []

        for exp in experiment_records:
            if exp.get("algorithm_id") != algorithm_id:
                continue
            
            exp_id = exp.get("experiment_id", "")
            if exp_id and exp_id not in source_exp_ids:
                source_exp_ids.append(exp_id)

            # Check fold-level variance as a proxy for fold stability
            if dimension == RobustnessDimension.FOLD_STABILITY:
                folds = exp.get("folds", [])
                if len(folds) >= 2:
                    accs = [
                        float(f["metrics"]["accuracy"])
                        for f in folds
                        if "metrics" in f and "accuracy" in f["metrics"] and f["metrics"]["accuracy"] is not None
                    ]
                    if len(accs) >= 2:
                        std_acc = float(np.std(accs))
                        # Stability score: 1.0 - min(std * 2, 1.0)
                        score = max(0.0, 1.0 - (std_acc * 2.0))
                        scores.append(score)

        if not scores:
            return RobustnessSummaryItem(
                robustness_id=f"ROB-{uuid.uuid4().hex[:8].upper()}",
                algorithm_id=algorithm_id,
                dimension=dimension,
                observed_stability_score=None,
                is_unknown=True,
                evidence_description=f"No empirical measurements available for {dimension.value}.",
                source_experiment_ids=source_exp_ids
            )

        mean_score = float(np.mean(scores))
        return RobustnessSummaryItem(
            robustness_id=f"ROB-{uuid.uuid4().hex[:8].upper()}",
            algorithm_id=algorithm_id,
            dimension=dimension,
            observed_stability_score=mean_score,
            is_unknown=False,
            evidence_description=f"Empirically measured {dimension.value} across {len(scores)} experiment(s). Stability index: {mean_score:.4f}.",
            source_experiment_ids=source_exp_ids
        )
