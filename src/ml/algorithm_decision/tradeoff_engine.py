"""
Phase 27: Algorithm Suitability Trade-off Engine.
Identifies and generates explicit pairwise multi-criteria trade-offs between candidate algorithms.
Avoids 1D ranking or score collapse.
"""

from typing import List, Dict, Tuple
from src.ml.algorithm_decision.decision_enums import CriterionAlignmentState
from src.ml.algorithm_decision.decision_schemas import (
    SuitabilityEvaluation,
    SuitabilityTradeoffRecord,
    DecisionCriterion,
)


class TradeoffEngine:
    """Engine for extracting objective pairwise trade-offs across explicit criteria."""

    @classmethod
    def identify_tradeoffs(
        cls,
        decision_id: str,
        criteria: List[DecisionCriterion],
        evaluations_by_algo: Dict[str, Dict[str, SuitabilityEvaluation]],
    ) -> List[SuitabilityTradeoffRecord]:
        """
        Compares each unique pair of algorithms (A, B) across each unique pair of criteria (C1, C2).
        A trade-off exists when:
        Algorithm A is superior/satisfied on C1 while B is inferior/unsatisfied,
        AND Algorithm B is superior/satisfied on C2 while A is inferior/unsatisfied.
        """
        tradeoffs: List[SuitabilityTradeoffRecord] = []
        algo_ids = list(evaluations_by_algo.keys())
        tradeoff_idx = 1

        for i in range(len(algo_ids)):
            for j in range(i + 1, len(algo_ids)):
                algo_a = algo_ids[i]
                algo_b = algo_ids[j]
                evals_a = evaluations_by_algo[algo_a]
                evals_b = evaluations_by_algo[algo_b]

                # Compare across criteria pairs
                for c1_idx in range(len(criteria)):
                    for c2_idx in range(c1_idx + 1, len(criteria)):
                        crit_1 = criteria[c1_idx]
                        crit_2 = criteria[c2_idx]

                        eval_a_c1 = evals_a.get(crit_1.criterion_id)
                        eval_a_c2 = evals_a.get(crit_2.criterion_id)
                        eval_b_c1 = evals_b.get(crit_1.criterion_id)
                        eval_b_c2 = evals_b.get(crit_2.criterion_id)

                        if not (eval_a_c1 and eval_a_c2 and eval_b_c1 and eval_b_c2):
                            continue

                        state_a_c1 = eval_a_c1.criterion_alignment
                        state_a_c2 = eval_a_c2.criterion_alignment
                        state_b_c1 = eval_b_c1.criterion_alignment
                        state_b_c2 = eval_b_c2.criterion_alignment

                        # Check trade-off condition
                        # (A better on C1 and B better on C2) OR (B better on C1 and A better on C2)
                        a_better_c1 = (state_a_c1 == CriterionAlignmentState.SATISFIED and state_b_c1 in [CriterionAlignmentState.NOT_SATISFIED, CriterionAlignmentState.PARTIALLY_SATISFIED])
                        b_better_c2 = (state_b_c2 == CriterionAlignmentState.SATISFIED and state_a_c2 in [CriterionAlignmentState.NOT_SATISFIED, CriterionAlignmentState.PARTIALLY_SATISFIED])

                        b_better_c1 = (state_b_c1 == CriterionAlignmentState.SATISFIED and state_a_c1 in [CriterionAlignmentState.NOT_SATISFIED, CriterionAlignmentState.PARTIALLY_SATISFIED])
                        a_better_c2 = (state_a_c2 == CriterionAlignmentState.SATISFIED and state_b_c2 in [CriterionAlignmentState.NOT_SATISFIED, CriterionAlignmentState.PARTIALLY_SATISFIED])

                        if (a_better_c1 and b_better_c2) or (b_better_c1 and a_better_c2):
                            evidence = list(set(eval_a_c1.evidence_ids + eval_a_c2.evidence_ids + eval_b_c1.evidence_ids + eval_b_c2.evidence_ids))
                            
                            explanation = (
                                f"Trade-off between {algo_a} and {algo_b}: "
                                f"{algo_a} aligns with '{crit_1.name}' ({state_a_c1.value}) vs '{crit_2.name}' ({state_a_c2.value}), "
                                f"whereas {algo_b} aligns with '{crit_1.name}' ({state_b_c1.value}) vs '{crit_2.name}' ({state_b_c2.value}). "
                                f"Decision requires user trade-off between {crit_1.name} and {crit_2.name}."
                            )

                            tradeoff_rec = SuitabilityTradeoffRecord(
                                tradeoff_id=f"TRADEOFF-{tradeoff_idx:04d}",
                                decision_id=decision_id,
                                criterion_a=crit_1.name,
                                criterion_b=crit_2.name,
                                algorithm_a=algo_a,
                                algorithm_b=algo_b,
                                alignment_a_crit_a=state_a_c1,
                                alignment_a_crit_b=state_a_c2,
                                alignment_b_crit_a=state_b_c1,
                                alignment_b_crit_b=state_b_c2,
                                evidence_ids=evidence,
                                explanation=explanation,
                            )
                            tradeoffs.append(tradeoff_rec)
                            tradeoff_idx += 1

        return tradeoffs
