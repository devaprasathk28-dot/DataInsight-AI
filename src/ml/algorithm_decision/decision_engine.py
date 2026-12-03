"""
Phase 27: Algorithm Decision & Suitability Engine.
Deterministic orchestration of criteria evaluations, hard constraint precedence,
UNKNOWN preservation, conflict detection, trade-off generation, evidence graph construction,
and snapshot immutability.

CRITICAL INVARIANTS:
- No hidden weights, no automatic ranking, no single-score collapse.
- Upstream INCOMPATIBLE cannot become ALIGNED.
- UNKNOWN required criterion yields INSUFFICIENT_EVIDENCE.
- No model training, no benchmark performance transfer.
"""

import hashlib
import json
from typing import Dict, Any, List, Optional
from datetime import datetime, timezone

from src.ml.algorithm_decision.decision_enums import (
    SuitabilityState,
    CriterionAlignmentState,
    CriterionPriority,
    CriterionDirection,
    CriterionCategory,
    resolve_aggregate_suitability_state,
)
from src.ml.algorithm_decision.decision_schemas import (
    DecisionProfile,
    DecisionCriterion,
    SuitabilityEvaluation,
    SuitabilityTradeoffRecord,
    SuitabilityConflictRecord,
    DecisionSupportSummary,
    DecisionEvidenceGraph,
    DecisionEvidenceGraphNode,
    DecisionEvidenceGraphEdge,
    AlgorithmDecisionRecord,
)
from src.ml.algorithm_decision.evaluators import (
    InterpretabilitySuitabilityEvaluator,
    ComputationalSuitabilityEvaluator,
    DeploymentSuitabilityEvaluator,
    DataHandlingSuitabilityEvaluator,
    OutputCapabilitySuitabilityEvaluator,
    RobustnessGovernanceSuitabilityEvaluator,
    GenericSuitabilityEvaluator,
)
from src.ml.algorithm_decision.evaluators.base_evaluator import (
    get_pda_algo_id,
    get_pda_status,
    get_pda_evidence_ids,
    get_pda_provenance_ids,
)
from src.ml.algorithm_decision.tradeoff_engine import TradeoffEngine
from src.ml.problem_dataset_algorithm.pda_schemas import ProblemDatasetAlgorithmAnalysisRecord
from src.ml.problem_dataset_algorithm.pda_enums import PDACompatibilityStatus, ConflictResolutionStatus


class DecisionEngine:
    """Core deterministic engine for Algorithm Suitability & Decision Intelligence."""

    def __init__(self):
        self.interpretability_evaluator = InterpretabilitySuitabilityEvaluator()
        self.computational_evaluator = ComputationalSuitabilityEvaluator()
        self.deployment_evaluator = DeploymentSuitabilityEvaluator()
        self.data_handling_evaluator = DataHandlingSuitabilityEvaluator()
        self.output_evaluator = OutputCapabilitySuitabilityEvaluator()
        self.robustness_evaluator = RobustnessGovernanceSuitabilityEvaluator()
        self.generic_evaluator = GenericSuitabilityEvaluator()

    def _select_evaluator(self, criterion: DecisionCriterion):
        """Dispatches criterion to specialized evaluator based on category and name."""
        cat = criterion.category
        name = criterion.name.lower()

        if cat == CriterionCategory.INTERPRETABILITY or "interp" in name or "explain" in name:
            return self.interpretability_evaluator
        elif cat == CriterionCategory.COMPUTATIONAL_COST or "comp" in name or "cost" in name or "latency" in name or "memory" in name or "sla" in name:
            return self.computational_evaluator
        elif cat == CriterionCategory.DEPLOYMENT or "deploy" in name or "implement" in name:
            return self.deployment_evaluator
        elif cat == CriterionCategory.DATA_HANDLING or "missing" in name or "categorical" in name or "scale" in name or "scaling" in name or "temporal" in name or "spatial" in name:
            return self.data_handling_evaluator
        elif cat == CriterionCategory.OUTPUT_CAPABILITIES or "prob" in name or "calib" in name or "multiclass" in name or "multilabel" in name or "multioutput" in name:
            return self.output_evaluator
        elif cat == CriterionCategory.ROBUSTNESS or cat == CriterionCategory.GOVERNANCE_LICENSING or "robust" in name or "license" in name or "licensing" in name:
            return self.robustness_evaluator
        else:
            return self.generic_evaluator

    def evaluate_decision(
        self,
        decision_profile: DecisionProfile,
        pda_analyses: Dict[str, ProblemDatasetAlgorithmAnalysisRecord],
        algorithm_records: Dict[str, Dict[str, Any]],
        conflicting_evidence_map: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    ) -> AlgorithmDecisionRecord:
        """
        Executes complete multi-algorithm decision intelligence workflow.
        """
        decision_id = decision_profile.decision_id
        criteria = decision_profile.criteria_profile.criteria
        candidate_algos = decision_profile.candidate_algorithms

        all_evaluations: List[SuitabilityEvaluation] = []
        evaluations_by_algo: Dict[str, Dict[str, SuitabilityEvaluation]] = {algo: {} for algo in candidate_algos}
        all_conflicts: List[SuitabilityConflictRecord] = []
        summaries: Dict[str, DecisionSupportSummary] = {}
        eval_idx = 1
        conflict_idx = 1

        for algo_id in candidate_algos:
            pda_analysis = pda_analyses.get(algo_id)
            algo_record = algorithm_records.get(algo_id)

            if not pda_analysis:
                raise ValueError(f"Missing required Phase 26 PDA analysis record for algorithm {algo_id}")

            pda_status = get_pda_status(pda_analysis)
            is_upstream_incompatible = (pda_status == PDACompatibilityStatus.INCOMPATIBLE)
            has_upstream_conflicts = (pda_status == PDACompatibilityStatus.CONFLICTING)

            algo_evals: List[SuitabilityEvaluation] = []
            has_unmet_hard = False
            has_required_unknown = False
            has_conditionals = (pda_status == PDACompatibilityStatus.CONDITIONAL)
            has_conflicts = has_upstream_conflicts
            satisfied_count = 0
            evaluable_count = 0

            satisfied_crit_names = []
            partially_satisfied_crit_names = []
            unmet_hard_names = []
            unknown_crit_names = []
            conflicting_crit_names = []
            conditional_crit_names = []
            unresolved_qs = list(getattr(pda_analysis, "unresolved_questions", []))

            # Evaluate each explicit criterion
            for crit in criteria:
                evaluator = self._select_evaluator(crit)
                evaluation_id = f"SEVAL-{eval_idx:04d}"
                eval_idx += 1

                seval = evaluator.evaluate(
                    criterion=crit,
                    pda_analysis=pda_analysis,
                    algorithm_record=algo_record,
                    evaluation_id=evaluation_id,
                    decision_id=decision_id,
                )

                # Check if conflicting evidence exists for this criterion & algorithm
                conflict_key = f"{algo_id}:{crit.name.lower()}"
                if conflicting_evidence_map and conflict_key in conflicting_evidence_map:
                    seval.criterion_alignment = CriterionAlignmentState.CONFLICTING
                    has_conflicts = True
                    conf_record = SuitabilityConflictRecord(
                        conflict_id=f"SCONF-{conflict_idx:04d}",
                        decision_id=decision_id,
                        algorithm_id=algo_id,
                        criterion_id=crit.criterion_id,
                        conflicting_values=conflicting_evidence_map[conflict_key],
                        resolution_status=ConflictResolutionStatus.UNRESOLVED,
                        evidence_ids=seval.evidence_ids,
                    )
                    all_conflicts.append(conf_record)
                    conflict_idx += 1

                # Track hard constraints
                if crit.hard_constraint:
                    if seval.criterion_alignment == CriterionAlignmentState.NOT_SATISFIED:
                        has_unmet_hard = True
                        unmet_hard_names.append(crit.name)

                # Track required UNKNOWN
                if crit.priority == CriterionPriority.REQUIRED or crit.hard_constraint:
                    if seval.criterion_alignment == CriterionAlignmentState.UNKNOWN:
                        has_required_unknown = True

                # Accumulate status tracking
                if seval.criterion_alignment == CriterionAlignmentState.SATISFIED:
                    satisfied_crit_names.append(crit.name)
                    satisfied_count += 1
                elif seval.criterion_alignment == CriterionAlignmentState.PARTIALLY_SATISFIED:
                    partially_satisfied_crit_names.append(crit.name)
                    satisfied_count += 0.5
                elif seval.criterion_alignment == CriterionAlignmentState.UNKNOWN:
                    unknown_crit_names.append(crit.name)
                elif seval.criterion_alignment == CriterionAlignmentState.CONFLICTING:
                    conflicting_crit_names.append(crit.name)
                    has_conflicts = True

                if seval.unresolved_questions:
                    unresolved_qs.extend(seval.unresolved_questions)

                evaluable_count += 1
                algo_evals.append(seval)
                all_evaluations.append(seval)
                evaluations_by_algo[algo_id][crit.criterion_id] = seval

            # Compute aggregate suitability state
            sat_ratio = (satisfied_count / evaluable_count) if evaluable_count > 0 else 0.0
            
            agg_state = resolve_aggregate_suitability_state(
                evaluations_alignments=[e.criterion_alignment for e in algo_evals],
                has_unmet_hard_constraint=has_unmet_hard,
                is_upstream_incompatible=is_upstream_incompatible,
                has_conflicts=has_conflicts,
                has_required_unknown=has_required_unknown,
                has_conditionals=has_conditionals,
                satisfied_ratio=sat_ratio,
            )

            # Build transparent structured explanation
            reasoning_lines = [
                f"Suitability state for {algo_id}: {agg_state.value}.",
                f"Upstream Phase 26 compatibility: {pda_status.value}.",
                f"Evaluated {evaluable_count} user criteria: {len(satisfied_crit_names)} satisfied, {len(partially_satisfied_crit_names)} partial, {len(unknown_crit_names)} unknown.",
            ]
            if unmet_hard_names:
                reasoning_lines.append(f"Unmet hard constraints: {', '.join(unmet_hard_names)}.")
            if has_required_unknown:
                reasoning_lines.append("Required criteria have UNKNOWN evidence, precluding high alignment.")
            if has_conflicts:
                reasoning_lines.append(f"Conflicting criteria detected: {', '.join(conflicting_crit_names)}.")

            explanation = " ".join(reasoning_lines)

            # Stringify any complex unresolved questions if needed
            string_unresolved = []
            for q in unresolved_qs:
                if hasattr(q, "question"):
                    string_unresolved.append(f"[{getattr(q, 'domain', 'UNKNOWN')}] {q.question}")
                else:
                    string_unresolved.append(str(q))

            summaries[algo_id] = DecisionSupportSummary(
                decision_id=decision_id,
                algorithm_id=algo_id,
                overall_suitability_state=agg_state,
                satisfied_criteria=satisfied_crit_names,
                partially_satisfied_criteria=partially_satisfied_crit_names,
                unmet_hard_constraints=unmet_hard_names,
                unknown_criteria=unknown_crit_names,
                conflicting_criteria=conflicting_crit_names,
                conditional_criteria=conditional_crit_names,
                tradeoffs_identified=[],
                unresolved_questions=list(set(string_unresolved)),
                explanation=explanation,
            )

        # Build trade-offs across candidate algorithms
        tradeoffs = TradeoffEngine.identify_tradeoffs(
            decision_id=decision_id,
            criteria=criteria,
            evaluations_by_algo=evaluations_by_algo,
        )

        # Attach identified trade-offs to summaries
        for toff in tradeoffs:
            toff_summary = f"{toff.algorithm_a} vs {toff.algorithm_b}: {toff.criterion_a} vs {toff.criterion_b}"
            if toff.algorithm_a in summaries:
                summaries[toff.algorithm_a].tradeoffs_identified.append(toff_summary)
            if toff.algorithm_b in summaries:
                summaries[toff.algorithm_b].tradeoffs_identified.append(toff_summary)

        # Build decision evidence graph
        evidence_graph = self._build_evidence_graph(
            decision_profile=decision_profile,
            pda_analyses=pda_analyses,
            evaluations=all_evaluations,
            summaries=summaries,
        )

        # Collect all evidence & provenance citations
        all_evidence_ids = []
        all_provenance_ids = []
        for e in all_evaluations:
            all_evidence_ids.extend(e.evidence_ids)
            all_provenance_ids.extend(e.provenance_ids)
        all_evidence_ids = sorted(list(set(all_evidence_ids)))
        all_provenance_ids = sorted(list(set(all_provenance_ids)))

        # Create deterministic snapshot
        snapshot_payload = {
            "decision_id": decision_id,
            "problem_id": decision_profile.problem_id,
            "dataset_id": decision_profile.dataset_id,
            "candidate_algorithms": candidate_algos,
            "criteria": [c.model_dump() for c in criteria],
            "upstream_snapshot_ids": decision_profile.snapshot_ids,
            "evaluations_count": len(all_evaluations),
        }
        raw_hash = hashlib.sha256(json.dumps(snapshot_payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        snapshot_id = f"DEC-SNAP-{raw_hash.upper()}"

        return AlgorithmDecisionRecord(
            decision_id=decision_id,
            decision_profile=decision_profile,
            evaluations=all_evaluations,
            tradeoffs=tradeoffs,
            conflicts=all_conflicts,
            summaries=summaries,
            evidence_graph=evidence_graph,
            all_evidence_ids=all_evidence_ids,
            all_provenance_ids=all_provenance_ids,
            snapshot_id=snapshot_id,
            created_at=datetime.now(timezone.utc).isoformat(),
        )

    def _build_evidence_graph(
        self,
        decision_profile: DecisionProfile,
        pda_analyses: Dict[str, ProblemDatasetAlgorithmAnalysisRecord],
        evaluations: List[SuitabilityEvaluation],
        summaries: Dict[str, DecisionSupportSummary],
    ) -> DecisionEvidenceGraph:
        """Constructs multi-level DAG tracing Decision -> Criteria -> PDA -> Algorithm -> Evidence."""
        nodes: List[DecisionEvidenceGraphNode] = []
        edges: List[DecisionEvidenceGraphEdge] = []

        prob_id = decision_profile.problem_id
        ds_id = decision_profile.dataset_id

        # Problem node
        nodes.append(DecisionEvidenceGraphNode(
            node_id=f"prob:{prob_id}",
            node_type="PROBLEM",
            label=f"Problem {prob_id}",
        ))

        # Dataset node
        nodes.append(DecisionEvidenceGraphNode(
            node_id=f"ds:{ds_id}",
            node_type="DATASET",
            label=f"Dataset {ds_id}",
        ))

        # Criteria nodes
        for crit in decision_profile.criteria_profile.criteria:
            crit_node_id = f"crit:{crit.criterion_id}"
            nodes.append(DecisionEvidenceGraphNode(
                node_id=crit_node_id,
                node_type="CRITERION",
                label=f"Criterion {crit.name}",
                metadata={"priority": crit.priority.value, "hard": crit.hard_constraint},
            ))

        # Algorithm & Compatibility nodes
        for algo_id, pda in pda_analyses.items():
            algo_node_id = f"algo:{algo_id}"
            nodes.append(DecisionEvidenceGraphNode(
                node_id=algo_node_id,
                node_type="ALGORITHM_CAPABILITY",
                label=f"Algorithm {algo_id}",
            ))

            pda_stat = get_pda_status(pda)
            compat_node_id = f"pda:{pda.analysis_id}"
            nodes.append(DecisionEvidenceGraphNode(
                node_id=compat_node_id,
                node_type="COMPATIBILITY",
                label=f"PDA {pda.analysis_id} ({pda_stat.value})",
            ))
            edges.append(DecisionEvidenceGraphEdge(
                source=f"prob:{prob_id}",
                target=compat_node_id,
                relationship="CONSTRAINS",
            ))
            edges.append(DecisionEvidenceGraphEdge(
                source=f"ds:{ds_id}",
                target=compat_node_id,
                relationship="GROUNDS",
            ))
            edges.append(DecisionEvidenceGraphEdge(
                source=algo_node_id,
                target=compat_node_id,
                relationship="EVALUATES",
            ))

            # Decision support summary node
            summary = summaries.get(algo_id)
            if summary:
                summary_node_id = f"summary:{algo_id}"
                nodes.append(DecisionEvidenceGraphNode(
                    node_id=summary_node_id,
                    node_type="DECISION_SUPPORT",
                    label=f"Decision Support {algo_id}: {summary.overall_suitability_state.value}",
                ))
                edges.append(DecisionEvidenceGraphEdge(
                    source=compat_node_id,
                    target=summary_node_id,
                    relationship="INFORMS_DECISION",
                ))

        # Evaluation nodes & edges
        for seval in evaluations:
            eval_node_id = f"seval:{seval.evaluation_id}"
            nodes.append(DecisionEvidenceGraphNode(
                node_id=eval_node_id,
                node_type="SUITABILITY_EVALUATION",
                label=f"{seval.algorithm_id} x {seval.criterion_id}: {seval.criterion_alignment.value}",
                metadata={"observed": str(seval.observed_value)},
            ))
            edges.append(DecisionEvidenceGraphEdge(
                source=f"crit:{seval.criterion_id}",
                target=eval_node_id,
                relationship="EVALUATED_BY",
            ))
            edges.append(DecisionEvidenceGraphEdge(
                source=f"algo:{seval.algorithm_id}",
                target=eval_node_id,
                relationship="ASSESSED_AGAINST",
            ))
            edges.append(DecisionEvidenceGraphEdge(
                source=eval_node_id,
                target=f"summary:{seval.algorithm_id}",
                relationship="CONTRIBUTES_TO",
            ))

        return DecisionEvidenceGraph(nodes=nodes, edges=edges)
