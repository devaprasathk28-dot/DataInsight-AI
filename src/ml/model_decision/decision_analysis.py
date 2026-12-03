"""
Phase 29: Decision Analysis Engine.

Orchestrates full empirical evidence synthesis across P28 experiments, P27 criteria,
and multi-criteria trade-off engines into a canonical EmpiricalDecisionAnalysisRecord.
CRITICAL INVARIANTS:
- No automatic algorithm ranking or selection.
- Generates evidence-backed DecisionAlternatives for human decision-maker review.
- Missing measurements remain UNKNOWN; contradictions remain CONFLICTING.
- All conclusions link back to source evidence and provenance.
"""

from typing import Dict, Any, List, Optional
from datetime import datetime, timezone
import uuid

from src.ml.model_decision.decision_enums import (
    AnalysisStatus,
    EligibilityStatus,
    ComparabilityStatus,
    ResourceDimension,
    RobustnessDimension,
)
from src.ml.model_decision.decision_schemas import (
    EmpiricalDecisionAnalysisRecord,
    DecisionAlternative,
    DecisionEligibilityAssessment,
    ExperimentComparabilityRecord,
    PerformanceSummaryItem,
    UncertaintySummaryItem,
    ResourceSummaryItem,
    FailureSummaryItem,
    RobustnessSummaryItem,
    EmpiricalCriterionEvaluation,
    DecisionTradeoffItem,
    ParetoAnalysisRecord,
    DecisionConflictItem,
)
from src.ml.model_decision.decision_eligibility import DecisionEligibilityEngine
from src.ml.model_decision.experiment_comparability import ExperimentComparabilityEngine
from src.ml.model_decision.performance_synthesis import PerformanceSynthesisEngine
from src.ml.model_decision.uncertainty_synthesis import UncertaintySynthesisEngine
from src.ml.model_decision.resource_tradeoff import ResourceTradeoffEngine
from src.ml.model_decision.failure_synthesis import FailureSynthesisEngine
from src.ml.model_decision.robustness_synthesis import RobustnessSynthesisEngine
from src.ml.model_decision.criterion_evaluation import CriterionEvaluationEngine
from src.ml.model_decision.tradeoff_engine import DecisionTradeoffEngine
from src.ml.model_decision.pareto_analysis import ParetoAnalysisEngine
from src.ml.model_decision.conflict_engine import DecisionConflictEngine
from src.ml.model_decision.evidence_graph import EvidenceGraphEngine
from src.ml.model_decision.provenance_engine import ProvenanceEngine
from src.ml.model_decision.snapshot_engine import SnapshotEngine


class DecisionAnalysisEngine:
    """
    Core synthesis engine for Phase 29.
    """

    @classmethod
    def execute_analysis(
        cls,
        analysis_id: str,
        problem_id: str,
        dataset_id: str,
        dataset_version: str,
        experiment_records: List[Dict[str, Any]],
        bundle_id: Optional[str] = None,
        decision_profile: Optional[Dict[str, Any]] = None,
        requested_metrics: Optional[List[str]] = None,
        pareto_dimensions: Optional[List[str]] = None,
    ) -> EmpiricalDecisionAnalysisRecord:
        """
        Synthesizes candidate experiments into a complete decision analysis record.
        """
        # 1. Evaluate Eligibility
        eligibility_map: Dict[str, DecisionEligibilityAssessment] = {}
        eligible_exps: List[Dict[str, Any]] = []

        for exp in experiment_records:
            exp_id = exp.get("experiment_id", "")
            assessment = DecisionEligibilityEngine.assess_experiment(
                experiment_record=exp,
                expected_dataset_id=dataset_id,
                expected_dataset_version=dataset_version,
                expected_problem_id=problem_id
            )
            eligibility_map[exp_id] = assessment
            if assessment.is_eligible:
                eligible_exps.append(exp)

        # 2. Pairwise Comparability
        comparability_records: List[ExperimentComparabilityRecord] = []
        for i in range(len(experiment_records)):
            for j in range(i + 1, len(experiment_records)):
                comp_rec = ExperimentComparabilityEngine.assess_pair(
                    experiment_records[i], experiment_records[j]
                )
                comparability_records.append(comp_rec)

        # Identify Candidate Algorithms
        algo_set = {
            exp.get("algorithm_id") for exp in experiment_records
            if exp.get("algorithm_id")
        }
        candidate_algorithms = sorted(list(algo_set))

        # Determine Comparison Metrics
        all_metrics_set = set()
        for exp in experiment_records:
            m_res = exp.get("metric_results", {})
            all_metrics_set.update(m_res.keys())
            for fold in exp.get("folds", []):
                all_metrics_set.update((fold.get("metrics") or {}).keys())

        comparison_metrics = requested_metrics or sorted(list(all_metrics_set))

        # 3. Performance & Uncertainty Synthesis
        perf_summaries: List[PerformanceSummaryItem] = []
        unc_summaries: List[UncertaintySummaryItem] = []

        for algo in candidate_algorithms:
            for metric in comparison_metrics:
                perf_item = PerformanceSynthesisEngine.synthesize_algorithm_metric(
                    algorithm_id=algo,
                    metric_name=metric,
                    experiment_records=eligible_exps
                )
                perf_summaries.append(perf_item)

                unc_item = UncertaintySynthesisEngine.synthesize_uncertainty(
                    algorithm_id=algo,
                    metric_name=metric,
                    experiment_records=eligible_exps
                )
                unc_summaries.append(unc_item)

        # 4. Resource Synthesis
        res_summaries: List[ResourceSummaryItem] = []
        for algo in candidate_algorithms:
            for dim in [
                ResourceDimension.TRAINING_TIME,
                ResourceDimension.INFERENCE_TIME,
                ResourceDimension.PEAK_MEMORY,
                ResourceDimension.CPU_TIME
            ]:
                res_item = ResourceTradeoffEngine.synthesize_resource(
                    algorithm_id=algo,
                    dimension=dim,
                    experiment_records=eligible_exps
                )
                res_summaries.append(res_item)

        # 5. Failure Synthesis
        fail_summaries: List[FailureSummaryItem] = []
        for algo in candidate_algorithms:
            fail_item = FailureSynthesisEngine.synthesize_failures(
                algorithm_id=algo,
                experiment_records=experiment_records # include all attempted
            )
            fail_summaries.append(fail_item)

        # 6. Robustness Synthesis
        rob_summaries: List[RobustnessSummaryItem] = []
        for algo in candidate_algorithms:
            for dim in [RobustnessDimension.FOLD_STABILITY]:
                rob_item = RobustnessSynthesisEngine.synthesize_robustness(
                    algorithm_id=algo,
                    dimension=dim,
                    experiment_records=eligible_exps
                )
                rob_summaries.append(rob_item)

        # 7. Criterion Evaluations
        crit_evaluations: List[EmpiricalCriterionEvaluation] = []
        d_prof_id = None
        if decision_profile:
            d_prof_id = decision_profile.get("profile_id")
            for crit in decision_profile.get("criteria", []):
                for algo in candidate_algorithms:
                    ceval = CriterionEvaluationEngine.evaluate_criterion(
                        criterion=crit,
                        algorithm_id=algo,
                        perf_summaries=perf_summaries,
                        res_summaries=res_summaries
                    )
                    crit_evaluations.append(ceval)

        # 8. Trade-off Analysis
        tradeoffs: List[DecisionTradeoffItem] = []
        for i in range(len(candidate_algorithms)):
            for j in range(i + 1, len(candidate_algorithms)):
                t_item = DecisionTradeoffEngine.analyze_pair(
                    algo_a=candidate_algorithms[i],
                    algo_b=candidate_algorithms[j],
                    perf_summaries=perf_summaries,
                    res_summaries=res_summaries
                )
                tradeoffs.append(t_item)

        # 9. Pareto Analysis
        pareto_rec: Optional[ParetoAnalysisRecord] = None
        if len(candidate_algorithms) >= 2:
            pareto_rec = ParetoAnalysisEngine.compute_pareto_frontier(
                algorithm_ids=candidate_algorithms,
                perf_summaries=perf_summaries,
                res_summaries=res_summaries,
                evaluated_dimensions=pareto_dimensions
            )

        # 10. Conflict Detection
        conflicts = DecisionConflictEngine.detect_conflicts(experiment_records)

        # 11. Unresolved Questions
        unresolved: List[str] = []
        for unc in unc_summaries:
            if unc.is_unknown:
                unresolved.append(f"Unmeasured uncertainty for {unc.algorithm_id} on {unc.metric_name}.")
        for res in res_summaries:
            if res.is_unknown:
                unresolved.append(f"Unmeasured resource {res.dimension.value} for {res.algorithm_id}.")
        for c in conflicts:
            unresolved.append(f"Unresolved conflict: {c.description}")

        # 12. Decision Alternatives for Human Reviewer
        alternatives: List[DecisionAlternative] = []
        for algo in candidate_algorithms:
            strengths: List[str] = []
            limits: List[str] = []
            gaps: List[str] = []

            for p in perf_summaries:
                if p.algorithm_id == algo and not p.is_unknown and p.mean_value is not None:
                    strengths.append(f"Measured {p.metric_name}: {p.mean_value:.4f}")
                elif p.algorithm_id == algo and p.is_unknown:
                    gaps.append(f"Metric {p.metric_name} not measured")

            for r in res_summaries:
                if r.algorithm_id == algo and not r.is_unknown and r.observed_value is not None:
                    limits.append(f"Resource {r.dimension.value}: {r.observed_value:.4f} {r.unit}")
                elif r.algorithm_id == algo and r.is_unknown:
                    gaps.append(f"Resource {r.dimension.value} unobserved")

            for f in fail_summaries:
                if f.algorithm_id == algo and f.failed_runs_count > 0:
                    limits.append(f"Recorded {f.failed_runs_count} execution failure(s)")

            # Criteria summary
            crit_matches = [c for c in crit_evaluations if c.algorithm_id == algo]
            sat_count = sum(1 for c in crit_matches if c.status.value == "SATISFIED")
            crit_summary = f"{sat_count}/{len(crit_matches)} criteria satisfied" if crit_matches else "No explicit criteria evaluated"

            # Pareto
            is_pareto = None
            if pareto_rec and algo in pareto_rec.pareto_efficient_algorithms:
                is_pareto = True
            elif pareto_rec and algo in pareto_rec.dominated_algorithms:
                is_pareto = False

            alternatives.append(DecisionAlternative(
                alternative_id=f"ALT-{uuid.uuid4().hex[:6].upper()}",
                algorithm_id=algo,
                empirical_strengths=strengths,
                empirical_limitations=limits,
                evidence_gaps=gaps,
                criteria_alignment_summary=crit_summary,
                is_pareto_efficient=is_pareto
            ))

        # 13. Evidence & Provenance Links
        ev_links = EvidenceGraphEngine.assemble_graph_links(
            experiment_records=experiment_records,
            decision_profile_id=d_prof_id
        )

        prov_link = ProvenanceEngine.generate_provenance_link(
            analysis_id=analysis_id,
            dataset_version=dataset_version,
            phase_27_snapshot_id=d_prof_id,
            phase_28_snapshot_ids=[exp.get("snapshot_id") for exp in experiment_records if exp.get("snapshot_id")]
        )

        # 14. Status
        if not eligible_exps:
            status = AnalysisStatus.INSUFFICIENT_EVIDENCE
        elif conflicts:
            status = AnalysisStatus.CONFLICTING
        else:
            status = AnalysisStatus.COMPLETED

        # 15. Snapshot
        analysis_dict = {
            "candidate_algorithms": candidate_algorithms,
            "comparison_metrics": comparison_metrics,
            "performance_summaries": [p.model_dump() for p in perf_summaries],
            "criterion_evaluations": [c.model_dump() for c in crit_evaluations],
        }

        snap = SnapshotEngine.create_snapshot(
            analysis_id=analysis_id,
            dataset_version=dataset_version,
            experiment_ids=[e.get("experiment_id", "") for e in experiment_records],
            decision_profile_id=d_prof_id,
            analysis_data=analysis_dict
        )

        return EmpiricalDecisionAnalysisRecord(
            analysis_id=analysis_id,
            problem_id=problem_id,
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            bundle_id=bundle_id,
            experiment_ids=[e.get("experiment_id", "") for e in experiment_records],
            decision_profile_id=d_prof_id,
            analysis_status=status,
            candidate_algorithms=candidate_algorithms,
            comparison_metrics=comparison_metrics,
            eligibility_assessments=eligibility_map,
            comparability_records=comparability_records,
            performance_summaries=perf_summaries,
            uncertainty_summaries=unc_summaries,
            resource_summaries=res_summaries,
            failure_summaries=fail_summaries,
            robustness_summaries=rob_summaries,
            criterion_evaluations=crit_evaluations,
            tradeoffs=tradeoffs,
            pareto_analysis=pareto_rec,
            conflicts=conflicts,
            unresolved_questions=unresolved,
            decision_alternatives=alternatives,
            evidence_links=ev_links,
            provenance_links=[prov_link],
            decision_snapshot_id=snap.snapshot_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            updated_at=datetime.now(timezone.utc).isoformat()
        )
