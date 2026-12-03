"""
Phase 16: Benchmark Runner.
End-to-end orchestrator for multi-model cross-validation, Phase 15 robustness benchmarking,
Phase 7 explainability, Pareto trade-off synthesis, and multi-dimensional scorecard generation.
"""

from typing import Dict, List, Any, Optional
import pandas as pd
import numpy as np

from src.ml.benchmarking.benchmark_schema import (
    TASK_REGRESSION, TASK_BINARY, TASK_MULTICLASS, TASK_MULTILABEL,
    PRIMARY_METRICS_BY_TASK, BenchmarkStatus, MANDATORY_BENCHMARK_CAVEATS
)
from src.ml.benchmarking.model_candidate_registry import ModelCandidateRegistry
from src.ml.benchmarking.cv_engine import CVEngine
from src.ml.benchmarking.benchmark_evaluator import BenchmarkEvaluator
from src.ml.benchmarking.model_ranker import ModelRanker
from src.ml.benchmarking.pareto_analyzer import ParetoAnalyzer
from src.ml.experiments.task_detector import TaskDetector
from src.ml.explainability.explainability_engine import ExplainabilityEngine
from src.ml.robustness.robustness_runner import RobustnessRunner


class BenchmarkRunner:
    """Orchestrates comprehensive, evidence-grounded multi-model ML benchmarks."""

    @classmethod
    def run_benchmark(
        cls,
        df_ref: pd.DataFrame,
        df_eval: Optional[pd.DataFrame] = None,
        reference_version_id: str = "DS-0001",
        evaluation_version_id: Optional[str] = None,
        task_type: Optional[str] = None,
        target_column: Optional[str] = None,
        multilabel_cols: Optional[List[str]] = None,
        candidate_models: Optional[List[str]] = None,
        cv_folds: int = 5,
        random_seed: int = 42,
        run_robustness: bool = False,
        run_xai: bool = True
    ) -> Dict[str, Any]:
        """
        Executes a complete multi-model benchmark across specified candidate models.
        """
        # 1. Resolve Task and Target
        if not task_type:
            task_info = TaskDetector.detect_task(df_ref, target_col=target_column, multilabel_cols=multilabel_cols)
            task_type = task_info["task_type"]
            if not target_column and task_info.get("target_columns"):
                target_column = task_info["target_columns"][0]

        if not target_column and task_type != TASK_MULTILABEL:
            target_column = "readiness_tier" if "readiness_tier" in df_ref.columns else df_ref.columns[-1]

        primary_metric = PRIMARY_METRICS_BY_TASK.get(task_type, "F1")

        # 2. Resolve Candidate Models
        all_supported = ModelCandidateRegistry.get_supported_models(task_type)
        if candidate_models:
            active_models = [m for m in candidate_models if m in all_supported]
            if not active_models:
                active_models = all_supported[:3]
        else:
            active_models = all_supported

        # 3. Cross-Validation Evaluation per Candidate
        candidate_evaluations: List[Dict[str, Any]] = []
        all_fold_records: List[Dict[str, Any]] = []

        for model_name in active_models:
            meta = ModelCandidateRegistry.get_model_metadata(task_type, model_name) or {}
            try:
                cv_res = CVEngine.evaluate_model_cv(
                    df=df_ref,
                    model_name=model_name,
                    task_type=task_type,
                    target_col=target_column,
                    multilabel_cols=multilabel_cols,
                    cv_folds=cv_folds,
                    random_seed=random_seed
                )

                agg = BenchmarkEvaluator.aggregate_fold_metrics(cv_res["fold_results"], task_type)

                if agg.get("success"):
                    evidence_q = BenchmarkEvaluator.evaluate_evidence_quality(
                        total_samples=len(df_ref),
                        successful_folds=agg["successful_folds"],
                        total_folds=cv_res["cv_folds_executed"],
                        primary_std=agg["primary_std"]
                    )

                    # Keep fold records for persistence
                    for f in cv_res["fold_results"]:
                        f_rec = dict(f)
                        f_rec["model_name"] = model_name
                        all_fold_records.append(f_rec)

                    eval_item = {
                        "model_name": model_name,
                        "model_family": meta.get("family", "Unknown"),
                        "evaluation_success": True,
                        "primary_metric": primary_metric,
                        "primary_metric_mean": agg["primary_mean"],
                        "primary_metric_std": agg["primary_std"],
                        "primary_ci_95": agg["primary_ci_95"],
                        "cv_stability_status": agg["cv_stability_status"],
                        "evidence_quality": evidence_q,
                        "fit_duration_sec": cv_res["total_fit_time_sec"],
                        "infer_duration_sec": cv_res["total_infer_time_sec"],
                        "metrics_summary": agg["metrics_summary"],
                        "fold_results": cv_res["fold_results"],
                        "robustness_score": None,
                        "worst_case_degradation": None,
                        "robustness_evaluated": False,
                        "diagnostics": None
                    }
                else:
                    eval_item = {
                        "model_name": model_name,
                        "model_family": meta.get("family", "Unknown"),
                        "evaluation_success": False,
                        "primary_metric": primary_metric,
                        "primary_metric_mean": 0.0,
                        "primary_metric_std": 0.0,
                        "primary_ci_95": [0.0, 0.0],
                        "cv_stability_status": "EVALUATION_FAILURE",
                        "evidence_quality": "INSUFFICIENT_EVIDENCE",
                        "fit_duration_sec": 0.0,
                        "infer_duration_sec": 0.0,
                        "metrics_summary": {},
                        "fold_results": cv_res["fold_results"],
                        "robustness_score": None,
                        "worst_case_degradation": None,
                        "robustness_evaluated": False,
                        "diagnostics": agg.get("error", "Fold evaluation failed.")
                    }

            except Exception as e:
                eval_item = {
                    "model_name": model_name,
                    "model_family": meta.get("family", "Unknown"),
                    "evaluation_success": False,
                    "primary_metric": primary_metric,
                    "primary_metric_mean": 0.0,
                    "primary_metric_std": 0.0,
                    "primary_ci_95": [0.0, 0.0],
                    "cv_stability_status": "EVALUATION_FAILURE",
                    "evidence_quality": "INSUFFICIENT_EVIDENCE",
                    "fit_duration_sec": 0.0,
                    "infer_duration_sec": 0.0,
                    "metrics_summary": {},
                    "fold_results": [],
                    "robustness_score": None,
                    "worst_case_degradation": None,
                    "robustness_evaluated": False,
                    "diagnostics": f"Fatal model execution error: {str(e)}"
                }

            candidate_evaluations.append(eval_item)

        # 4. Optional Phase 15 Robustness Benchmarking
        if run_robustness:
            for item in candidate_evaluations:
                if item.get("evaluation_success"):
                    try:
                        rob_bench = RobustnessRunner.run_benchmark(
                            df_ref=df_ref,
                            df_eval=df_eval,
                            model_name=item["model_name"],
                            task_type=task_type,
                            target_column=target_column,
                            multilabel_cols=multilabel_cols,
                            n_bootstrap=500,
                            random_seed=random_seed
                        )
                        item["robustness_score"] = rob_bench.get("robustness_score")
                        item["worst_case_degradation"] = rob_bench.get("worst_case", {}).get("max_degradation_pct")
                        item["worst_case_scenario"] = rob_bench.get("worst_case", {}).get("scenario")
                        item["worst_case_intensity"] = rob_bench.get("worst_case", {}).get("intensity")
                        item["strongest_scenario"] = rob_bench.get("strongest_scenario")
                        item["weakest_scenario"] = rob_bench.get("weakest_scenario")
                        item["scenario_scores"] = rob_bench.get("scenario_scores", {})
                        item["robustness_evaluated"] = True
                    except Exception:
                        item["robustness_evaluated"] = False

        # 5. Rank Models & Assign Recommendations
        ranked_candidates = ModelRanker.rank_models(candidate_evaluations, primary_metric=primary_metric)
        recommendation_info = ModelRanker.generate_recommendation_narrative(
            ranked_candidates=ranked_candidates,
            task_type=task_type,
            primary_metric=primary_metric
        )

        # 6. Matched Fold Comparisons Against Top Candidate
        top_model = ranked_candidates[0] if ranked_candidates else None
        if top_model and top_model.get("evaluation_success"):
            top_folds = top_model.get("fold_results", [])
            for c in ranked_candidates[1:]:
                if c.get("evaluation_success"):
                    c_folds = c.get("fold_results", [])
                    c["comparison_with_leader"] = BenchmarkEvaluator.compute_fold_paired_difference(
                        folds_a=top_folds,
                        folds_b=c_folds,
                        metric_name=primary_metric
                    )

        # 7. Pareto Frontier & Trade-Off Analysis
        pareto_analysis = ParetoAnalyzer.compute_pareto_frontier(
            ranked_candidates=ranked_candidates,
            primary_metric=primary_metric
        )

        # Update candidates with Pareto tags
        for c in ranked_candidates:
            if c["model_name"] in pareto_analysis.get("pareto_efficient_models", []):
                c["pareto_status"] = "PARETO_EFFICIENT"
            elif c["model_name"] in pareto_analysis.get("dominated_models", []):
                c["pareto_status"] = "DOMINATED"
            else:
                c["pareto_status"] = "NOT_EVALUATED"

        # 8. Unified XAI for Recommended Model
        xai_importance: Optional[List[Dict[str, Any]]] = None
        if run_xai and top_model and top_model.get("evaluation_success"):
            try:
                # Instantiate fresh model and fit on full reference data for global XAI
                full_model = ModelCandidateRegistry.instantiate_model(task_type, top_model["model_name"], random_seed)
                if task_type == TASK_MULTILABEL:
                    m_cols = multilabel_cols or [c for c in df_ref.columns if c.startswith("risk_") or c.startswith("label_")]
                    feat_cols = [c for c in df_ref.columns if c not in m_cols]
                    X_full = df_ref[feat_cols].copy()
                    Y_full = df_ref[m_cols].fillna(0).values
                else:
                    feat_cols = [c for c in df_ref.columns if c != target_column]
                    X_full = df_ref[feat_cols].copy()
                    Y_full = df_ref[target_column].copy().values

                # Simple clean numeric matrix for XAI
                for c in feat_cols:
                    if X_full[c].dtype.kind in ["O", "b", "S", "U", "category"]:
                        X_full[c] = pd.factorize(X_full[c].astype(str))[0]
                X_full = X_full.fillna(0)

                full_model.fit(X_full.values, Y_full)
                xai_importance = ExplainabilityEngine.compute_global_importance(full_model, feat_cols)
            except Exception:
                xai_importance = None

        # 9. Overall Benchmark Status
        successful_cnt = sum(1 for c in ranked_candidates if c.get("evaluation_success"))
        if successful_cnt == len(ranked_candidates):
            bench_status = BenchmarkStatus.COMPLETED.value
        elif successful_cnt > 0:
            bench_status = BenchmarkStatus.PARTIAL_SUCCESS.value
        else:
            bench_status = BenchmarkStatus.FAILED.value

        return {
            "reference_version_id": reference_version_id,
            "evaluation_version_id": evaluation_version_id,
            "task_type": task_type,
            "target_column": target_column,
            "primary_metric": primary_metric,
            "candidate_count": len(ranked_candidates),
            "successful_candidates": successful_cnt,
            "benchmark_status": bench_status,
            "recommended_model": recommendation_info.get("recommended_model"),
            "recommendation": recommendation_info,
            "candidate_models": ranked_candidates,
            "all_fold_records": all_fold_records,
            "pareto_analysis": pareto_analysis,
            "xai_importance": xai_importance,
            "caveats": MANDATORY_BENCHMARK_CAVEATS
        }
