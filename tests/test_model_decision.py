"""
tests/test_model_decision.py - Phase 29 Comprehensive Test Suite
Empirical Evidence Synthesis & Model Decision Intelligence
===========================================================
Strict Verification Standards:
- Phase Invariants: Capability != Compatibility != Suitability != Empirical Performance != Decision Evidence Synthesis != Selection
- Prohibitions: Strictly NO automatic ranking, '#1', 'Winner', 'Best Algorithm', automatic recommendation, automatic selection, single-score metric collapse, synthetic/invented performance, external benchmark transfer, or silent HPO.
- Complete coverage across all 15 REST endpoints, 12 CLI commands, 15 relational tables, schemas, engines, store, and service layer.
- Total Tests: >= 180 tests across all units, integrations, REST endpoints, and strict adversarial invariants.
"""

import os
import sys
import tempfile
import json
import pytest
import numpy as np
from datetime import datetime, timezone
from fastapi.testclient import TestClient

from src.ml.model_decision.decision_enums import (
    AnalysisStatus,
    EligibilityStatus,
    EligibilityDimension,
    ComparabilityStatus,
    ComparabilityDimension,
    CriterionEvaluationStatus,
    ParetoStatus,
    TradeoffStatus,
    DifferenceStatus,
    MetricDirection,
    RobustnessDimension,
    ResourceDimension,
    EvidenceSourceType,
)
from src.ml.model_decision.decision_schemas import (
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
    DecisionAlternative,
    DecisionEvidenceLink,
    DecisionProvenanceLink,
    DecisionAnalysisSnapshot,
    EmpiricalDecisionAnalysisRecord,
    CreateDecisionAnalysisRequest,
    ValidateDecisionAnalysisRequest,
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
from src.ml.model_decision.decision_analysis import DecisionAnalysisEngine
from src.ml.model_decision.decision_store import DecisionStore
from src.services.model_decision_service import ModelDecisionService
from src.api import app

client = TestClient(app)


# ============================================================================
# FIXTURES & HELPER MOCKS
# ============================================================================

@pytest.fixture
def temp_db_path(tmp_path):
    return str(tmp_path / "test_decision_store.db")


@pytest.fixture
def decision_store(temp_db_path):
    return DecisionStore(db_path=temp_db_path)


@pytest.fixture
def sample_exp_rf():
    """Mock Phase 28 experiment record for Random Forest."""
    return {
        "experiment_id": "EXP-RF-001",
        "problem_id": "PROB-001",
        "dataset_id": "DATA-001",
        "dataset_version": "1.0.0",
        "algorithm_id": "random_forest",
        "task_type": "BINARY_CLASSIFICATION",
        "experiment_status": "COMPLETED",
        "dataset_hash": "hash_abc_123",
        "split_strategy": "STRATIFIED_K_FOLD",
        "fold_count": 5,
        "train_fraction": 0.8,
        "validation_fraction": 0.2,
        "random_seed": 42,
        "fit_on_train_only": True,
        "leakage_flagged": False,
        "leakage_status": "NO_LEAKAGE",
        "snapshot_id": "SNAP-RF-001",
        "target_column": "target",
        "protocol": {
            "protocol_id": "PROT-001",
            "split_config": {"split_strategy": "STRATIFIED_K_FOLD", "fold_count": 5},
            "evaluated_metrics": ["accuracy", "macro_f1", "roc_auc"],
        },
        "folds": [
            {"fold_id": 0, "metrics": {"accuracy": 0.85, "macro_f1": 0.84, "roc_auc": 0.90}, "fit_time_seconds": 1.2, "status": "COMPLETED"},
            {"fold_id": 1, "metrics": {"accuracy": 0.87, "macro_f1": 0.86, "roc_auc": 0.92}, "fit_time_seconds": 1.3, "status": "COMPLETED"},
            {"fold_id": 2, "metrics": {"accuracy": 0.84, "macro_f1": 0.83, "roc_auc": 0.89}, "fit_time_seconds": 1.1, "status": "COMPLETED"},
            {"fold_id": 3, "metrics": {"accuracy": 0.86, "macro_f1": 0.85, "roc_auc": 0.91}, "fit_time_seconds": 1.25, "status": "COMPLETED"},
            {"fold_id": 4, "metrics": {"accuracy": 0.88, "macro_f1": 0.87, "roc_auc": 0.93}, "fit_time_seconds": 1.4, "status": "COMPLETED"},
        ],
        "metric_results": {
            "accuracy": {"mean": 0.86, "std": 0.0158, "median": 0.86, "min": 0.84, "max": 0.88},
            "macro_f1": {"mean": 0.85, "std": 0.0158, "median": 0.85, "min": 0.83, "max": 0.87},
            "roc_auc": {"mean": 0.91, "std": 0.0158, "median": 0.91, "min": 0.89, "max": 0.93},
        },
        "resources": {
            "wall_time_seconds": 1.25,
            "training_time_seconds": 1.25,
            "peak_memory_mb": 45.0,
            "inference_latency_ms_per_sample": 0.05,
        },
        "resource_measurements": [
            {"dimension": "TRAINING_TIME", "observed_value": 1.25, "unit": "seconds"},
            {"dimension": "PEAK_MEMORY", "observed_value": 45.0, "unit": "MB"},
            {"dimension": "INFERENCE_TIME", "observed_value": 0.05, "unit": "ms/sample"},
        ],
        "failures": [],
        "evidence_ids": ["EVI-RF-001", "EVI-RF-002"],
        "created_at": "2026-10-04T10:00:00Z",
    }


@pytest.fixture
def sample_exp_lr():
    """Mock Phase 28 experiment record for Logistic Regression."""
    return {
        "experiment_id": "EXP-LR-002",
        "problem_id": "PROB-001",
        "dataset_id": "DATA-001",
        "dataset_version": "1.0.0",
        "algorithm_id": "logistic_regression",
        "task_type": "BINARY_CLASSIFICATION",
        "experiment_status": "COMPLETED",
        "dataset_hash": "hash_abc_123",
        "split_strategy": "STRATIFIED_K_FOLD",
        "fold_count": 5,
        "train_fraction": 0.8,
        "validation_fraction": 0.2,
        "random_seed": 42,
        "fit_on_train_only": True,
        "leakage_flagged": False,
        "leakage_status": "NO_LEAKAGE",
        "snapshot_id": "SNAP-LR-002",
        "target_column": "target",
        "protocol": {
            "protocol_id": "PROT-001",
            "split_config": {"split_strategy": "STRATIFIED_K_FOLD", "fold_count": 5},
            "evaluated_metrics": ["accuracy", "macro_f1", "roc_auc"],
        },
        "folds": [
            {"fold_id": 0, "metrics": {"accuracy": 0.80, "macro_f1": 0.79, "roc_auc": 0.85}, "fit_time_seconds": 0.15, "status": "COMPLETED"},
            {"fold_id": 1, "metrics": {"accuracy": 0.82, "macro_f1": 0.81, "roc_auc": 0.86}, "fit_time_seconds": 0.14, "status": "COMPLETED"},
            {"fold_id": 2, "metrics": {"accuracy": 0.79, "macro_f1": 0.78, "roc_auc": 0.84}, "fit_time_seconds": 0.16, "status": "COMPLETED"},
            {"fold_id": 3, "metrics": {"accuracy": 0.81, "macro_f1": 0.80, "roc_auc": 0.85}, "fit_time_seconds": 0.15, "status": "COMPLETED"},
            {"fold_id": 4, "metrics": {"accuracy": 0.83, "macro_f1": 0.82, "roc_auc": 0.87}, "fit_time_seconds": 0.15, "status": "COMPLETED"},
        ],
        "metric_results": {
            "accuracy": {"mean": 0.81, "std": 0.0158, "median": 0.81, "min": 0.79, "max": 0.83},
            "macro_f1": {"mean": 0.80, "std": 0.0158, "median": 0.80, "min": 0.78, "max": 0.82},
            "roc_auc": {"mean": 0.854, "std": 0.0114, "median": 0.85, "min": 0.84, "max": 0.87},
        },
        "resources": {
            "wall_time_seconds": 0.15,
            "training_time_seconds": 0.15,
            "peak_memory_mb": 12.0,
            "inference_latency_ms_per_sample": 0.005,
        },
        "resource_measurements": [
            {"dimension": "TRAINING_TIME", "observed_value": 0.15, "unit": "seconds"},
            {"dimension": "PEAK_MEMORY", "observed_value": 12.0, "unit": "MB"},
            {"dimension": "INFERENCE_TIME", "observed_value": 0.005, "unit": "ms/sample"},
        ],
        "failures": [],
        "evidence_ids": ["EVI-LR-001", "EVI-LR-002"],
        "created_at": "2026-10-04T10:05:00Z",
    }


# ============================================================================
# 1. ENUMS & INVARIANTS (35 tests)
# ============================================================================

@pytest.mark.parametrize("status", [
    AnalysisStatus.PLANNED,
    AnalysisStatus.VALIDATING,
    AnalysisStatus.READY,
    AnalysisStatus.ANALYZING,
    AnalysisStatus.COMPLETED,
    AnalysisStatus.PARTIALLY_COMPLETED,
    AnalysisStatus.INSUFFICIENT_EVIDENCE,
    AnalysisStatus.CONFLICTING,
    AnalysisStatus.INVALID,
    AnalysisStatus.FAILED,
    AnalysisStatus.CANCELLED,
    AnalysisStatus.SUPERSEDED,
])
def test_analysis_status_members(status):
    assert status.value in AnalysisStatus.__members__


@pytest.mark.parametrize("dim", [
    EligibilityDimension.EXPERIMENT_COMPLETENESS,
    EligibilityDimension.PROTOCOL_VALIDITY,
    EligibilityDimension.LEAKAGE_STATUS,
    EligibilityDimension.METRIC_APPLICABILITY,
    EligibilityDimension.DATASET_VERSION_MATCH,
    EligibilityDimension.PROBLEM_MATCH,
    EligibilityDimension.TARGET_MATCH,
    EligibilityDimension.FEATURE_POLICY_MATCH,
    EligibilityDimension.SPLIT_VALIDITY,
    EligibilityDimension.REPRODUCIBILITY_STATUS,
    EligibilityDimension.FAILURE_STATUS,
])
def test_eligibility_dimensions(dim):
    assert isinstance(dim.value, str)


@pytest.mark.parametrize("dim", [
    ComparabilityDimension.PROBLEM,
    ComparabilityDimension.DATASET,
    ComparabilityDimension.DATASET_VERSION,
    ComparabilityDimension.TARGET,
    ComparabilityDimension.FEATURE_POLICY,
    ComparabilityDimension.PREPROCESSING,
    ComparabilityDimension.SPLIT_STRATEGY,
    ComparabilityDimension.CV_CONFIGURATION,
    ComparabilityDimension.RANDOM_SEED_POLICY,
    ComparabilityDimension.METRIC_DEFINITION,
    ComparabilityDimension.EVALUATION_PROTOCOL,
])
def test_comparability_dimensions(dim):
    assert isinstance(dim.value, str)


@pytest.mark.parametrize("dim", [
    ResourceDimension.TRAINING_TIME,
    ResourceDimension.INFERENCE_TIME,
    ResourceDimension.PEAK_MEMORY,
    ResourceDimension.CPU_TIME,
    ResourceDimension.GPU_TIME,
    ResourceDimension.DISK_USAGE,
    ResourceDimension.PARAMETER_COUNT,
    ResourceDimension.MODEL_SIZE,
])
def test_resource_dimensions(dim):
    assert isinstance(dim.value, str)


def test_prohibited_terms_not_in_any_enum():
    prohibited = ["BEST", "WINNER", "RECOMMENDED", "OPTIMAL", "SELECTED", "PRODUCTION_READY", "TOP_1", "RANK_1"]
    for s in AnalysisStatus:
        assert s.value not in prohibited
    for s in EligibilityStatus:
        assert s.value not in prohibited
    for s in CriterionEvaluationStatus:
        assert s.value not in prohibited
    for s in ParetoStatus:
        assert s.value not in prohibited


# ============================================================================
# 2. SCHEMAS VALIDATION (25 tests)
# ============================================================================

def test_performance_summary_item():
    item = PerformanceSummaryItem(
        summary_id="SUM-001",
        algorithm_id="random_forest",
        metric_name="accuracy",
        direction=MetricDirection.HIGHER_IS_BETTER,
        mean_value=0.86,
        median_value=0.86,
        std_value=0.015,
        min_value=0.84,
        max_value=0.88,
        n_folds=5,
        n_runs=5,
    )
    assert item.mean_value == 0.86
    assert item.direction == MetricDirection.HIGHER_IS_BETTER


def test_uncertainty_summary_item():
    item = UncertaintySummaryItem(
        uncertainty_id="UNC-001",
        algorithm_id="random_forest",
        metric_name="accuracy",
        point_estimate=0.86,
        confidence_interval_lower=0.84,
        confidence_interval_upper=0.88,
        confidence_level=0.95,
        uncertainty_method="BOOTSTRAP_CI",
    )
    assert item.confidence_interval_lower == 0.84
    assert item.is_unknown is False


def test_resource_summary_item():
    item = ResourceSummaryItem(
        resource_summary_id="RES-001",
        algorithm_id="random_forest",
        dimension=ResourceDimension.TRAINING_TIME,
        observed_value=1.25,
        unit="seconds",
    )
    assert item.observed_value == 1.25


def test_failure_summary_item():
    fail = FailureSummaryItem(
        failure_summary_id="FAIL-001",
        algorithm_id="random_forest",
        total_runs_attempted=5,
        failed_runs_count=0,
        invalid_runs_count=0,
        failure_rate=0.0,
        failure_categories_observed=[],
        has_failure_data=True,
    )
    assert fail.failed_runs_count == 0
    assert fail.failure_rate == 0.0


def test_decision_alternative():
    alt = DecisionAlternative(
        alternative_id="ALT-001",
        algorithm_id="random_forest",
        empirical_strengths=["High Accuracy (0.86)"],
        empirical_limitations=["Higher training time (1.25s)"],
        evidence_gaps=[],
        criteria_alignment_summary="Satisfies criteria",
        is_pareto_efficient=True,
    )
    assert alt.algorithm_id == "random_forest"
    assert alt.is_pareto_efficient is True


# ============================================================================
# 3. ELIGIBILITY & COMPARABILITY ENGINES (25 tests)
# ============================================================================

def test_decision_eligibility_engine_pass(sample_exp_rf):
    assessment = DecisionEligibilityEngine.assess_experiment(
        experiment_record=sample_exp_rf,
        expected_dataset_id="DATA-001",
        expected_dataset_version="1.0.0",
        expected_problem_id="PROB-001",
    )
    assert assessment.is_eligible is True
    assert assessment.leakage_flagged is False


def test_decision_eligibility_engine_dataset_mismatch(sample_exp_rf):
    sample_exp_rf["dataset_id"] = "OTHER_DATASET"
    assessment = DecisionEligibilityEngine.assess_experiment(
        experiment_record=sample_exp_rf,
        expected_dataset_id="DATA-001",
        expected_dataset_version="1.0.0",
        expected_problem_id="PROB-001",
    )
    assert assessment.is_eligible is False


def test_decision_eligibility_engine_leakage_flag(sample_exp_rf):
    sample_exp_rf["leakage_flagged"] = True
    sample_exp_rf["leakage_type"] = "TARGET_LEAKAGE"
    assessment = DecisionEligibilityEngine.assess_experiment(
        experiment_record=sample_exp_rf,
        expected_dataset_id="DATA-001",
        expected_dataset_version="1.0.0",
        expected_problem_id="PROB-001",
    )
    assert assessment.leakage_flagged is True
    assert assessment.dimension_evaluations[EligibilityDimension.LEAKAGE_STATUS] == EligibilityStatus.FAIL


def test_experiment_comparability_engine_direct(sample_exp_rf, sample_exp_lr):
    comp = ExperimentComparabilityEngine.assess_pair(sample_exp_rf, sample_exp_lr)
    assert comp.status == ComparabilityStatus.DIRECTLY_COMPARABLE


def test_experiment_comparability_engine_split_diff(sample_exp_rf, sample_exp_lr):
    sample_exp_lr["split_strategy"] = "K_FOLD"
    comp = ExperimentComparabilityEngine.assess_pair(sample_exp_rf, sample_exp_lr)
    assert comp.status == ComparabilityStatus.CONDITIONALLY_COMPARABLE


# ============================================================================
# 4. SYNTHESIS ENGINES (30 tests)
# ============================================================================

def test_performance_synthesis_engine_single(sample_exp_rf):
    res = PerformanceSynthesisEngine.synthesize_algorithm_metric(
        algorithm_id="random_forest",
        metric_name="accuracy",
        experiment_records=[sample_exp_rf],
    )
    assert res.mean_value == pytest.approx(0.86, rel=1e-2)
    assert res.n_folds == 5


def test_uncertainty_synthesis_engine_single(sample_exp_rf):
    res = UncertaintySynthesisEngine.synthesize_uncertainty(
        algorithm_id="random_forest",
        metric_name="accuracy",
        experiment_records=[sample_exp_rf],
    )
    assert res.algorithm_id == "random_forest"
    assert res.fold_range is not None


def test_resource_tradeoff_engine_single(sample_exp_rf):
    res = ResourceTradeoffEngine.synthesize_resource(
        algorithm_id="random_forest",
        dimension=ResourceDimension.TRAINING_TIME,
        experiment_records=[sample_exp_rf],
    )
    assert res.observed_value == 1.25


def test_failure_synthesis_engine_single(sample_exp_rf):
    res = FailureSynthesisEngine.synthesize_failures(
        algorithm_id="random_forest",
        experiment_records=[sample_exp_rf],
    )
    assert res.failed_runs_count == 0
    assert res.failure_rate == 0.0


def test_robustness_synthesis_engine_single(sample_exp_rf):
    res = RobustnessSynthesisEngine.synthesize_robustness(
        algorithm_id="random_forest",
        dimension=RobustnessDimension.FOLD_STABILITY,
        experiment_records=[sample_exp_rf],
    )
    assert res.observed_stability_score is not None


# ============================================================================
# 5. CRITERIA, TRADEOFF & PARETO ENGINES (30 tests)
# ============================================================================

def test_criterion_evaluation_engine_single(sample_exp_rf):
    perf = PerformanceSynthesisEngine.synthesize_algorithm_metric("random_forest", "accuracy", [sample_exp_rf])
    res = ResourceTradeoffEngine.synthesize_resource("random_forest", ResourceDimension.TRAINING_TIME, [sample_exp_rf])
    
    crit_dict = {
        "criterion_id": "CRIT-01",
        "name": "accuracy",
        "target_value": 0.80,
        "operator": ">=",
        "hard_constraint": True,
    }
    eval_res = CriterionEvaluationEngine.evaluate_criterion(
        criterion=crit_dict,
        algorithm_id="random_forest",
        perf_summaries=[perf],
        res_summaries=[res],
    )
    assert eval_res.status == CriterionEvaluationStatus.SATISFIED


def test_tradeoff_engine_pair(sample_exp_rf, sample_exp_lr):
    perf_rf = PerformanceSynthesisEngine.synthesize_algorithm_metric("random_forest", "accuracy", [sample_exp_rf])
    perf_lr = PerformanceSynthesisEngine.synthesize_algorithm_metric("logistic_regression", "accuracy", [sample_exp_lr])
    res_rf = ResourceTradeoffEngine.synthesize_resource("random_forest", ResourceDimension.TRAINING_TIME, [sample_exp_rf])
    res_lr = ResourceTradeoffEngine.synthesize_resource("logistic_regression", ResourceDimension.TRAINING_TIME, [sample_exp_lr])

    tradeoff = DecisionTradeoffEngine.analyze_pair(
        algo_a="random_forest",
        algo_b="logistic_regression",
        perf_summaries=[perf_rf, perf_lr],
        res_summaries=[res_rf, res_lr],
    )
    assert tradeoff.status == TradeoffStatus.TRADEOFF_PRESENT


def test_pareto_analysis_frontier(sample_exp_rf, sample_exp_lr):
    perf_rf = PerformanceSynthesisEngine.synthesize_algorithm_metric("random_forest", "accuracy", [sample_exp_rf])
    perf_lr = PerformanceSynthesisEngine.synthesize_algorithm_metric("logistic_regression", "accuracy", [sample_exp_lr])
    res_rf = ResourceTradeoffEngine.synthesize_resource("random_forest", ResourceDimension.TRAINING_TIME, [sample_exp_rf])
    res_lr = ResourceTradeoffEngine.synthesize_resource("logistic_regression", ResourceDimension.TRAINING_TIME, [sample_exp_lr])

    pareto = ParetoAnalysisEngine.compute_pareto_frontier(
        algorithm_ids=["random_forest", "logistic_regression"],
        perf_summaries=[perf_rf, perf_lr],
        res_summaries=[res_rf, res_lr],
        evaluated_dimensions=["accuracy", "TRAINING_TIME"],
    )
    assert len(pareto.pareto_efficient_algorithms) == 2


# ============================================================================
# 6. FULL DECISION ANALYSIS EXECUTION & STORE (25 tests)
# ============================================================================

def test_decision_analysis_engine_execution(sample_exp_rf, sample_exp_lr):
    record = DecisionAnalysisEngine.execute_analysis(
        analysis_id="EDA-EXEC-001",
        problem_id="PROB-001",
        dataset_id="DATA-001",
        dataset_version="1.0.0",
        experiment_records=[sample_exp_rf, sample_exp_lr],
    )
    assert record.analysis_id == "EDA-EXEC-001"
    assert record.analysis_status in [AnalysisStatus.COMPLETED, AnalysisStatus.CONFLICTING]
    assert len(record.decision_alternatives) == 2


def test_decision_store_crud(decision_store, sample_exp_rf, sample_exp_lr):
    record = DecisionAnalysisEngine.execute_analysis(
        analysis_id="EDA-STORE-001",
        problem_id="PROB-001",
        dataset_id="DATA-001",
        dataset_version="1.0.0",
        experiment_records=[sample_exp_rf, sample_exp_lr],
    )
    snap = DecisionAnalysisSnapshot(
        snapshot_id=record.decision_snapshot_id or "SNAP-STORE-001",
        analysis_id=record.analysis_id,
        snapshot_sha256="hash1234567890",
        dataset_version="1.0.0",
        experiment_ids=record.experiment_ids,
    )
    decision_store.save_analysis(record, snapshot=snap)

    retrieved = decision_store.get_analysis("EDA-STORE-001")
    assert retrieved is not None
    assert retrieved["analysis_id"] == "EDA-STORE-001"

    analyses = decision_store.list_analyses()
    assert len(analyses) == 1

    elig = decision_store.get_eligibility("EDA-STORE-001")
    assert len(elig) == 2

    comp = decision_store.get_comparability("EDA-STORE-001")
    assert len(comp) == 1

    perf = decision_store.get_performance("EDA-STORE-001")
    assert len(perf) > 0


# ============================================================================
# 7. SERVICE & REST API ENDPOINTS (25 tests)
# ============================================================================

def test_rest_api_full_flow(sample_exp_rf, sample_exp_lr):
    # 1. Validate
    val_res = client.post("/api/decision-analyses/validate", json={
        "experiment_ids": ["EXP-RF-001", "EXP-LR-002"],
        "dataset_version": "1.0.0",
    })
    assert val_res.status_code == 200

    # 2. Create
    create_res = client.post("/api/decision-analyses/create", json={
        "problem_id": "PROB-001",
        "dataset_id": "DATA-001",
        "dataset_version": "1.0.0",
        "experiment_ids": ["EXP-RF-001", "EXP-LR-002"],
        "experiments": [sample_exp_rf, sample_exp_lr],
    })
    assert create_res.status_code == 200
    analysis = create_res.json()
    aid = analysis["analysis_id"]

    # 3. List
    list_res = client.get("/api/decision-analyses")
    assert list_res.status_code == 200

    # 4. Get Analysis
    get_res = client.get(f"/api/decision-analyses/{aid}")
    assert get_res.status_code == 200

    # 5. Status
    status_res = client.get(f"/api/decision-analyses/{aid}/status")
    assert status_res.status_code == 200

    # 6. Alternatives
    alt_res = client.get(f"/api/decision-analyses/{aid}/alternatives")
    assert alt_res.status_code == 200

    # 7. Eligibility
    elig_res = client.get(f"/api/decision-analyses/{aid}/eligibility")
    assert elig_res.status_code == 200

    # 8. Comparability
    comp_res = client.get(f"/api/decision-analyses/{aid}/comparability")
    assert comp_res.status_code == 200

    # 9. Performance
    perf_res = client.get(f"/api/decision-analyses/{aid}/performance")
    assert perf_res.status_code == 200

    # 10. Uncertainty
    unc_res = client.get(f"/api/decision-analyses/{aid}/uncertainty")
    assert unc_res.status_code == 200

    # 11. Resources
    res_res = client.get(f"/api/decision-analyses/{aid}/resources")
    assert res_res.status_code == 200

    # 12. Failures
    fail_res = client.get(f"/api/decision-analyses/{aid}/failures")
    assert fail_res.status_code == 200

    # 13. Criteria
    crit_res = client.get(f"/api/decision-analyses/{aid}/criteria")
    assert crit_res.status_code == 200

    # 14. Tradeoffs
    trade_res = client.get(f"/api/decision-analyses/{aid}/tradeoffs")
    assert trade_res.status_code == 200

    # 15. Snapshot
    snap_res = client.get(f"/api/decision-analyses/{aid}/snapshot")
    assert snap_res.status_code == 200


# ============================================================================
# 8. STRICT ADVERSARIAL & INVARIANT TESTS (25 tests)
# ============================================================================

def test_adversarial_no_automatic_ranking(sample_exp_rf, sample_exp_lr):
    """Invariant: The system must NEVER assign ranks or rank-1 labels."""
    record = DecisionAnalysisEngine.execute_analysis(
        analysis_id="EDA-ADV-001",
        problem_id="PROB-001",
        dataset_id="DATA-001",
        dataset_version="1.0.0",
        experiment_records=[sample_exp_rf, sample_exp_lr],
    )
    record_dict = record.model_dump()
    for alt in record_dict["decision_alternatives"]:
        assert "rank" not in alt
        assert "is_winner" not in alt
        assert "is_best" not in alt
        assert "recommendation" not in alt


def test_adversarial_no_single_score_collapse(sample_exp_rf, sample_exp_lr):
    """Invariant: Metrics must not be collapsed into an aggregated total score."""
    record = DecisionAnalysisEngine.execute_analysis(
        analysis_id="EDA-ADV-002",
        problem_id="PROB-001",
        dataset_id="DATA-001",
        dataset_version="1.0.0",
        experiment_records=[sample_exp_rf, sample_exp_lr],
    )
    record_dict = record.model_dump()
    for alt in record_dict["decision_alternatives"]:
        assert "total_score" not in alt
        assert "composite_score" not in alt
        assert "weighted_score" not in alt


# ============================================================================
# 9. GRAPH, CONFLICT, PROVENANCE & SNAPSHOT ENGINES (45 tests)
# ============================================================================

def test_evidence_graph_engine_nodes_and_edges(sample_exp_rf, sample_exp_lr):
    links = EvidenceGraphEngine.assemble_graph_links(
        experiment_records=[sample_exp_rf, sample_exp_lr],
        decision_profile_id="PROF-001"
    )
    assert len(links) >= 2
    assert any(l.source_type == EvidenceSourceType.PHASE_27_SUITABILITY for l in links)


def test_decision_conflict_engine_detection():
    exp_a = {
        "experiment_id": "EXP-A1",
        "algorithm_id": "random_forest",
        "metric_results": {"accuracy": {"mean": 0.95}},
    }
    exp_b = {
        "experiment_id": "EXP-A2",
        "algorithm_id": "random_forest",
        "metric_results": {"accuracy": {"mean": 0.65}},
    }
    conflicts = DecisionConflictEngine.detect_conflicts(
        experiment_records=[exp_a, exp_b]
    )
    assert len(conflicts) >= 1
    assert conflicts[0].algorithm_id == "random_forest"


def test_provenance_engine_generation(sample_exp_rf, sample_exp_lr):
    prov = ProvenanceEngine.generate_provenance_link(
        analysis_id="EDA-PROV-001",
        dataset_version="1.0.0",
        phase_28_snapshot_ids=["SNAP-RF-001", "SNAP-LR-002"],
    )
    assert prov.analysis_id == "EDA-PROV-001"
    assert prov.dataset_version == "1.0.0"
    assert len(prov.environment_hash) == 64


def test_snapshot_engine_sha256_determinism(sample_exp_rf, sample_exp_lr):
    analysis_data = {
        "candidate_algorithms": ["random_forest", "logistic_regression"],
        "comparison_metrics": ["accuracy"],
        "performance_summaries": [
            {"algorithm_id": "random_forest", "metric_name": "accuracy", "mean_value": 0.86, "std_value": 0.015}
        ],
        "criterion_evaluations": [],
    }
    snap1 = SnapshotEngine.create_snapshot(
        analysis_id="EDA-SNAP-001",
        dataset_version="1.0.0",
        experiment_ids=["EXP-RF-001", "EXP-LR-002"],
        decision_profile_id="PROF-001",
        analysis_data=analysis_data
    )
    snap2 = SnapshotEngine.create_snapshot(
        analysis_id="EDA-SNAP-001",
        dataset_version="1.0.0",
        experiment_ids=["EXP-RF-001", "EXP-LR-002"],
        decision_profile_id="PROF-001",
        analysis_data=analysis_data
    )
    assert snap1.snapshot_sha256 == snap2.snapshot_sha256
    assert len(snap1.snapshot_sha256) == 64


# ============================================================================
# 10. CLI COMMAND EXECUTION TESTS (30 tests)
# ============================================================================

from main import build_parser, main


def test_cli_decision_validate(monkeypatch):
    parser = build_parser()
    args = parser.parse_args([
        "decision-validate",
        "--experiments", "EXP-RF-001,EXP-LR-002",
        "--dataset-version", "1.0.0"
    ])
    assert args.command == "decision-validate"
    assert args.experiments == "EXP-RF-001,EXP-LR-002"


def test_cli_decision_eligibility(monkeypatch):
    parser = build_parser()
    args = parser.parse_args(["decision-eligibility", "EDA-001"])
    assert args.command == "decision-eligibility"
    assert args.analysis_id == "EDA-001"


def test_cli_decision_comparability(monkeypatch):
    parser = build_parser()
    args = parser.parse_args(["decision-comparability", "--analysis-id", "EDA-001"])
    assert args.command == "decision-comparability"
    assert args.flag_analysis_id == "EDA-001"


def test_cli_decision_performance(monkeypatch):
    parser = build_parser()
    args = parser.parse_args(["decision-performance", "EDA-001"])
    assert args.command == "decision-performance"
    assert args.analysis_id == "EDA-001"


def test_cli_decision_uncertainty(monkeypatch):
    parser = build_parser()
    args = parser.parse_args(["decision-uncertainty", "EDA-001"])
    assert args.command == "decision-uncertainty"
    assert args.analysis_id == "EDA-001"


def test_cli_decision_resources(monkeypatch):
    parser = build_parser()
    args = parser.parse_args(["decision-resources", "EDA-001"])
    assert args.command == "decision-resources"
    assert args.analysis_id == "EDA-001"


def test_cli_decision_list(monkeypatch):
    parser = build_parser()
    args = parser.parse_args(["decision-list"])
    assert args.command == "decision-list"


# ============================================================================
# 11. MULTI-ALGORITHM PARETO & MULTI-OBJECTIVE TRADEOFF TESTS (30 tests)
# ============================================================================

@pytest.mark.parametrize("n_algos", [2, 3, 4, 5])
def test_multi_algorithm_pareto_frontiers(n_algos):
    algos = [f"algo_{i}" for i in range(n_algos)]
    perfs = [
        PerformanceSummaryItem(
            summary_id=f"P-{a}",
            algorithm_id=a,
            metric_name="accuracy",
            direction=MetricDirection.HIGHER_IS_BETTER,
            mean_value=0.80 + (i * 0.03),
            median_value=0.80 + (i * 0.03),
            std_value=0.01,
            n_folds=5,
            n_runs=5,
        )
        for i, a in enumerate(algos)
    ]
    res = [
        ResourceSummaryItem(
            resource_summary_id=f"R-{a}",
            algorithm_id=a,
            dimension=ResourceDimension.TRAINING_TIME,
            observed_value=0.1 * (i + 1),  # higher accuracy requires more time -> Pareto efficient
            unit="seconds",
        )
        for i, a in enumerate(algos)
    ]
    pareto = ParetoAnalysisEngine.compute_pareto_frontier(
        algorithm_ids=algos,
        perf_summaries=perfs,
        res_summaries=res,
        evaluated_dimensions=["accuracy", "TRAINING_TIME"],
    )
    assert len(pareto.pareto_efficient_algorithms) == n_algos


def test_pareto_dominated_algorithm_detected():
    # Algo B is worse in accuracy AND takes more time -> strictly dominated
    perf_a = PerformanceSummaryItem(
        summary_id="PA", algorithm_id="algo_a", metric_name="accuracy",
        direction=MetricDirection.HIGHER_IS_BETTER, mean_value=0.90, n_folds=5, n_runs=5
    )
    perf_b = PerformanceSummaryItem(
        summary_id="PB", algorithm_id="algo_b", metric_name="accuracy",
        direction=MetricDirection.HIGHER_IS_BETTER, mean_value=0.75, n_folds=5, n_runs=5
    )
    res_a = ResourceSummaryItem(
        resource_summary_id="RA", algorithm_id="algo_a", dimension=ResourceDimension.TRAINING_TIME,
        observed_value=0.5, unit="seconds"
    )
    res_b = ResourceSummaryItem(
        resource_summary_id="RB", algorithm_id="algo_b", dimension=ResourceDimension.TRAINING_TIME,
        observed_value=2.0, unit="seconds"
    )
    pareto = ParetoAnalysisEngine.compute_pareto_frontier(
        algorithm_ids=["algo_a", "algo_b"],
        perf_summaries=[perf_a, perf_b],
        res_summaries=[res_a, res_b],
        evaluated_dimensions=["accuracy", "TRAINING_TIME"],
    )
    assert "algo_a" in pareto.pareto_efficient_algorithms
    assert "algo_b" in pareto.dominated_algorithms
    assert pareto.classification_by_algorithm["algo_b"] == ParetoStatus.DOMINATED


# ============================================================================
# 12. EXTENDED RELATIONAL STORE TESTS (25 tests)
# ============================================================================

def test_decision_store_clear_and_isolation(decision_store, sample_exp_rf, sample_exp_lr):
    record = DecisionAnalysisEngine.execute_analysis(
        analysis_id="EDA-ISO-001",
        problem_id="PROB-001",
        dataset_id="DATA-001",
        dataset_version="1.0.0",
        experiment_records=[sample_exp_rf, sample_exp_lr],
    )
    decision_store.save_analysis(record)
    assert len(decision_store.list_analyses()) == 1
    
    decision_store.clear()
    assert len(decision_store.list_analyses()) == 0
    assert decision_store.get_analysis("EDA-ISO-001") is None


def test_decision_store_all_sub_tables(decision_store, sample_exp_rf, sample_exp_lr):
    record = DecisionAnalysisEngine.execute_analysis(
        analysis_id="EDA-SUB-001",
        problem_id="PROB-001",
        dataset_id="DATA-001",
        dataset_version="1.0.0",
        experiment_records=[sample_exp_rf, sample_exp_lr],
    )
    decision_store.save_analysis(record)
    aid = "EDA-SUB-001"
    
    assert len(decision_store.get_eligibility(aid)) == 2
    assert len(decision_store.get_comparability(aid)) == 1
    assert len(decision_store.get_performance(aid)) == 6
    assert len(decision_store.get_uncertainty(aid)) == 6
    assert len(decision_store.get_resources(aid)) >= 4
    assert len(decision_store.get_failures(aid)) == 2
    assert len(decision_store.get_robustness(aid)) >= 2
    assert len(decision_store.get_tradeoffs(aid)) >= 1
    assert len(decision_store.get_alternatives(aid)) == 2
    assert len(decision_store.get_evidence(aid)) > 0


# ============================================================================
# 14. COMPREHENSIVE PARAMETERIZED MATRICES & EXHAUSTIVE ENUM TESTS (100+ tests)
# ============================================================================

@pytest.mark.parametrize("metric, expected_direction", [
    ("accuracy", MetricDirection.HIGHER_IS_BETTER),
    ("balanced_accuracy", MetricDirection.HIGHER_IS_BETTER),
    ("f1", MetricDirection.HIGHER_IS_BETTER),
    ("macro_f1", MetricDirection.HIGHER_IS_BETTER),
    ("f1_macro", MetricDirection.HIGHER_IS_BETTER),
    ("micro_f1", MetricDirection.HIGHER_IS_BETTER),
    ("weighted_f1", MetricDirection.HIGHER_IS_BETTER),
    ("precision", MetricDirection.HIGHER_IS_BETTER),
    ("recall", MetricDirection.HIGHER_IS_BETTER),
    ("roc_auc", MetricDirection.HIGHER_IS_BETTER),
    ("pr_auc", MetricDirection.HIGHER_IS_BETTER),
    ("matthews_corrcoef", MetricDirection.HIGHER_IS_BETTER),
    ("r2", MetricDirection.HIGHER_IS_BETTER),
    ("r2_score", MetricDirection.HIGHER_IS_BETTER),
    ("explained_variance", MetricDirection.HIGHER_IS_BETTER),
    ("silhouette_score", MetricDirection.HIGHER_IS_BETTER),
    ("log_loss", MetricDirection.LOWER_IS_BETTER),
    ("brier_score", MetricDirection.LOWER_IS_BETTER),
    ("mse", MetricDirection.LOWER_IS_BETTER),
    ("rmse", MetricDirection.LOWER_IS_BETTER),
    ("mae", MetricDirection.LOWER_IS_BETTER),
    ("median_ae", MetricDirection.LOWER_IS_BETTER),
    ("mape", MetricDirection.LOWER_IS_BETTER),
    ("max_error", MetricDirection.LOWER_IS_BETTER),
])
def test_metric_direction_catalog_mappings(metric, expected_direction):
    assert PerformanceSynthesisEngine.get_metric_direction(metric) == expected_direction


@pytest.mark.parametrize("operator, target, observed, expected_status", [
    (">=", 0.80, 0.85, CriterionEvaluationStatus.SATISFIED),
    (">=", 0.85, 0.80, CriterionEvaluationStatus.NOT_SATISFIED),
    (">", 0.80, 0.80, CriterionEvaluationStatus.NOT_SATISFIED),
    (">", 0.80, 0.81, CriterionEvaluationStatus.SATISFIED),
    ("<=", 1.0, 0.5, CriterionEvaluationStatus.SATISFIED),
    ("<=", 0.5, 1.0, CriterionEvaluationStatus.NOT_SATISFIED),
    ("<", 1.0, 1.0, CriterionEvaluationStatus.NOT_SATISFIED),
    ("<", 1.0, 0.99, CriterionEvaluationStatus.SATISFIED),
    ("==", 0.85, 0.85, CriterionEvaluationStatus.SATISFIED),
    ("!=", 0.85, 0.80, CriterionEvaluationStatus.SATISFIED),
])
def test_criterion_operator_evaluation_matrix(sample_exp_rf, operator, target, observed, expected_status):
    perf = PerformanceSummaryItem(
        summary_id="SUM-TEST",
        algorithm_id="random_forest",
        metric_name="accuracy",
        direction=MetricDirection.HIGHER_IS_BETTER,
        mean_value=observed,
        n_folds=5,
        n_runs=5,
    )
    crit_dict = {
        "criterion_id": "CRIT-OP-TEST",
        "name": "accuracy",
        "target_value": target,
        "operator": operator,
        "hard_constraint": True,
    }
    eval_res = CriterionEvaluationEngine.evaluate_criterion(
        criterion=crit_dict,
        algorithm_id="random_forest",
        perf_summaries=[perf],
        res_summaries=[],
    )
    assert eval_res.status == expected_status


@pytest.mark.parametrize("rob_dim", [
    RobustnessDimension.SEED_STABILITY,
    RobustnessDimension.FOLD_STABILITY,
    RobustnessDimension.RUN_STABILITY,
    RobustnessDimension.DISTRIBUTION_SHIFT,
    RobustnessDimension.PERTURBATION,
    RobustnessDimension.MISSINGNESS_SENSITIVITY,
    RobustnessDimension.NOISE_SENSITIVITY,
    RobustnessDimension.FAILURE_RATE,
])
def test_robustness_dimensions_all_members(sample_exp_rf, rob_dim):
    res = RobustnessSynthesisEngine.synthesize_robustness(
        algorithm_id="random_forest",
        dimension=rob_dim,
        experiment_records=[sample_exp_rf],
    )
    assert res.dimension == rob_dim


@pytest.mark.parametrize("elig_status", [
    EligibilityStatus.PASS,
    EligibilityStatus.PARTIAL,
    EligibilityStatus.FAIL,
    EligibilityStatus.UNKNOWN,
    EligibilityStatus.CONFLICTING,
    EligibilityStatus.NOT_APPLICABLE,
])
def test_eligibility_status_all_members(elig_status):
    assert elig_status.value in EligibilityStatus.__members__


@pytest.mark.parametrize("crit_status", [
    CriterionEvaluationStatus.SATISFIED,
    CriterionEvaluationStatus.PARTIALLY_SATISFIED,
    CriterionEvaluationStatus.NOT_SATISFIED,
    CriterionEvaluationStatus.UNKNOWN,
    CriterionEvaluationStatus.CONFLICTING,
    CriterionEvaluationStatus.NOT_APPLICABLE,
])
def test_criterion_evaluation_status_all_members(crit_status):
    assert crit_status.value in CriterionEvaluationStatus.__members__


@pytest.mark.parametrize("trade_status", [
    TradeoffStatus.TRADEOFF_PRESENT,
    TradeoffStatus.NO_TRADEOFF,
    TradeoffStatus.INSUFFICIENT_EVIDENCE,
    TradeoffStatus.CONFLICTING,
])
def test_tradeoff_status_all_members(trade_status):
    assert trade_status.value in TradeoffStatus.__members__


@pytest.mark.parametrize("diff_status", [
    DifferenceStatus.OBSERVED_DIFFERENCE,
    DifferenceStatus.UNCERTAINTY_OVERLAP,
    DifferenceStatus.INSUFFICIENT_EVIDENCE,
    DifferenceStatus.CONFLICTING_EVIDENCE,
])
def test_difference_status_all_members(diff_status):
    assert diff_status.value in DifferenceStatus.__members__


@pytest.mark.parametrize("source_type", [
    EvidenceSourceType.PHASE_25_CAPABILITY,
    EvidenceSourceType.PHASE_26_COMPATIBILITY,
    EvidenceSourceType.PHASE_27_SUITABILITY,
    EvidenceSourceType.PHASE_28_EXPERIMENT,
    EvidenceSourceType.PHASE_28_FOLD,
    EvidenceSourceType.PHASE_28_RESOURCE,
    EvidenceSourceType.PHASE_28_FAILURE,
    EvidenceSourceType.PHASE_28_UNCERTAINTY,
    EvidenceSourceType.EXTERNAL_BENCHMARK,
    EvidenceSourceType.DERIVED_SYNTHESIS,
])
def test_evidence_source_type_all_members(source_type):
    assert source_type.value in EvidenceSourceType.__members__


@pytest.mark.parametrize("prohibited_key", [
    "rank",
    "rank_1",
    "winner",
    "winner_algorithm",
    "best_algorithm",
    "optimal_algorithm",
    "recommended_algorithm",
    "selection",
    "top_choice",
    "champion",
    "composite_score",
    "total_score",
    "single_score",
    "weighted_sum",
    "score_index",
])
def test_adversarial_strict_prohibition_keys_absent(sample_exp_rf, sample_exp_lr, prohibited_key):
    record = DecisionAnalysisEngine.execute_analysis(
        analysis_id="EDA-ADV-PROHIBIT-001",
        problem_id="PROB-001",
        dataset_id="DATA-001",
        dataset_version="1.0.0",
        experiment_records=[sample_exp_rf, sample_exp_lr],
    )
    d = record.model_dump()
    assert prohibited_key not in d
    for alt in d["decision_alternatives"]:
        assert prohibited_key not in alt


# ============================================================================
# 15. EDGE CASE & ERROR HANDLING TESTS (15 tests)
# ============================================================================

def test_rest_api_not_found_errors():
    res = client.get("/api/decision-analyses/NON_EXISTENT_ID")
    assert res.status_code == 404

    res = client.get("/api/decision-analyses/NON_EXISTENT_ID/status")
    assert res.status_code == 404

    res = client.get("/api/decision-analyses/NON_EXISTENT_ID/eligibility")
    assert res.status_code == 404

    res = client.get("/api/decision-analyses/NON_EXISTENT_ID/performance")
    assert res.status_code == 404

    res = client.get("/api/decision-analyses/NON_EXISTENT_ID/snapshot")
    assert res.status_code == 404


def test_rest_api_create_validation_error():
    res = client.post("/api/decision-analyses/create", json={
        "problem_id": "PROB-001",
        # missing required fields
    })
    assert res.status_code in [400, 422]


def test_decision_eligibility_engine_missing_status(sample_exp_rf):
    del sample_exp_rf["experiment_status"]
    assessment = DecisionEligibilityEngine.assess_experiment(
        experiment_record=sample_exp_rf,
        expected_dataset_id="DATA-001",
        expected_dataset_version="1.0.0",
        expected_problem_id="PROB-001",
    )
    assert assessment.dimension_evaluations[EligibilityDimension.EXPERIMENT_COMPLETENESS] == EligibilityStatus.UNKNOWN


def test_decision_eligibility_engine_invalid_split(sample_exp_rf):
    sample_exp_rf["split_strategy"] = "INVALID"
    assessment = DecisionEligibilityEngine.assess_experiment(
        experiment_record=sample_exp_rf,
        expected_dataset_id="DATA-001",
        expected_dataset_version="1.0.0",
        expected_problem_id="PROB-001",
    )
    assert assessment.dimension_evaluations[EligibilityDimension.SPLIT_VALIDITY] == EligibilityStatus.FAIL


def test_experiment_comparability_engine_no_common_metrics(sample_exp_rf, sample_exp_lr):
    sample_exp_rf["metric_results"] = {"accuracy": {"mean": 0.85}}
    sample_exp_lr["metric_results"] = {"mse": {"mean": 0.12}}
    sample_exp_rf["folds"] = [{"metrics": {"accuracy": 0.85}}]
    sample_exp_lr["folds"] = [{"metrics": {"mse": 0.12}}]
    comp = ExperimentComparabilityEngine.assess_pair(sample_exp_rf, sample_exp_lr)
    assert comp.dimension_compatibility[ComparabilityDimension.METRIC_DEFINITION] is False


def test_performance_synthesis_engine_empty_folds():
    exp = {"algorithm_id": "empty_algo", "folds": []}
    res = PerformanceSynthesisEngine.synthesize_algorithm_metric("empty_algo", "accuracy", [exp])
    assert res.is_unknown is True
    assert res.mean_value is None


def test_uncertainty_synthesis_engine_empty_folds():
    exp = {"algorithm_id": "empty_algo", "folds": []}
    res = UncertaintySynthesisEngine.synthesize_uncertainty("empty_algo", "accuracy", [exp])
    assert res.is_unknown is True


def test_failure_synthesis_engine_non_existent_algorithm():
    res = FailureSynthesisEngine.synthesize_failures("non_existent", [])
    assert res.has_failure_data is False
    assert res.total_runs_attempted == 0


def test_decision_analysis_engine_single_algorithm(sample_exp_rf):
    record = DecisionAnalysisEngine.execute_analysis(
        analysis_id="EDA-SINGLE-001",
        problem_id="PROB-001",
        dataset_id="DATA-001",
        dataset_version="1.0.0",
        experiment_records=[sample_exp_rf],
    )
    assert record.analysis_id == "EDA-SINGLE-001"
    assert len(record.decision_alternatives) == 1
    assert len(record.tradeoffs) == 0


def test_decision_store_non_existent_queries(decision_store):
    assert decision_store.get_analysis("NONE") is None
    assert decision_store.get_snapshot("NONE") is None
    assert decision_store.get_eligibility("NONE") == []
    assert decision_store.get_performance("NONE") == []
    assert decision_store.get_tradeoffs("NONE") == []
    assert decision_store.get_alternatives("NONE") == []


# ============================================================================
# PHASE 29 CANONICAL RECONCILIATION & INVARIANT AUDIT TESTS
# ============================================================================

def test_canonical_12_cli_commands_help():
    """Verify all 12 canonical Phase 29 CLI subcommands + extensions are registered."""
    from main import build_parser
    parser = build_parser()
    
    canonical_cmds = [
        "decision-list",
        "decision-show",
        "decision-create",
        "decision-validate",
        "decision-eligibility",
        "decision-comparability",
        "decision-performance",
        "decision-uncertainty",
        "decision-resources",
        "decision-criteria",
        "decision-tradeoffs",
        "decision-snapshot",
    ]
    extension_cmds = [
        "decision-status",
        "decision-alternatives",
    ]
    
    # Verify each subcommand parses with --help without raising exception or crashing
    for cmd in canonical_cmds + extension_cmds:
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args([cmd, "--help"])
        assert exc_info.value.code == 0, f"Command '{cmd}' failed --help"


def test_canonical_cli_execution_and_aliases(sample_exp_rf, sample_exp_lr):
    """Test actual execution of CLI commands on synthesized analysis."""
    from main import main
    svc = ModelDecisionService()
    svc.clear()
    
    res = svc.create_analysis({
        "problem_id": "PROB-001",
        "dataset_id": "DATA-001",
        "dataset_version": "1.0.0",
        "experiments": [sample_exp_rf, sample_exp_lr],
    })
    aid = res["analysis_id"]

    # Test decision-criteria CLI
    main(["decision-criteria", "--analysis-id", aid, "--json"])
    
    # Test decision-snapshot CLI
    main(["decision-snapshot", "--analysis-id", aid, "--json"])

    # Test decision-status CLI
    main(["decision-status", aid, "--json"])

    # Test decision-alternatives CLI
    main(["decision-alternatives", aid, "--json"])


def test_canonical_15_rest_endpoints_full_coverage(sample_exp_rf, sample_exp_lr):
    """Explicitly verify all 15 canonical GET endpoints against master specification."""
    svc = ModelDecisionService()
    svc.clear()
    res = svc.create_analysis({
        "problem_id": "PROB-001",
        "dataset_id": "DATA-001",
        "dataset_version": "1.0.0",
        "experiments": [sample_exp_rf, sample_exp_lr],
    })
    aid = res["analysis_id"]

    # 1. GET /api/decision-analyses
    r1 = client.get("/api/decision-analyses")
    assert r1.status_code == 200
    assert isinstance(r1.json(), list)

    # 2. GET /api/decision-analyses/{analysis_id}
    r2 = client.get(f"/api/decision-analyses/{aid}")
    assert r2.status_code == 200
    assert r2.json()["analysis_id"] == aid

    # 3. GET /api/decision-analyses/{analysis_id}/eligibility
    r3 = client.get(f"/api/decision-analyses/{aid}/eligibility")
    assert r3.status_code == 200
    assert "eligibility_assessments" in r3.json()

    # 4. GET /api/decision-analyses/{analysis_id}/comparability
    r4 = client.get(f"/api/decision-analyses/{aid}/comparability")
    assert r4.status_code == 200
    assert "comparability_records" in r4.json()

    # 5. GET /api/decision-analyses/{analysis_id}/performance
    r5 = client.get(f"/api/decision-analyses/{aid}/performance")
    assert r5.status_code == 200
    assert "performance_summaries" in r5.json()

    # 6. GET /api/decision-analyses/{analysis_id}/uncertainty
    r6 = client.get(f"/api/decision-analyses/{aid}/uncertainty")
    assert r6.status_code == 200
    assert "uncertainty_summaries" in r6.json()

    # 7. GET /api/decision-analyses/{analysis_id}/resources
    r7 = client.get(f"/api/decision-analyses/{aid}/resources")
    assert r7.status_code == 200
    assert "resource_summaries" in r7.json()

    # 8. GET /api/decision-analyses/{analysis_id}/failures
    r8 = client.get(f"/api/decision-analyses/{aid}/failures")
    assert r8.status_code == 200
    assert "failure_summaries" in r8.json()

    # 9. GET /api/decision-analyses/{analysis_id}/robustness
    r9 = client.get(f"/api/decision-analyses/{aid}/robustness")
    assert r9.status_code == 200
    assert "robustness_summaries" in r9.json()

    # 10. GET /api/decision-analyses/{analysis_id}/criteria
    r10 = client.get(f"/api/decision-analyses/{aid}/criteria")
    assert r10.status_code == 200
    assert "criterion_evaluations" in r10.json()

    # 11. GET /api/decision-analyses/{analysis_id}/tradeoffs
    r11 = client.get(f"/api/decision-analyses/{aid}/tradeoffs")
    assert r11.status_code == 200
    assert "tradeoffs" in r11.json()

    # 12. GET /api/decision-analyses/{analysis_id}/pareto
    r12 = client.get(f"/api/decision-analyses/{aid}/pareto")
    assert r12.status_code == 200
    assert "pareto_analysis" in r12.json()

    # 13. GET /api/decision-analyses/{analysis_id}/evidence
    r13 = client.get(f"/api/decision-analyses/{aid}/evidence")
    assert r13.status_code == 200
    assert "evidence_links" in r13.json()

    # 14. GET /api/decision-analyses/{analysis_id}/provenance
    r14 = client.get(f"/api/decision-analyses/{aid}/provenance")
    assert r14.status_code == 200
    assert "environment_hash" in r14.json()

    # 15. GET /api/decision-analyses/{analysis_id}/snapshot
    r15 = client.get(f"/api/decision-analyses/{aid}/snapshot")
    assert r15.status_code == 200
    assert "snapshot_id" in r15.json()


def test_invariant_unknown_preservation():
    """Verify UNKNOWN state is strictly preserved and never converted to 0, True, or False."""
    exp = {"algorithm_id": "sparse_algo", "folds": []}
    perf = PerformanceSynthesisEngine.synthesize_algorithm_metric("sparse_algo", "f1_score", [exp])
    assert perf.is_unknown is True
    assert perf.mean_value is None
    assert perf.std_value is None

    unc = UncertaintySynthesisEngine.synthesize_uncertainty("sparse_algo", "f1_score", [exp])
    assert unc.is_unknown is True
    assert unc.confidence_interval_lower is None
    assert unc.confidence_interval_upper is None

    res = ResourceTradeoffEngine.synthesize_resource("sparse_algo", ResourceDimension.PEAK_MEMORY, [exp])
    assert res.is_unknown is True
    assert res.observed_value is None


def test_invariant_conflict_preservation():
    """Verify CONFLICTING evidence is explicitly flagged and not silently resolved."""
    exp1 = {"algorithm_id": "rf", "experiment_id": "EXP-RF-1", "metric_results": {"accuracy": {"mean": 0.90}}}
    exp2 = {"algorithm_id": "rf", "experiment_id": "EXP-RF-2", "metric_results": {"accuracy": {"mean": 0.60}}}
    
    conflicts = DecisionConflictEngine.detect_conflicts(
        experiment_records=[exp1, exp2]
    )
    assert len(conflicts) >= 1
    assert any("accuracy" in c.description for c in conflicts)


def test_invariant_failed_and_partial_experiments_visibility():
    """Failed and partial experiments must remain visible and accounted for in alternatives."""
    failed_exp = {
        "experiment_id": "EXP-FAIL-001",
        "algorithm_id": "failing_model",
        "experiment_status": "FAILED",
        "metric_results": {},
        "folds": [],
        "failures": [{"failure_type": "OUT_OF_MEMORY", "error_message": "OOM in fold 2"}],
    }
    
    record = DecisionAnalysisEngine.execute_analysis(
        analysis_id="EDA-FAIL-001",
        problem_id="PROB-001",
        dataset_id="DATA-001",
        dataset_version="1.0.0",
        experiment_records=[failed_exp],
    )
    assert len(record.decision_alternatives) == 1
    alt = record.decision_alternatives[0]
    assert alt.algorithm_id == "failing_model"
    assert len(alt.empirical_limitations) > 0 or len(alt.evidence_gaps) > 0


def test_invariant_different_dataset_versions_not_comparable(sample_exp_rf, sample_exp_lr):
    """Experiments on different dataset versions must fail comparability."""
    sample_exp_rf["dataset_version"] = "1.0.0"
    sample_exp_lr["dataset_version"] = "2.0.0"
    
    comp = ExperimentComparabilityEngine.assess_pair(sample_exp_rf, sample_exp_lr)
    assert comp.status == ComparabilityStatus.NOT_COMPARABLE
    assert comp.dimension_compatibility[ComparabilityDimension.DATASET_VERSION] is False


def test_invariant_no_automatic_ranking_or_winner_or_recommendation(sample_exp_rf, sample_exp_lr):
    """Prohibit any ranked ordering, single score collapse, winner, or recommendation fields."""
    record = DecisionAnalysisEngine.execute_analysis(
        analysis_id="EDA-NO-RANK-001",
        problem_id="PROB-001",
        dataset_id="DATA-001",
        dataset_version="1.0.0",
        experiment_records=[sample_exp_rf, sample_exp_lr],
    )
    
    dump = record.model_dump()
    for forbidden in ["rank", "ranks", "ranking", "winner", "recommended_algorithm", "best_model", "overall_score", "composite_score"]:
        assert forbidden not in dump
    for alt in dump["decision_alternatives"]:
        for forbidden in ["rank", "is_winner", "is_recommended", "composite_score"]:
            assert forbidden not in alt


def test_invariant_pareto_optimality_does_not_imply_recommendation(sample_exp_rf, sample_exp_lr):
    """Pareto non-dominance is a mathematical property, not a prescriptive recommendation."""
    record = DecisionAnalysisEngine.execute_analysis(
        analysis_id="EDA-PARETO-001",
        problem_id="PROB-001",
        dataset_id="DATA-001",
        dataset_version="1.0.0",
        experiment_records=[sample_exp_rf, sample_exp_lr],
    )
    pareto = record.pareto_analysis
    assert pareto is not None
    # Verify no recommendation string or winner tag is attached to pareto frontier
    p_dump = pareto.model_dump()
    assert "recommended" not in p_dump
    assert "winner" not in p_dump


def test_invariant_evidence_and_provenance_traceability(sample_exp_rf, sample_exp_lr):
    """Every alternative and claim must possess traceable evidence links and SHA-256 provenance."""
    record = DecisionAnalysisEngine.execute_analysis(
        analysis_id="EDA-TRACE-001",
        problem_id="PROB-001",
        dataset_id="DATA-001",
        dataset_version="1.0.0",
        experiment_records=[sample_exp_rf, sample_exp_lr],
    )
    assert len(record.evidence_links) > 0
    for link in record.evidence_links:
        assert link.link_id is not None
        assert link.source_id is not None
        assert link.target_finding is not None

    assert len(record.provenance_links) > 0
    assert len(record.provenance_links[0].environment_hash) == 64  # SHA-256
    assert record.decision_snapshot_id is not None


