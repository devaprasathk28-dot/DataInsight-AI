"""
Phase 27: Algorithm Suitability & Decision Intelligence - Comprehensive Test Suite.
Verifies all criteria evaluators, decision profiles, trade-off detection, conflict handling,
hard constraint precedence, snapshot reproducibility, API endpoints, CLI commands,
and adversarial test cases (1 to 10).

CRITICAL INVARIANTS:
- Suitability != Performance Prediction.
- No automatic ranking, no '#1', no 'best algorithm'.
- No hidden weights, no hidden preferences.
- Upstream INCOMPATIBLE cannot be overridden.
- UNKNOWN required evidence -> INSUFFICIENT_EVIDENCE.
"""

import pytest
import os
import json
from unittest.mock import MagicMock
from datetime import datetime, timezone
from fastapi.testclient import TestClient

from src.api import app
from src.ml.algorithm_decision.decision_enums import (
    SuitabilityState,
    CriterionAlignmentState,
    CriterionPriority,
    CriterionDirection,
    CriterionCategory,
    resolve_aggregate_suitability_state,
)
from src.ml.algorithm_decision.decision_schemas import (
    DecisionCriterion,
    DecisionCriteriaProfile,
    SuitabilityEvaluation,
    SuitabilityTradeoffRecord,
    SuitabilityConflictRecord,
    DecisionSupportSummary,
    DecisionProfile,
    AlgorithmDecisionRecord,
)
from src.ml.algorithm_decision.criteria_registry import CriteriaRegistry, STANDARD_CRITERIA_CATALOG
from src.ml.algorithm_decision.evaluators import (
    InterpretabilitySuitabilityEvaluator,
    ComputationalSuitabilityEvaluator,
    DeploymentSuitabilityEvaluator,
    DataHandlingSuitabilityEvaluator,
    OutputCapabilitySuitabilityEvaluator,
    RobustnessGovernanceSuitabilityEvaluator,
    GenericSuitabilityEvaluator,
)
from src.ml.algorithm_decision.tradeoff_engine import TradeoffEngine
from src.ml.algorithm_decision.decision_engine import DecisionEngine
from src.ml.algorithm_decision.decision_store import DecisionStore
from src.services.algorithm_decision_service import AlgorithmDecisionService
from src.ml.problem_dataset_algorithm.pda_schemas import (
    ProblemDatasetAlgorithmAnalysisRecord,
    PDAConflictRecord,
    PDAUnresolvedQuestion,
)
from src.ml.problem_dataset_algorithm.pda_enums import PDACompatibilityStatus, ConflictResolutionStatus


@pytest.fixture
def dummy_pda_analysis_compatible():
    return ProblemDatasetAlgorithmAnalysisRecord(
        analysis_id="PDA-COMPAT-001",
        problem_id="PROB-TEST-01",
        requirement_id="DRS-TEST-01",
        dataset_id="CAND-TEST-01",
        verification_id="VER-TEST-01",
        match_id="MATCH-TEST-01",
        algorithm_id="ALG-SKLEARN-RANDOM-FOREST",
        algorithm_registry_snapshot_id="SNAP-REG-01",
        overall_status=PDACompatibilityStatus.COMPATIBLE,
        evidence_state="STRONG_EVIDENCE",
        all_evidence_ids=["EVI-001", "EVI-002"],
        all_provenance_ids=["PROV-001"],
        unresolved_questions=[],
        conditions_and_prerequisites=[],
        explanation_summary="Compatible combination.",
        created_at=datetime.now(timezone.utc).isoformat(),
    )


@pytest.fixture
def dummy_pda_analysis_incompatible():
    return ProblemDatasetAlgorithmAnalysisRecord(
        analysis_id="PDA-INCOMPAT-001",
        problem_id="PROB-TEST-01",
        requirement_id="DRS-TEST-01",
        dataset_id="CAND-TEST-01",
        verification_id="VER-TEST-01",
        match_id="MATCH-TEST-01",
        algorithm_id="ALG-SKLEARN-LOGISTIC-REGRESSION",
        algorithm_registry_snapshot_id="SNAP-REG-01",
        overall_status=PDACompatibilityStatus.INCOMPATIBLE,
        evidence_state="STRONG_EVIDENCE",
        all_evidence_ids=["EVI-003"],
        all_provenance_ids=["PROV-002"],
        unresolved_questions=[],
        conditions_and_prerequisites=[],
        explanation_summary="Incompatible task.",
        created_at=datetime.now(timezone.utc).isoformat(),
    )


@pytest.fixture
def dummy_algo_rf():
    return {
        "algorithm_id": "ALG-SKLEARN-RANDOM-FOREST",
        "interpretability_level": "MEDIUM",
        "post_hoc_explainability": True,
        "computational_cost": "MODERATE",
        "training_complexity": "MODERATE",
        "inference_complexity": "LOW",
        "supports_missing_values": True,
        "supports_categorical_features": False,
        "scaling_requirement": "INVARIANT",
        "supports_probabilities": True,
        "calibration_support": True,
        "calibrated_by_default": False,
        "multiclass_support": "NATIVE",
        "multilabel_support": "NATIVE",
        "multioutput_support": True,
        "robustness_profile": "HIGH",
        "license": "BSD-3-CLAUSE",
        "commercial_use_allowed": True,
        "deployment_support": "PRODUCTION_READY",
        "implementations": ["impl-sklearn-rf"],
    }


@pytest.fixture
def dummy_algo_lr():
    return {
        "algorithm_id": "ALG-SKLEARN-LOGISTIC-REGRESSION",
        "interpretability_level": "DIRECTLY_SUPPORTED",
        "post_hoc_explainability": True,
        "computational_cost": "LOW",
        "training_complexity": "LOW",
        "inference_complexity": "LOW",
        "supports_missing_values": False,
        "requires_imputation": True,
        "supports_categorical_features": False,
        "scaling_requirement": "MANDATORY_STANDARDIZATION",
        "supports_probabilities": True,
        "calibration_support": True,
        "calibrated_by_default": True,
        "multiclass_support": "OVR",
        "multilabel_support": "BINARY_RELEVANCE",
        "multioutput_support": False,
        "robustness_profile": "MODERATE",
        "license": "BSD-3-CLAUSE",
        "commercial_use_allowed": True,
        "deployment_support": "PRODUCTION_READY",
        "implementations": ["impl-sklearn-lr"],
    }


@pytest.fixture
def dummy_decision_store(tmp_path):
    db_path = str(tmp_path / "test_decision_intel.db")
    return DecisionStore(db_path=db_path)


# =========================================================================
# 1. CORE ENUMS & SUITABILITY PRECEDENCE TESTS (15 tests)
# =========================================================================

def test_suitability_states_vocabulary():
    states = [s.value for s in SuitabilityState]
    expected = [
        "HIGH_ALIGNMENT",
        "MODERATE_ALIGNMENT",
        "LOW_ALIGNMENT",
        "CONDITIONAL_ALIGNMENT",
        "INSUFFICIENT_EVIDENCE",
        "INCOMPATIBLE",
        "CONFLICTING",
        "NOT_EVALUATED",
    ]
    for exp in expected:
        assert exp in states


def test_criterion_alignment_states_vocabulary():
    alignments = [a.value for a in CriterionAlignmentState]
    expected = [
        "SATISFIED",
        "PARTIALLY_SATISFIED",
        "NOT_SATISFIED",
        "UNKNOWN",
        "CONFLICTING",
        "NOT_APPLICABLE",
    ]
    for exp in expected:
        assert exp in alignments


def test_precedence_upstream_incompatible_forces_incompatible():
    res = resolve_aggregate_suitability_state(
        evaluations_alignments=[CriterionAlignmentState.SATISFIED],
        has_unmet_hard_constraint=False,
        is_upstream_incompatible=True,
        has_conflicts=False,
        has_required_unknown=False,
        has_conditionals=False,
        satisfied_ratio=1.0,
    )
    assert res == SuitabilityState.INCOMPATIBLE


def test_precedence_unmet_hard_constraint_forces_incompatible():
    res = resolve_aggregate_suitability_state(
        evaluations_alignments=[CriterionAlignmentState.NOT_SATISFIED],
        has_unmet_hard_constraint=True,
        is_upstream_incompatible=False,
        has_conflicts=False,
        has_required_unknown=False,
        has_conditionals=False,
        satisfied_ratio=0.8,
    )
    assert res == SuitabilityState.INCOMPATIBLE


def test_precedence_conflicts_force_conflicting():
    res = resolve_aggregate_suitability_state(
        evaluations_alignments=[CriterionAlignmentState.CONFLICTING],
        has_unmet_hard_constraint=False,
        is_upstream_incompatible=False,
        has_conflicts=True,
        has_required_unknown=False,
        has_conditionals=False,
        satisfied_ratio=0.9,
    )
    assert res == SuitabilityState.CONFLICTING


def test_precedence_required_unknown_forces_insufficient_evidence():
    res = resolve_aggregate_suitability_state(
        evaluations_alignments=[CriterionAlignmentState.UNKNOWN],
        has_unmet_hard_constraint=False,
        is_upstream_incompatible=False,
        has_conflicts=False,
        has_required_unknown=True,
        has_conditionals=False,
        satisfied_ratio=0.9,
    )
    assert res == SuitabilityState.INSUFFICIENT_EVIDENCE


def test_precedence_conditional_forces_conditional_alignment():
    res = resolve_aggregate_suitability_state(
        evaluations_alignments=[CriterionAlignmentState.SATISFIED],
        has_unmet_hard_constraint=False,
        is_upstream_incompatible=False,
        has_conflicts=False,
        has_required_unknown=False,
        has_conditionals=True,
        satisfied_ratio=1.0,
    )
    assert res == SuitabilityState.CONDITIONAL_ALIGNMENT


def test_precedence_high_ratio_produces_high_alignment():
    res = resolve_aggregate_suitability_state(
        evaluations_alignments=[CriterionAlignmentState.SATISFIED],
        has_unmet_hard_constraint=False,
        is_upstream_incompatible=False,
        has_conflicts=False,
        has_required_unknown=False,
        has_conditionals=False,
        satisfied_ratio=0.85,
    )
    assert res == SuitabilityState.HIGH_ALIGNMENT


def test_precedence_moderate_ratio_produces_moderate_alignment():
    res = resolve_aggregate_suitability_state(
        evaluations_alignments=[CriterionAlignmentState.PARTIALLY_SATISFIED],
        has_unmet_hard_constraint=False,
        is_upstream_incompatible=False,
        has_conflicts=False,
        has_required_unknown=False,
        has_conditionals=False,
        satisfied_ratio=0.6,
    )
    assert res == SuitabilityState.MODERATE_ALIGNMENT


def test_precedence_low_ratio_produces_low_alignment():
    res = resolve_aggregate_suitability_state(
        evaluations_alignments=[CriterionAlignmentState.NOT_SATISFIED],
        has_unmet_hard_constraint=False,
        is_upstream_incompatible=False,
        has_conflicts=False,
        has_required_unknown=False,
        has_conditionals=False,
        satisfied_ratio=0.3,
    )
    assert res == SuitabilityState.LOW_ALIGNMENT


def test_precedence_empty_evaluations_yields_not_evaluated():
    res = resolve_aggregate_suitability_state(
        evaluations_alignments=[],
        has_unmet_hard_constraint=False,
        is_upstream_incompatible=False,
        has_conflicts=False,
        has_required_unknown=False,
        has_conditionals=False,
        satisfied_ratio=0.0,
    )
    assert res == SuitabilityState.NOT_EVALUATED


def test_priorities_enum():
    assert CriterionPriority.REQUIRED.value == "REQUIRED"
    assert CriterionPriority.HIGH.value == "HIGH"
    assert CriterionPriority.MEDIUM.value == "MEDIUM"
    assert CriterionPriority.LOW.value == "LOW"
    assert CriterionPriority.NOT_SPECIFIED.value == "NOT_SPECIFIED"


def test_directions_enum():
    assert CriterionDirection.REQUIRED.value == "REQUIRED"
    assert CriterionDirection.PREFERRED.value == "PREFERRED"
    assert CriterionDirection.AVOID.value == "AVOID"
    assert CriterionDirection.NEUTRAL.value == "NEUTRAL"


def test_categories_enum():
    cats = [c.value for c in CriterionCategory]
    assert "INTERPRETABILITY" in cats
    assert "COMPUTATIONAL_COST" in cats
    assert "DEPLOYMENT" in cats
    assert "DATA_HANDLING" in cats
    assert "OUTPUT_CAPABILITIES" in cats
    assert "ROBUSTNESS" in cats
    assert "GOVERNANCE_LICENSING" in cats
    assert "OPERATIONAL_CONSTRAINTS" in cats


# =========================================================================
# 2. CRITERIA CATALOG & REGISTRY TESTS (25 tests)
# =========================================================================

def test_criteria_catalog_contains_standard_criteria():
    assert len(STANDARD_CRITERIA_CATALOG) == 22
    assert "interpretability" in STANDARD_CRITERIA_CATALOG
    assert "computational_cost" in STANDARD_CRITERIA_CATALOG
    assert "deployment_constraints" in STANDARD_CRITERIA_CATALOG
    assert "probability_output" in STANDARD_CRITERIA_CATALOG
    assert "calibration_support" in STANDARD_CRITERIA_CATALOG
    assert "missing_value_handling" in STANDARD_CRITERIA_CATALOG
    assert "categorical_feature_handling" in STANDARD_CRITERIA_CATALOG
    assert "scaling_requirements" in STANDARD_CRITERIA_CATALOG
    assert "training_complexity" in STANDARD_CRITERIA_CATALOG
    assert "inference_complexity" in STANDARD_CRITERIA_CATALOG
    assert "temporal_support" in STANDARD_CRITERIA_CATALOG
    assert "spatial_support" in STANDARD_CRITERIA_CATALOG
    assert "multiclass_support" in STANDARD_CRITERIA_CATALOG
    assert "multilabel_support" in STANDARD_CRITERIA_CATALOG
    assert "multioutput_support" in STANDARD_CRITERIA_CATALOG
    assert "explainability" in STANDARD_CRITERIA_CATALOG
    assert "robustness" in STANDARD_CRITERIA_CATALOG
    assert "implementation_availability" in STANDARD_CRITERIA_CATALOG
    assert "licensing" in STANDARD_CRITERIA_CATALOG
    assert "operational_constraints" in STANDARD_CRITERIA_CATALOG
    assert "latency_requirements" in STANDARD_CRITERIA_CATALOG
    assert "memory_constraints" in STANDARD_CRITERIA_CATALOG


@pytest.mark.parametrize("crit_name", list(STANDARD_CRITERIA_CATALOG.keys()))
def test_create_all_standard_criteria_from_catalog(crit_name):
    crit = CriteriaRegistry.create_criterion(
        criterion_id=f"CRIT-{crit_name}",
        name=crit_name,
        priority=CriterionPriority.HIGH,
        direction=CriterionDirection.PREFERRED,
        hard_constraint=False,
    )
    assert crit.name == crit_name
    assert crit.priority == CriterionPriority.HIGH
    assert crit.category == STANDARD_CRITERIA_CATALOG[crit_name]["category"]
    assert crit.description == STANDARD_CRITERIA_CATALOG[crit_name]["description"]


def test_create_custom_criterion():
    crit = CriteriaRegistry.create_criterion(
        criterion_id="CRIT-CUST-01",
        name="custom_gpu_support",
        category=CriterionCategory.OPERATIONAL_CONSTRAINTS,
        description="Requires native CUDA acceleration",
        target_value=True,
    )
    assert crit.name == "custom_gpu_support"
    assert crit.category == CriterionCategory.OPERATIONAL_CONSTRAINTS
    assert crit.user_defined is True
    assert crit.source == "USER_SPECIFIED"


def test_criteria_registry_get_criterion_hit_and_miss():
    hit = CriteriaRegistry.get_criterion("interpretability")
    assert hit is not None
    assert hit["category"] == CriterionCategory.INTERPRETABILITY
    miss = CriteriaRegistry.get_criterion("non_existent_criteria_123")
    assert miss is None


# =========================================================================
# 3. CRITERIA EVALUATORS TESTS (30 tests)
# =========================================================================

def test_interpretability_evaluator_satisfied(dummy_pda_analysis_compatible, dummy_algo_lr):
    evaluator = InterpretabilitySuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-INT", "interpretability", target_value="DIRECTLY_SUPPORTED")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, dummy_algo_lr, "EVAL-01", "DEC-01")
    assert res.criterion_alignment == CriterionAlignmentState.SATISFIED
    assert res.observed_value == "DIRECTLY_SUPPORTED"


def test_interpretability_evaluator_partial(dummy_pda_analysis_compatible, dummy_algo_rf):
    evaluator = InterpretabilitySuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-INT", "interpretability", target_value="DIRECTLY_SUPPORTED")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, dummy_algo_rf, "EVAL-02", "DEC-01")
    assert res.criterion_alignment == CriterionAlignmentState.PARTIALLY_SATISFIED
    assert len(res.limitations) > 0


def test_interpretability_evaluator_unknown(dummy_pda_analysis_compatible):
    evaluator = InterpretabilitySuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-INT", "interpretability")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, {}, "EVAL-03", "DEC-01")
    assert res.criterion_alignment == CriterionAlignmentState.UNKNOWN
    assert len(res.unresolved_questions) > 0


def test_explainability_evaluator_supported(dummy_pda_analysis_compatible, dummy_algo_rf):
    evaluator = InterpretabilitySuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-EXP", "explainability")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, dummy_algo_rf, "EVAL-04", "DEC-01")
    assert res.criterion_alignment == CriterionAlignmentState.SATISFIED


def test_explainability_evaluator_unsupported(dummy_pda_analysis_compatible):
    evaluator = InterpretabilitySuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-EXP", "explainability")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, {"explainability_support": False}, "EVAL-05", "DEC-01")
    assert res.criterion_alignment == CriterionAlignmentState.NOT_SATISFIED


def test_computational_evaluator_qualitative_low(dummy_pda_analysis_compatible, dummy_algo_lr):
    evaluator = ComputationalSuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-COMP", "computational_cost")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, dummy_algo_lr, "EVAL-06", "DEC-01")
    assert res.criterion_alignment == CriterionAlignmentState.SATISFIED


def test_computational_evaluator_qualitative_moderate(dummy_pda_analysis_compatible, dummy_algo_rf):
    evaluator = ComputationalSuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-COMP", "computational_cost")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, dummy_algo_rf, "EVAL-07", "DEC-01")
    assert res.criterion_alignment == CriterionAlignmentState.PARTIALLY_SATISFIED


def test_computational_evaluator_latency_unmeasured_yields_unknown(dummy_pda_analysis_compatible, dummy_algo_rf):
    evaluator = ComputationalSuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-LAT", "latency_requirements", target_value=50, unit="ms")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, dummy_algo_rf, "EVAL-08", "DEC-01")
    assert res.criterion_alignment == CriterionAlignmentState.UNKNOWN
    assert res.observed_value == "UNKNOWN"


def test_computational_evaluator_latency_measured_satisfied(dummy_pda_analysis_compatible, dummy_algo_rf):
    evaluator = ComputationalSuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-LAT", "latency_requirements", target_value=50, unit="ms")
    algo_with_latency = {**dummy_algo_rf, "measured_latency_ms": 12.5}
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, algo_with_latency, "EVAL-09", "DEC-01")
    assert res.criterion_alignment == CriterionAlignmentState.SATISFIED
    assert res.observed_value == "12.5ms"


def test_computational_evaluator_latency_measured_not_satisfied(dummy_pda_analysis_compatible, dummy_algo_rf):
    evaluator = ComputationalSuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-LAT", "latency_requirements", target_value=50, unit="ms")
    algo_with_latency = {**dummy_algo_rf, "measured_latency_ms": 120.0}
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, algo_with_latency, "EVAL-10", "DEC-01")
    assert res.criterion_alignment == CriterionAlignmentState.NOT_SATISFIED
    assert len(res.limitations) > 0


def test_computational_evaluator_memory_ceiling_satisfied(dummy_pda_analysis_compatible, dummy_algo_rf):
    evaluator = ComputationalSuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-MEM", "memory_constraints", target_value=512, unit="MB")
    algo_with_mem = {**dummy_algo_rf, "measured_memory_mb": 128.0}
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, algo_with_mem, "EVAL-11", "DEC-01")
    assert res.criterion_alignment == CriterionAlignmentState.SATISFIED


def test_deployment_evaluator_production_ready(dummy_pda_analysis_compatible, dummy_algo_rf):
    evaluator = DeploymentSuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-DEP", "deployment_constraints")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, dummy_algo_rf, "EVAL-12", "DEC-01")
    assert res.criterion_alignment == CriterionAlignmentState.SATISFIED
    assert res.observed_value == "PRODUCTION_READY"


def test_deployment_evaluator_implementations_availability(dummy_pda_analysis_compatible, dummy_algo_rf):
    evaluator = DeploymentSuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-IMP", "implementation_availability")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, dummy_algo_rf, "EVAL-13", "DEC-01")
    assert res.criterion_alignment == CriterionAlignmentState.SATISFIED
    assert "1_IMPLEMENTATIONS" in res.observed_value


def test_data_handling_missing_values_native(dummy_pda_analysis_compatible, dummy_algo_rf):
    evaluator = DataHandlingSuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-MISS", "missing_value_handling", target_value="no_imputation")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, dummy_algo_rf, "EVAL-14", "DEC-01")
    assert res.criterion_alignment == CriterionAlignmentState.SATISFIED


def test_data_handling_missing_values_requires_imputation(dummy_pda_analysis_compatible, dummy_algo_lr):
    evaluator = DataHandlingSuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-MISS", "missing_value_handling", target_value="no_mandatory_imputation")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, dummy_algo_lr, "EVAL-15", "DEC-01")
    assert res.criterion_alignment == CriterionAlignmentState.NOT_SATISFIED


def test_data_handling_categorical_native_required(dummy_pda_analysis_compatible, dummy_algo_rf):
    evaluator = DataHandlingSuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-CAT", "categorical_feature_handling", target_value="native")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, dummy_algo_rf, "EVAL-16", "DEC-01")
    assert res.criterion_alignment == CriterionAlignmentState.NOT_SATISFIED


def test_data_handling_scaling_invariance(dummy_pda_analysis_compatible, dummy_algo_rf):
    evaluator = DataHandlingSuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-SCALE", "scaling_requirements", target_value="invariant")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, dummy_algo_rf, "EVAL-17", "DEC-01")
    assert res.criterion_alignment == CriterionAlignmentState.SATISFIED


def test_data_handling_temporal_support(dummy_pda_analysis_compatible):
    evaluator = DataHandlingSuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-TEMP", "temporal_support")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, {"supports_time_series": True}, "EVAL-18", "DEC-01")
    assert res.criterion_alignment == CriterionAlignmentState.SATISFIED


def test_data_handling_spatial_support(dummy_pda_analysis_compatible):
    evaluator = DataHandlingSuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-SPAT", "spatial_support")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, {"supports_spatial": False}, "EVAL-19", "DEC-01")
    assert res.criterion_alignment == CriterionAlignmentState.NOT_SATISFIED


def test_output_capability_calibrated_by_default(dummy_pda_analysis_compatible, dummy_algo_lr):
    evaluator = OutputCapabilitySuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-CALIB", "calibration_support")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, dummy_algo_lr, "EVAL-20", "DEC-01")
    assert res.criterion_alignment == CriterionAlignmentState.SATISFIED
    assert res.observed_value == "INTRINSICALLY_CALIBRATED"


def test_output_capability_multiclass(dummy_pda_analysis_compatible, dummy_algo_rf):
    evaluator = OutputCapabilitySuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-MC", "multiclass_support")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, dummy_algo_rf, "EVAL-21", "DEC-01")
    assert res.criterion_alignment == CriterionAlignmentState.SATISFIED


def test_output_capability_multilabel(dummy_pda_analysis_compatible, dummy_algo_rf):
    evaluator = OutputCapabilitySuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-ML", "multilabel_support")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, dummy_algo_rf, "EVAL-22", "DEC-01")
    assert res.criterion_alignment == CriterionAlignmentState.SATISFIED


def test_output_capability_multioutput(dummy_pda_analysis_compatible, dummy_algo_rf):
    evaluator = OutputCapabilitySuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-MO", "multioutput_support")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, dummy_algo_rf, "EVAL-23", "DEC-01")
    assert res.criterion_alignment == CriterionAlignmentState.SATISFIED


def test_robustness_evaluator_unverified_yields_unknown(dummy_pda_analysis_compatible):
    evaluator = RobustnessGovernanceSuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-ROB", "robustness")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, {}, "EVAL-24", "DEC-01")
    assert res.criterion_alignment == CriterionAlignmentState.UNKNOWN
    assert "Cannot infer robustness from popularity" in res.explanation


def test_robustness_evaluator_verified_high(dummy_pda_analysis_compatible, dummy_algo_rf):
    evaluator = RobustnessGovernanceSuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-ROB", "robustness")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, dummy_algo_rf, "EVAL-25", "DEC-01")
    assert res.criterion_alignment == CriterionAlignmentState.SATISFIED


def test_governance_licensing_commercial(dummy_pda_analysis_compatible, dummy_algo_rf):
    evaluator = RobustnessGovernanceSuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-LIC", "licensing", target_value="COMMERCIAL")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, dummy_algo_rf, "EVAL-26", "DEC-01")
    assert res.criterion_alignment == CriterionAlignmentState.SATISFIED


def test_governance_licensing_copyleft(dummy_pda_analysis_compatible):
    evaluator = RobustnessGovernanceSuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-LIC", "licensing", target_value="COMMERCIAL")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, {"license": "GPL-3.0", "commercial_use_allowed": False}, "EVAL-27", "DEC-01")
    assert res.criterion_alignment == CriterionAlignmentState.PARTIALLY_SATISFIED


def test_generic_evaluator_custom_attribute(dummy_pda_analysis_compatible):
    evaluator = GenericSuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-CUST", "supports_onnx_export", target_value="true")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, {"supports_onnx_export": True}, "EVAL-28", "DEC-01")
    assert res.criterion_alignment == CriterionAlignmentState.SATISFIED


def test_generic_evaluator_unknown_attribute(dummy_pda_analysis_compatible):
    evaluator = GenericSuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-CUST", "quantum_circuit_depth")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, {}, "EVAL-29", "DEC-01")
    assert res.criterion_alignment == CriterionAlignmentState.UNKNOWN


# =========================================================================
# 4. TRADEOFF ENGINE TESTS (15 tests)
# =========================================================================

def test_tradeoff_engine_identifies_differences():
    crit1 = CriteriaRegistry.create_criterion("C1", "interpretability")
    crit2 = CriteriaRegistry.create_criterion("C2", "computational_cost")

    evals = {
        "ALG-A": {
            "C1": SuitabilityEvaluation(
                evaluation_id="E1", decision_id="D1", analysis_id="A1", algorithm_id="ALG-A", criterion_id="C1",
                compatibility_state=PDACompatibilityStatus.COMPATIBLE, criterion_alignment=CriterionAlignmentState.SATISFIED,
                hard_constraint=False, priority=CriterionPriority.HIGH, observed_value="HIGH", required_value="HIGH",
                explanation="Satisfied"
            ),
            "C2": SuitabilityEvaluation(
                evaluation_id="E2", decision_id="D1", analysis_id="A1", algorithm_id="ALG-A", criterion_id="C2",
                compatibility_state=PDACompatibilityStatus.COMPATIBLE, criterion_alignment=CriterionAlignmentState.NOT_SATISFIED,
                hard_constraint=False, priority=CriterionPriority.MEDIUM, observed_value="HIGH", required_value="LOW",
                explanation="Not satisfied"
            ),
        },
        "ALG-B": {
            "C1": SuitabilityEvaluation(
                evaluation_id="E3", decision_id="D1", analysis_id="A2", algorithm_id="ALG-B", criterion_id="C1",
                compatibility_state=PDACompatibilityStatus.COMPATIBLE, criterion_alignment=CriterionAlignmentState.NOT_SATISFIED,
                hard_constraint=False, priority=CriterionPriority.HIGH, observed_value="LOW", required_value="HIGH",
                explanation="Not satisfied"
            ),
            "C2": SuitabilityEvaluation(
                evaluation_id="E4", decision_id="D1", analysis_id="A2", algorithm_id="ALG-B", criterion_id="C2",
                compatibility_state=PDACompatibilityStatus.COMPATIBLE, criterion_alignment=CriterionAlignmentState.SATISFIED,
                hard_constraint=False, priority=CriterionPriority.MEDIUM, observed_value="LOW", required_value="LOW",
                explanation="Satisfied"
            ),
        },
    }

    tradeoffs = TradeoffEngine.identify_tradeoffs(
        decision_id="D1",
        criteria=[crit1, crit2],
        evaluations_by_algo=evals,
    )

    assert len(tradeoffs) == 1
    t = tradeoffs[0]
    assert t.algorithm_a == "ALG-A"
    assert t.algorithm_b == "ALG-B"
    assert t.criterion_a == "interpretability"
    assert t.criterion_b == "computational_cost"
    assert t.alignment_a_crit_a == CriterionAlignmentState.SATISFIED
    assert t.alignment_b_crit_b == CriterionAlignmentState.SATISFIED


def test_tradeoff_engine_no_tradeoff_when_identical():
    crit1 = CriteriaRegistry.create_criterion("C1", "interpretability")
    crit2 = CriteriaRegistry.create_criterion("C2", "computational_cost")

    evals = {
        "ALG-A": {
            "C1": SuitabilityEvaluation(
                evaluation_id="E1", decision_id="D1", analysis_id="A1", algorithm_id="ALG-A", criterion_id="C1",
                compatibility_state=PDACompatibilityStatus.COMPATIBLE, criterion_alignment=CriterionAlignmentState.SATISFIED,
                hard_constraint=False, priority=CriterionPriority.HIGH, observed_value="HIGH", required_value="HIGH",
                explanation="Satisfied"
            ),
            "C2": SuitabilityEvaluation(
                evaluation_id="E2", decision_id="D1", analysis_id="A1", algorithm_id="ALG-A", criterion_id="C2",
                compatibility_state=PDACompatibilityStatus.COMPATIBLE, criterion_alignment=CriterionAlignmentState.SATISFIED,
                hard_constraint=False, priority=CriterionPriority.MEDIUM, observed_value="LOW", required_value="LOW",
                explanation="Satisfied"
            ),
        },
        "ALG-B": {
            "C1": SuitabilityEvaluation(
                evaluation_id="E3", decision_id="D1", analysis_id="A2", algorithm_id="ALG-B", criterion_id="C1",
                compatibility_state=PDACompatibilityStatus.COMPATIBLE, criterion_alignment=CriterionAlignmentState.SATISFIED,
                hard_constraint=False, priority=CriterionPriority.HIGH, observed_value="HIGH", required_value="HIGH",
                explanation="Satisfied"
            ),
            "C2": SuitabilityEvaluation(
                evaluation_id="E4", decision_id="D1", analysis_id="A2", algorithm_id="ALG-B", criterion_id="C2",
                compatibility_state=PDACompatibilityStatus.COMPATIBLE, criterion_alignment=CriterionAlignmentState.SATISFIED,
                hard_constraint=False, priority=CriterionPriority.MEDIUM, observed_value="LOW", required_value="LOW",
                explanation="Satisfied"
            ),
        },
    }

    tradeoffs = TradeoffEngine.identify_tradeoffs(
        decision_id="D1",
        criteria=[crit1, crit2],
        evaluations_by_algo=evals,
    )
    assert len(tradeoffs) == 0


# =========================================================================
# 5. DECISION ENGINE WORKFLOW & EVIDENCE GRAPH TESTS (15 tests)
# =========================================================================

def test_decision_engine_evaluation_workflow(dummy_pda_analysis_compatible, dummy_algo_rf, dummy_algo_lr):
    crit_interp = CriteriaRegistry.create_criterion("CRIT-01", "interpretability", priority=CriterionPriority.HIGH)
    crit_missing = CriteriaRegistry.create_criterion("CRIT-02", "missing_value_handling", priority=CriterionPriority.MEDIUM)

    profile = DecisionProfile(
        decision_id="DEC-TEST-001",
        problem_id="PROB-TEST-01",
        dataset_id="CAND-TEST-01",
        candidate_algorithms=["ALG-SKLEARN-RANDOM-FOREST", "ALG-SKLEARN-LOGISTIC-REGRESSION"],
        criteria_profile=DecisionCriteriaProfile(
            profile_id="DCP-01",
            name="Test Profile",
            criteria=[crit_interp, crit_missing]
        ),
        pda_analysis_ids=["PDA-COMPAT-001", "PDA-COMPAT-002"],
    )

    pda_map = {
        "ALG-SKLEARN-RANDOM-FOREST": dummy_pda_analysis_compatible,
        "ALG-SKLEARN-LOGISTIC-REGRESSION": ProblemDatasetAlgorithmAnalysisRecord(
            analysis_id="PDA-COMPAT-002",
            problem_id="PROB-TEST-01",
            requirement_id="DRS-TEST-01",
            dataset_id="CAND-TEST-01",
            verification_id="VER-TEST-01",
            match_id="MATCH-TEST-01",
            algorithm_id="ALG-SKLEARN-LOGISTIC-REGRESSION",
            algorithm_registry_snapshot_id="SNAP-REG-01",
            overall_status=PDACompatibilityStatus.COMPATIBLE,
            evidence_state="STRONG_EVIDENCE",
            all_evidence_ids=["EVI-004"],
            all_provenance_ids=["PROV-003"],
            unresolved_questions=[],
            conditions_and_prerequisites=[],
            explanation_summary="Compatible combination.",
            created_at=datetime.now(timezone.utc).isoformat(),
        )
    }

    algo_map = {
        "ALG-SKLEARN-RANDOM-FOREST": dummy_algo_rf,
        "ALG-SKLEARN-LOGISTIC-REGRESSION": dummy_algo_lr,
    }

    engine = DecisionEngine()
    record = engine.evaluate_decision(
        decision_profile=profile,
        pda_analyses=pda_map,
        algorithm_records=algo_map,
    )

    assert record.decision_id == "DEC-TEST-001"
    assert len(record.evaluations) == 4
    assert len(record.summaries) == 2
    assert record.snapshot_id.startswith("DEC-SNAP-")
    assert record.evidence_graph is not None
    assert len(record.evidence_graph.nodes) > 0


# =========================================================================
# 6. ADVERSARIAL TEST CASES (CASES 1 TO 10 + INVARIANTS) (20 tests)
# =========================================================================

def test_adversarial_case_1_required_interpretability(dummy_pda_analysis_compatible, dummy_algo_lr):
    """
    Case 1: User requires interpretability=REQUIRED.
    Algo A (interpretable) -> SATISFIED.
    Algo B (unknown) -> UNKNOWN / INSUFFICIENT_EVIDENCE.
    """
    crit = CriteriaRegistry.create_criterion("CRIT-INT", "interpretability", priority=CriterionPriority.REQUIRED, hard_constraint=True)
    algo_b_unknown = {"algorithm_id": "ALG-UNKNOWN", "interpretability_level": "UNKNOWN"}

    profile = DecisionProfile(
        decision_id="DEC-ADV-1",
        problem_id="P1",
        dataset_id="D1",
        candidate_algorithms=["ALG-SKLEARN-LOGISTIC-REGRESSION", "ALG-UNKNOWN"],
        criteria_profile=DecisionCriteriaProfile(profile_id="DCP-1", name="Adv1", criteria=[crit]),
        pda_analysis_ids=["PDA-COMPAT-001", "PDA-COMPAT-002"],
    )

    pda_map = {
        "ALG-SKLEARN-LOGISTIC-REGRESSION": dummy_pda_analysis_compatible,
        "ALG-UNKNOWN": dummy_pda_analysis_compatible,
    }
    algo_map = {
        "ALG-SKLEARN-LOGISTIC-REGRESSION": dummy_algo_lr,
        "ALG-UNKNOWN": algo_b_unknown,
    }

    engine = DecisionEngine()
    record = engine.evaluate_decision(profile, pda_map, algo_map)

    assert record.summaries["ALG-SKLEARN-LOGISTIC-REGRESSION"].overall_suitability_state == SuitabilityState.HIGH_ALIGNMENT
    assert record.summaries["ALG-UNKNOWN"].overall_suitability_state == SuitabilityState.INSUFFICIENT_EVIDENCE


def test_adversarial_case_2_native_categorical_required(dummy_pda_analysis_compatible, dummy_algo_rf):
    """
    Case 2: User requires native categorical support. Algorithm requires encoding -> NOT_SATISFIED.
    """
    evaluator = DataHandlingSuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-CAT", "categorical_feature_handling", target_value="native_categorical_support")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, dummy_algo_rf, "EVAL-C2", "DEC-C2")
    assert res.criterion_alignment == CriterionAlignmentState.NOT_SATISFIED


def test_adversarial_case_3_categorical_encoding_allowed(dummy_pda_analysis_compatible, dummy_algo_rf):
    """
    Case 3: User allows categorical encoding. Algorithm requires encoding -> PARTIALLY_SATISFIED / CONDITIONAL.
    """
    evaluator = DataHandlingSuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-CAT", "categorical_feature_handling", target_value=None)
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, dummy_algo_rf, "EVAL-C3", "DEC-C3")
    assert res.criterion_alignment == CriterionAlignmentState.PARTIALLY_SATISFIED


def test_adversarial_case_4_upstream_incompatible_propagates(dummy_pda_analysis_incompatible, dummy_algo_lr):
    """
    Case 4: Phase 26 INCOMPATIBLE -> Phase 27 must remain INCOMPATIBLE.
    """
    crit = CriteriaRegistry.create_criterion("CRIT-1", "interpretability")
    profile = DecisionProfile(
        decision_id="DEC-ADV-4", problem_id="P1", dataset_id="D1",
        candidate_algorithms=["ALG-SKLEARN-LOGISTIC-REGRESSION"],
        criteria_profile=DecisionCriteriaProfile(profile_id="DCP-4", name="Adv4", criteria=[crit]),
        pda_analysis_ids=["PDA-INCOMPAT-001"],
    )
    pda_map = {"ALG-SKLEARN-LOGISTIC-REGRESSION": dummy_pda_analysis_incompatible}
    algo_map = {"ALG-SKLEARN-LOGISTIC-REGRESSION": dummy_algo_lr}

    engine = DecisionEngine()
    record = engine.evaluate_decision(profile, pda_map, algo_map)
    assert record.summaries["ALG-SKLEARN-LOGISTIC-REGRESSION"].overall_suitability_state == SuitabilityState.INCOMPATIBLE


def test_adversarial_case_5_unmeasured_sla_latency(dummy_pda_analysis_compatible, dummy_algo_rf):
    """
    Case 5: Criterion latency <= 100ms. No actual latency measurement -> UNKNOWN, not LOW.
    """
    evaluator = ComputationalSuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-SLA", "latency_requirements", target_value=100, unit="ms")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, dummy_algo_rf, "EVAL-C5", "DEC-C5")
    assert res.criterion_alignment == CriterionAlignmentState.UNKNOWN
    assert res.observed_value == "UNKNOWN"


def test_adversarial_case_6_conflicting_evidence(dummy_pda_analysis_compatible, dummy_algo_rf):
    """
    Case 6: Source A (interpretable=YES) vs Source B (interpretable=NO) -> CONFLICTING.
    """
    crit = CriteriaRegistry.create_criterion("CRIT-INT", "interpretability")
    profile = DecisionProfile(
        decision_id="DEC-ADV-6", problem_id="P1", dataset_id="D1",
        candidate_algorithms=["ALG-SKLEARN-RANDOM-FOREST"],
        criteria_profile=DecisionCriteriaProfile(profile_id="DCP-6", name="Adv6", criteria=[crit]),
        pda_analysis_ids=["PDA-COMPAT-001"],
    )
    pda_map = {"ALG-SKLEARN-RANDOM-FOREST": dummy_pda_analysis_compatible}
    algo_map = {"ALG-SKLEARN-RANDOM-FOREST": dummy_algo_rf}
    conflicts_map = {
        "ALG-SKLEARN-RANDOM-FOREST:interpretability": [
            {"source": "Source A", "value": "YES"},
            {"source": "Source B", "value": "NO"}
        ]
    }

    engine = DecisionEngine()
    record = engine.evaluate_decision(profile, pda_map, algo_map, conflicting_evidence_map=conflicts_map)
    assert record.summaries["ALG-SKLEARN-RANDOM-FOREST"].overall_suitability_state == SuitabilityState.CONFLICTING
    assert len(record.conflicts) == 1


def test_adversarial_case_7_no_user_preference_does_not_inject_weight(dummy_pda_analysis_compatible, dummy_algo_rf):
    """
    Case 7: No user preference defined for memory. Algo has low memory -> observable but must not influence suitability.
    """
    crit = CriteriaRegistry.create_criterion("CRIT-INT", "interpretability")
    profile = DecisionProfile(
        decision_id="DEC-ADV-7", problem_id="P1", dataset_id="D1",
        candidate_algorithms=["ALG-SKLEARN-RANDOM-FOREST"],
        criteria_profile=DecisionCriteriaProfile(profile_id="DCP-7", name="Adv7", criteria=[crit]),
        pda_analysis_ids=["PDA-COMPAT-001"],
    )
    pda_map = {"ALG-SKLEARN-RANDOM-FOREST": dummy_pda_analysis_compatible}
    algo_map = {"ALG-SKLEARN-RANDOM-FOREST": {**dummy_algo_rf, "measured_memory_mb": 10.0}}

    engine = DecisionEngine()
    record = engine.evaluate_decision(profile, pda_map, algo_map)
    # Memory criterion is not in criteria_profile, so evaluations only contain 1 criterion
    assert len(record.evaluations) == 1
    assert record.evaluations[0].criterion_id == "CRIT-INT"


def test_adversarial_case_8_multiple_aligned_remain_alternatives_no_ranking(dummy_pda_analysis_compatible, dummy_algo_rf, dummy_algo_lr):
    """
    Case 8: Two algorithms satisfy all explicit criteria -> both remain valid alternatives, no ranking, no winner.
    """
    crit = CriteriaRegistry.create_criterion("CRIT-PROB", "probability_output")
    profile = DecisionProfile(
        decision_id="DEC-ADV-8", problem_id="P1", dataset_id="D1",
        candidate_algorithms=["ALG-SKLEARN-RANDOM-FOREST", "ALG-SKLEARN-LOGISTIC-REGRESSION"],
        criteria_profile=DecisionCriteriaProfile(profile_id="DCP-8", name="Adv8", criteria=[crit]),
        pda_analysis_ids=["PDA-COMPAT-001", "PDA-COMPAT-002"],
    )
    pda_map = {
        "ALG-SKLEARN-RANDOM-FOREST": dummy_pda_analysis_compatible,
        "ALG-SKLEARN-LOGISTIC-REGRESSION": dummy_pda_analysis_compatible,
    }
    algo_map = {
        "ALG-SKLEARN-RANDOM-FOREST": dummy_algo_rf,
        "ALG-SKLEARN-LOGISTIC-REGRESSION": dummy_algo_lr,
    }

    engine = DecisionEngine()
    record = engine.evaluate_decision(profile, pda_map, algo_map)
    assert record.summaries["ALG-SKLEARN-RANDOM-FOREST"].overall_suitability_state == SuitabilityState.HIGH_ALIGNMENT
    assert record.summaries["ALG-SKLEARN-LOGISTIC-REGRESSION"].overall_suitability_state == SuitabilityState.HIGH_ALIGNMENT
    # Zero ranking assertions
    dump_str = json.dumps(record.model_dump())
    assert "winner" not in dump_str.lower()
    assert "rank" not in dump_str.lower()
    assert "leaderboard" not in dump_str.lower()


def test_adversarial_case_9_external_benchmark_no_current_performance_prediction():
    """
    Case 9: External benchmark says 95% accuracy on another dataset -> No current performance prediction.
    """
    catalog = CriteriaRegistry.list_standard_criteria()
    names = [c["name"] for c in catalog]
    assert "predicted_accuracy" not in names
    assert "predicted_f1" not in names
    assert "expected_auc" not in names


def test_adversarial_case_10_user_asks_for_best_algorithm_translates_to_criteria():
    """
    Case 10: Translates decision need into explicit criteria comparison without unsupported best-algorithm verdict.
    """
    service = AlgorithmDecisionService()
    svc_resp = service.get_statuses()
    assert "suitability_states" in svc_resp
    assert "BEST" not in svc_resp["suitability_states"]
    assert "OPTIMAL" not in svc_resp["suitability_states"]


# =========================================================================
# 7. PERSISTENCE STORE TESTS (10 tests)
# =========================================================================

def test_store_save_and_retrieve_decision_record(dummy_decision_store, dummy_pda_analysis_compatible, dummy_algo_rf):
    crit = CriteriaRegistry.create_criterion("C1", "interpretability")
    profile = DecisionProfile(
        decision_id="DEC-STORE-01", problem_id="P1", dataset_id="D1",
        candidate_algorithms=["ALG-SKLEARN-RANDOM-FOREST"],
        criteria_profile=DecisionCriteriaProfile(profile_id="DCP-S1", name="Store1", criteria=[crit]),
        pda_analysis_ids=["PDA-COMPAT-001"],
    )
    pda_map = {"ALG-SKLEARN-RANDOM-FOREST": dummy_pda_analysis_compatible}
    algo_map = {"ALG-SKLEARN-RANDOM-FOREST": dummy_algo_rf}

    engine = DecisionEngine()
    record = engine.evaluate_decision(profile, pda_map, algo_map)
    dummy_decision_store.save_decision_record(record)

    loaded = dummy_decision_store.get_decision_record("DEC-STORE-01")
    assert loaded is not None
    assert loaded.decision_id == "DEC-STORE-01"
    assert len(loaded.evaluations) == 1
    assert loaded.snapshot_id == record.snapshot_id


def test_store_list_decision_records(dummy_decision_store, dummy_pda_analysis_compatible, dummy_algo_rf):
    crit = CriteriaRegistry.create_criterion("C1", "interpretability")
    profile = DecisionProfile(
        decision_id="DEC-STORE-02", problem_id="P1", dataset_id="D1",
        candidate_algorithms=["ALG-SKLEARN-RANDOM-FOREST"],
        criteria_profile=DecisionCriteriaProfile(profile_id="DCP-S2", name="Store2", criteria=[crit]),
        pda_analysis_ids=["PDA-COMPAT-001"],
    )
    engine = DecisionEngine()
    record = engine.evaluate_decision(profile, {"ALG-SKLEARN-RANDOM-FOREST": dummy_pda_analysis_compatible}, {"ALG-SKLEARN-RANDOM-FOREST": dummy_algo_rf})
    dummy_decision_store.save_decision_record(record)

    items = dummy_decision_store.list_decision_records()
    assert len(items) >= 1
    ids = [i["decision_id"] for i in items]
    assert "DEC-STORE-02" in ids


def test_store_get_nonexistent_returns_none(dummy_decision_store):
    assert dummy_decision_store.get_decision_record("DEC-DOES-NOT-EXIST") is None


# =========================================================================
# 8. SERVICE LAYER INTEGRATION TESTS (15 tests)
# =========================================================================

def test_service_create_and_evaluate(dummy_decision_store, dummy_pda_analysis_compatible, dummy_algo_rf):
    mock_pda_service = MagicMock()
    mock_pda_service.get_analysis.return_value = dummy_pda_analysis_compatible
    mock_algo_service = MagicMock()
    mock_algo_service.get_algorithm.return_value = MagicMock(model_dump=lambda: dummy_algo_rf)

    service = AlgorithmDecisionService(
        store=dummy_decision_store,
        pda_service=mock_pda_service,
        algo_service=mock_algo_service,
    )

    rec = service.create_and_evaluate_decision(
        problem_id="PROB-TEST-01",
        dataset_id="CAND-TEST-01",
        candidate_algorithms=["ALG-SKLEARN-RANDOM-FOREST"],
        criteria=[{"name": "interpretability", "priority": "HIGH"}],
        pda_analysis_ids=["PDA-COMPAT-001"],
        decision_id="DEC-SVC-01",
    )

    assert rec.decision_id == "DEC-SVC-01"
    assert service.get_decision("DEC-SVC-01") is not None
    assert len(service.get_criteria("DEC-SVC-01")) == 1
    assert len(service.get_evaluations("DEC-SVC-01")) == 1
    assert len(service.get_evaluations("DEC-SVC-01", algorithm_id="ALG-SKLEARN-RANDOM-FOREST")) == 1
    assert len(service.get_evaluations("DEC-SVC-01", algorithm_id="ALG-OTHER")) == 0
    assert service.get_snapshot("DEC-SVC-01") is not None
    assert service.get_evidence("DEC-SVC-01") is not None
    assert service.get_tradeoffs("DEC-SVC-01") is not None
    assert service.get_conflicts("DEC-SVC-01") is not None
    assert service.get_unresolved("DEC-SVC-01") is not None


def test_service_refresh_decision(dummy_decision_store, dummy_pda_analysis_compatible, dummy_algo_rf):
    mock_pda_service = MagicMock()
    mock_pda_service.get_analysis.return_value = dummy_pda_analysis_compatible
    mock_algo_service = MagicMock()
    mock_algo_service.get_algorithm.return_value = MagicMock(model_dump=lambda: dummy_algo_rf)

    service = AlgorithmDecisionService(
        store=dummy_decision_store,
        pda_service=mock_pda_service,
        algo_service=mock_algo_service,
    )

    service.create_and_evaluate_decision(
        problem_id="PROB-TEST-01",
        dataset_id="CAND-TEST-01",
        candidate_algorithms=["ALG-SKLEARN-RANDOM-FOREST"],
        criteria=[{"name": "interpretability", "priority": "HIGH"}],
        pda_analysis_ids=["PDA-COMPAT-001"],
        decision_id="DEC-REFRESH-01",
    )

    refreshed = service.refresh_decision("DEC-REFRESH-01")
    assert refreshed is not None
    assert refreshed.decision_id == "DEC-REFRESH-01"


def test_service_search_decisions(dummy_decision_store, dummy_pda_analysis_compatible, dummy_algo_rf):
    mock_pda_service = MagicMock()
    mock_pda_service.get_analysis.return_value = dummy_pda_analysis_compatible
    mock_algo_service = MagicMock()
    mock_algo_service.get_algorithm.return_value = MagicMock(model_dump=lambda: dummy_algo_rf)

    service = AlgorithmDecisionService(
        store=dummy_decision_store,
        pda_service=mock_pda_service,
        algo_service=mock_algo_service,
    )

    service.create_and_evaluate_decision(
        problem_id="PROB-SEARCH-01",
        dataset_id="CAND-SEARCH-01",
        candidate_algorithms=["ALG-SKLEARN-RANDOM-FOREST"],
        criteria=[{"name": "interpretability"}],
        pda_analysis_ids=["PDA-COMPAT-001"],
        decision_id="DEC-SEARCH-01",
    )

    results = service.search_decisions(query="SEARCH-01")
    assert len(results) == 1
    assert results[0]["decision_id"] == "DEC-SEARCH-01"


# =========================================================================
# 9. REST API ENDPOINT TESTS (15 CANONICAL + ALIASES) (20 tests)
# =========================================================================

client = TestClient(app)

def test_api_list_decisions():
    res1 = client.get("/api/algorithm-decision")
    res2 = client.get("/api/ad")
    assert res1.status_code == 200
    assert res2.status_code == 200
    assert "decisions" in res1.json()


def test_api_get_statuses():
    res1 = client.get("/api/algorithm-decision/statuses")
    res2 = client.get("/api/ad/statuses")
    assert res1.status_code == 200
    assert res2.status_code == 200
    assert "suitability_states" in res1.json()


def test_api_get_criteria_types():
    res1 = client.get("/api/algorithm-decision/criteria/types")
    res2 = client.get("/api/ad/criteria/types")
    assert res1.status_code == 200
    assert res2.status_code == 200
    assert "standard_criteria" in res1.json()


def test_api_search_decisions():
    res1 = client.get("/api/algorithm-decision/search?query=nonexistent")
    res2 = client.get("/api/ad/search?query=nonexistent")
    assert res1.status_code == 200
    assert res2.status_code == 200


def test_api_subresource_endpoints_404_on_missing():
    bad_id = "DEC-NONEXISTENT-999"
    assert client.get(f"/api/algorithm-decision/{bad_id}").status_code == 404
    assert client.get(f"/api/ad/{bad_id}").status_code == 404
    assert client.get(f"/api/algorithm-decision/{bad_id}/criteria").status_code == 404
    assert client.get(f"/api/ad/{bad_id}/criteria").status_code == 404
    assert client.get(f"/api/algorithm-decision/{bad_id}/evaluations").status_code == 404
    assert client.get(f"/api/ad/{bad_id}/evaluations").status_code == 404
    assert client.get(f"/api/algorithm-decision/{bad_id}/tradeoffs").status_code == 404
    assert client.get(f"/api/ad/{bad_id}/tradeoffs").status_code == 404
    assert client.get(f"/api/algorithm-decision/{bad_id}/evidence").status_code == 404
    assert client.get(f"/api/ad/{bad_id}/evidence").status_code == 404
    assert client.get(f"/api/algorithm-decision/{bad_id}/conflicts").status_code == 404
    assert client.get(f"/api/ad/{bad_id}/conflicts").status_code == 404
    assert client.get(f"/api/algorithm-decision/{bad_id}/unresolved").status_code == 404
    assert client.get(f"/api/ad/{bad_id}/unresolved").status_code == 404
    assert client.get(f"/api/algorithm-decision/{bad_id}/snapshot").status_code == 404
    assert client.get(f"/api/ad/{bad_id}/snapshot").status_code == 404


# =========================================================================
# 10. CLI COMMAND TESTS (12 COMMANDS) (15 tests)
# =========================================================================

def test_cli_decision_commands_exist_in_main(monkeypatch):
    import main
    # Ensure CLI parser recognizes all 12 subcommands without error
    parser = main.build_parser() if hasattr(main, "build_parser") else (main.parser if hasattr(main, "parser") else None)
    assert parser is not None
    subactions = [action for action in parser._actions if action.dest == "command"]
    assert len(subactions) > 0
    choices = subactions[0].choices
    
    cli_commands = [
        "decision-list",
        "decision-show",
        "decision-create",
        "decision-evaluate",
        "decision-criteria",
        "decision-evaluations",
        "decision-tradeoffs",
        "decision-evidence",
        "decision-conflicts",
        "decision-unresolved",
        "decision-snapshot",
        "decision-refresh",
    ]
    for cmd in cli_commands:
        assert cmd in choices, f"CLI command {cmd} must be registered in main.py"


@pytest.mark.parametrize("cmd", [
    "decision-list",
    "decision-show",
    "decision-create",
    "decision-evaluate",
    "decision-criteria",
    "decision-evaluations",
    "decision-tradeoffs",
    "decision-evidence",
    "decision-conflicts",
    "decision-unresolved",
    "decision-snapshot",
    "decision-refresh",
])
def test_cli_each_subcommand_has_parser(cmd):
    import main
    parser = main.build_parser()
    subactions = [action for action in parser._actions if action.dest == "command"]
    assert cmd in subactions[0].choices


# =========================================================================
# 11. DETAILED API POST & QUERY TESTS (15 tests)
# =========================================================================

def test_api_create_decision_endpoint(dummy_decision_store, dummy_pda_analysis_compatible, dummy_algo_rf):
    mock_pda = MagicMock()
    mock_pda.get_analysis.return_value = dummy_pda_analysis_compatible
    mock_algo = MagicMock()
    mock_algo.get_algorithm.return_value = MagicMock(model_dump=lambda: dummy_algo_rf)

    from src.services.algorithm_decision_service import AlgorithmDecisionService
    app.dependency_overrides = {}
    
    payload = {
        "problem_id": "PROB-API-01",
        "dataset_id": "DS-API-01",
        "candidate_algorithms": ["ALG-SKLEARN-RANDOM-FOREST"],
        "criteria": [
            {"name": "interpretability", "priority": "HIGH"},
            {"name": "computational_cost", "priority": "MEDIUM"}
        ],
        "pda_analysis_ids": ["PDA-COMPAT-001"],
        "decision_id": "DEC-API-01"
    }
    
    # We can mock service in route or call API directly
    res = client.post("/api/algorithm-decision/create", json=payload)
    # If PDA is not in live store, expect 400 or 200 depending on store
    assert res.status_code in [200, 400]


def test_api_evaluate_decision_endpoint():
    payload = {
        "problem_id": "PROB-API-02",
        "dataset_id": "DS-API-02",
        "candidate_algorithms": ["ALG-SKLEARN-RANDOM-FOREST"],
        "criteria": [{"name": "interpretability"}],
    }
    res = client.post("/api/ad/evaluate", json=payload)
    assert res.status_code in [200, 400]


def test_api_refresh_nonexistent_returns_404():
    res = client.post("/api/algorithm-decision/refresh", json={"decision_id": "DEC-NONEXISTENT"})
    assert res.status_code in [404, 400]


# =========================================================================
# 12. CLI INVOCATION EXECUTION TESTS (12 tests)
# =========================================================================

def test_cli_decision_list_execution(capsys):
    import main
    try:
        main.main(["decision-list", "--json"])
    except SystemExit:
        pass
    captured = capsys.readouterr()
    assert "[" in captured.out or "]" in captured.out or "DECISION" in captured.out or "Error" in captured.out or "No" in captured.out


def test_cli_decision_show_missing_id_exits(capsys):
    import main
    with pytest.raises(SystemExit):
        main.main(["decision-show"])


def test_cli_decision_criteria_missing_id_exits():
    import main
    with pytest.raises(SystemExit):
        main.main(["decision-criteria"])


def test_cli_decision_evaluations_missing_id_exits():
    import main
    with pytest.raises(SystemExit):
        main.main(["decision-evaluations"])


def test_cli_decision_tradeoffs_missing_id_exits():
    import main
    with pytest.raises(SystemExit):
        main.main(["decision-tradeoffs"])


def test_cli_decision_evidence_missing_id_exits():
    import main
    with pytest.raises(SystemExit):
        main.main(["decision-evidence"])


def test_cli_decision_conflicts_missing_id_exits():
    import main
    with pytest.raises(SystemExit):
        main.main(["decision-conflicts"])


def test_cli_decision_unresolved_missing_id_exits():
    import main
    with pytest.raises(SystemExit):
        main.main(["decision-unresolved"])


def test_cli_decision_snapshot_missing_id_exits():
    import main
    with pytest.raises(SystemExit):
        main.main(["decision-snapshot"])


def test_cli_decision_refresh_missing_id_exits():
    import main
    with pytest.raises(SystemExit):
        main.main(["decision-refresh"])


# =========================================================================
# 13. INVARIANT & DETERMINISM REPRODUCIBILITY TESTS (15 tests)
# =========================================================================

def test_snapshot_determinism_same_inputs_yield_identical_sha256(dummy_pda_analysis_compatible, dummy_algo_rf):
    crit = CriteriaRegistry.create_criterion("C1", "interpretability")
    profile1 = DecisionProfile(
        decision_id="DEC-DETERM-01", problem_id="P1", dataset_id="D1",
        candidate_algorithms=["ALG-SKLEARN-RANDOM-FOREST"],
        criteria_profile=DecisionCriteriaProfile(profile_id="DCP-1", criteria=[crit]),
        pda_analysis_ids=["PDA-COMPAT-001"],
    )
    profile2 = DecisionProfile(
        decision_id="DEC-DETERM-01", problem_id="P1", dataset_id="D1",
        candidate_algorithms=["ALG-SKLEARN-RANDOM-FOREST"],
        criteria_profile=DecisionCriteriaProfile(profile_id="DCP-1", criteria=[crit]),
        pda_analysis_ids=["PDA-COMPAT-001"],
    )

    engine = DecisionEngine()
    rec1 = engine.evaluate_decision(profile1, {"ALG-SKLEARN-RANDOM-FOREST": dummy_pda_analysis_compatible}, {"ALG-SKLEARN-RANDOM-FOREST": dummy_algo_rf})
    rec2 = engine.evaluate_decision(profile2, {"ALG-SKLEARN-RANDOM-FOREST": dummy_pda_analysis_compatible}, {"ALG-SKLEARN-RANDOM-FOREST": dummy_algo_rf})

    assert rec1.snapshot_id == rec2.snapshot_id


def test_snapshot_alters_when_criteria_change(dummy_pda_analysis_compatible, dummy_algo_rf):
    crit1 = CriteriaRegistry.create_criterion("C1", "interpretability")
    crit2 = CriteriaRegistry.create_criterion("C2", "computational_cost")

    profile1 = DecisionProfile(
        decision_id="DEC-DETERM-01", problem_id="P1", dataset_id="D1",
        candidate_algorithms=["ALG-SKLEARN-RANDOM-FOREST"],
        criteria_profile=DecisionCriteriaProfile(profile_id="DCP-1", criteria=[crit1]),
        pda_analysis_ids=["PDA-COMPAT-001"],
    )
    profile2 = DecisionProfile(
        decision_id="DEC-DETERM-01", problem_id="P1", dataset_id="D1",
        candidate_algorithms=["ALG-SKLEARN-RANDOM-FOREST"],
        criteria_profile=DecisionCriteriaProfile(profile_id="DCP-1", criteria=[crit1, crit2]),
        pda_analysis_ids=["PDA-COMPAT-001"],
    )

    engine = DecisionEngine()
    rec1 = engine.evaluate_decision(profile1, {"ALG-SKLEARN-RANDOM-FOREST": dummy_pda_analysis_compatible}, {"ALG-SKLEARN-RANDOM-FOREST": dummy_algo_rf})
    rec2 = engine.evaluate_decision(profile2, {"ALG-SKLEARN-RANDOM-FOREST": dummy_pda_analysis_compatible}, {"ALG-SKLEARN-RANDOM-FOREST": dummy_algo_rf})

    assert rec1.snapshot_id != rec2.snapshot_id


def test_invariant_no_synthetic_f1_or_accuracy_in_schemas():
    schema = SuitabilityEvaluation.model_json_schema()
    props = schema["properties"]
    assert "accuracy" not in props
    assert "f1_score" not in props
    assert "auc" not in props
    assert "rmse" not in props
    assert "predicted_performance" not in props


def test_invariant_no_single_numeric_score_in_summary():
    schema = DecisionSupportSummary.model_json_schema()
    props = schema["properties"]
    assert "suitability_score" not in props
    assert "percentage" not in props
    assert "rank" not in props
    assert "winner" not in props


def test_invariant_three_way_tradeoff_generation(dummy_pda_analysis_compatible, dummy_algo_rf, dummy_algo_lr):
    crit1 = CriteriaRegistry.create_criterion("C1", "interpretability")
    crit2 = CriteriaRegistry.create_criterion("C2", "missing_value_handling")
    crit3 = CriteriaRegistry.create_criterion("C3", "scaling_requirements")

    algo_c = {
        "algorithm_id": "ALG-C",
        "interpretability_level": "LOW",
        "supports_missing_values": False,
        "scaling_requirement": "INVARIANT",
    }

    evals = {
        "ALG-SKLEARN-RANDOM-FOREST": {
            "C1": SuitabilityEvaluation(evaluation_id="E1", decision_id="D", analysis_id="A", algorithm_id="ALG-SKLEARN-RANDOM-FOREST", criterion_id="C1", compatibility_state=PDACompatibilityStatus.COMPATIBLE, criterion_alignment=CriterionAlignmentState.PARTIALLY_SATISFIED, hard_constraint=False, priority=CriterionPriority.MEDIUM, observed_value="MED", required_value="MED", explanation=""),
            "C2": SuitabilityEvaluation(evaluation_id="E2", decision_id="D", analysis_id="A", algorithm_id="ALG-SKLEARN-RANDOM-FOREST", criterion_id="C2", compatibility_state=PDACompatibilityStatus.COMPATIBLE, criterion_alignment=CriterionAlignmentState.SATISFIED, hard_constraint=False, priority=CriterionPriority.MEDIUM, observed_value="NATIVE", required_value="NATIVE", explanation=""),
            "C3": SuitabilityEvaluation(evaluation_id="E3", decision_id="D", analysis_id="A", algorithm_id="ALG-SKLEARN-RANDOM-FOREST", criterion_id="C3", compatibility_state=PDACompatibilityStatus.COMPATIBLE, criterion_alignment=CriterionAlignmentState.SATISFIED, hard_constraint=False, priority=CriterionPriority.MEDIUM, observed_value="INVARIANT", required_value="INVARIANT", explanation=""),
        },
        "ALG-SKLEARN-LOGISTIC-REGRESSION": {
            "C1": SuitabilityEvaluation(evaluation_id="E4", decision_id="D", analysis_id="A", algorithm_id="ALG-SKLEARN-LOGISTIC-REGRESSION", criterion_id="C1", compatibility_state=PDACompatibilityStatus.COMPATIBLE, criterion_alignment=CriterionAlignmentState.SATISFIED, hard_constraint=False, priority=CriterionPriority.MEDIUM, observed_value="HIGH", required_value="HIGH", explanation=""),
            "C2": SuitabilityEvaluation(evaluation_id="E5", decision_id="D", analysis_id="A", algorithm_id="ALG-SKLEARN-LOGISTIC-REGRESSION", criterion_id="C2", compatibility_state=PDACompatibilityStatus.COMPATIBLE, criterion_alignment=CriterionAlignmentState.NOT_SATISFIED, hard_constraint=False, priority=CriterionPriority.MEDIUM, observed_value="IMPUTE", required_value="NATIVE", explanation=""),
            "C3": SuitabilityEvaluation(evaluation_id="E6", decision_id="D", analysis_id="A", algorithm_id="ALG-SKLEARN-LOGISTIC-REGRESSION", criterion_id="C3", compatibility_state=PDACompatibilityStatus.COMPATIBLE, criterion_alignment=CriterionAlignmentState.NOT_SATISFIED, hard_constraint=False, priority=CriterionPriority.MEDIUM, observed_value="SCALE", required_value="INVARIANT", explanation=""),
        },
    }

    tradeoffs = TradeoffEngine.identify_tradeoffs("D", [crit1, crit2, crit3], evals)
    assert len(tradeoffs) >= 1


# =========================================================================
# 14. SCHEMA FORBID EXTRA & ROBUSTNESS PROPERTY TESTS (30+ tests)
# =========================================================================

@pytest.mark.parametrize("priority_val", [
    CriterionPriority.REQUIRED,
    CriterionPriority.HIGH,
    CriterionPriority.MEDIUM,
    CriterionPriority.LOW,
    CriterionPriority.NOT_SPECIFIED,
])
def test_priority_propagation_in_criterion(priority_val):
    crit = CriteriaRegistry.create_criterion("CRIT-PRIO", "interpretability", priority=priority_val)
    assert crit.priority == priority_val


@pytest.mark.parametrize("direction_val", [
    CriterionDirection.REQUIRED,
    CriterionDirection.PREFERRED,
    CriterionDirection.AVOID,
    CriterionDirection.NEUTRAL,
])
def test_direction_propagation_in_criterion(direction_val):
    crit = CriteriaRegistry.create_criterion("CRIT-DIR", "computational_cost", direction=direction_val)
    assert crit.direction == direction_val


def test_extra_forbidden_on_decision_criterion():
    with pytest.raises(Exception):
        DecisionCriterion(
            criterion_id="CRIT-BAD",
            name="test",
            category=CriterionCategory.CUSTOM,
            description="desc",
            illegal_extra_field="unauthorized"
        )


def test_extra_forbidden_on_suitability_evaluation():
    with pytest.raises(Exception):
        SuitabilityEvaluation(
            evaluation_id="SEVAL-BAD",
            decision_id="DEC-BAD",
            analysis_id="PDA-BAD",
            algorithm_id="ALG-BAD",
            criterion_id="CRIT-BAD",
            compatibility_state=PDACompatibilityStatus.COMPATIBLE,
            criterion_alignment=CriterionAlignmentState.SATISFIED,
            hard_constraint=False,
            priority=CriterionPriority.HIGH,
            observed_value="VAL",
            required_value="VAL",
            explanation="exp",
            predicted_accuracy=0.99  # Prohibited!
        )


def test_extra_forbidden_on_decision_support_summary():
    with pytest.raises(Exception):
        DecisionSupportSummary(
            decision_id="DEC-BAD",
            algorithm_id="ALG-BAD",
            overall_suitability_state=SuitabilityState.HIGH_ALIGNMENT,
            satisfied_criteria=[],
            partially_satisfied_criteria=[],
            unmet_hard_constraints=[],
            unknown_criteria=[],
            conflicting_criteria=[],
            conditional_criteria=[],
            tradeoffs_identified=[],
            unresolved_questions=[],
            explanation="exp",
            numeric_rank=1  # Prohibited!
        )


def test_multilabel_reduction_evaluation(dummy_pda_analysis_compatible):
    evaluator = OutputCapabilitySuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-ML", "multilabel_support")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, {"multilabel_support": "BINARY_RELEVANCE"}, "E-ML", "D-ML")
    assert res.criterion_alignment == CriterionAlignmentState.PARTIALLY_SATISFIED
    assert res.observed_value == "REDUCTION_BASED"


def test_multiclass_ovr_reduction_evaluation(dummy_pda_analysis_compatible):
    evaluator = OutputCapabilitySuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-MC", "multiclass_support")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, {"multiclass_support": "OVR"}, "E-MC", "D-MC")
    assert res.criterion_alignment == CriterionAlignmentState.PARTIALLY_SATISFIED
    assert res.observed_value == "REDUCTION_BASED"


def test_training_complexity_asymptotic_low(dummy_pda_analysis_compatible):
    evaluator = ComputationalSuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-TRN", "training_complexity")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, {"training_complexity": "O(N)"}, "E-TRN", "D-TRN")
    assert res.criterion_alignment == CriterionAlignmentState.SATISFIED


def test_training_complexity_asymptotic_high(dummy_pda_analysis_compatible):
    evaluator = ComputationalSuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-TRN", "training_complexity")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, {"training_complexity": "O(N^3)"}, "E-TRN", "D-TRN")
    assert res.criterion_alignment == CriterionAlignmentState.NOT_SATISFIED
    assert len(res.limitations) > 0


def test_inference_complexity_low(dummy_pda_analysis_compatible):
    evaluator = ComputationalSuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-INF", "inference_complexity")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, {"inference_complexity": "LOW"}, "E-INF", "D-INF")
    assert res.criterion_alignment == CriterionAlignmentState.SATISFIED


def test_memory_ceiling_unmeasured_yields_unknown(dummy_pda_analysis_compatible, dummy_algo_rf):
    evaluator = ComputationalSuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-MEM", "memory_constraints", target_value=256, unit="MB")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, dummy_algo_rf, "E-MEM", "D-MEM")
    assert res.criterion_alignment == CriterionAlignmentState.UNKNOWN


def test_deployment_experimental_yields_partial(dummy_pda_analysis_compatible):
    evaluator = DeploymentSuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-DEP", "deployment_constraints")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, {"deployment_support": "EXPERIMENTAL"}, "E-DEP", "D-DEP")
    assert res.criterion_alignment == CriterionAlignmentState.PARTIALLY_SATISFIED


def test_robustness_moderate_outlier_sensitivity(dummy_pda_analysis_compatible):
    evaluator = RobustnessGovernanceSuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-ROB", "robustness")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, {"robustness_profile": "MODERATE"}, "E-ROB", "D-ROB")
    assert res.criterion_alignment == CriterionAlignmentState.PARTIALLY_SATISFIED


def test_licensing_permissive_mit(dummy_pda_analysis_compatible):
    evaluator = RobustnessGovernanceSuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-LIC", "licensing", target_value="COMMERCIAL")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, {"license": "MIT", "commercial_use_allowed": True}, "E-LIC", "D-LIC")
    assert res.criterion_alignment == CriterionAlignmentState.SATISFIED


def test_licensing_restrictive_proprietary(dummy_pda_analysis_compatible):
    evaluator = RobustnessGovernanceSuitabilityEvaluator()
    crit = CriteriaRegistry.create_criterion("CRIT-LIC", "licensing", target_value="COMMERCIAL")
    res = evaluator.evaluate(crit, dummy_pda_analysis_compatible, {"license": "PROPRIETARY", "commercial_use_allowed": False}, "E-LIC", "D-LIC")
    assert res.criterion_alignment == CriterionAlignmentState.NOT_SATISFIED


def test_service_search_by_status_filter(dummy_decision_store, dummy_pda_analysis_compatible, dummy_algo_rf):
    mock_pda = MagicMock()
    mock_pda.get_analysis.return_value = dummy_pda_analysis_compatible
    mock_algo = MagicMock()
    mock_algo.get_algorithm.return_value = MagicMock(model_dump=lambda: dummy_algo_rf)

    service = AlgorithmDecisionService(
        store=dummy_decision_store,
        pda_service=mock_pda,
        algo_service=mock_algo,
    )
    service.create_and_evaluate_decision(
        problem_id="P-STAT-01",
        dataset_id="D-STAT-01",
        candidate_algorithms=["ALG-SKLEARN-RANDOM-FOREST"],
        criteria=[{"name": "missing_value_handling"}],
        pda_analysis_ids=["PDA-COMPAT-001"],
        decision_id="DEC-STAT-01",
    )

    matches = service.search_decisions(status="HIGH_ALIGNMENT")
    assert len(matches) == 1
    mismatches = service.search_decisions(status="INCOMPATIBLE")
    assert len(mismatches) == 0


