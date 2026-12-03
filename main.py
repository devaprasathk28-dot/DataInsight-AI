import sys
import argparse
import json
import json as _json
import pandas as pd
import numpy as np

from src.generate_dataset import generate_synthetic_dataset
from src.ml.trainer import ModelTrainer
from src.ml.evaluator import ModelEvaluator
from src.ml.predictor import QualityPredictor
from src.ml.classification.generate_binary_dataset import generate_binary_readiness_dataset
from src.ml.classification.binary_trainer import BinaryModelTrainer
from src.ml.classification.binary_predictor import BinaryReadinessPredictor
from src.ml.classification.generate_multiclass_dataset import generate_multiclass_readiness_dataset
from src.ml.classification.multiclass_trainer import MulticlassModelTrainer
from src.ml.classification.multiclass_predictor import MulticlassReadinessPredictor
from src.ml.classification.generate_multilabel_dataset import generate_multilabel_risk_dataset
from src.ml.classification.multilabel_trainer import MultilabelModelTrainer
from src.ml.classification.multilabel_predictor import MultilabelRiskPredictor
from src.ml.explainability.explainability_engine import ExplainabilityEngine
from src.services.dataset_doctor_service import DatasetDoctorService
from src.services.what_if_service import WhatIfSimulationService
from src.ml.experiments.experiment_runner import ExperimentRunner
from src.ml.experiments.experiment_registry import ExperimentRegistry
from src.ml.leakage.leakage_detector import DataLeakageDetector
from src.analyzers.dataset_analyzer import DatasetAnalyzer
from src.services.dataset_version_service import DatasetVersionRegistry, DatasetFingerprint
from src.services.drift_service import DriftService, DriftRegistry
from src.services.performance_monitoring_service import PerformanceMonitoringService, PerformanceRegistry
from src.services.robustness_service import RobustnessService, RobustnessRegistry
from src.services.model_benchmark_service import ModelBenchmarkService, ModelBenchmarkRegistry
from src.services.calibration_service import ModelCalibrationService, ModelCalibrationRegistry
from src.services.selective_prediction_service import SelectivePredictionService, SelectivePredictionRegistry
from src.services.problem_intelligence_service import ProblemIntelligenceService, ProblemIntelligenceRegistry
from src.services.data_requirement_service import DataRequirementService, DataRequirementRegistry
from src.ml.benchmarking.model_candidate_registry import ModelCandidateRegistry

def build_parser():
    parser = argparse.ArgumentParser(
        description="DataInsight AI — Dataset Quality & ML Readiness Platform CLI Manager"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Command: generate
    gen_parser = subparsers.add_parser("generate", help="Generate synthetic regression profiling dataset")
    gen_parser.add_argument("--samples", type=int, default=1000, help="Number of synthetic samples to generate")

    # Command: train
    subparsers.add_parser("train", help="Train regression models (Random Forest, Extra Trees, XGBoost)")

    # Command: evaluate
    subparsers.add_parser("evaluate", help="Evaluate champion regression model")

    # Command: run-all
    run_all_parser = subparsers.add_parser("run-all", help="Run full regression pipeline: generate, train, evaluate")
    run_all_parser.add_argument("--samples", type=int, default=1000, help="Number of synthetic samples to generate")

    # Command: predict
    pred_parser = subparsers.add_parser("predict", help="Predict dataset quality score (0-100)")
    pred_parser.add_argument("--file", type=str, default=None, help="Path to CSV dataset file")

    # Command: train-binary
    bin_train_parser = subparsers.add_parser("train-binary", help="Train prototype binary ML readiness classifiers")
    bin_train_parser.add_argument("--samples", type=int, default=1000, help="Number of synthetic samples to generate")

    # Command: classify-binary
    bin_pred_parser = subparsers.add_parser("classify-binary", help="Classify dataset ML readiness (ML_READY vs NOT_ML_READY)")
    bin_pred_parser.add_argument("--file", type=str, default=None, help="Path to CSV dataset file")

    # Command: train-multiclass
    multi_train_parser = subparsers.add_parser("train-multiclass", help="Train prototype 5-tier multiclass ML readiness classifiers")
    multi_train_parser.add_argument("--samples", type=int, default=1000, help="Number of synthetic samples to generate")

    # Command: classify-multiclass
    multi_pred_parser = subparsers.add_parser("classify-multiclass", help="Classify dataset 5-tier ML readiness (CRITICAL..EXCELLENT)")
    multi_pred_parser.add_argument("--file", type=str, default=None, help="Path to CSV dataset file")

    # Command: train-multilabel
    mlabel_train_parser = subparsers.add_parser("train-multilabel", help="Train prototype 10-label multilabel dataset risk classifiers")
    mlabel_train_parser.add_argument("--samples", type=int, default=1000, help="Number of synthetic samples to generate")

    # Command: classify-multilabel
    mlabel_pred_parser = subparsers.add_parser("classify-multilabel", help="Classify 10 simultaneous dataset health risks")
    mlabel_pred_parser.add_argument("--file", type=str, default=None, help="Path to CSV dataset file")

    # Command: explain
    explain_parser = subparsers.add_parser("explain", help="Explain model prediction drivers and evidence")
    explain_parser.add_argument("--type", type=str, default="multiclass", choices=["regression", "binary", "multiclass", "multilabel"], help="Model engine to explain")
    explain_parser.add_argument("--file", type=str, default=None, help="Path to CSV dataset file")

    # Command: doctor
    doctor_parser = subparsers.add_parser("doctor", help="Run AI Dataset Doctor diagnosis & prescription action plan")
    doctor_parser.add_argument("--file", type=str, default=None, help="Path to CSV dataset file")

    # Command: what-if
    wif_parser = subparsers.add_parser("what-if", help="Run Dataset What-If Lab virtual remediation simulation")
    wif_parser.add_argument("--file", type=str, default=None, help="Path to CSV dataset file")
    wif_parser.add_argument("--missing", type=str, default="median_imputation", help="Missing values intervention")
    wif_parser.add_argument("--duplicates", type=str, default="remove_duplicates", help="Duplicates intervention")

    # Command: run-experiment
    exp_parser = subparsers.add_parser("run-experiment", help="Run empirical ML experiment on user dataset target")
    exp_parser.add_argument("--file", type=str, default=None, help="Path to CSV dataset file")
    exp_parser.add_argument("--target", type=str, default=None, help="Target column name")
    exp_parser.add_argument("--task", type=str, default=None, choices=["regression", "binary", "multiclass", "multilabel"], help="Override task type")

    # Command: list-experiments
    subparsers.add_parser("list-experiments", help="List all historical ML experiment runs")

    # Command: scan-leakage
    leak_parser = subparsers.add_parser("scan-leakage", help="Run AI Data Leakage Guardian scan on dataset")
    leak_parser.add_argument("--file", type=str, default=None, help="Path to CSV dataset file")
    leak_parser.add_argument("--target", type=str, default=None, help="Target column name")

    # Command: version
    ver_parser = subparsers.add_parser("version", help="Fingerprint and register a canonical dataset version")
    ver_parser.add_argument("--file", type=str, required=True, help="Path to CSV dataset file")
    ver_parser.add_argument("--tags", type=str, default=None, help="Comma-separated tags")
    ver_parser.add_argument("--notes", type=str, default=None, help="Descriptive version notes")
    ver_parser.add_argument("--parent", type=str, default=None, help="Parent version ID (e.g. DS-0001)")

    # Command: list-versions
    subparsers.add_parser("list-versions", help="List all registered dataset versions in registry")

    # Command: compare-versions
    comp_parser = subparsers.add_parser("compare-versions", help="Compare two dataset versions (Version A -> Version B)")
    comp_parser.add_argument("version_a", type=str, help="Base version ID (e.g. DS-0001)")
    comp_parser.add_argument("version_b", type=str, help="Target version ID (e.g. DS-0002)")

    # Command: analyze-drift
    drift_parser = subparsers.add_parser("analyze-drift", help="Run comprehensive dataset drift analysis between Reference and Current versions")
    drift_parser.add_argument("--reference", type=str, required=True, help="Reference dataset version ID (e.g. DS-0001)")
    drift_parser.add_argument("--current", type=str, required=True, help="Current dataset version ID (e.g. DS-0002)")
    drift_parser.add_argument("--target", type=str, default=None, help="Target column name for target drift analysis")

    # Command: list-drift
    subparsers.add_parser("list-drift", help="List all historical dataset drift reports in registry")

    # Command: show-drift
    show_drift_parser = subparsers.add_parser("show-drift", help="Display full details of a saved drift report")
    show_drift_parser.add_argument("report_id", type=str, help="Drift Report ID (e.g. DRIFT-0001)")

    # Command: monitor-performance
    perf_parser = subparsers.add_parser("monitor-performance", help="Evaluate model performance shift between Reference and Current datasets")
    perf_parser.add_argument("--reference", type=str, required=True, help="Reference dataset version ID (e.g. DS-0001)")
    perf_parser.add_argument("--current", type=str, required=True, help="Current dataset version ID (e.g. DS-0002)")
    perf_parser.add_argument("--experiment", type=str, default=None, help="Experiment ID (e.g. EXP-0001)")
    perf_parser.add_argument("--model", type=str, default=None, help="Model name (e.g. 'Random Forest', 'XGBoost')")
    perf_parser.add_argument("--target", type=str, default=None, help="Target column name")
    perf_parser.add_argument("--task", type=str, default=None, choices=["regression", "binary", "multiclass", "multilabel"], help="Task type override")
    perf_parser.add_argument("--bootstrap", type=int, default=1000, help="Number of bootstrap iterations for uncertainty estimation")
    perf_parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    perf_parser.add_argument("--reference-file", type=str, default=None, help="Explicit path to reference CSV file")
    perf_parser.add_argument("--current-file", type=str, default=None, help="Explicit path to current CSV file")
    perf_parser.add_argument("--output", type=str, default=None, help="Optional output path to save JSON report")

    # Command: list-performance
    list_perf_parser = subparsers.add_parser("list-performance", help="List all historical model performance monitoring reports")
    list_perf_parser.add_argument("--reference", type=str, default=None, help="Filter by reference version")
    list_perf_parser.add_argument("--current", type=str, default=None, help="Filter by current version")
    list_perf_parser.add_argument("--experiment", type=str, default=None, help="Filter by experiment ID")
    list_perf_parser.add_argument("--impact", type=str, default=None, help="Filter by impact level (e.g. LOW, HIGH)")
    list_perf_parser.add_argument("--limit", type=int, default=20, help="Maximum number of reports to list")

    # Command: show-performance
    show_perf_parser = subparsers.add_parser("show-performance", help="Display full details of a saved performance monitoring report")
    show_perf_parser.add_argument("report_id", type=str, help="Performance Report ID (e.g. PM-0001)")
    show_perf_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: benchmark-robustness
    rb_parser = subparsers.add_parser("benchmark-robustness", help="Run controlled stress-test robustness benchmark on model evaluation data")
    rb_parser.add_argument("--reference", type=str, required=True, help="Reference dataset version ID (e.g. DS-0001)")
    rb_parser.add_argument("--evaluation", type=str, default=None, help="Optional evaluation dataset version ID")
    rb_parser.add_argument("--experiment", type=str, default=None, help="Experiment ID (e.g. EXP-0001)")
    rb_parser.add_argument("--model", type=str, default="Random Forest", help="Model name (e.g. 'Random Forest', 'XGBoost')")
    rb_parser.add_argument("--target", type=str, default=None, help="Target column name")
    rb_parser.add_argument("--task", type=str, default=None, choices=["regression", "binary", "multiclass", "multilabel"], help="Task type override")
    rb_parser.add_argument("--scenarios", type=str, default=None, help="Comma-separated scenarios (missingness,outliers,distribution_shift,category_shift,noise,class_imbalance)")
    rb_parser.add_argument("--bootstrap", type=int, default=1000, help="Number of bootstrap iterations")
    rb_parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    rb_parser.add_argument("--reference-file", type=str, default=None, help="Explicit path to reference CSV file")
    rb_parser.add_argument("--evaluation-file", type=str, default=None, help="Explicit path to evaluation CSV file")
    rb_parser.add_argument("--output", type=str, default=None, help="Optional output path to save JSON benchmark")

    # Command: list-robustness
    list_rb_parser = subparsers.add_parser("list-robustness", help="List all historical model robustness benchmarks")
    list_rb_parser.add_argument("--reference", type=str, default=None, help="Filter by reference version")
    list_rb_parser.add_argument("--status", type=str, default=None, help="Filter by overall status (e.g. ROBUST, SLIGHT_DEGRADATION)")
    list_rb_parser.add_argument("--limit", type=int, default=20, help="Maximum number of benchmarks to list")

    # Command: show-robustness
    show_rb_parser = subparsers.add_parser("show-robustness", help="Display full details of a saved robustness benchmark")
    show_rb_parser.add_argument("benchmark_id", type=str, help="Robustness Benchmark ID (e.g. RB-0001)")
    show_rb_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: benchmark-models
    mb_parser = subparsers.add_parser("benchmark-models", help="Run multi-model cross-validation benchmark with selection intelligence")
    mb_parser.add_argument("--reference", type=str, required=True, help="Reference dataset version ID (e.g. DS-0001)")
    mb_parser.add_argument("--evaluation", type=str, default=None, help="Optional evaluation dataset version ID")
    mb_parser.add_argument("--task", type=str, default=None, choices=["regression", "binary", "multiclass", "multilabel"], help="Task type override")
    mb_parser.add_argument("--target", type=str, default=None, help="Target column name")
    mb_parser.add_argument("--models", type=str, default=None, help="Comma-separated candidate models to benchmark")
    mb_parser.add_argument("--folds", type=int, default=5, help="Number of cross-validation folds (default: 5)")
    mb_parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed (default: 42)")
    mb_parser.add_argument("--robustness", action="store_true", help="Optionally execute Phase 15 robustness benchmarking on candidates")
    mb_parser.add_argument("--no-xai", action="store_true", help="Disable Unified XAI for the recommended model")
    mb_parser.add_argument("--reference-file", type=str, default=None, help="Explicit path to reference CSV file")
    mb_parser.add_argument("--output", type=str, default=None, help="Optional output path to save JSON benchmark")

    # Command: list-model-benchmarks
    list_mb_parser = subparsers.add_parser("list-model-benchmarks", help="List historical model benchmarks in registry")
    list_mb_parser.add_argument("--reference", type=str, default=None, help="Filter by reference version")
    list_mb_parser.add_argument("--task", type=str, default=None, help="Filter by task type")
    list_mb_parser.add_argument("--status", type=str, default=None, help="Filter by benchmark status")
    list_mb_parser.add_argument("--limit", type=int, default=20, help="Maximum number of benchmarks to list")

    # Command: show-model-benchmark
    show_mb_parser = subparsers.add_parser("show-model-benchmark", help="Display full details and scorecard of a saved model benchmark")
    show_mb_parser.add_argument("benchmark_id", type=str, help="Model Benchmark ID (e.g. MB-0001)")
    show_mb_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: compare-models
    compare_mb_parser = subparsers.add_parser("compare-models", help="Compare candidate models side-by-side from a model benchmark")
    compare_mb_parser.add_argument("benchmark_id", type=str, help="Model Benchmark ID (e.g. MB-0001)")

    # Command: calibrate-model
    cal_parser = subparsers.add_parser("calibrate-model", help="Run empirical probability calibration & decision reliability evaluation")
    cal_parser.add_argument("--reference", type=str, required=True, help="Reference dataset version ID (e.g. DS-0001)")
    cal_parser.add_argument("--model", type=str, required=True, help="Candidate model name (e.g. 'Random Forest Classifier')")
    cal_parser.add_argument("--task", type=str, required=True, choices=["binary", "multiclass", "multilabel", "regression"], help="Task type family")
    cal_parser.add_argument("--target", type=str, default=None, help="Target column name")
    cal_parser.add_argument("--experiment", type=str, default=None, help="Optional Phase 10 experiment ID (e.g. EXP-0001)")
    cal_parser.add_argument("--folds", type=int, default=5, help="Number of cross-validation folds (default: 5)")
    cal_parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed (default: 42)")
    cal_parser.add_argument("--bins", type=int, default=10, help="Number of probability bins for ECE (default: 10)")
    cal_parser.add_argument("--evaluation", type=str, default=None, help="Optional evaluation dataset version ID")
    cal_parser.add_argument("--no-method-comparison", action="store_true", help="Skip comparative Sigmoid / Isotonic evaluation")
    cal_parser.add_argument("--robustness", action="store_true", help="Optionally evaluate calibration under simulated perturbation")
    cal_parser.add_argument("--output", type=str, default=None, help="Optional output path to save JSON calibration report")

    # Command: list-calibration
    list_cal_parser = subparsers.add_parser("list-calibration", help="List historical model calibration reports in registry")
    list_cal_parser.add_argument("--reference", type=str, default=None, help="Filter by reference version ID")
    list_cal_parser.add_argument("--model", type=str, default=None, help="Filter by candidate model name")
    list_cal_parser.add_argument("--task", type=str, default=None, help="Filter by task family")
    list_cal_parser.add_argument("--status", type=str, default=None, help="Filter by calibration status")
    list_cal_parser.add_argument("--limit", type=int, default=20, help="Maximum number of reports to list")

    # Command: show-calibration
    show_cal_parser = subparsers.add_parser("show-calibration", help="Display full details and reliability curves of a saved calibration report")
    show_cal_parser.add_argument("report_id", type=str, help="Calibration Report ID (e.g. CR-0001)")
    show_cal_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: compare-calibration
    comp_cal_parser = subparsers.add_parser("compare-calibration", help="Display calibration methods comparison (None vs Sigmoid vs Isotonic)")
    comp_cal_parser.add_argument("report_id", type=str, help="Calibration Report ID (e.g. CR-0001)")

    # =========================================================================
    # PHASE 18: SELECTIVE PREDICTION & ABSTENTION INTELLIGENCE CLI COMMANDS
    # =========================================================================

    # Command: selective-prediction
    sel_parser = subparsers.add_parser("selective-prediction", help="Run empirical prediction risk, selective prediction & abstention analysis")
    sel_parser.add_argument("--reference", type=str, required=True, help="Reference dataset version ID (e.g. DS-0001)")
    sel_parser.add_argument("--model", type=str, required=True, help="Candidate model name (e.g. 'Random Forest Classifier')")
    sel_parser.add_argument("--task", type=str, required=True, choices=["binary", "multiclass", "multilabel", "regression"], help="Task type family")
    sel_parser.add_argument("--target", type=str, default=None, help="Target column name")
    sel_parser.add_argument("--benchmark", type=str, default=None, help="Optional Model Benchmark ID (e.g. BM-0001)")
    sel_parser.add_argument("--calibration", type=str, default=None, help="Optional Calibration Report ID (e.g. CR-0001)")
    sel_parser.add_argument("--evaluation", type=str, default=None, help="Optional evaluation dataset version ID")
    sel_parser.add_argument("--folds", type=int, default=5, help="Number of cross-validation folds (default: 5)")
    sel_parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed (default: 42)")
    sel_parser.add_argument("--method-comparison", action="store_true", help="Compare uncalibrated vs sigmoid vs isotonic selective performance")
    sel_parser.add_argument("--robustness", action="store_true", help="Optionally evaluate selective prediction under simulated perturbation")
    sel_parser.add_argument("--output", type=str, default=None, help="Optional output path to save JSON report")

    # Command: list-selective
    list_sel_parser = subparsers.add_parser("list-selective", help="List historical selective prediction reports in registry")
    list_sel_parser.add_argument("--reference", type=str, default=None, help="Filter by reference version ID")
    list_sel_parser.add_argument("--model", type=str, default=None, help="Filter by candidate model name")
    list_sel_parser.add_argument("--task", type=str, default=None, help="Filter by task family")
    list_sel_parser.add_argument("--status", type=str, default=None, help="Filter by status")
    list_sel_parser.add_argument("--limit", type=int, default=20, help="Maximum number of reports to list")

    # Command: show-selective
    show_sel_parser = subparsers.add_parser("show-selective", help="Display full details and risk-coverage curve of a saved selective report")
    show_sel_parser.add_argument("report_id", type=str, help="Selective Report ID (e.g. SR-0001)")
    show_sel_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: compare-selective
    comp_sel_parser = subparsers.add_parser("compare-selective", help="Display calibration, robustness, and drift cross-comparison")
    comp_sel_parser.add_argument("report_id", type=str, help="Selective Report ID (e.g. SR-0001)")

    # =========================================================================
    # PHASE 19: PROBLEM INTELLIGENCE ENGINE CLI COMMANDS
    # =========================================================================

    # Command: problem-intelligence
    prob_parser = subparsers.add_parser("problem-intelligence", help="Analyze a natural-language problem prompt into a structured ML specification")
    prob_parser.add_argument("--prompt", type=str, required=True, help="Natural language problem description")
    prob_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: list-problems
    list_prob_parser = subparsers.add_parser("list-problems", help="List historical problem specifications in registry")
    list_prob_parser.add_argument("--limit", type=int, default=20, help="Maximum number of problems to list")

    # Command: show-problem
    show_prob_parser = subparsers.add_parser("show-problem", help="Display full details and evidence of a saved problem specification")
    show_prob_parser.add_argument("problem_id", type=str, nargs="?", default=None, help="Problem ID (e.g. PI-0001)")
    show_prob_parser.add_argument("--problem-id", dest="flag_problem_id", type=str, default=None, help="Problem ID flag")
    show_prob_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: refine-problem
    ref_prob_parser = subparsers.add_parser("refine-problem", help="Refine an existing problem specification with follow-up clarification")
    ref_prob_parser.add_argument("problem_id", type=str, nargs="?", default=None, help="Problem ID (e.g. PI-0001)")
    ref_prob_parser.add_argument("--problem-id", dest="flag_problem_id", type=str, default=None, help="Problem ID flag")
    ref_prob_parser.add_argument("--refinement", type=str, required=True, help="Additional clarification or details")
    ref_prob_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # =========================================================================
    # PHASE 20: DATA REQUIREMENT INTELLIGENCE CLI COMMANDS
    # =========================================================================

    # Command: generate-requirements
    gen_req_parser = subparsers.add_parser("generate-requirements", help="Transform a ProblemSpecification into a DatasetRequirementSpecification")
    gen_req_parser.add_argument("--problem-id", type=str, required=True, help="Source Problem ID (e.g. PI-0001)")
    gen_req_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: list-requirements
    list_req_parser = subparsers.add_parser("list-requirements", help="List historical DatasetRequirementSpecifications in registry")
    list_req_parser.add_argument("--limit", type=int, default=20, help="Maximum number of requirements to list")

    # Command: show-requirements
    show_req_parser = subparsers.add_parser("show-requirements", help="Display full details of a DatasetRequirementSpecification")
    show_req_parser.add_argument("requirement_id", type=str, nargs="?", default=None, help="Requirement ID (e.g. DRS-0001)")
    show_req_parser.add_argument("--requirement-id", dest="flag_req_id", type=str, default=None, help="Requirement ID flag")
    show_req_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: refine-requirements
    ref_req_parser = subparsers.add_parser("refine-requirements", help="Refine an existing DatasetRequirementSpecification")
    ref_req_parser.add_argument("requirement_id", type=str, nargs="?", default=None, help="Requirement ID (e.g. DRS-0001)")
    ref_req_parser.add_argument("--requirement-id", dest="flag_req_id", type=str, default=None, help="Requirement ID flag")
    ref_req_parser.add_argument("--refinement", type=str, required=True, help="Additional requirement clarification text")
    ref_req_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # =========================================================================
    # PHASE 21: DATASET DISCOVERY & SOURCE AGGREGATION CLI COMMANDS
    # =========================================================================

    # Command: discover-datasets
    disc_parser = subparsers.add_parser("discover-datasets", help="Discover candidate datasets across multiple sources from a DRS specification")
    disc_parser.add_argument("requirement_id", type=str, nargs="?", default=None, help="Source Requirement ID (e.g. DRS-0001)")
    disc_parser.add_argument("--requirement-id", dest="flag_req_id", type=str, default=None, help="Requirement ID flag")
    disc_parser.add_argument("--providers", type=str, default=None, help="Comma-separated provider list (e.g. huggingface,kaggle,openml,uci)")
    disc_parser.add_argument("--max-results", type=int, default=25, help="Max candidate results per provider (default: 25)")
    disc_parser.add_argument("--max-queries", type=int, default=5, help="Max queries per provider (default: 5)")
    disc_parser.add_argument("--no-cache", action="store_true", help="Bypass metadata cache")
    disc_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: list-discoveries
    list_disc_parser = subparsers.add_parser("list-discoveries", help="List historical dataset discovery sessions")
    list_disc_parser.add_argument("--limit", type=int, default=20, help="Maximum number of sessions to list")
    list_disc_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: show-discovery
    show_disc_parser = subparsers.add_parser("show-discovery", help="Display full details and candidate pool of a discovery session")
    show_disc_parser.add_argument("discovery_id", type=str, nargs="?", default=None, help="Discovery Session ID (e.g. DISC-0001)")
    show_disc_parser.add_argument("--discovery-id", dest="flag_disc_id", type=str, default=None, help="Discovery ID flag")
    show_disc_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: list-candidates
    list_cand_parser = subparsers.add_parser("list-candidates", help="List discovered candidate datasets for a discovery session")
    list_cand_parser.add_argument("discovery_id", type=str, nargs="?", default=None, help="Discovery Session ID (e.g. DISC-0001)")
    list_cand_parser.add_argument("--discovery-id", dest="flag_disc_id", type=str, default=None, help="Discovery ID flag")
    list_cand_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: show-candidate
    show_cand_parser = subparsers.add_parser("show-candidate", help="Display detailed metadata and provenance for a single candidate dataset")
    show_cand_parser.add_argument("candidate_id", type=str, nargs="?", default=None, help="Candidate ID (e.g. CAND-abcdef123456)")
    show_cand_parser.add_argument("--candidate-id", dest="flag_cand_id", type=str, default=None, help="Candidate ID flag")
    show_cand_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: list-providers
    list_prov_parser = subparsers.add_parser("list-providers", help="List all registered dataset source providers and capabilities")
    list_prov_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: provider-health
    health_prov_parser = subparsers.add_parser("provider-health", help="Check operational health status of dataset source providers")
    health_prov_parser.add_argument("provider_id", type=str, nargs="?", default=None, help="Optional provider ID to check")
    health_prov_parser.add_argument("--provider-id", dest="flag_prov_id", type=str, default=None, help="Provider ID flag")
    health_prov_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # =========================================================================
    # PHASE 22: DATASET VERIFICATION & EVIDENCE CLI COMMANDS
    # =========================================================================

    # Command: verify-dataset
    ver_parser = subparsers.add_parser("verify-dataset", help="Factually verify a candidate dataset and record supporting evidence")
    ver_parser.add_argument("candidate_id", type=str, nargs="?", default=None, help="Candidate ID (e.g. CAND-abcdef123456)")
    ver_parser.add_argument("--candidate-id", dest="flag_cand_id", type=str, default=None, help="Candidate ID flag")
    ver_parser.add_argument("--scope", type=str, default=None, help="Comma-separated verification scope claims (e.g. identity,accessibility,license,schema)")
    ver_parser.add_argument("--offline", action="store_true", help="Run purely offline with local cached/fixture metadata")
    ver_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: list-verifications
    list_ver_parser = subparsers.add_parser("list-verifications", help="List historical dataset verification records")
    list_ver_parser.add_argument("--candidate-id", type=str, default=None, help="Optional candidate ID filter")
    list_ver_parser.add_argument("--limit", type=int, default=20, help="Maximum number of records to list")
    list_ver_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: show-verification
    show_ver_parser = subparsers.add_parser("show-verification", help="Display full details and verified claims of a verification record")
    show_ver_parser.add_argument("verification_id", type=str, nargs="?", default=None, help="Verification ID (e.g. VER-0001)")
    show_ver_parser.add_argument("--verification-id", dest="flag_ver_id", type=str, default=None, help="Verification ID flag")
    show_ver_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: show-evidence
    show_ev_parser = subparsers.add_parser("show-evidence", help="Display discrete evidence items for a verification record")
    show_ev_parser.add_argument("verification_id", type=str, nargs="?", default=None, help="Verification ID (e.g. VER-0001)")
    show_ev_parser.add_argument("--verification-id", dest="flag_ver_id", type=str, default=None, help="Verification ID flag")
    show_ev_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: show-verification-conflicts
    show_conf_parser = subparsers.add_parser("show-verification-conflicts", help="Display detected cross-source contradictions for a verification record")
    show_conf_parser.add_argument("verification_id", type=str, nargs="?", default=None, help="Verification ID (e.g. VER-0001)")
    show_conf_parser.add_argument("--verification-id", dest="flag_ver_id", type=str, default=None, help="Verification ID flag")
    show_conf_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: refresh-verification
    ref_ver_parser = subparsers.add_parser("refresh-verification", help="Re-verify mutable metadata and create a new versioned snapshot")
    ref_ver_parser.add_argument("verification_id", type=str, nargs="?", default=None, help="Verification ID (e.g. VER-0001)")
    ref_ver_parser.add_argument("--verification-id", dest="flag_ver_id", type=str, default=None, help="Verification ID flag")
    ref_ver_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: verify-provider
    ver_prov_parser = subparsers.add_parser("verify-provider", help="Display verification capability declarations across source providers")
    ver_prov_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # =========================================================================
    # PHASE 23: PROBLEM–DATASET MATCHING INTELLIGENCE CLI COMMANDS
    # =========================================================================

    # Command: match-dataset
    match_parser = subparsers.add_parser("match-dataset", help="Evaluate how well a verified dataset candidate satisfies problem requirements")
    match_parser.add_argument("--problem-id", type=str, required=True, help="Problem Specification ID (e.g. PROB-0001)")
    match_parser.add_argument("--requirement-id", type=str, required=True, help="Dataset Requirement Specification ID (e.g. DRS-0001)")
    match_parser.add_argument("--candidate-id", type=str, required=True, help="Discovered Candidate ID (e.g. CAND-0001)")
    match_parser.add_argument("--verification-id", type=str, required=True, help="Verification Record ID (e.g. VER-0001)")
    match_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: match-datasets (batch)
    batch_match_parser = subparsers.add_parser("match-datasets", help="Evaluate multiple candidates independently without cross-candidate ranking")
    batch_match_parser.add_argument("--problem-id", type=str, required=True, help="Problem Specification ID")
    batch_match_parser.add_argument("--requirement-id", type=str, required=True, help="Dataset Requirement Specification ID")
    batch_match_parser.add_argument("--candidate-ids", type=str, required=True, help="Comma-separated candidate IDs")
    batch_match_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: list-matches
    list_match_parser = subparsers.add_parser("list-matches", help="List historical problem-dataset match evaluation records")
    list_match_parser.add_argument("--problem-id", type=str, default=None, help="Optional problem ID filter")
    list_match_parser.add_argument("--candidate-id", type=str, default=None, help="Optional candidate ID filter")
    list_match_parser.add_argument("--limit", type=int, default=20, help="Maximum number of records to list")
    list_match_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: show-match
    show_match_parser = subparsers.add_parser("show-match", help="Display full details of a dataset match record")
    show_match_parser.add_argument("match_id", type=str, nargs="?", default=None, help="Match ID (e.g. MAT-0001)")
    show_match_parser.add_argument("--match-id", dest="flag_match_id", type=str, default=None, help="Match ID flag")
    show_match_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: show-match-requirements
    show_mreq_parser = subparsers.add_parser("show-match-requirements", help="Display requirement evaluation matrix for a match record")
    show_mreq_parser.add_argument("match_id", type=str, nargs="?", default=None, help="Match ID (e.g. MAT-0001)")
    show_mreq_parser.add_argument("--match-id", dest="flag_match_id", type=str, default=None, help="Match ID flag")
    show_mreq_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: show-match-evidence
    show_mev_parser = subparsers.add_parser("show-match-evidence", help="Display evidence items cited in match evaluations")
    show_mev_parser.add_argument("match_id", type=str, nargs="?", default=None, help="Match ID (e.g. MAT-0001)")
    show_mev_parser.add_argument("--match-id", dest="flag_match_id", type=str, default=None, help="Match ID flag")
    show_mev_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: show-match-conflicts
    show_mconf_parser = subparsers.add_parser("show-match-conflicts", help="Display conflicts that affected match decisions")
    show_mconf_parser.add_argument("match_id", type=str, nargs="?", default=None, help="Match ID (e.g. MAT-0001)")
    show_mconf_parser.add_argument("--match-id", dest="flag_match_id", type=str, default=None, help="Match ID flag")
    show_mconf_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # =========================================================================
    # PHASE 24: DATASET BUNDLE & COMPATIBILITY INTELLIGENCE CLI COMMANDS
    # =========================================================================

    # Command: evaluate-dataset-bundle
    bnd_parser = subparsers.add_parser("evaluate-dataset-bundle", help="Evaluate compatibility across multiple candidates to form a dataset bundle")
    bnd_parser.add_argument("--problem-id", type=str, required=True, help="Problem Specification ID (e.g. PI-0001)")
    bnd_parser.add_argument("--requirement-id", type=str, required=True, help="Dataset Requirement Specification ID (e.g. DRS-0001)")
    bnd_parser.add_argument("--candidate-ids", type=str, required=True, help="Comma-separated candidate IDs (2 to 10 candidates)")
    bnd_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: list-dataset-bundles
    list_bnd_parser = subparsers.add_parser("list-dataset-bundles", help="List historical dataset bundle compatibility records")
    list_bnd_parser.add_argument("--problem-id", type=str, default=None, help="Optional problem ID filter")
    list_bnd_parser.add_argument("--limit", type=int, default=20, help="Maximum number of records to list")
    list_bnd_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: show-dataset-bundle
    show_bnd_parser = subparsers.add_parser("show-dataset-bundle", help="Display full details and relationships of a dataset bundle record")
    show_bnd_parser.add_argument("bundle_id", type=str, nargs="?", default=None, help="Bundle ID (e.g. BND-0001)")
    show_bnd_parser.add_argument("--bundle-id", dest="flag_bnd_id", type=str, default=None, help="Bundle ID flag")
    show_bnd_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: show-bundle-members
    show_bmem_parser = subparsers.add_parser("show-bundle-members", help="Display member candidates and assigned roles for a bundle")
    show_bmem_parser.add_argument("bundle_id", type=str, nargs="?", default=None, help="Bundle ID (e.g. BND-0001)")
    show_bmem_parser.add_argument("--bundle-id", dest="flag_bnd_id", type=str, default=None, help="Bundle ID flag")
    show_bmem_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: show-bundle-relationships
    show_brel_parser = subparsers.add_parser("show-bundle-relationships", help="Display pairwise relationship graph edges and join keys for a bundle")
    show_brel_parser.add_argument("bundle_id", type=str, nargs="?", default=None, help="Bundle ID (e.g. BND-0001)")
    show_brel_parser.add_argument("--bundle-id", dest="flag_bnd_id", type=str, default=None, help="Bundle ID flag")
    show_brel_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: show-bundle-conflicts
    show_bconf_parser = subparsers.add_parser("show-bundle-conflicts", help="Display schema, duplication, and governance conflicts in a bundle")
    show_bconf_parser.add_argument("bundle_id", type=str, nargs="?", default=None, help="Bundle ID (e.g. BND-0001)")
    show_bconf_parser.add_argument("--bundle-id", dest="flag_bnd_id", type=str, default=None, help="Bundle ID flag")
    show_bconf_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: show-bundle-plan
    show_bplan_parser = subparsers.add_parser("show-bundle-plan", help="Display non-executing compatibility plan, required operations, and risks")
    show_bplan_parser.add_argument("bundle_id", type=str, nargs="?", default=None, help="Bundle ID (e.g. BND-0001)")
    show_bplan_parser.add_argument("--bundle-id", dest="flag_bnd_id", type=str, default=None, help="Bundle ID flag")
    show_bplan_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: refresh-dataset-bundle
    ref_bnd_parser = subparsers.add_parser("refresh-dataset-bundle", help="Re-evaluate a dataset bundle against latest verifications creating a new version snapshot")
    ref_bnd_parser.add_argument("bundle_id", type=str, nargs="?", default=None, help="Bundle ID (e.g. BND-0001)")
    ref_bnd_parser.add_argument("--bundle-id", dest="flag_bnd_id", type=str, default=None, help="Bundle ID flag")
    ref_bnd_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # =========================================================================
    # PHASE 25: ALGORITHM CAPABILITY REGISTRY CLI COMMANDS
    # =========================================================================

    # Command: list-algorithms
    list_alg_parser = subparsers.add_parser("list-algorithms", help="List algorithms registered in the capability registry")
    list_alg_parser.add_argument("--family", type=str, default=None, help="Optional algorithm family filter (e.g. ENSEMBLE, LINEAR_MODELS)")
    list_alg_parser.add_argument("--paradigm", type=str, default=None, help="Optional ML paradigm filter (e.g. SUPERVISED, UNSUPERVISED)")
    list_alg_parser.add_argument("--task", type=str, default=None, help="Optional task capability filter (e.g. BINARY_CLASSIFICATION, REGRESSION)")
    list_alg_parser.add_argument("--modality", type=str, default=None, help="Optional modality filter (e.g. TABULAR, TEXT)")
    list_alg_parser.add_argument("--status", type=str, default=None, help="Optional registry status filter (e.g. ACTIVE, DEPRECATED)")
    list_alg_parser.add_argument("--limit", type=int, default=50, help="Maximum number of records to list")
    list_alg_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: show-algorithm
    show_alg_parser = subparsers.add_parser("show-algorithm", help="Display full capability specification of a registered algorithm")
    show_alg_parser.add_argument("algorithm_id", type=str, nargs="?", default=None, help="Algorithm ID or alias (e.g. ALG-SKLEARN-RANDOM-FOREST)")
    show_alg_parser.add_argument("--algorithm-id", dest="flag_alg_id", type=str, default=None, help="Algorithm ID flag")
    show_alg_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: show-algorithm-capabilities
    show_acap_parser = subparsers.add_parser("show-algorithm-capabilities", help="Display granular capability dimensions of an algorithm")
    show_acap_parser.add_argument("algorithm_id", type=str, nargs="?", default=None, help="Algorithm ID (e.g. ALG-SKLEARN-RANDOM-FOREST)")
    show_acap_parser.add_argument("--algorithm-id", dest="flag_alg_id", type=str, default=None, help="Algorithm ID flag")
    show_acap_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: show-algorithm-requirements
    show_areq_parser = subparsers.add_parser("show-algorithm-requirements", help="Display input, target, and data requirements for an algorithm")
    show_areq_parser.add_argument("algorithm_id", type=str, nargs="?", default=None, help="Algorithm ID (e.g. ALG-SKLEARN-RANDOM-FOREST)")
    show_areq_parser.add_argument("--algorithm-id", dest="flag_alg_id", type=str, default=None, help="Algorithm ID flag")
    show_areq_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: show-algorithm-limitations
    show_alim_parser = subparsers.add_parser("show-algorithm-limitations", help="Display documented limitations and caveats for an algorithm")
    show_alim_parser.add_argument("algorithm_id", type=str, nargs="?", default=None, help="Algorithm ID (e.g. ALG-SKLEARN-RANDOM-FOREST)")
    show_alim_parser.add_argument("--algorithm-id", dest="flag_alg_id", type=str, default=None, help="Algorithm ID flag")
    show_alim_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: show-algorithm-implementations
    show_aimpl_parser = subparsers.add_parser("show-algorithm-implementations", help="Display library implementation records for an algorithm")
    show_aimpl_parser.add_argument("algorithm_id", type=str, nargs="?", default=None, help="Algorithm ID (e.g. ALG-SKLEARN-RANDOM-FOREST)")
    show_aimpl_parser.add_argument("--algorithm-id", dest="flag_alg_id", type=str, default=None, help="Algorithm ID flag")
    show_aimpl_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: show-algorithm-evidence
    show_aevi_parser = subparsers.add_parser("show-algorithm-evidence", help="Display empirical/documentation citations for an algorithm")
    show_aevi_parser.add_argument("algorithm_id", type=str, nargs="?", default=None, help="Algorithm ID (e.g. ALG-SKLEARN-RANDOM-FOREST)")
    show_aevi_parser.add_argument("--algorithm-id", dest="flag_alg_id", type=str, default=None, help="Algorithm ID flag")
    show_aevi_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: show-algorithm-provenance
    show_aprov_parser = subparsers.add_parser("show-algorithm-provenance", help="Display source provenance and conflict records for an algorithm")
    show_aprov_parser.add_argument("algorithm_id", type=str, nargs="?", default=None, help="Algorithm ID (e.g. ALG-SKLEARN-RANDOM-FOREST)")
    show_aprov_parser.add_argument("--algorithm-id", dest="flag_alg_id", type=str, default=None, help="Algorithm ID flag")
    show_aprov_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: list-algorithm-families
    list_fam_parser = subparsers.add_parser("list-algorithm-families", help="List all controlled algorithm families in registry taxonomy")
    list_fam_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: list-algorithm-tasks
    list_tasks_parser = subparsers.add_parser("list-algorithm-tasks", help="List all supported ML task capability types")
    list_tasks_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: list-algorithm-snapshots
    list_snaps_parser = subparsers.add_parser("list-algorithm-snapshots", help="List historical immutable snapshots of the algorithm registry")
    list_snaps_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: refresh-algorithm-registry
    ref_alg_parser = subparsers.add_parser("refresh-algorithm-registry", help="Re-seed algorithm records and generate a new immutable registry snapshot")
    ref_alg_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # =========================================================================
    # PHASE 26: PROBLEM–DATASET–ALGORITHM INTELLIGENCE CLI COMMANDS
    # =========================================================================

    # Command: pda-list
    pda_list_parser = subparsers.add_parser("pda-list", help="List Problem–Dataset–Algorithm compatibility analyses")
    pda_list_parser.add_argument("--problem-id", type=str, default=None, help="Optional problem ID filter")
    pda_list_parser.add_argument("--dataset-id", type=str, default=None, help="Optional dataset candidate ID filter")
    pda_list_parser.add_argument("--algorithm-id", type=str, default=None, help="Optional algorithm ID filter")
    pda_list_parser.add_argument("--status", type=str, default=None, help="Optional compatibility status filter")
    pda_list_parser.add_argument("--limit", type=int, default=50, help="Maximum number of records to list")
    pda_list_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: pda-show
    pda_show_parser = subparsers.add_parser("pda-show", help="Display full Problem–Dataset–Algorithm compatibility analysis")
    pda_show_parser.add_argument("analysis_id", type=str, nargs="?", default=None, help="Analysis ID (e.g. PDA-000001)")
    pda_show_parser.add_argument("--analysis-id", dest="flag_pda_id", type=str, default=None, help="Analysis ID flag")
    pda_show_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: pda-analyze
    pda_ana_parser = subparsers.add_parser("pda-analyze", help="Execute three-way compatibility analysis between Problem, Dataset, and Algorithm")
    pda_ana_parser.add_argument("--problem-id", type=str, required=True, help="Problem Specification ID (Phase 19)")
    pda_ana_parser.add_argument("--requirement-id", type=str, required=True, help="Dataset Requirement Specification ID (Phase 20)")
    pda_ana_parser.add_argument("--candidate-id", type=str, required=True, help="Dataset Candidate ID (Phase 21)")
    pda_ana_parser.add_argument("--verification-id", type=str, required=True, help="Dataset Verification Record ID (Phase 22)")
    pda_ana_parser.add_argument("--match-id", type=str, required=True, help="Dataset Match Record ID (Phase 23)")
    pda_ana_parser.add_argument("--algorithm-id", type=str, required=True, help="Algorithm Capability ID (Phase 25)")
    pda_ana_parser.add_argument("--snapshot-id", type=str, required=True, help="Algorithm Registry Snapshot ID (Phase 25)")
    pda_ana_parser.add_argument("--bundle-id", type=str, default=None, help="Optional Dataset Bundle ID (Phase 24)")
    pda_ana_parser.add_argument("--implementation-id", type=str, default=None, help="Optional Implementation ID")
    pda_ana_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: pda-requirements
    pda_req_parser = subparsers.add_parser("pda-requirements", help="Display granular requirement evaluations of a compatibility analysis")
    pda_req_parser.add_argument("analysis_id", type=str, nargs="?", default=None, help="Analysis ID (e.g. PDA-000001)")
    pda_req_parser.add_argument("--analysis-id", dest="flag_pda_id", type=str, default=None, help="Analysis ID flag")
    pda_req_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: pda-features
    pda_feat_parser = subparsers.add_parser("pda-features", help="Display feature-level compatibility evaluations and identifier checks")
    pda_feat_parser.add_argument("analysis_id", type=str, nargs="?", default=None, help="Analysis ID (e.g. PDA-000001)")
    pda_feat_parser.add_argument("--analysis-id", dest="flag_pda_id", type=str, default=None, help="Analysis ID flag")
    pda_feat_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: pda-target
    pda_targ_parser = subparsers.add_parser("pda-target", help="Display target-level compatibility evaluation")
    pda_targ_parser.add_argument("analysis_id", type=str, nargs="?", default=None, help="Analysis ID (e.g. PDA-000001)")
    pda_targ_parser.add_argument("--analysis-id", dest="flag_pda_id", type=str, default=None, help="Analysis ID flag")
    pda_targ_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: pda-capabilities
    pda_caps_parser = subparsers.add_parser("pda-capabilities", help="Display algorithm capability dimension evaluations")
    pda_caps_parser.add_argument("analysis_id", type=str, nargs="?", default=None, help="Analysis ID (e.g. PDA-000001)")
    pda_caps_parser.add_argument("--analysis-id", dest="flag_pda_id", type=str, default=None, help="Analysis ID flag")
    pda_caps_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: pda-evidence
    pda_evi_parser = subparsers.add_parser("pda-evidence", help="Display aggregated evidence citations and provenance references")
    pda_evi_parser.add_argument("analysis_id", type=str, nargs="?", default=None, help="Analysis ID (e.g. PDA-000001)")
    pda_evi_parser.add_argument("--analysis-id", dest="flag_pda_id", type=str, default=None, help="Analysis ID flag")
    pda_evi_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: pda-conflicts
    pda_conf_parser = subparsers.add_parser("pda-conflicts", help="Display documented contradictory evidence for an analysis")
    pda_conf_parser.add_argument("analysis_id", type=str, nargs="?", default=None, help="Analysis ID (e.g. PDA-000001)")
    pda_conf_parser.add_argument("--analysis-id", dest="flag_pda_id", type=str, default=None, help="Analysis ID flag")
    pda_conf_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: pda-unresolved
    pda_unres_parser = subparsers.add_parser("pda-unresolved", help="Display unresolved questions and unknown epistemic gaps")
    pda_unres_parser.add_argument("analysis_id", type=str, nargs="?", default=None, help="Analysis ID (e.g. PDA-000001)")
    pda_unres_parser.add_argument("--analysis-id", dest="flag_pda_id", type=str, default=None, help="Analysis ID flag")
    pda_unres_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: pda-snapshot
    pda_snap_parser = subparsers.add_parser("pda-snapshot", help="Display immutable snapshot reproducibility metadata")
    pda_snap_parser.add_argument("analysis_id", type=str, nargs="?", default=None, help="Analysis ID (e.g. PDA-000001)")
    pda_snap_parser.add_argument("--analysis-id", dest="flag_pda_id", type=str, default=None, help="Analysis ID flag")
    pda_snap_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: pda-refresh
    pda_ref_parser = subparsers.add_parser("pda-refresh", help="Re-evaluate compatibility analysis creating an updated snapshot")
    pda_ref_parser.add_argument("analysis_id", type=str, nargs="?", default=None, help="Analysis ID (e.g. PDA-000001)")
    pda_ref_parser.add_argument("--analysis-id", dest="flag_pda_id", type=str, default=None, help="Analysis ID flag")
    pda_ref_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # =========================================================================
    # PHASE 27: ALGORITHM SUITABILITY & DECISION INTELLIGENCE CLI COMMANDS
    # =========================================================================

    # Command: decision-list
    dec_list_parser = subparsers.add_parser("decision-list", help="List registered algorithm decision analyses")
    dec_list_parser.add_argument("--query", type=str, default=None, help="Optional search keyword filter")
    dec_list_parser.add_argument("--status", type=str, default=None, help="Optional suitability status filter")
    dec_list_parser.add_argument("--limit", type=int, default=50, help="Maximum number of records to list")
    dec_list_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: decision-show
    dec_show_parser = subparsers.add_parser("decision-show", help="Display full Algorithm Decision Intelligence analysis record")
    dec_show_parser.add_argument("decision_id", type=str, nargs="?", default=None, help="Decision/Analysis ID (e.g. EDA-0001 or DEC-2026-001)")
    dec_show_parser.add_argument("--decision-id", dest="flag_dec_id", type=str, default=None, help="Decision ID flag")
    dec_show_parser.add_argument("--analysis-id", dest="flag_analysis_id", type=str, default=None, help="Analysis ID flag")
    dec_show_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: decision-create
    dec_create_parser = subparsers.add_parser("decision-create", help="Create decision profile and evaluate multi-criteria suitability")
    dec_create_parser.add_argument("--problem-id", type=str, required=True, help="Problem Specification ID (Phase 19)")
    dec_create_parser.add_argument("--dataset-id", type=str, required=True, help="Dataset ID (Phase 21/22)")
    dec_create_parser.add_argument("--algorithms", type=str, required=True, help="Comma-separated list of candidate algorithm IDs")
    dec_create_parser.add_argument("--criteria", type=str, required=True, help="Comma-separated criteria names (e.g. 'interpretability,computational_cost') or JSON file path")
    dec_create_parser.add_argument("--pda-ids", type=str, default=None, help="Optional comma-separated PDA analysis IDs")
    dec_create_parser.add_argument("--bundle-id", type=str, default=None, help="Optional Dataset Bundle ID (Phase 24)")
    dec_create_parser.add_argument("--decision-id", type=str, default=None, help="Optional custom Decision ID")
    dec_create_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: decision-evaluate
    dec_eval_parser = subparsers.add_parser("decision-evaluate", help="Evaluate candidates against explicit decision criteria profile")
    dec_eval_parser.add_argument("--problem-id", type=str, required=True, help="Problem Specification ID (Phase 19)")
    dec_eval_parser.add_argument("--dataset-id", type=str, required=True, help="Dataset ID (Phase 21/22)")
    dec_eval_parser.add_argument("--algorithms", type=str, required=True, help="Comma-separated list of candidate algorithm IDs")
    dec_eval_parser.add_argument("--criteria", type=str, required=True, help="Comma-separated criteria names or JSON file path")
    dec_eval_parser.add_argument("--pda-ids", type=str, default=None, help="Optional comma-separated PDA analysis IDs")
    dec_eval_parser.add_argument("--bundle-id", type=str, default=None, help="Optional Dataset Bundle ID (Phase 24)")
    dec_eval_parser.add_argument("--decision-id", type=str, default=None, help="Optional custom Decision ID")
    dec_eval_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: decision-criteria
    dec_crit_parser = subparsers.add_parser("decision-criteria", help="Display explicit decision criteria for a decision analysis")
    dec_crit_parser.add_argument("decision_id", type=str, nargs="?", default=None, help="Decision/Analysis ID (e.g. EDA-0001 or DEC-2026-001)")
    dec_crit_parser.add_argument("--decision-id", dest="flag_dec_id", type=str, default=None, help="Decision ID flag")
    dec_crit_parser.add_argument("--analysis-id", dest="flag_analysis_id", type=str, default=None, help="Analysis ID flag")
    dec_crit_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: decision-evaluations
    dec_evals_parser = subparsers.add_parser("decision-evaluations", help="Display granular suitability evaluations")
    dec_evals_parser.add_argument("decision_id", type=str, nargs="?", default=None, help="Decision ID (e.g. DEC-2026-001)")
    dec_evals_parser.add_argument("--decision-id", dest="flag_dec_id", type=str, default=None, help="Decision ID flag")
    dec_evals_parser.add_argument("--algorithm-id", type=str, default=None, help="Optional algorithm filter")
    dec_evals_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: decision-tradeoffs
    dec_trade_parser = subparsers.add_parser("decision-tradeoffs", help="Display multi-criteria trade-offs between candidate algorithms")
    dec_trade_parser.add_argument("decision_id", type=str, nargs="?", default=None, help="Decision/Analysis ID (e.g. EDA-0001 or DEC-2026-001)")
    dec_trade_parser.add_argument("--decision-id", dest="flag_dec_id", type=str, default=None, help="Decision ID flag")
    dec_trade_parser.add_argument("--analysis-id", dest="flag_analysis_id", type=str, default=None, help="Analysis ID flag")
    dec_trade_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: decision-evidence
    dec_evi_parser = subparsers.add_parser("decision-evidence", help="Display decision evidence graph and citations")
    dec_evi_parser.add_argument("decision_id", type=str, nargs="?", default=None, help="Decision ID (e.g. DEC-2026-001)")
    dec_evi_parser.add_argument("--decision-id", dest="flag_dec_id", type=str, default=None, help="Decision ID flag")
    dec_evi_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: decision-conflicts
    dec_conf_parser = subparsers.add_parser("decision-conflicts", help="Display conflicting evidence records for a decision")
    dec_conf_parser.add_argument("decision_id", type=str, nargs="?", default=None, help="Decision ID (e.g. DEC-2026-001)")
    dec_conf_parser.add_argument("--decision-id", dest="flag_dec_id", type=str, default=None, help="Decision ID flag")
    dec_conf_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: decision-unresolved
    dec_unres_parser = subparsers.add_parser("decision-unresolved", help="Display unresolved questions for candidate algorithms")
    dec_unres_parser.add_argument("decision_id", type=str, nargs="?", default=None, help="Decision ID (e.g. DEC-2026-001)")
    dec_unres_parser.add_argument("--decision-id", dest="flag_dec_id", type=str, default=None, help="Decision ID flag")
    dec_unres_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: decision-snapshot
    dec_snap_parser = subparsers.add_parser("decision-snapshot", help="Display immutable decision snapshot metadata")
    dec_snap_parser.add_argument("decision_id", type=str, nargs="?", default=None, help="Decision/Analysis ID (e.g. EDA-0001 or DEC-2026-001)")
    dec_snap_parser.add_argument("--decision-id", dest="flag_dec_id", type=str, default=None, help="Decision ID flag")
    dec_snap_parser.add_argument("--analysis-id", dest="flag_analysis_id", type=str, default=None, help="Analysis ID flag")
    dec_snap_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Command: decision-refresh
    dec_ref_parser = subparsers.add_parser("decision-refresh", help="Re-evaluate decision analysis creating updated snapshot")
    dec_ref_parser.add_argument("decision_id", type=str, nargs="?", default=None, help="Decision ID (e.g. DEC-2026-001)")
    dec_ref_parser.add_argument("--decision-id", dest="flag_dec_id", type=str, default=None, help="Decision ID flag")
    dec_ref_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # ==========================================
    # PHASE 28: EMPIRICAL ALGORITHM EVALUATION CLI
    # ==========================================

    # 1. experiment-list
    exp_list_parser = subparsers.add_parser("experiment-list", help="List all empirical algorithm experiments")
    exp_list_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 2. experiment-show
    exp_show_parser = subparsers.add_parser("experiment-show", help="Display details of an algorithm experiment")
    exp_show_parser.add_argument("experiment_id", type=str, nargs="?", default=None, help="Experiment ID (e.g. EXP-000001)")
    exp_show_parser.add_argument("--experiment-id", dest="flag_exp_id", type=str, default=None, help="Experiment ID flag")
    exp_show_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 3. experiment-create
    exp_create_parser = subparsers.add_parser("experiment-create", help="Create/plan an algorithm evaluation experiment")
    exp_create_parser.add_argument("--problem", type=str, default="PROB-001", help="Problem ID")
    exp_create_parser.add_argument("--dataset", type=str, default="DATA-001", help="Dataset ID")
    exp_create_parser.add_argument("--algorithm", type=str, default="logistic_regression", help="Algorithm ID")
    exp_create_parser.add_argument("--task", type=str, default="BINARY_CLASSIFICATION", help="Task type")
    exp_create_parser.add_argument("--split", type=str, default="K_FOLD", help="Split strategy")
    exp_create_parser.add_argument("--folds", type=int, default=5, help="Number of folds")
    exp_create_parser.add_argument("--seed", type=int, default=42, help="Random seed")
    exp_create_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 4. experiment-validate
    exp_val_parser = subparsers.add_parser("experiment-validate", help="Validate experiment feasibility and eligibility")
    exp_val_parser.add_argument("--algorithm", type=str, default="logistic_regression", help="Algorithm ID")
    exp_val_parser.add_argument("--task", type=str, default="BINARY_CLASSIFICATION", help="Task type")
    exp_val_parser.add_argument("--split", type=str, default="K_FOLD", help="Split strategy")
    exp_val_parser.add_argument("--compatibility", type=str, default="COMPATIBLE", help="Phase 26 compatibility")
    exp_val_parser.add_argument("--suitability", type=str, default="SUITABLE", help="Phase 27 suitability")
    exp_val_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 5. experiment-run
    exp_run_parser = subparsers.add_parser("experiment-run", help="Execute controlled algorithm evaluation experiment")
    exp_run_parser.add_argument("--experiment-id", type=str, default=None, help="Optional experiment ID")
    exp_run_parser.add_argument("--algorithm", type=str, default="logistic_regression", help="Algorithm ID")
    exp_run_parser.add_argument("--task", type=str, default="BINARY_CLASSIFICATION", help="Task type")
    exp_run_parser.add_argument("--split", type=str, default="K_FOLD", help="Split strategy")
    exp_run_parser.add_argument("--folds", type=int, default=5, help="Number of folds")
    exp_run_parser.add_argument("--seed", type=int, default=42, help="Random seed")
    exp_run_parser.add_argument("--dataset-file", type=str, default=None, help="Optional CSV file")
    exp_run_parser.add_argument("--target", type=str, default="target", help="Target column name")
    exp_run_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 6. experiment-protocol
    exp_proto_parser = subparsers.add_parser("experiment-protocol", help="Display experimental protocol for an experiment")
    exp_proto_parser.add_argument("experiment_id", type=str, nargs="?", default=None, help="Experiment ID")
    exp_proto_parser.add_argument("--experiment-id", dest="flag_exp_id", type=str, default=None, help="Experiment ID flag")
    exp_proto_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 7. experiment-metrics
    exp_metrics_parser = subparsers.add_parser("experiment-metrics", help="Display empirical metrics for an experiment")
    exp_metrics_parser.add_argument("experiment_id", type=str, nargs="?", default=None, help="Experiment ID")
    exp_metrics_parser.add_argument("--experiment-id", dest="flag_exp_id", type=str, default=None, help="Experiment ID flag")
    exp_metrics_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 8. experiment-folds
    exp_folds_parser = subparsers.add_parser("experiment-folds", help="Display fold-level results for an experiment")
    exp_folds_parser.add_argument("experiment_id", type=str, nargs="?", default=None, help="Experiment ID")
    exp_folds_parser.add_argument("--experiment-id", dest="flag_exp_id", type=str, default=None, help="Experiment ID flag")
    exp_folds_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 9. experiment-runs
    exp_runs_parser = subparsers.add_parser("experiment-runs", help="Display run results for an experiment")
    exp_runs_parser.add_argument("experiment_id", type=str, nargs="?", default=None, help="Experiment ID")
    exp_runs_parser.add_argument("--experiment-id", dest="flag_exp_id", type=str, default=None, help="Experiment ID flag")
    exp_runs_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 10. experiment-resources
    exp_res_parser = subparsers.add_parser("experiment-resources", help="Display measured resource telemetry for an experiment")
    exp_res_parser.add_argument("experiment_id", type=str, nargs="?", default=None, help="Experiment ID")
    exp_res_parser.add_argument("--experiment-id", dest="flag_exp_id", type=str, default=None, help="Experiment ID flag")
    exp_res_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 11. experiment-evidence
    exp_evi_parser = subparsers.add_parser("experiment-evidence", help="Display traceable empirical evidence items for an experiment")
    exp_evi_parser.add_argument("experiment_id", type=str, nargs="?", default=None, help="Experiment ID")
    exp_evi_parser.add_argument("--experiment-id", dest="flag_exp_id", type=str, default=None, help="Experiment ID flag")
    exp_evi_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 12. experiment-snapshot
    exp_snap_parser = subparsers.add_parser("experiment-snapshot", help="Display reproducibility snapshot and SHA-256 hash")
    exp_snap_parser.add_argument("experiment_id", type=str, nargs="?", default=None, help="Experiment ID")
    exp_snap_parser.add_argument("--experiment-id", dest="flag_exp_id", type=str, default=None, help="Experiment ID flag")
    exp_snap_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # ==========================================
    # PHASE 29: EMPIRICAL EVIDENCE SYNTHESIS & DECISION INTELLIGENCE CLI
    # ==========================================

    # 4. decision-validate
    dec_val_parser = subparsers.add_parser("decision-validate", help="Validate experiment eligibility and comparability for Phase 29 decision analysis")
    dec_val_parser.add_argument("--experiments", type=str, required=True, help="Comma-separated list of Phase 28 experiment IDs")
    dec_val_parser.add_argument("--dataset-version", type=str, default="1.0.0", help="Expected dataset version")
    dec_val_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 5. decision-eligibility
    dec_elig_parser = subparsers.add_parser("decision-eligibility", help="Display experiment eligibility assessments for a decision analysis")
    dec_elig_parser.add_argument("analysis_id", type=str, nargs="?", default=None, help="Decision Analysis ID (e.g. EDA-0001)")
    dec_elig_parser.add_argument("--analysis-id", dest="flag_analysis_id", type=str, default=None, help="Analysis ID flag")
    dec_elig_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 6. decision-comparability
    dec_comp_parser = subparsers.add_parser("decision-comparability", help="Display pairwise experiment comparability records for an analysis")
    dec_comp_parser.add_argument("analysis_id", type=str, nargs="?", default=None, help="Decision Analysis ID (e.g. EDA-0001)")
    dec_comp_parser.add_argument("--analysis-id", dest="flag_analysis_id", type=str, default=None, help="Analysis ID flag")
    dec_comp_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 7. decision-performance
    dec_perf_parser = subparsers.add_parser("decision-performance", help="Display synthesized empirical performance metrics")
    dec_perf_parser.add_argument("analysis_id", type=str, nargs="?", default=None, help="Decision Analysis ID (e.g. EDA-0001)")
    dec_perf_parser.add_argument("--analysis-id", dest="flag_analysis_id", type=str, default=None, help="Analysis ID flag")
    dec_perf_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 8. decision-uncertainty
    dec_unc_parser = subparsers.add_parser("decision-uncertainty", help="Display synthesized empirical uncertainty intervals")
    dec_unc_parser.add_argument("analysis_id", type=str, nargs="?", default=None, help="Decision Analysis ID (e.g. EDA-0001)")
    dec_unc_parser.add_argument("--analysis-id", dest="flag_analysis_id", type=str, default=None, help="Analysis ID flag")
    dec_unc_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 9. decision-resources
    dec_res_parser = subparsers.add_parser("decision-resources", help="Display synthesized computational resource telemetry")
    dec_res_parser.add_argument("analysis_id", type=str, nargs="?", default=None, help="Decision Analysis ID (e.g. EDA-0001)")
    dec_res_parser.add_argument("--analysis-id", dest="flag_analysis_id", type=str, default=None, help="Analysis ID flag")
    dec_res_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 10. decision-status
    dec_stat_parser = subparsers.add_parser("decision-status", help="Display execution status for a decision analysis")
    dec_stat_parser.add_argument("analysis_id", type=str, nargs="?", default=None, help="Decision Analysis ID (e.g. EDA-0001)")
    dec_stat_parser.add_argument("--analysis-id", dest="flag_analysis_id", type=str, default=None, help="Analysis ID flag")
    dec_stat_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 11. decision-alternatives
    dec_alt_parser = subparsers.add_parser("decision-alternatives", help="Display synthesized decision alternatives for human review")
    dec_alt_parser.add_argument("analysis_id", type=str, nargs="?", default=None, help="Decision Analysis ID (e.g. EDA-0001)")
    dec_alt_parser.add_argument("--analysis-id", dest="flag_analysis_id", type=str, default=None, help="Analysis ID flag")
    dec_alt_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # ==========================================
    # PHASE 30: MODEL SELECTION, APPROVAL & DEPLOYMENT READINESS CLI
    # ==========================================

    # 1. selection-list
    sel_list_parser = subparsers.add_parser("selection-list", help="List all model selection records")
    sel_list_parser.add_argument("--dataset-id", type=str, default=None, help="Optional dataset ID filter")
    sel_list_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 2. selection-show
    sel_show_parser = subparsers.add_parser("selection-show", help="Display details of a model selection record")
    sel_show_parser.add_argument("selection_id", type=str, nargs="?", default=None, help="Model Selection ID")
    sel_show_parser.add_argument("--selection-id", dest="flag_selection_id", type=str, default=None, help="Selection ID flag")
    sel_show_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 3. selection-create
    sel_create_parser = subparsers.add_parser("selection-create", help="Create a model selection and evaluation workflow")
    sel_create_parser.add_argument("--analysis-id", type=str, required=True, help="Decision Analysis ID (Phase 29)")
    sel_create_parser.add_argument("--problem-id", type=str, default="problem_default", help="Problem ID")
    sel_create_parser.add_argument("--dataset-id", type=str, default="dataset_default", help="Dataset ID")
    sel_create_parser.add_argument("--dataset-version", type=str, default="1.0.0", help="Dataset version")
    sel_create_parser.add_argument("--policy-name", type=str, default="Default Policy", help="Policy name")
    sel_create_parser.add_argument("--actor", type=str, default="cli_user", help="Actor name")
    sel_create_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 4. selection-validate
    sel_val_parser = subparsers.add_parser("selection-validate", help="Validate candidate alternatives and policy consistency")
    sel_val_parser.add_argument("selection_id", type=str, nargs="?", default=None, help="Model Selection ID")
    sel_val_parser.add_argument("--selection-id", dest="flag_selection_id", type=str, default=None, help="Selection ID flag")
    sel_val_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 5. selection-evaluate
    sel_eval_parser = subparsers.add_parser("selection-evaluate", help="Machine-evaluate candidate alternatives under explicit policy")
    sel_eval_parser.add_argument("selection_id", type=str, nargs="?", default=None, help="Model Selection ID")
    sel_eval_parser.add_argument("--selection-id", dest="flag_selection_id", type=str, default=None, help="Selection ID flag")
    sel_eval_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 6. selection-decide
    sel_dec_parser = subparsers.add_parser("selection-decide", help="Record explicit human model selection decision")
    sel_dec_parser.add_argument("selection_id", type=str, nargs="?", default=None, help="Model Selection ID")
    sel_dec_parser.add_argument("--selection-id", dest="flag_selection_id", type=str, default=None, help="Selection ID flag")
    sel_dec_parser.add_argument("--algorithm-id", type=str, required=True, help="Selected algorithm ID")
    sel_dec_parser.add_argument("--decision-maker", type=str, required=True, help="Human decision maker name/role")
    sel_dec_parser.add_argument("--reason", type=str, required=True, help="Explicit selection rationale/reason")
    sel_dec_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 7. selection-approve
    sel_appr_parser = subparsers.add_parser("selection-approve", help="Manage governance approval workflow (approve/reject/revoke)")
    sel_appr_parser.add_argument("selection_id", type=str, nargs="?", default=None, help="Model Selection ID")
    sel_appr_parser.add_argument("--selection-id", dest="flag_selection_id", type=str, default=None, help="Selection ID flag")
    sel_appr_parser.add_argument("--action", type=str, default="approve", choices=["request", "approve", "reject", "revoke"], help="Approval action")
    sel_appr_parser.add_argument("--reviewer", type=str, required=True, help="Reviewer name/role")
    sel_appr_parser.add_argument("--comment", type=str, required=True, help="Review comment / reason")
    sel_appr_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 8. selection-readiness
    sel_read_parser = subparsers.add_parser("selection-readiness", help="Evaluate deployment readiness across all 18 dimensions")
    sel_read_parser.add_argument("selection_id", type=str, nargs="?", default=None, help="Model Selection ID")
    sel_read_parser.add_argument("--selection-id", dest="flag_selection_id", type=str, default=None, help="Selection ID flag")
    sel_read_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 9. selection-blockers
    sel_blk_parser = subparsers.add_parser("selection-blockers", help="Display hard deployment blockers for a selection")
    sel_blk_parser.add_argument("selection_id", type=str, nargs="?", default=None, help="Model Selection ID")
    sel_blk_parser.add_argument("--selection-id", dest="flag_selection_id", type=str, default=None, help="Selection ID flag")
    sel_blk_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 10. selection-risks
    sel_risk_parser = subparsers.add_parser("selection-risks", help="Display deployment risk register for a selection")
    sel_risk_parser.add_argument("selection_id", type=str, nargs="?", default=None, help="Model Selection ID")
    sel_risk_parser.add_argument("--selection-id", dest="flag_selection_id", type=str, default=None, help="Selection ID flag")
    sel_risk_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 11. selection-audit
    sel_aud_parser = subparsers.add_parser("selection-audit", help="Display immutable audit trail for a selection")
    sel_aud_parser.add_argument("selection_id", type=str, nargs="?", default=None, help="Model Selection ID")
    sel_aud_parser.add_argument("--selection-id", dest="flag_selection_id", type=str, default=None, help="Selection ID flag")
    sel_aud_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 12. selection-snapshot
    sel_snap_parser = subparsers.add_parser("selection-snapshot", help="Display or generate immutable point-in-time selection snapshot")
    sel_snap_parser.add_argument("selection_id", type=str, nargs="?", default=None, help="Model Selection ID")
    sel_snap_parser.add_argument("--selection-id", dest="flag_selection_id", type=str, default=None, help="Selection ID flag")
    sel_snap_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # ==========================================
    # PHASE 31: MODEL LIFECYCLE & MONITORING CLI (12 Canonical Commands)
    # ==========================================

    # 1. lifecycle-list
    lc_list_parser = subparsers.add_parser("lifecycle-list", help="List all registered model lifecycle monitoring records")
    lc_list_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 2. lifecycle-show
    lc_show_parser = subparsers.add_parser("lifecycle-show", help="Display details of a model lifecycle record")
    lc_show_parser.add_argument("lifecycle_id", type=str, nargs="?", default=None, help="Model Lifecycle ID")
    lc_show_parser.add_argument("--lifecycle-id", dest="flag_lifecycle_id", type=str, default=None, help="Lifecycle ID flag")
    lc_show_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 3. lifecycle-register
    lc_reg_parser = subparsers.add_parser("lifecycle-register", help="Register an approved model deployment into active monitoring")
    lc_reg_parser.add_argument("--selection-id", type=str, required=True, help="P30 Selection ID")
    lc_reg_parser.add_argument("--approval-id", type=str, required=True, help="P30 Approval ID")
    lc_reg_parser.add_argument("--model-id", type=str, default="model-001", help="Model ID")
    lc_reg_parser.add_argument("--algorithm-id", type=str, default="random_forest", help="Algorithm ID")
    lc_reg_parser.add_argument("--algorithm-version", type=str, default="1.0.0", help="Algorithm version")
    lc_reg_parser.add_argument("--deployment-id", type=str, default="deploy-001", help="Deployment ID")
    lc_reg_parser.add_argument("--environment-id", type=str, default="prod-us-east", help="Environment ID")
    lc_reg_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 4. lifecycle-status
    lc_stat_parser = subparsers.add_parser("lifecycle-status", help="Display or transition model lifecycle status")
    lc_stat_parser.add_argument("lifecycle_id", type=str, nargs="?", default=None, help="Model Lifecycle ID")
    lc_stat_parser.add_argument("--lifecycle-id", dest="flag_lifecycle_id", type=str, default=None, help="Lifecycle ID flag")
    lc_stat_parser.add_argument("--transition", type=str, default=None, help="Target status transition")
    lc_stat_parser.add_argument("--reason", type=str, default="CLI manual update", help="Transition reason")
    lc_stat_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 5. lifecycle-health
    lc_health_parser = subparsers.add_parser("lifecycle-health", help="Evaluate multi-dimensional model health")
    lc_health_parser.add_argument("lifecycle_id", type=str, nargs="?", default=None, help="Model Lifecycle ID")
    lc_health_parser.add_argument("--lifecycle-id", dest="flag_lifecycle_id", type=str, default=None, help="Lifecycle ID flag")
    lc_health_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 6. lifecycle-drift
    lc_drift_parser = subparsers.add_parser("lifecycle-drift", help="Evaluate feature distribution drift against baseline")
    lc_drift_parser.add_argument("lifecycle_id", type=str, nargs="?", default=None, help="Model Lifecycle ID")
    lc_drift_parser.add_argument("--lifecycle-id", dest="flag_lifecycle_id", type=str, default=None, help="Lifecycle ID flag")
    lc_drift_parser.add_argument("--feature", type=str, default="numeric_features", help="Feature name to test")
    lc_drift_parser.add_argument("--method", type=str, default="PSI", choices=["PSI", "KS", "WASSERSTEIN", "CHI_SQUARE", "MISSING_RATE_DELTA"], help="Drift method")
    lc_drift_parser.add_argument("--threshold", type=float, default=0.2, help="Drift threshold")
    lc_drift_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 7. lifecycle-data-quality
    lc_dq_parser = subparsers.add_parser("lifecycle-data-quality", help="Evaluate production data quality and anomaly checks")
    lc_dq_parser.add_argument("lifecycle_id", type=str, nargs="?", default=None, help="Model Lifecycle ID")
    lc_dq_parser.add_argument("--lifecycle-id", dest="flag_lifecycle_id", type=str, default=None, help="Lifecycle ID flag")
    lc_dq_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 8. lifecycle-performance
    lc_perf_parser = subparsers.add_parser("lifecycle-performance", help="Evaluate performance degradation with verified labels")
    lc_perf_parser.add_argument("lifecycle_id", type=str, nargs="?", default=None, help="Model Lifecycle ID")
    lc_perf_parser.add_argument("--lifecycle-id", dest="flag_lifecycle_id", type=str, default=None, help="Lifecycle ID flag")
    lc_perf_parser.add_argument("--task-type", type=str, default="CLASSIFICATION", help="Task type")
    lc_perf_parser.add_argument("--metric", type=str, default="accuracy", help="Metric name")
    lc_perf_parser.add_argument("--value", type=float, default=0.82, help="Observed metric value")
    lc_perf_parser.add_argument("--samples", type=int, default=100, help="Sample count")
    lc_perf_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 9. lifecycle-operations
    lc_ops_parser = subparsers.add_parser("lifecycle-operations", help="Evaluate system and operational telemetry")
    lc_ops_parser.add_argument("lifecycle_id", type=str, nargs="?", default=None, help="Model Lifecycle ID")
    lc_ops_parser.add_argument("--lifecycle-id", dest="flag_lifecycle_id", type=str, default=None, help="Lifecycle ID flag")
    lc_ops_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 10. lifecycle-alerts
    lc_alerts_parser = subparsers.add_parser("lifecycle-alerts", help="Display active monitoring alerts and occurrences")
    lc_alerts_parser.add_argument("lifecycle_id", type=str, nargs="?", default=None, help="Model Lifecycle ID")
    lc_alerts_parser.add_argument("--lifecycle-id", dest="flag_lifecycle_id", type=str, default=None, help="Lifecycle ID flag")
    lc_alerts_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 11. lifecycle-incidents
    lc_inc_parser = subparsers.add_parser("lifecycle-incidents", help="Manage production model incidents and root causes")
    lc_inc_parser.add_argument("lifecycle_id", type=str, nargs="?", default=None, help="Model Lifecycle ID")
    lc_inc_parser.add_argument("--lifecycle-id", dest="flag_lifecycle_id", type=str, default=None, help="Lifecycle ID flag")
    lc_inc_parser.add_argument("--title", type=str, default=None, help="Title for opening new incident")
    lc_inc_parser.add_argument("--severity", type=str, default="MEDIUM", choices=["LOW", "MEDIUM", "HIGH", "CRITICAL"], help="Incident severity")
    lc_inc_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 12. lifecycle-snapshot
    lc_snap_parser = subparsers.add_parser("lifecycle-snapshot", help="Create or display immutable monitoring snapshot")
    lc_snap_parser.add_argument("lifecycle_id", type=str, nargs="?", default=None, help="Model Lifecycle ID")
    lc_snap_parser.add_argument("--lifecycle-id", dest="flag_lifecycle_id", type=str, default=None, help="Lifecycle ID flag")
    lc_snap_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # ==========================================
    # PHASE 32: CONTINUOUS IMPROVEMENT & MODEL CHANGE INTELLIGENCE CLI (12 Canonical Commands)
    # ==========================================

    # 1. change-list
    ch_list_parser = subparsers.add_parser("change-list", help="List all Model Change Requests in store")
    ch_list_parser.add_argument("--status", type=str, default=None, help="Filter by change status")
    ch_list_parser.add_argument("--lifecycle-id", type=str, default=None, help="Filter by lifecycle ID")
    ch_list_parser.add_argument("--priority", type=str, default=None, help="Filter by priority")
    ch_list_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 2. change-show
    ch_show_parser = subparsers.add_parser("change-show", help="Display details of a Model Change Request")
    ch_show_parser.add_argument("change_id", type=str, nargs="?", default=None, help="Model Change Request ID")
    ch_show_parser.add_argument("--change-id", dest="flag_change_id", type=str, default=None, help="Change Request ID flag")
    ch_show_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 3. change-create
    ch_create_parser = subparsers.add_parser("change-create", help="Create and evaluate a new Model Change Request")
    ch_create_parser.add_argument("--lifecycle-id", type=str, required=True, help="P31 Lifecycle ID")
    ch_create_parser.add_argument("--deployment-id", type=str, default="deploy-001", help="Deployment ID")
    ch_create_parser.add_argument("--model-version", type=str, default="1.0.0", help="Current model version")
    ch_create_parser.add_argument("--trigger-type", type=str, default="PERFORMANCE_DEGRADATION", help="Trigger type")
    ch_create_parser.add_argument("--observation", type=str, default="Empirical degradation observed", help="Trigger observation")
    ch_create_parser.add_argument("--problem", type=str, default="Macro F1 dropped below policy threshold", help="Problem statement")
    ch_create_parser.add_argument("--priority", type=str, default="MEDIUM", help="Priority level")
    ch_create_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 4. change-validate
    ch_val_parser = subparsers.add_parser("change-validate", help="Validate change proposal consistency and constraints")
    ch_val_parser.add_argument("change_id", type=str, nargs="?", default=None, help="Model Change Request ID")
    ch_val_parser.add_argument("--change-id", dest="flag_change_id", type=str, default=None, help="Change Request ID flag")
    ch_val_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 5. change-evidence
    ch_evi_parser = subparsers.add_parser("change-evidence", help="Display immutable evidence links supporting a change request")
    ch_evi_parser.add_argument("change_id", type=str, nargs="?", default=None, help="Model Change Request ID")
    ch_evi_parser.add_argument("--change-id", dest="flag_change_id", type=str, default=None, help="Change Request ID flag")
    ch_evi_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 6. change-hypotheses
    ch_hyp_parser = subparsers.add_parser("change-hypotheses", help="Display working hypotheses and evidence confidence")
    ch_hyp_parser.add_argument("change_id", type=str, nargs="?", default=None, help="Model Change Request ID")
    ch_hyp_parser.add_argument("--change-id", dest="flag_change_id", type=str, default=None, help="Change Request ID flag")
    ch_hyp_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 7. change-eligibility
    ch_elig_parser = subparsers.add_parser("change-eligibility", help="Display retraining eligibility and blocker evaluation")
    ch_elig_parser.add_argument("change_id", type=str, nargs="?", default=None, help="Model Change Request ID")
    ch_elig_parser.add_argument("--change-id", dest="flag_change_id", type=str, default=None, help="Change Request ID flag")
    ch_elig_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 8. change-plan
    ch_plan_parser = subparsers.add_parser("change-plan", help="Display unified improvement plan and P28 experiment specification")
    ch_plan_parser.add_argument("change_id", type=str, nargs="?", default=None, help="Model Change Request ID")
    ch_plan_parser.add_argument("--change-id", dest="flag_change_id", type=str, default=None, help="Change Request ID flag")
    ch_plan_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 9. change-risks
    ch_risk_parser = subparsers.add_parser("change-risks", help="Display multi-dimensional risk evaluations for a change request")
    ch_risk_parser.add_argument("change_id", type=str, nargs="?", default=None, help="Model Change Request ID")
    ch_risk_parser.add_argument("--change-id", dest="flag_change_id", type=str, default=None, help="Change Request ID flag")
    ch_risk_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 10. change-impact
    ch_imp_parser = subparsers.add_parser("change-impact", help="Display systemic impact footprint across downstream models and metrics")
    ch_imp_parser.add_argument("change_id", type=str, nargs="?", default=None, help="Model Change Request ID")
    ch_imp_parser.add_argument("--change-id", dest="flag_change_id", type=str, default=None, help="Change Request ID flag")
    ch_imp_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 11. change-approve
    ch_appr_parser = subparsers.add_parser("change-approve", help="Record human governance approval or rejection decision")
    ch_appr_parser.add_argument("change_id", type=str, nargs="?", default=None, help="Model Change Request ID")
    ch_appr_parser.add_argument("--change-id", dest="flag_change_id", type=str, default=None, help="Change Request ID flag")
    ch_appr_parser.add_argument("--decision", type=str, default="APPROVED", choices=["APPROVED", "REJECTED", "DEFERRED"], help="Decision")
    ch_appr_parser.add_argument("--reviewer", type=str, required=True, help="Human decision maker name/role")
    ch_appr_parser.add_argument("--reason", type=str, required=True, help="Explicit decision rationale")
    ch_appr_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 12. change-snapshot
    ch_snap_parser = subparsers.add_parser("change-snapshot", help="Generate or display immutable cryptographically verifiable snapshot")
    ch_snap_parser.add_argument("change_id", type=str, nargs="?", default=None, help="Model Change Request ID")
    ch_snap_parser.add_argument("--change-id", dest="flag_change_id", type=str, default=None, help="Change Request ID flag")
    ch_snap_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # =========================================================================
    # PHASE 33: CHANGE VALIDATION & RELEASE INTELLIGENCE PARSERS (12 Canonical)
    # =========================================================================

    # 1. validation-list
    val_list_parser = subparsers.add_parser("validation-list", help="List all Change Validation Records")
    val_list_parser.add_argument("--status", type=str, default=None, help="Filter by validation status")
    val_list_parser.add_argument("--change-id", type=str, default=None, help="Filter by Change Request ID")
    val_list_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 2. validation-show
    val_show_parser = subparsers.add_parser("validation-show", help="Display full details of a Change Validation Record")
    val_show_parser.add_argument("validation_id", type=str, nargs="?", default=None, help="Validation Record ID")
    val_show_parser.add_argument("--validation-id", dest="flag_val_id", type=str, default=None, help="Validation Record ID flag")
    val_show_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 3. validation-create
    val_create_parser = subparsers.add_parser("validation-create", help="Initiate and evaluate post-change release validation")
    val_create_parser.add_argument("--change-id", required=True, help="Associated P32 Change Request ID")
    val_create_parser.add_argument("--selection-id", required=True, help="Associated P30 Selection ID")
    val_create_parser.add_argument("--approval-id", required=True, help="Associated P30 Approval ID")
    val_create_parser.add_argument("--release-id", required=True, help="Actual Release ID")
    val_create_parser.add_argument("--model-version", required=True, help="Actual Model Semantic Version")
    val_create_parser.add_argument("--dataset-version", required=True, help="Actual Dataset Version")
    val_create_parser.add_argument("--features", default="f1,f2,f3", help="Comma-separated feature list")
    val_create_parser.add_argument("--baseline-type", default="PREVIOUS_PRODUCTION_VERSION", help="Baseline Reference Type")
    val_create_parser.add_argument("--baseline-version", default="1.0.0", help="Baseline Version")
    val_create_parser.add_argument("--target-metric", default="macro_f1", help="Primary Target Metric")
    val_create_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 4. validation-validate
    val_check_parser = subparsers.add_parser("validation-validate", help="Validate release contract consistency and integrity")
    val_check_parser.add_argument("validation_id", type=str, nargs="?", default=None, help="Validation Record ID")
    val_check_parser.add_argument("--validation-id", dest="flag_val_id", type=str, default=None, help="Validation Record ID flag")
    val_check_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 5. validation-release
    val_rel_parser = subparsers.add_parser("validation-release", help="Display release contract and component identity checks")
    val_rel_parser.add_argument("validation_id", type=str, nargs="?", default=None, help="Validation Record ID")
    val_rel_parser.add_argument("--validation-id", dest="flag_val_id", type=str, default=None, help="Validation Record ID flag")
    val_rel_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 6. validation-baseline
    val_base_parser = subparsers.add_parser("validation-baseline", help="Display established baseline configuration and comparison")
    val_base_parser.add_argument("validation_id", type=str, nargs="?", default=None, help="Validation Record ID")
    val_base_parser.add_argument("--validation-id", dest="flag_val_id", type=str, default=None, help="Validation Record ID flag")
    val_base_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 7. validation-criteria
    val_crit_parser = subparsers.add_parser("validation-criteria", help="Display acceptance criteria evaluations")
    val_crit_parser.add_argument("validation_id", type=str, nargs="?", default=None, help="Validation Record ID")
    val_crit_parser.add_argument("--validation-id", dest="flag_val_id", type=str, default=None, help="Validation Record ID flag")
    val_crit_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 8. validation-objectives
    val_obj_parser = subparsers.add_parser("validation-objectives", help="Display objective achievement and causality attribution")
    val_obj_parser.add_argument("validation_id", type=str, nargs="?", default=None, help="Validation Record ID")
    val_obj_parser.add_argument("--validation-id", dest="flag_val_id", type=str, default=None, help="Validation Record ID flag")
    val_obj_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 9. validation-performance
    val_perf_parser = subparsers.add_parser("validation-performance", help="Display task performance metrics comparison")
    val_perf_parser.add_argument("validation_id", type=str, nargs="?", default=None, help="Validation Record ID")
    val_perf_parser.add_argument("--validation-id", dest="flag_val_id", type=str, default=None, help="Validation Record ID flag")
    val_perf_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 10. validation-regressions
    val_reg_parser = subparsers.add_parser("validation-regressions", help="Display regression scan findings")
    val_reg_parser.add_argument("validation_id", type=str, nargs="?", default=None, help="Validation Record ID")
    val_reg_parser.add_argument("--validation-id", dest="flag_val_id", type=str, default=None, help="Validation Record ID flag")
    val_reg_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 11. validation-decide
    val_dec_parser = subparsers.add_parser("validation-decide", help="Record explicit human governance validation decision")
    val_dec_parser.add_argument("validation_id", type=str, nargs="?", default=None, help="Validation Record ID")
    val_dec_parser.add_argument("--validation-id", dest="flag_val_id", type=str, default=None, help="Validation Record ID flag")
    val_dec_parser.add_argument("--decision", required=True, choices=["ACCEPT", "ACCEPT_WITH_CONDITIONS", "REJECT", "DEFER", "REQUEST_MORE_EVIDENCE"], help="Decision Outcome")
    val_dec_parser.add_argument("--reviewer", required=True, help="Human reviewer name/role")
    val_dec_parser.add_argument("--reason", required=True, help="Explicit decision rationale")
    val_dec_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 12. validation-snapshot
    val_snap_parser = subparsers.add_parser("validation-snapshot", help="Generate or display immutable cryptographically verifiable snapshot")
    val_snap_parser.add_argument("validation_id", type=str, nargs="?", default=None, help="Validation Record ID")
    val_snap_parser.add_argument("--validation-id", dest="flag_val_id", type=str, default=None, help="Validation Record ID flag")
    val_snap_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # =======================================================================
    # PHASE 34: MODEL FLEET & PORTFOLIO INTELLIGENCE CLI COMMANDS (1-12)
    # =======================================================================

    # 1. fleet-list
    fl_list_parser = subparsers.add_parser("fleet-list", help="List all registered Model Fleets")
    fl_list_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 2. fleet-show
    fl_show_parser = subparsers.add_parser("fleet-show", help="Display full details of a Model Fleet")
    fl_show_parser.add_argument("fleet_id", type=str, nargs="?", default=None, help="Fleet ID")
    fl_show_parser.add_argument("--fleet-id", dest="flag_fleet_id", type=str, default=None, help="Fleet ID flag")
    fl_show_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 3. fleet-create
    fl_create_parser = subparsers.add_parser("fleet-create", help="Create a new Model Fleet")
    fl_create_parser.add_argument("--name", required=True, help="Fleet name")
    fl_create_parser.add_argument("--description", default=None, help="Fleet description")
    fl_create_parser.add_argument("--fleet-id", default=None, help="Explicit Fleet ID")
    fl_create_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 4. fleet-validate
    fl_val_parser = subparsers.add_parser("fleet-validate", help="Validate fleet integrity and governance consistency")
    fl_val_parser.add_argument("fleet_id", type=str, nargs="?", default=None, help="Fleet ID")
    fl_val_parser.add_argument("--fleet-id", dest="flag_fleet_id", type=str, default=None, help="Fleet ID flag")
    fl_val_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 5. fleet-models
    fl_models_parser = subparsers.add_parser("fleet-models", help="List models registered in the fleet")
    fl_models_parser.add_argument("fleet_id", type=str, nargs="?", default=None, help="Fleet ID")
    fl_models_parser.add_argument("--fleet-id", dest="flag_fleet_id", type=str, default=None, help="Fleet ID flag")
    fl_models_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 6. fleet-owners
    fl_owners_parser = subparsers.add_parser("fleet-owners", help="Display fleet ownership and accountability matrix")
    fl_owners_parser.add_argument("fleet_id", type=str, nargs="?", default=None, help="Fleet ID")
    fl_owners_parser.add_argument("--fleet-id", dest="flag_fleet_id", type=str, default=None, help="Fleet ID flag")
    fl_owners_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 7. fleet-lifecycle
    fl_life_parser = subparsers.add_parser("fleet-lifecycle", help="Display fleet lifecycle state aggregation")
    fl_life_parser.add_argument("fleet_id", type=str, nargs="?", default=None, help="Fleet ID")
    fl_life_parser.add_argument("--fleet-id", dest="flag_fleet_id", type=str, default=None, help="Fleet ID flag")
    fl_life_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 8. fleet-dependencies
    fl_dep_parser = subparsers.add_parser("fleet-dependencies", help="Display cross-model dependency graph")
    fl_dep_parser.add_argument("fleet_id", type=str, nargs="?", default=None, help="Fleet ID")
    fl_dep_parser.add_argument("--fleet-id", dest="flag_fleet_id", type=str, default=None, help="Fleet ID flag")
    fl_dep_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 9. fleet-governance
    fl_gov_parser = subparsers.add_parser("fleet-governance", help="Display governance coverage matrices and gaps")
    fl_gov_parser.add_argument("fleet_id", type=str, nargs="?", default=None, help="Fleet ID")
    fl_gov_parser.add_argument("--fleet-id", dest="flag_fleet_id", type=str, default=None, help="Fleet ID flag")
    fl_gov_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 10. fleet-health
    fl_health_parser = subparsers.add_parser("fleet-health", help="Display multidimensional fleet health breakdown")
    fl_health_parser.add_argument("fleet_id", type=str, nargs="?", default=None, help="Fleet ID")
    fl_health_parser.add_argument("--fleet-id", dest="flag_fleet_id", type=str, default=None, help="Fleet ID flag")
    fl_health_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 11. fleet-risks
    fl_risks_parser = subparsers.add_parser("fleet-risks", help="Display discrete portfolio risk dimensions")
    fl_risks_parser.add_argument("fleet_id", type=str, nargs="?", default=None, help="Fleet ID")
    fl_risks_parser.add_argument("--fleet-id", dest="flag_fleet_id", type=str, default=None, help="Fleet ID flag")
    fl_risks_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 12. fleet-snapshot
    fl_snap_parser = subparsers.add_parser("fleet-snapshot", help="Generate or display immutable cryptographic snapshot of the fleet")
    fl_snap_parser.add_argument("fleet_id", type=str, nargs="?", default=None, help="Fleet ID")
    fl_snap_parser.add_argument("--fleet-id", dest="flag_fleet_id", type=str, default=None, help="Fleet ID flag")
    fl_snap_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # =========================================================================
    # PHASE 35: AI GOVERNANCE, COMPLIANCE & AUDIT INTELLIGENCE CLI (12 COMMANDS)
    # =========================================================================

    # 1. governance-list
    gov_list_parser = subparsers.add_parser("governance-list", help="List all AI governance registries")
    gov_list_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 2. governance-show
    gov_show_parser = subparsers.add_parser("governance-show", help="Display full details of a governance registry")
    gov_show_parser.add_argument("governance_id", type=str, nargs="?", default=None, help="Governance Registry ID")
    gov_show_parser.add_argument("--governance-id", dest="flag_gov_id", type=str, default=None, help="Governance ID flag")
    gov_show_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 3. governance-create
    gov_create_parser = subparsers.add_parser("governance-create", help="Create a new AI governance registry")
    gov_create_parser.add_argument("--name", type=str, required=True, help="Governance registry name")
    gov_create_parser.add_argument("--description", type=str, default=None, help="Optional description")
    gov_create_parser.add_argument("--scope", type=str, default="MODEL_SPECIFIC", help="Governance scope")
    gov_create_parser.add_argument("--model-id", type=str, default=None, help="Optional model ID")
    gov_create_parser.add_argument("--fleet-id", type=str, default=None, help="Optional fleet ID")
    gov_create_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 4. governance-validate
    gov_val_parser = subparsers.add_parser("governance-validate", help="Validate governance registry consistency and integrity")
    gov_val_parser.add_argument("governance_id", type=str, nargs="?", default=None, help="Governance Registry ID")
    gov_val_parser.add_argument("--governance-id", dest="flag_gov_id", type=str, default=None, help="Governance ID flag")
    gov_val_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 5. governance-requirements
    gov_reqs_parser = subparsers.add_parser("governance-requirements", help="List governance requirements for a registry")
    gov_reqs_parser.add_argument("governance_id", type=str, nargs="?", default=None, help="Governance Registry ID")
    gov_reqs_parser.add_argument("--governance-id", dest="flag_gov_id", type=str, default=None, help="Governance ID flag")
    gov_reqs_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 6. governance-controls
    gov_ctrls_parser = subparsers.add_parser("governance-controls", help="List governance controls for a registry")
    gov_ctrls_parser.add_argument("governance_id", type=str, nargs="?", default=None, help="Governance Registry ID")
    gov_ctrls_parser.add_argument("--governance-id", dest="flag_gov_id", type=str, default=None, help="Governance ID flag")
    gov_ctrls_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 7. governance-assess
    gov_assess_parser = subparsers.add_parser("governance-assess", help="Execute and view evidence-backed assessments")
    gov_assess_parser.add_argument("governance_id", type=str, nargs="?", default=None, help="Governance Registry ID")
    gov_assess_parser.add_argument("--governance-id", dest="flag_gov_id", type=str, default=None, help="Governance ID flag")
    gov_assess_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 8. governance-findings
    gov_find_parser = subparsers.add_parser("governance-findings", help="Scan and list advisory audit findings and gaps")
    gov_find_parser.add_argument("governance_id", type=str, nargs="?", default=None, help="Governance Registry ID")
    gov_find_parser.add_argument("--governance-id", dest="flag_gov_id", type=str, default=None, help="Governance ID flag")
    gov_find_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 9. governance-evidence
    gov_evi_parser = subparsers.add_parser("governance-evidence", help="List supporting evidence records")
    gov_evi_parser.add_argument("governance_id", type=str, nargs="?", default=None, help="Governance Registry ID")
    gov_evi_parser.add_argument("--governance-id", dest="flag_gov_id", type=str, default=None, help="Governance ID flag")
    gov_evi_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 10. governance-review
    gov_rev_parser = subparsers.add_parser("governance-review", help="Record or display human governance reviews")
    gov_rev_parser.add_argument("governance_id", type=str, nargs="?", default=None, help="Governance Registry ID")
    gov_rev_parser.add_argument("--governance-id", dest="flag_gov_id", type=str, default=None, help="Governance ID flag")
    gov_rev_parser.add_argument("--reviewer", type=str, default=None, help="Reviewer name")
    gov_rev_parser.add_argument("--decision", type=str, default="ACKNOWLEDGED", choices=["ACKNOWLEDGED", "ACCEPTED", "REJECTED", "DEFERRED", "ESCALATED", "CONDITIONAL"], help="Review decision")
    gov_rev_parser.add_argument("--reason", type=str, default=None, help="Attested review reason")
    gov_rev_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 11. governance-audit
    gov_aud_parser = subparsers.add_parser("governance-audit", help="Generate or display reproducible audit package")
    gov_aud_parser.add_argument("governance_id", type=str, nargs="?", default=None, help="Governance Registry ID")
    gov_aud_parser.add_argument("--governance-id", dest="flag_gov_id", type=str, default=None, help="Governance ID flag")
    gov_aud_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # 12. governance-snapshot
    gov_snap_parser = subparsers.add_parser("governance-snapshot", help="Generate or display immutable governance snapshot")
    gov_snap_parser.add_argument("governance_id", type=str, nargs="?", default=None, help="Governance Registry ID")
    gov_snap_parser.add_argument("--governance-id", dest="flag_gov_id", type=str, default=None, help="Governance ID flag")
    gov_snap_parser.add_argument("--json", action="store_true", help="Output raw JSON format")

    # Phase 36 canonical CLI (12 commands). These commands only create/read
    # intelligence records; they never execute a model or risk action.
    for _name, _help in [
        ("risk-list", "List risk records"), ("risk-show", "Show a risk record"),
        ("risk-create", "Create an identified risk"), ("risk-validate", "Validate a risk record"),
        ("risk-assess", "Show risk assessment"), ("risk-impact", "Show potential impact"),
        ("risk-scenarios", "Show risk scenarios"), ("risk-evidence", "Show risk evidence"),
        ("risk-controls", "Show risk controls"), ("risk-treatment", "Show recorded treatment"),
        ("risk-review", "Show human risk reviews"), ("risk-snapshot", "Create risk snapshot")]:
        _risk_parser = subparsers.add_parser(_name, help=_help)
        _risk_parser.add_argument("risk_id", nargs="?", default=None)
        _risk_parser.add_argument("--name", default=None, help="Risk name (risk-create)")
        _risk_parser.add_argument("--description", default="", help="Risk description (risk-create)")
        _risk_parser.add_argument("--category", default="UNKNOWN", help="Risk category (risk-create)")
        _risk_parser.add_argument("--model-id", default=None)
        _risk_parser.add_argument("--fleet-id", default=None)
        _risk_parser.add_argument("--json", action="store_true")

    # Phase 37 canonical CLI (12 commands). These commands only create/read
    # intelligence records; they never execute remediations, rollbacks, or deployments.
    for _iname, _ihelp in [
        ("incident-list", "List incident records"), ("incident-show", "Show an incident record"),
        ("incident-create", "Create a detected incident"), ("incident-validate", "Validate an incident record"),
        ("incident-triage", "Triage incident state"), ("incident-assess", "Show incident assessment"),
        ("incident-impact", "Show incident impact"), ("incident-investigate", "Show incident investigation"),
        ("incident-causality", "Show causal assessment"), ("incident-findings", "Show incident findings"),
        ("incident-review", "Show human incident reviews"), ("incident-snapshot", "Create incident snapshot")]:
        _inc_parser = subparsers.add_parser(_iname, help=_ihelp)
        _inc_parser.add_argument("incident_id", nargs="?", default=None)
        _inc_parser.add_argument("--model-id", default=None)
        _inc_parser.add_argument("--fleet-id", default=None)
        _inc_parser.add_argument("--title", default=None, help="Incident title (incident-create)")
        _inc_parser.add_argument("--description", default="", help="Incident description (incident-create)")
        _inc_parser.add_argument("--incident-type", default="UNKNOWN", help="Incident type (incident-create)")
        _inc_parser.add_argument("--severity", default="UNKNOWN", help="Incident severity (incident-create)")
        _inc_parser.add_argument("--new-state", default=None, help="New state (incident-triage)")
        _inc_parser.add_argument("--domain", default=None, help="Impact domain (incident-impact)")
        _inc_parser.add_argument("--investigator", default=None, help="Investigator name (incident-investigate)")
        _inc_parser.add_argument("--scope", default=None, help="Investigation scope (incident-investigate)")
        _inc_parser.add_argument("--causal-claim", default=None, help="Causal claim (incident-causality)")
        _inc_parser.add_argument("--causality-state", default=None, help="Causality state (incident-causality)")
        _inc_parser.add_argument("--reviewer", default=None, help="Reviewer name (incident-review)")
        _inc_parser.add_argument("--decision", default=None, help="Review decision (incident-review)")
        _inc_parser.add_argument("--reason", default=None, help="Review reason (incident-review)")
        _inc_parser.add_argument("--json", action="store_true")

    # Phase 38 canonical CLI (12 commands). These commands only create/read
    # intelligence records; they never execute autonomous failover, restore, or remediations.
    for _rname, _rhelp in [
        ("resilience-list", "List resilience profiles"), ("resilience-show", "Show a resilience profile"),
        ("resilience-create", "Create a resilience profile"), ("resilience-validate", "Validate a resilience profile"),
        ("resilience-scenarios", "Show failure and resilience scenarios"), ("resilience-capabilities", "Show recovery capabilities"),
        ("resilience-plans", "Show recovery plans"), ("resilience-dependencies", "Show recovery dependencies"),
        ("resilience-tests", "Show recovery tests and drills"), ("resilience-assess", "Show multi-dimensional resilience assessment"),
        ("resilience-review", "Show human resilience reviews"), ("resilience-snapshot", "Create resilience snapshot")]:
        _res_parser = subparsers.add_parser(_rname, help=_rhelp)
        _res_parser.add_argument("resilience_id", nargs="?", default=None)
        _res_parser.add_argument("--model-id", default=None)
        _res_parser.add_argument("--fleet-id", default=None)
        _res_parser.add_argument("--title", default=None, help="Profile title (resilience-create)")
        _res_parser.add_argument("--description", default="", help="Profile description (resilience-create)")
        _res_parser.add_argument("--reviewer", default=None, help="Reviewer name (resilience-review)")
        _res_parser.add_argument("--decision", default=None, help="Review decision (resilience-review)")
        _res_parser.add_argument("--rationale", default=None, help="Review rationale (resilience-review)")
        _res_parser.add_argument("--json", action="store_true")

    # Phase 39 canonical CLI (12 commands). These commands provide crisis decision intelligence;
    # they never execute autonomous failover, recovery, deployment, or closure.
    for _cname, _chelp in [
        ("crisis-list", "List crisis intelligence profiles"),
        ("crisis-show", "Show a crisis profile"),
        ("crisis-create", "Create a crisis intelligence profile"),
        ("crisis-validate", "Validate crisis decision completeness"),
        ("crisis-assess", "Perform evidence-backed crisis assessment"),
        ("crisis-context", "Capture or show operational context"),
        ("crisis-scope", "Record or show scope evaluation"),
        ("crisis-options", "Show candidate decision options"),
        ("crisis-decisions", "Show human decisions"),
        ("crisis-review", "Show human governance reviews"),
        ("crisis-timeline", "Show immutable chronological timeline"),
        ("crisis-snapshot", "Generate immutable crisis snapshot"),
        # Extension commands (separated from canonical 12)
        ("crisis-posture", "Extension: Show 16-dimensional crisis posture"),
        ("crisis-signals", "Extension: List crisis warning indicators and signals"),
        ("crisis-affected", "Extension: List affected assets and parties"),
        ("crisis-tradeoffs", "Extension: List explicit trade-offs and constraints"),
        ("crisis-recommendations", "Extension: List actionable decision recommendations"),
        ("crisis-executions", "Extension: List authorized action execution tracking records"),
    ]:
        _crisis_parser = subparsers.add_parser(_cname, help=_chelp)
        _crisis_parser.add_argument("crisis_id", nargs="?", default=None)
        _crisis_parser.add_argument("--title", default=None, help="Crisis title (crisis-create)")
        _crisis_parser.add_argument("--type", default="MODEL_CRISIS", help="Crisis type (crisis-create)")
        _crisis_parser.add_argument("--description", default="", help="Description")
        _crisis_parser.add_argument("--state", default="SIGNAL", help="Initial state (crisis-create)")
        _crisis_parser.add_argument("--assessor", default=None, help="Assessor name (crisis-assess)")
        _crisis_parser.add_argument("--status", default="UNDER_ASSESSMENT", help="Assessment status (crisis-assess)")
        _crisis_parser.add_argument("--environment", default="production", help="Environment (crisis-context)")
        _crisis_parser.add_argument("--geography", default="GLOBAL", help="Geography (crisis-context)")
        _crisis_parser.add_argument("--identifier", default=None, help="Scope identifier (crisis-scope)")
        _crisis_parser.add_argument("--authority-id", default=None, help="Decision authority ID (crisis-decisions)")
        _crisis_parser.add_argument("--option-id", default=None, help="Option ID (crisis-decisions)")
        _crisis_parser.add_argument("--reviewer", default=None, help="Reviewer name (crisis-review)")
        _crisis_parser.add_argument("--decision", default=None, help="Review decision (crisis-review)")
        _crisis_parser.add_argument("--rationale", default=None, help="Rationale")
        _crisis_parser.add_argument("--json", action="store_true")

    # Phase 40 canonical CLI (12 commands). These commands coordinate operational response;
    # they never execute autonomous infrastructure or model actions.
    for _oname, _ohelp in [
        ("operation-list", "List operational response plans"),
        ("operation-show", "Show an operational plan"),
        ("operation-create", "Create an operational plan"),
        ("operation-validate", "Validate operational plan consistency"),
        ("operation-plan", "Inspect or update operational plan"),
        ("operation-tasks", "Show operational tasks"),
        ("operation-dependencies", "Show task dependencies"),
        ("operation-execute", "Record execution evidence (no autonomous execution)"),
        ("operation-verify", "Verify execution against acceptance criteria"),
        ("operation-blockers", "Show operational blockers"),
        ("operation-handoff", "Record responsibility handoff"),
        ("operation-snapshot", "Generate immutable operational snapshot"),
        # Extension commands (separated from canonical 12)
        ("operation-status", "Extension: Show 15-dimensional operational status"),
        ("operation-timeline", "Extension: Inspect immutable chronological timeline"),
        ("operation-review", "Extension: Record governance review of operation"),
    ]:
        _op_parser = subparsers.add_parser(_oname, help=_ohelp)
        _op_parser.add_argument("operation_id", nargs="?", default=None)
        _op_parser.add_argument("--title", default=None, help="Plan title (operation-create) / Task title (operation-tasks)")
        _op_parser.add_argument("--crisis-id", default=None, help="Associated crisis ID")
        _op_parser.add_argument("--decision-id", default=None, help="Associated decision ID")
        _op_parser.add_argument("--commander", default=None, help="Incident commander")
        _op_parser.add_argument("--description", default="", help="Description")
        _op_parser.add_argument("--state", default="DRAFT", help="Initial state / execution state")
        _op_parser.add_argument("--priority", default="MEDIUM", help="Task priority")
        _op_parser.add_argument("--source", default=None, help="Source task ID (operation-dependencies)")
        _op_parser.add_argument("--target", default=None, help="Target task ID (operation-dependencies)")
        _op_parser.add_argument("--type", default="DEPENDS_ON", help="Dependency type / Blocker type")
        _op_parser.add_argument("--task-id", default=None, help="Task ID")
        _op_parser.add_argument("--executor", default=None, help="Executor name")
        _op_parser.add_argument("--role", default="OPERATOR", help="Executor / Verifier role")
        _op_parser.add_argument("--raw-output", default=None, help="Raw output")
        _op_parser.add_argument("--execution-id", default=None, help="Execution ID")
        _op_parser.add_argument("--verifier", default=None, help="Verifier name")
        _op_parser.add_argument("--criteria", default=None, help="Acceptance criteria")
        _op_parser.add_argument("--expected", default=None, help="Expected state")
        _op_parser.add_argument("--observed", default=None, help="Observed state")
        _op_parser.add_argument("--result", default="PASS", help="Verification result")
        _op_parser.add_argument("--from-party", default=None, help="Originating party")
        _op_parser.add_argument("--to-party", default=None, help="Receiving party")
        _op_parser.add_argument("--reviewer", default=None, help="Reviewer name")
        _op_parser.add_argument("--decision", default=None, help="Review decision")
        _op_parser.add_argument("--rationale", default=None, help="Review rationale")
        _op_parser.add_argument("--json", action="store_true")

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "generate":
        print(f"Generating {args.samples} synthetic regression samples...")
        generate_synthetic_dataset(num_samples=args.samples)

    elif args.command == "train":
        print("Training regression models...")
        ModelTrainer.train()

    elif args.command == "evaluate":
        print("Evaluating regression model...")
        ModelEvaluator.evaluate()

    elif args.command == "run-all":
        print(f"Running full regression pipeline (generate {args.samples} samples -> train -> evaluate)...")
        generate_synthetic_dataset(num_samples=args.samples)
        ModelTrainer.train()
        ModelEvaluator.evaluate()

    elif args.command == "predict":
        predictor = QualityPredictor()
        if args.file:
            result = predictor.predict_from_csv(args.file)
            print("=" * 60)
            print(f"File                     : {args.file}")
            print(f"Predicted Quality Score  : {result['quality_score']:.2f}/100")
            print(f"Quality Category         : {result['category']}")
            print("=" * 60)
        else:
            features = DatasetAnalyzer.analyze(pd.DataFrame(np.random.randn(500, 10)))
            result = predictor.predict_from_features(features)
            print("=" * 60)
            print(f"Manual Input Prediction")
            print(f"Predicted Quality Score  : {result['quality_score']:.2f}/100")
            print(f"Quality Category         : {result['category']}")
            print("=" * 60)

    elif args.command == "train-binary":
        print(f"Generating {args.samples} binary dataset samples & training classifiers...")
        generate_binary_readiness_dataset(num_samples=args.samples)
        BinaryModelTrainer.train()

    elif args.command == "classify-binary":
        predictor = BinaryReadinessPredictor()
        if args.file:
            result = predictor.predict_from_csv(args.file)
        else:
            analysis = DatasetAnalyzer.analyze(pd.DataFrame(np.random.randn(500, 10)))
            result = predictor.predict_from_features(analysis["features_v2"])
        print("=" * 60)
        print(f"ML Readiness Label    : {result['prediction']}")
        print(f"Class ID              : {result['class_id']}")
        print(f"Predicted Probability : {result['predicted_probability']:.4f}")
        print(f"Model Champion        : {result['model_name']}")
        print("=" * 60)

    elif args.command == "train-multiclass":
        print(f"Generating {args.samples} 5-tier multiclass dataset samples & training classifiers...")
        generate_multiclass_readiness_dataset(num_samples=args.samples)
        MulticlassModelTrainer.train()

    elif args.command == "classify-multiclass":
        predictor = MulticlassReadinessPredictor()
        if args.file:
            result = predictor.predict_from_csv(args.file)
        else:
            analysis = DatasetAnalyzer.analyze(pd.DataFrame(np.random.randn(500, 10)))
            result = predictor.predict_from_features(analysis["features_v2"])
        print("=" * 60)
        print(f"Readiness Level Label : {result['prediction']}")
        print(f"Class ID              : {result['class_id']}")
        print(f"Class Probabilities   : {result['class_probabilities']}")
        print(f"Model Champion        : {result['model_name']}")
        print("=" * 60)

    elif args.command == "train-multilabel":
        print(f"Generating {args.samples} 10-label multilabel dataset samples & training classifiers...")
        generate_multilabel_risk_dataset(num_samples=args.samples)
        MultilabelModelTrainer.train()

    elif args.command == "classify-multilabel":
        predictor = MultilabelRiskPredictor()
        if args.file:
            result = predictor.predict_from_csv(args.file)
        else:
            analysis = DatasetAnalyzer.analyze(pd.DataFrame(np.random.randn(500, 10)))
            result = predictor.predict_from_features(analysis["features_v2"])
        print("=" * 60)
        print(f"Detected Risk Labels  : {result['detected_risks']}")
        print(f"Risk Probabilities    : {result['per_label_probabilities']}")
        print(f"Risk Severities       : {result['per_label_severity']}")
        print(f"Model Champion        : {result['model_name']}")
        print("=" * 60)

    elif args.command == "explain":
        if args.file:
            analysis = DatasetAnalyzer.analyze(args.file)
        else:
            analysis = DatasetAnalyzer.analyze(pd.DataFrame(np.random.randn(500, 10)))
        xai = ExplainabilityEngine.explain_prediction(args.type, analysis["features"], analysis["features_v2"])
        print("=" * 60)
        print(f" Model Engine Explained   : {xai['model_type'].upper()}")
        print(f" Prediction               : {xai['prediction']}")
        print(f" Explanation Method       : {xai['explanation_method']}")
        print("=" * 60)
        print("\nTop 5 Contributing Features:")
        for item in xai["local_feature_contributions"][:5]:
            print(f"  - {item['feature']:<25}: Val={item['value']} | Weight={item['contribution']} ({item['direction']})")
        print("=" * 60)

    elif args.command == "doctor":
        if args.file:
            analysis = DatasetAnalyzer.analyze(args.file)
        else:
            analysis = DatasetAnalyzer.analyze(pd.DataFrame(np.random.randn(500, 10)))
        doctor = DatasetDoctorService.diagnose_dataset(
            analysis["features"], analysis["features_v2"],
            column_profiles=analysis.get("column_profiles", [])
        )
        print("=" * 60)
        print(" AI DATASET DOCTOR DIAGNOSIS & PRESCRIPTION ACTION PLAN")
        print("=" * 60)
        print(f"Overall Dataset Status  : {doctor['overall_status']}")
        print(f"Dataset Health Score    : {doctor['health_score']}/100")
        print(f"Critical Issues Count   : {doctor['critical_issues_count']}")
        print("=" * 60)
        print("\nPrioritized Prescription Action Plan:")
        for act in doctor["action_plan"][:5]:
            print(f"\nStep {act['step']} [{act['priority_tier']}] -- {act['title']} (Severity: {act['severity']})")
            print(f"  Measured Value : {act['measured_value']}")
            print(f"  Recommendation : {act['recommendation']}")
        print("=" * 60)

    elif args.command == "what-if":
        if args.file:
            analysis = DatasetAnalyzer.analyze(args.file)
        else:
            analysis = DatasetAnalyzer.analyze(pd.DataFrame(np.random.randn(500, 10)))

        interventions = {
            "missing_values": args.missing,
            "duplicates": args.duplicates
        }
        res = WhatIfSimulationService.run_simulation(analysis["features"], analysis["features_v2"], interventions)

        print("=" * 60)
        print(" DATASET WHAT-IF LAB SIMULATION RESULTS")
        print("=" * 60)
        print(f"Baseline Quality Score  : {res['before_state']['quality_score']:.2f}")
        print(f"Simulated Quality Score : {res['after_state']['quality_score']:.2f} (Delta: +{res['deltas']['quality_score_delta']:.2f})")
        print(f"Baseline Readiness Tier : {res['before_state']['multiclass_prediction']}")
        print(f"Simulated Readiness Tier: {res['after_state']['multiclass_prediction']}")
        print(f"Baseline Risk Count     : {res['before_state']['detected_risks_count']}")
        print(f"Simulated Risk Count    : {res['after_state']['detected_risks_count']}")
        print("=" * 60)
        print("\nRanked Interventions Leaderboard:")
        for item in res["ranked_interventions"]:
            print(f"  Rank {item['rank']}: {item['name']:<45} -> Delta: +{item['score_delta']:.2f}")
        print("=" * 60)

    elif args.command == "run-experiment":
        if args.file:
            df = pd.read_csv(args.file)
        else:
            df = pd.DataFrame({
                "feature1": np.random.randn(500),
                "feature2": np.random.randn(500),
                "target": np.random.choice([0, 1], size=500)
            })

        target = args.target or df.columns[-1]
        report = ExperimentRunner.run_experiment_on_dataframe(df, target_col=target, task_type=args.task)

        print("=" * 60)
        print(" EMPIRICAL ML EXPERIMENT REPORT")
        print("=" * 60)
        print(f"Experiment ID         : {report['experiment_id']}")
        print(f"Detected Task Type    : {report['task_type'].upper()}")
        print(f"Target Column         : {report['target_column']}")
        print(f"Champion Model        : {report['champion_model']}")
        print(f"Primary Metric ({report['primary_metric']}) : {report['champion_score']:.4f}")
        print("=" * 60)
        print("\nModel Comparison Leaderboard:")
        for item in report["model_results"]:
            print(f"  - {item['model_name']:<22} | Metrics: {item['metrics']} | Time: {item['training_duration_sec']}s")
        print("=" * 60)

    elif args.command == "list-experiments":
        exps = ExperimentRegistry.list_experiments()
        print("=" * 60)
        print(" ML EXPERIMENT REGISTRY HISTORY")
        print("=" * 60)
        if not exps:
            print("No experiment runs found.")
        else:
            for item in exps:
                print(f"ID: {item['experiment_id']} | Task: {item['task_type']:<10} | Target: {item['target_column']:<12} | Champion: {item['champion_model']:<18} | {item['primary_metric']}: {item['champion_score']}")
        print("=" * 60)

    elif args.command == "scan-leakage":
        if args.file:
            df = pd.read_csv(args.file)
        else:
            df = pd.DataFrame({
                "feat1": np.random.randn(200),
                "target": np.random.choice([0, 1], size=200),
                "target_copy": np.random.choice([0, 1], size=200)
            })
            df["target_copy"] = df["target"]

        target = args.target or df.columns[1]
        res = DataLeakageDetector.scan_dataset(df, target_col=target)

        print("=" * 60)
        print(" AI DATA LEAKAGE GUARDIAN SCAN REPORT")
        print("=" * 60)
        print(f"Leakage Risk Score    : {res['risk_score']:.1f}/100")
        print(f"Leakage Severity      : {res['severity']}")
        print(f"Confirmed Findings    : {res['confirmed_count']}")
        print(f"Suspicious Findings   : {res['suspicious_count']}")
        print(f"Potential Findings    : {res['potential_count']}")
        print(f"Experiment Allowed    : {res['experiment_allowed']}")
        print("=" * 60)
        print("\nDetected Findings:")
        for item in res["findings"]:
            print(f"  - [{item['classification']}] {item['title']}: {item['evidence_description']}")
        print("=" * 60)

    elif args.command == "version":
        df = pd.read_csv(args.file)
        tag_list = [t.strip() for t in args.tags.split(",") if t.strip()] if args.tags else []
        ver = DatasetVersionRegistry.register_version(
            df=df,
            source_filename=args.file,
            tags=tag_list,
            notes=args.notes,
            parent_version_id=args.parent
        )
        print("=" * 70)
        print(" DATASET VERSION REGISTERED")
        print("=" * 70)
        print(f"Version ID       : {ver['version_id']}")
        print(f"Source Filename  : {ver['source_filename']}")
        print(f"Dataset SHA-256  : {ver['dataset_hash']}")
        print(f"Schema SHA-256   : {ver['schema_hash']}")
        print(f"Dimensions       : {ver['row_count']} rows x {ver['column_count']} columns")
        print(f"Created At       : {ver['created_at']}")
        if ver.get("parent_version_id"):
            print(f"Parent Version   : {ver['parent_version_id']}")
        if ver.get("tags"):
            print(f"Tags             : {', '.join(ver['tags'])}")
        if ver.get("notes"):
            print(f"Notes            : {ver['notes']}")
        print("=" * 70)

    elif args.command == "list-versions":
        versions = DatasetVersionRegistry.list_versions()
        print("=" * 90)
        print(" DATASET VERSION REGISTRY")
        print("=" * 90)
        if not versions:
            print("No dataset versions registered yet. Use 'python main.py version --file <path>' to register one.")
        else:
            header = f"{'Version':<10} | {'Filename':<22} | {'Rows':<7} | {'Cols':<5} | {'Created At':<20} | {'SHA-256 (Truncated)':<16}"
            print(header)
            print("-" * len(header))
            for v in versions:
                trunc_hash = v['dataset_hash'][:14] + "..."
                created = v['created_at'][:19].replace("T", " ")
                print(f"{v['version_id']:<10} | {v['source_filename'][:20]:<22} | {v['row_count']:<7} | {v['column_count']:<5} | {created:<20} | {trunc_hash:<16}")
        print("=" * 90)

    elif args.command == "compare-versions":
        try:
            comp = DatasetVersionRegistry.compare_versions(args.version_a, args.version_b)
            print("=" * 70)
            print(f" DATASET VERSION COMPARISON: {args.version_a} -> {args.version_b}")
            print("=" * 70)
            print(f"Content Changed     : {'YES (Hash Mismatch)' if comp['content_changed'] else 'NO (Identical Content)'}")
            print(f"Schema Changed      : {'YES' if comp['schema_changed'] else 'NO'}")
            print(f"Row Count Delta     : {comp['row_change_summary']} ({comp['version_a']['row_count']} -> {comp['version_b']['row_count']})")
            print(f"Column Count Delta  : {comp['column_count_delta']:+d} ({comp['version_a']['column_count']} -> {comp['version_b']['column_count']})")
            if comp.get("quality_score_delta") is not None:
                print(f"Quality Score Delta : {comp['quality_score_delta']:+0.2f}")
            if comp.get("risk_score_delta") is not None:
                print(f"Risk Score Delta    : {comp['risk_score_delta']:+0.2f}")
            if comp["added_columns"]:
                print(f"Added Columns       : {', '.join(comp['added_columns'])}")
            if comp["removed_columns"]:
                print(f"Removed Columns     : {', '.join(comp['removed_columns'])}")
            if comp["changed_types"]:
                print("Changed Data Types  :")
                for col, info in comp["changed_types"].items():
                    print(f"  - {col}: {info['from_type']} -> {info['to_type']}")
            print("=" * 70)
        except Exception as e:
            print(f"Error comparing versions: {e}")

    elif args.command == "analyze-drift":
        import os
        ref_rec = DatasetVersionRegistry.get_version(args.reference)
        cur_rec = DatasetVersionRegistry.get_version(args.current)
        if not ref_rec:
            print(f"Error: Reference version '{args.reference}' not found in registry.")
            sys.exit(1)
        if not cur_rec:
            print(f"Error: Current version '{args.current}' not found in registry.")
            sys.exit(1)

        # Resolve DataFrames
        ref_fn = ref_rec.get("source_filename")
        cur_fn = cur_rec.get("source_filename")

        df_ref = None
        df_cur = None
        for path in [ref_fn, os.path.join("data", os.path.basename(ref_fn or "")), "test_dataset.csv"]:
            if path and os.path.exists(path):
                df_ref = pd.read_csv(path)
                break
        for path in [cur_fn, os.path.join("data", os.path.basename(cur_fn or "")), "test_dataset.csv"]:
            if path and os.path.exists(path):
                df_cur = pd.read_csv(path)
                break

        if df_ref is None or df_cur is None:
            print(f"Error: Could not locate CSV files on disk for versions ({ref_fn}, {cur_fn}).")
            sys.exit(1)

        print(f"Analyzing dataset drift: Current ({args.current}) vs Reference ({args.reference})...")
        report = DriftService.run_drift_analysis(
            df_ref=df_ref,
            df_cur=df_cur,
            reference_version_id=args.reference,
            current_version_id=args.current,
            target_column=args.target,
            persist=True
        )

        print("=" * 80)
        print(f" DATASET DRIFT & MONITORING REPORT ({report.get('report_id', 'UNSAVED')})")
        print("=" * 80)
        print(f"Reference Version : {report['reference_version_id']}")
        print(f"Current Version   : {report['current_version_id']}")
        print(f"Overall Drift     : {report['drift_score']:.1f}/100 [{report['severity']}] (Alert: {report['alert_level']})")
        print(f"Tested Features   : {report['statistics']['total_features_tested']} ({report['statistics']['features_with_drift']} drifted, {report['statistics']['features_high_drift']} high)")
        print(f"Summary           : {report['summary']}")
        print("-" * 80)

        if report.get("schema_drift", {}).get("schema_changed"):
            sd = report["schema_drift"]
            print("Schema Changes Detected:")
            if sd.get("added_columns"):
                print(f"  + Added Columns   : {', '.join(sd['added_columns'])}")
            if sd.get("removed_columns"):
                print(f"  - Removed Columns : {', '.join(sd['removed_columns'])}")
            if sd.get("changed_dtypes"):
                print(f"  ~ Dtype Changes   : {sd['changed_dtypes']}")

        if report.get("top_drifted_features"):
            print("\nTop Shifted Features:")
            print(f"{'Feature':<20} | {'Type':<12} | {'Status':<12} | {'Metric':<14} | {'Val':<8} | {'Adj P-Val':<10}")
            print("-" * 80)
            for f in report["top_drifted_features"][:6]:
                adj_p = f"{f.get('adjusted_p_value'):.4f}" if f.get('adjusted_p_value') is not None else "-"
                val = f"{f.get('metric_value'):.4f}" if f.get('metric_value') is not None else "-"
                print(f"{f['feature'][:18]:<20} | {f['type']:<12} | {f['status']:<12} | {f['primary_metric'] or '-':<14} | {val:<8} | {adj_p:<10}")

        if report.get("recommendations"):
            print("\nMonitoring Recommendations:")
            for idx, r in enumerate(report["recommendations"][:4], start=1):
                print(f"  {idx}. [{r['priority']}] {r['recommendation']}")

        print("\nStatistical Caveats:")
        for cav in report.get("statistical_limitations", [])[:2]:
            print(f"  * {cav}")
        print("=" * 80)

    elif args.command == "list-drift":
        reports = DriftRegistry.list_reports()
        print("=" * 95)
        print(" DATASET DRIFT REPORTS REGISTRY")
        print("=" * 95)
        if not reports:
            print("No drift reports logged yet. Use 'python main.py analyze-drift --reference <ref> --current <cur>' to generate one.")
        else:
            header = f"{'Report ID':<12} | {'Reference':<10} | {'Current':<10} | {'Drift Score':<12} | {'Severity':<10} | {'Alert':<10} | {'Created At':<20}"
            print(header)
            print("-" * len(header))
            for r in reports:
                created = r['created_at'][:19].replace("T", " ")
                print(f"{r['report_id']:<12} | {r['reference_version_id']:<10} | {r['current_version_id']:<10} | {r['drift_score']:<12.1f} | {r['severity']:<10} | {r['alert_level']:<10} | {created:<20}")
        print("=" * 95)

    elif args.command == "show-drift":
        report = DriftRegistry.get_report(args.report_id)
        if not report:
            print(f"Error: Drift report '{args.report_id}' not found in registry.")
            sys.exit(1)
        print("=" * 80)
        print(f" DRIFT REPORT DETAILS: {report['report_id']}")
        print("=" * 80)
        print(f"Reference Version : {report['reference_version_id']}")
        print(f"Current Version   : {report['current_version_id']}")
        print(f"Drift Score       : {report['drift_score']:.1f}/100 [{report['severity']}] (Alert: {report['alert_level']})")
        print(f"Created At        : {report['created_at']}")
        print(f"Summary           : {report['summary']}")
        print("\nComponent Breakdown:")
        for comp, score in report.get("component_scores", {}).items():
            if score is not None:
                print(f"  - {comp:<24}: {score:.1f}/100")
        print("\nRecommendations:")
        for r in report.get("recommendations", []):
            print(f"  [{r['priority']}] {r['recommendation']}")
        print("=" * 80)

    elif args.command == "monitor-performance":
        import os
        import json
        ref_rec = DatasetVersionRegistry.get_version(args.reference)
        cur_rec = DatasetVersionRegistry.get_version(args.current)
        if not ref_rec:
            print(f"Error: Reference version '{args.reference}' not found in registry.")
            sys.exit(1)
        if not cur_rec:
            print(f"Error: Current version '{args.current}' not found in registry.")
            sys.exit(1)

        # Resolve DataFrames
        ref_fn = getattr(args, "reference_file", None) or ref_rec.get("source_filename")
        cur_fn = getattr(args, "current_file", None) or cur_rec.get("source_filename")
        df_ref = None
        df_cur = None
        for path in [ref_fn, os.path.join("data", os.path.basename(ref_fn or ""))]:
            if path and os.path.exists(path):
                df_ref = pd.read_csv(path)
                break
        for path in [cur_fn, os.path.join("data", os.path.basename(cur_fn or ""))]:
            if path and os.path.exists(path):
                df_cur = pd.read_csv(path)
                break

        if df_ref is None or df_cur is None:
            print(f"Error: Could not locate CSV files on disk for versions ({ref_fn}, {cur_fn}).")
            sys.exit(1)

        print(f"Running Empirical Model Performance Monitoring...")
        print(f"  Reference: {args.reference} | Current: {args.current} | Experiment: {args.experiment or 'None'} | Model: {args.model or 'Auto'}")
        report = PerformanceMonitoringService.run_performance_monitoring(
            df_ref=df_ref,
            df_cur=df_cur,
            reference_version_id=args.reference,
            current_version_id=args.current,
            experiment_id=args.experiment,
            model_name=args.model,
            target_column=args.target,
            task_type=args.task,
            n_bootstrap=args.bootstrap,
            random_seed=args.seed,
            persist=True
        )

        if report.get("status") == "INCOMPATIBLE_COMPARISON":
            print("=" * 80)
            print(" INCOMPATIBLE COMPARISON DETECTED")
            print("=" * 80)
            print(f"Reason: {report.get('error_reason')}")
            for r in report.get("recommendations", []):
                print(f"  * [{r['priority']}] {r['recommendation']}")
            print("=" * 80)
            sys.exit(1)

        print("=" * 85)
        print(f" MODEL PERFORMANCE MONITORING & DRIFT IMPACT REPORT ({report.get('report_id', 'UNSAVED')})")
        print("=" * 85)
        print(f"Reference Version   : {report['reference_version_id']}")
        print(f"Current Version     : {report['current_version_id']}")
        print(f"Evaluated Model     : {report['model_name']} ({report['task_type']})")
        if report.get("experiment_id"):
            print(f"Source Experiment   : {report['experiment_id']}")
        print(f"Primary Metric      : {report['primary_metric']}")
        print(f"Performance Shift   : {report['reference_metric']:.4f} -> {report['current_metric']:.4f} (Delta = {report['metric_delta']:+.4f}, {report['relative_delta_pct']:+.2f}%)")
        print(f"Performance Status  : [{report['performance_status']}]")
        print(f"Associated Drift    : {report['drift_score']:.1f}/100 [{report['drift_severity']}]")
        print(f"Empirical Impact    : {report['impact_score']:.1f}/100 [{report['impact_level']}]")
        print(f"Robustness Score    : {report.get('robustness_indicator', 50.0):.1f}/100")
        print("-" * 85)
        print(f"Analytical Summary  : {report['summary']}")
        print("-" * 85)

        print("\nMetric Comparisons:")
        print(f"{'Metric':<18} | {'Direction':<16} | {'Reference':<10} | {'Current':<10} | {'Delta':<10} | {'Rel %':<10} | {'Status':<12}")
        print("-" * 92)
        for m in report.get("metric_comparisons", []):
            rel_str = f"{m['relative_delta_pct']:+.2f}%"
            print(f"{m['metric'][:16]:<18} | {m['direction']:<16} | {m['reference']:<10.4f} | {m['current']:<10.4f} | {m['delta']:<+10.4f} | {rel_str:<10} | {m['status']:<12}")

        unc = report.get("uncertainty", {})
        if unc.get("confidence_interval"):
            ci = unc["confidence_interval"]
            sig_str = "Statistically Significant" if unc.get("is_significant") else "Not Significant"
            print(f"\nBootstrap 95% Confidence Interval for {report['primary_metric']} Delta: [{ci[0]:.4f}, {ci[1]:.4f}] ({sig_str})")

        f_ov = report.get("feature_overlap", {})
        if f_ov.get("overlapping_features"):
            print(f"\nFeature Drift x Model Importance Overlap ({f_ov.get('overlap_count', 0)} features):")
            for ov in f_ov["overlapping_features"]:
                print(f"  * {ov['feature']} (Importance: {ov.get('model_importance', 0):.4f}) — Drifted")

        if report.get("recommendations"):
            print("\nMonitoring Recommendations:")
            for idx, r in enumerate(report["recommendations"], start=1):
                print(f"  {idx}. [{r['priority']}] {r['recommendation']}")

        print("\nStatistical Caveats:")
        for cav in report.get("statistical_limitations", [])[:2]:
            print(f"  * {cav}")
        print("=" * 85)

        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
            print(f"Saved full performance report JSON to '{args.output}'.")

    elif args.command == "list-performance":
        reports = PerformanceRegistry.list_reports(
            reference_version_id=args.reference,
            current_version_id=args.current,
            experiment_id=args.experiment,
            impact_level=args.impact,
            limit=args.limit
        )
        print("=" * 110)
        print(" MODEL PERFORMANCE MONITORING REPORTS REGISTRY")
        print("=" * 110)
        if not reports:
            print("No performance monitoring reports found. Run 'python main.py monitor-performance --reference <ref> --current <cur>' to create one.")
        else:
            header = f"{'Report ID':<12} | {'Ref':<8} | {'Cur':<8} | {'Model':<16} | {'Metric':<10} | {'Delta':<8} | {'Status':<10} | {'Impact':<10} | {'Created At':<19}"
            print(header)
            print("-" * len(header))
            for r in reports:
                created = r['created_at'][:19].replace("T", " ")
                m_name = (r['model_name'][:14] + "..") if len(r['model_name']) > 16 else r['model_name']
                print(f"{r['report_id']:<12} | {r['reference_version_id']:<8} | {r['current_version_id']:<8} | {m_name:<16} | {r['primary_metric']:<10} | {r['metric_delta']:<+8.4f} | {r['performance_status']:<10} | {r['impact_level']:<10} | {created:<19}")
        print("=" * 110)

    elif args.command == "show-performance":
        import json
        report = PerformanceRegistry.get_report(args.report_id)
        if not report:
            print(f"Error: Performance report '{args.report_id}' not found in registry.")
            sys.exit(1)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print("=" * 85)
            print(f" PERFORMANCE MONITORING REPORT DETAILS: {report['report_id']}")
            print("=" * 85)
            print(f"Reference Version   : {report['reference_version_id']}")
            print(f"Current Version     : {report['current_version_id']}")
            print(f"Model Name          : {report['model_name']} ({report['task_type']})")
            if report.get("experiment_id"):
                print(f"Experiment ID       : {report['experiment_id']}")
            print(f"Primary Metric      : {report['primary_metric']}")
            print(f"Reference Metric    : {report['reference_metric']:.4f}")
            print(f"Current Metric      : {report['current_metric']:.4f}")
            print(f"Metric Delta        : {report['metric_delta']:+.4f} ({report['relative_delta_pct']:+.2f}%)")
            print(f"Performance Status  : {report['performance_status']}")
            print(f"Associated Drift    : {report.get('drift_score', 0):.1f}/100 [{report.get('drift_severity', 'LOW')}]")
            print(f"Impact Score        : {report['impact_score']:.1f}/100 [{report['impact_level']}]")
            print(f"Robustness Score    : {report.get('robustness_indicator', 50.0):.1f}/100")
            print(f"Created At          : {report['created_at']}")
            print(f"Summary             : {report['summary']}")
            print("\nRecommendations:")
            for r in report.get("recommendations", []):
                print(f"  [{r['priority']}] {r['recommendation']}")
            print("=" * 85)

    elif args.command == "benchmark-robustness":
        import os
        import json
        ref_rec = DatasetVersionRegistry.get_version(args.reference)
        if not ref_rec:
            print(f"Error: Reference version '{args.reference}' not found in registry.")
            sys.exit(1)

        ref_fn = getattr(args, "reference_file", None) or ref_rec.get("source_filename")
        df_ref = None
        for path in [ref_fn, os.path.join("data", os.path.basename(ref_fn or ""))]:
            if path and os.path.exists(path):
                df_ref = pd.read_csv(path)
                break
        if df_ref is None:
            print(f"Error: Could not locate reference CSV file on disk ({ref_fn}).")
            sys.exit(1)

        df_eval = None
        if args.evaluation:
            eval_rec = DatasetVersionRegistry.get_version(args.evaluation)
            if eval_rec:
                eval_fn = getattr(args, "evaluation_file", None) or eval_rec.get("source_filename")
                for path in [eval_fn, os.path.join("data", os.path.basename(eval_fn or ""))]:
                    if path and os.path.exists(path):
                        df_eval = pd.read_csv(path)
                        break

        # Parse scenarios
        scenarios_list = None
        if args.scenarios:
            scenarios_list = [s.strip() for s in args.scenarios.split(",") if s.strip()]

        print("Running Controlled Model Robustness & Resilience Benchmark...")
        print(f"  Reference: {args.reference} | Model: {args.model} | Task: {args.task or 'Auto'}")
        benchmark = RobustnessService.run_benchmark(
            df_ref=df_ref,
            df_eval=df_eval,
            reference_version_id=args.reference,
            evaluation_version_id=args.evaluation,
            experiment_id=args.experiment,
            model_name=args.model,
            target_column=args.target,
            task_type=args.task,
            scenarios=scenarios_list,
            n_bootstrap=args.bootstrap,
            random_seed=args.seed,
            persist=True
        )

        if args.output:
            with open(args.output, "w") as f:
                json.dump(benchmark, f, indent=2)
            print(f"Benchmark saved to: {args.output}")

        print("=" * 90)
        print(f" MODEL ROBUSTNESS & RESILIENCE BENCHMARK ({benchmark.get('benchmark_id', 'UNSAVED')})")
        print("=" * 90)
        print(f"Reference Dataset   : {benchmark['reference_version_id']}")
        if benchmark.get('evaluation_version_id') and benchmark['evaluation_version_id'] != benchmark['reference_version_id']:
            print(f"Evaluation Dataset  : {benchmark['evaluation_version_id']}")
        print(f"Model Architecture  : {benchmark['model_name']} ({benchmark['task_type']})")
        print(f"Evaluated Target    : {benchmark['target_column']}")
        print(f"Primary Metric      : {benchmark['primary_metric']}")
        print(f"Baseline Metric     : {benchmark['baseline_metric']:.4f}")
        print(f"Robustness Score    : {benchmark['robustness_score']:.1f}/100 [{benchmark['overall_status']}]")
        print(f"Worst-Case Stress   : {benchmark['worst_case']['scenario']} at {benchmark['worst_case']['intensity']} -> {benchmark['worst_case']['max_degradation_pct']:.1f}% degradation ({benchmark['worst_case']['status']})")
        print(f"Strongest Scenario  : {benchmark.get('strongest_scenario', 'None')}")
        print(f"Weakest Scenario    : {benchmark.get('weakest_scenario', 'None')}")

        print("\nScenario Robustness Breakdown:")
        for sc, score in benchmark.get("scenario_scores", {}).items():
            status = benchmark.get("scenario_statuses", {}).get(sc, "N/A")
            score_str = f"{score:.1f}/100" if score is not None else "NOT_APPLICABLE"
            print(f"  - {sc:<22}: {score_str:<16} [{status}]")

        if benchmark.get("feature_sensitivities"):
            print("\nTop Feature Sensitivities:")
            for fs in benchmark["feature_sensitivities"][:5]:
                print(f"  * {fs['feature']:<20}: {fs['degradation_pct']:.1f}% degradation under {fs['stress_applied']} [{fs['status']}]")

        print("\nEmpirical Recommendations:")
        for r in benchmark.get("recommendations", []):
            print(f"  [{r['priority']}] {r['recommendation']}")
        print("=" * 90)

    elif args.command == "list-robustness":
        benchmarks = RobustnessRegistry.list_benchmarks(
            reference_version_id=args.reference,
            status=args.status,
            limit=args.limit
        )
        print("=" * 110)
        print(" MODEL ROBUSTNESS BENCHMARK REGISTRY")
        print("=" * 110)
        if not benchmarks:
            print("No robustness benchmarks found.")
        else:
            header = f"{'Benchmark ID':<14} | {'Ref':<8} | {'Model':<16} | {'Task':<12} | {'Metric':<8} | {'Base':<8} | {'Score':<8} | {'Worst Degradation':<20} | {'Status':<12}"
            print(header)
            print("-" * len(header))
            for b in benchmarks:
                worst_desc = f"{b['worst_case_scenario']} ({b['worst_case_degradation']:.1f}%)"
                m_name = (b['model_name'][:14] + "..") if len(b['model_name']) > 16 else b['model_name']
                print(f"{b['benchmark_id']:<14} | {b['reference_version_id']:<8} | {m_name:<16} | {b['task_type']:<12} | {b['primary_metric']:<8} | {b['baseline_metric']:<8.4f} | {b['robustness_score']:<8.1f} | {worst_desc:<20} | {b['overall_status']:<12}")
        print("=" * 110)

    elif args.command == "show-robustness":
        import json
        bench = RobustnessRegistry.get_benchmark(args.benchmark_id)
        if not bench:
            print(f"Error: Robustness benchmark '{args.benchmark_id}' not found in registry.")
            sys.exit(1)
        if args.json:
            print(json.dumps(bench, indent=2))
        else:
            print("=" * 90)
            print(f" ROBUSTNESS BENCHMARK DETAILS: {bench['benchmark_id']}")
            print("=" * 90)
            print(f"Reference Dataset   : {bench['reference_version_id']}")
            print(f"Model Architecture  : {bench['model_name']} ({bench['task_type']})")
            print(f"Target Column       : {bench['target_column']}")
            print(f"Primary Metric      : {bench['primary_metric']}")
            print(f"Baseline Metric     : {bench['baseline_metric']:.4f}")
            print(f"Robustness Score    : {bench['robustness_score']:.1f}/100 [{bench['overall_status']}]")
            print(f"Worst-Case Stress   : {bench['worst_case']['scenario']} ({bench['worst_case']['intensity']}) -> {bench['worst_case']['max_degradation_pct']:.1f}% drop")
            print(f"Created At          : {bench['created_at']}")
            print("\nScenario Profile:")
            for sc, score in bench.get("scenario_scores", {}).items():
                st = bench.get("scenario_statuses", {}).get(sc, "N/A")
                score_str = f"{score:.1f}/100" if score is not None else "NOT_APPLICABLE"
                print(f"  - {sc:<22}: {score_str:<16} [{st}]")
            print("\nRecommendations:")
            for r in bench.get("recommendations", []):
                print(f"  [{r['priority']}] {r['recommendation']}")
            print("=" * 90)

    elif args.command == "benchmark-models":
        ref_df = None
        if args.reference_file:
            ref_df = pd.read_csv(args.reference_file)

        cands = [m.strip() for m in args.models.split(",")] if args.models else None

        print("=" * 90)
        print(" RUNNING MODEL BENCHMARKING & SELECTION INTELLIGENCE")
        print("=" * 90)
        print(f"Reference Dataset   : {args.reference}")
        print(f"Task Type           : {args.task or 'Auto-Detect'}")
        print(f"Target Column       : {args.target or 'Auto-Detect'}")
        print(f"CV Folds            : {args.folds}")
        print(f"Random Seed         : {args.seed}")
        print(f"Run Robustness (P15): {args.robustness}")
        print(f"Unified XAI (P7)    : {not args.no_xai}")
        print("Executing cross-validation across candidate models...")

        bench = ModelBenchmarkService.run_benchmark(
            df_ref=ref_df,
            reference_version_id=args.reference,
            evaluation_version_id=args.evaluation,
            task_type=args.task,
            target_column=args.target,
            candidate_models=cands,
            cv_folds=args.folds,
            random_seed=args.seed,
            run_robustness=args.robustness,
            run_xai=not args.no_xai,
            persist=True
        )

        if args.output:
            import json
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(bench, f, indent=2)
            print(f"Benchmark saved to: {args.output}")

        primary_m = bench["primary_metric"]
        print("\n" + "=" * 90)
        print(f" MODEL BENCHMARK REPORT ({bench.get('benchmark_id', 'MB-XXXX')})")
        print("=" * 90)
        print(f"Dataset Version     : {bench['reference_version_id']}")
        print(f"Task Family         : {bench['task_type']}")
        print(f"Evaluated Target    : {bench['target_column']}")
        print(f"Cross-Validation    : {bench.get('cv_folds', 5)}-Fold Cross-Validation")
        print(f"Primary Metric      : {primary_m}")
        print(f"Recommended Model   : {bench.get('recommended_model', 'None')}")
        print(f"Benchmark Status    : {bench['benchmark_status']}")

        print("\nCandidate Model Performance & Stability:")
        header = f"{'Rank':<5} | {'Model':<24} | {'Family':<14} | {primary_m + ' Mean':<10} | {'CV Std':<8} | {'Stability':<18} | {'Robustness':<10} | {'Status':<14}"
        print(header)
        print("-" * len(header))
        for c in bench.get("candidate_models", []):
            m_name = c["model_name"]
            mean_str = f"{c.get('primary_metric_mean', 0.0):.4f}"
            std_str = f"{c.get('primary_metric_std', 0.0):.4f}"
            rob_str = f"{c['robustness_score']:.1f}/100" if c.get("robustness_score") is not None else "N/A"
            print(f"#{c.get('rank', 99):<4} | {m_name:<24} | {c.get('model_family', 'Unknown'):<14} | {mean_str:<10} | {std_str:<8} | {c.get('cv_stability_status', 'N/A'):<18} | {rob_str:<10} | {c.get('recommendation_status', 'N/A'):<14}")

        rec = bench.get("recommendation", {})
        print("\nRecommendation Rationale:")
        print(f"  {rec.get('rationale', 'N/A')}")
        print(f"  Contextual Caveat: {rec.get('contextual_disclaimer', 'N/A')}")

        pareto = bench.get("pareto_analysis", {})
        if pareto.get("has_pareto"):
            print("\nPareto-Efficient Candidates:")
            for p in pareto.get("pareto_efficient_models", []):
                print(f"  * {p} (Non-dominated in Performance vs Robustness)")
            if pareto.get("trade_offs"):
                print("\nModel Trade-Off Analysis:")
                for to in pareto.get("trade_offs", []):
                    print(f"  - {to['trade_off_summary']}")
        print("=" * 90)

    elif args.command == "list-model-benchmarks":
        benchmarks = ModelBenchmarkRegistry.list_benchmarks(
            reference_version_id=args.reference,
            task_type=args.task,
            status=args.status,
            limit=args.limit
        )
        print("=" * 110)
        print(" MODEL BENCHMARK REGISTRY")
        print("=" * 110)
        if not benchmarks:
            print("No model benchmarks found.")
        else:
            header = f"{'Benchmark ID':<14} | {'Ref':<8} | {'Task':<12} | {'Target':<16} | {'Metric':<8} | {'Candidates':<10} | {'Recommended Model':<24} | {'Status':<12}"
            print(header)
            print("-" * len(header))
            for b in benchmarks:
                rec = b.get("recommended_model") or "None"
                print(f"{b['benchmark_id']:<14} | {b['reference_version_id']:<8} | {b['task_type']:<12} | {str(b['target']):<16} | {b['primary_metric']:<8} | {b['candidate_count']:<10} | {rec:<24} | {b['benchmark_status']:<12}")
        print("=" * 110)

    elif args.command == "show-model-benchmark":
        import json
        bench = ModelBenchmarkRegistry.get_benchmark(args.benchmark_id)
        if not bench:
            print(f"Error: Model benchmark '{args.benchmark_id}' not found in registry.")
            sys.exit(1)
        if args.json:
            print(json.dumps(bench, indent=2))
        else:
            primary_m = bench["primary_metric"]
            print("=" * 95)
            print(f" MODEL BENCHMARK DETAILS: {bench.get('benchmark_id', args.benchmark_id)}")
            print("=" * 95)
            print(f"Reference Dataset   : {bench.get('reference_version_id')}")
            print(f"Task Family         : {bench.get('task_type')}")
            print(f"Evaluated Target    : {bench.get('target_column')}")
            print(f"Primary Metric      : {primary_m}")
            print(f"Recommended Model   : {bench.get('recommended_model')}")
            print(f"Benchmark Status    : {bench.get('benchmark_status')}")
            print(f"Created At          : {bench.get('created_at')}")

            print("\nCandidate Rankings & Scorecard:")
            for c in bench.get("candidate_models", []):
                rob = f"{c['robustness_score']:.1f}/100" if c.get("robustness_score") is not None else "N/A"
                print(f"  #{c.get('rank', 99)} {c['model_name']} ({c.get('model_family')})")
                print(f"     Mean {primary_m}: {c.get('primary_metric_mean', 0.0):.4f} | CV Std: {c.get('primary_metric_std', 0.0):.4f} | 95% CI: {c.get('primary_ci_95')}")
                print(f"     Stability: {c.get('cv_stability_status')} | Evidence: {c.get('evidence_quality')} | Robustness: {rob}")
                print(f"     Status: {c.get('recommendation_status')}")

            rec = bench.get("recommendation", {})
            print(f"\nRecommendation: {rec.get('headline')}")
            print(f"Rationale     : {rec.get('rationale')}")

            if bench.get("xai_importance"):
                print("\nTop Feature Contributions (Recommended Model):")
                for f in bench["xai_importance"][:5]:
                    print(f"  * {f['feature']:<20}: {f['importance']:.4f} ({f['percentage']}%)")

            print("\nScientific Caveats:")
            for cav in bench.get("caveats", [])[:3]:
                print(f"  - {cav}")
            print("=" * 95)

    elif args.command == "compare-models":
        models = ModelBenchmarkRegistry.get_models_for_benchmark(args.benchmark_id)
        if not models:
            print(f"Error: No models found for benchmark '{args.benchmark_id}'.")
            sys.exit(1)
        print("=" * 105)
        print(f" CANDIDATE MODEL COMPARISON: {args.benchmark_id}")
        print("=" * 105)
        header = f"{'Rank':<5} | {'Model':<24} | {'Family':<14} | {'Primary Mean':<12} | {'CV Std':<8} | {'Robustness':<10} | {'Evidence':<18} | {'Status':<12}"
        print(header)
        print("-" * len(header))
        for m in models:
            rob = f"{m['robustness_score']:.1f}" if m.get("robustness_score") is not None else "N/A"
            mean_val = m.get("primary_metric_mean") if m.get("primary_metric_mean") is not None else m.get("mean_metric", 0.0)
            std_val = m.get("primary_metric_std") if m.get("primary_metric_std") is not None else m.get("std_metric", 0.0)
            print(f"#{m.get('rank', 99):<4} | {m['model_name']:<24} | {m.get('model_family', 'N/A'):<14} | {mean_val:<12.4f} | {std_val:<8.4f} | {rob:<10} | {m.get('evidence_quality', 'N/A'):<18} | {m.get('recommendation_status', 'N/A'):<12}")
        print("=" * 105)

    elif args.command == "calibrate-model":
        print("=" * 80)
        print(" DATAINSIGHT AI — MODEL CALIBRATION & DECISION RELIABILITY ENGINE")
        print("=" * 80)
        print(f"Reference Version : {args.reference}")
        print(f"Candidate Model   : {args.model}")
        print(f"Task Family       : {args.task}")
        print(f"Target Column     : {args.target or '(default/auto)'}")
        print(f"CV Folds          : {args.folds}")
        print(f"Random Seed       : {args.seed}")
        print(f"Probability Bins  : {args.bins}")
        print(f"Method Comparison : {'Disabled' if args.no_method_comparison else 'Enabled (Platt Sigmoid / Isotonic)'}")
        print(f"Stress Robustness : {'Enabled' if args.robustness else 'Disabled'}")
        print("-" * 80)

        try:
            report = ModelCalibrationService.run_and_save_calibration(
                reference_version_id=args.reference,
                model_name=args.model,
                task_type=args.task,
                target_col=args.target,
                experiment_id=args.experiment,
                evaluation_version_id=args.evaluation,
                cv_folds=args.folds,
                random_seed=args.seed,
                n_bins=args.bins,
                run_method_comparison=not args.no_method_comparison,
                run_robustness_calibration=args.robustness
            )
        except Exception as e:
            print(f"Error during model calibration: {e}")
            sys.exit(1)

        rep_id = report.get("calibration_report_id", "CR-????")
        print("\n" + "=" * 80)
        print(f" MODEL CALIBRATION REPORT: {rep_id}")
        print("=" * 80)
        print(f"Model Name           : {report.get('model_name')}")
        print(f"Task Family          : {report.get('task_type')}")
        print(f"Target Column        : {report.get('target')}")
        print(f"Sample Size          : {report.get('sample_size')}")
        print(f"Calibration Status   : {report.get('calibration_status')}")

        brier = f"{report['brier_score']:.4f}" if report.get("brier_score") is not None else "N/A"
        ece = f"{report['ece']:.4f}" if report.get("ece") is not None else "N/A"
        mce = f"{report['mce']:.4f}" if report.get("mce") is not None else "N/A"
        ll = f"{report['log_loss']:.4f}" if report.get("log_loss") is not None else "N/A"

        print(f"\nCalibration Metrics:")
        print(f"  * Expected Calibration Error (ECE) : {ece}")
        print(f"  * Maximum Calibration Error (MCE)  : {mce}")
        print(f"  * Brier Score (lower is better)    : {brier}")
        print(f"  * Log Loss / Cross-Entropy         : {ll}")

        # Confidence Error Analysis
        conf_analysis = report.get("confidence_error_analysis", {})
        if conf_analysis:
            alert = "YES [!] Elevated Error" if conf_analysis.get("has_high_confidence_error") else "No (Normal)"
            print(f"\nConfidence vs Error Analysis:")
            print(f"  * High-Confidence Error Alert     : {alert}")
            print(f"  * High-Confidence Error Rate      : {conf_analysis.get('high_confidence_error_rate', 0.0) * 100:.1f}%")
            print(f"  * High-Confidence Sample Count    : {conf_analysis.get('high_confidence_sample_count', 0)}")
            print(f"  * Diagnostic: {conf_analysis.get('high_confidence_alert')}")

        # Threshold Curve
        t_curve = report.get("threshold_curve", {})
        if t_curve and t_curve.get("best_f1_threshold") is not None:
            print(f"\nDecision Threshold Optimization:")
            print(f"  * Observed F1-Maximizing Threshold : {t_curve.get('best_f1_threshold'):.2f}")
            print(f"  * Best Observed F1 Score           : {t_curve.get('best_observed_f1'):.4f}")
            print(f"  * Note: {t_curve.get('caveat')}")

        # Method Comparison summary
        method_comp = report.get("method_comparison", {})
        if method_comp and method_comp.get("applicable"):
            print("\nCalibration Method Comparison (Out-of-Fold):")
            for m in method_comp.get("methods_evaluated", []):
                ece_str = f"{m['ece']:.4f}" if m.get("ece") is not None else "N/A"
                print(f"  * {m['method'].upper():<10} -> ECE: {ece_str} | F1: {m.get('f1_score', 0.0):.4f} | Acc: {m.get('accuracy', 0.0):.4f} | Status: {m.get('calibration_status')}")

        print(f"\nEvidence-Based Interpretation:")
        print(f"  {report.get('interpretation')}")

        print("\nMandatory Scientific Caveats:")
        for cav in report.get("caveats", [])[:3]:
            print(f"  - {cav}")
        print("=" * 80)

        if args.output:
            import json
            with open(args.output, "w") as f:
                json.dump(report, f, indent=2)
            print(f"\nSaved calibration report JSON to: {args.output}")

    elif args.command == "list-calibration":
        reports = ModelCalibrationRegistry.list_reports(
            reference_version_id=args.reference,
            model_name=args.model,
            task_type=args.task,
            status=args.status,
            limit=args.limit
        )
        if not reports:
            print("No model calibration reports found in registry.")
            return

        print("=" * 115)
        print(" HISTORICAL MODEL CALIBRATION & DECISION RELIABILITY REPORTS")
        print("=" * 115)
        header = f"{'Report ID':<10} | {'Reference':<10} | {'Model Name':<24} | {'Task':<12} | {'ECE':<8} | {'Brier':<8} | {'Status':<24} | {'Created At':<19}"
        print(header)
        print("-" * len(header))
        for r in reports:
            ece_str = f"{r['ece']:.4f}" if r.get("ece") is not None else "N/A"
            brier_str = f"{r['brier_score']:.4f}" if r.get("brier_score") is not None else "N/A"
            dt_str = str(r.get("created_at", ""))[:19]
            print(f"{r['calibration_report_id']:<10} | {r.get('reference_version_id', 'N/A'):<10} | {r.get('model_name', 'N/A'):<24} | {r.get('task_type', 'N/A'):<12} | {ece_str:<8} | {brier_str:<8} | {r.get('calibration_status', 'N/A'):<24} | {dt_str:<19}")
        print("=" * 115)

    elif args.command == "show-calibration":
        report = ModelCalibrationRegistry.get_report(args.report_id)
        if not report:
            print(f"Error: Calibration report '{args.report_id}' not found.")
            sys.exit(1)

        if args.json:
            import json
            print(json.dumps(report, indent=2))
            return

        print("=" * 90)
        print(f" MODEL CALIBRATION REPORT DETAILS: {args.report_id}")
        print("=" * 90)
        print(f"Model Name           : {report.get('model_name')}")
        print(f"Reference Dataset    : {report.get('reference_version_id')}")
        print(f"Task Family          : {report.get('task_type')}")
        print(f"Target Column        : {report.get('target')}")
        print(f"Sample Size          : {report.get('sample_size')}")
        print(f"Calibration Status   : {report.get('calibration_status')}")

        ece = f"{report['ece']:.4f}" if report.get("ece") is not None else "N/A"
        mce = f"{report['mce']:.4f}" if report.get("mce") is not None else "N/A"
        brier = f"{report['brier_score']:.4f}" if report.get("brier_score") is not None else "N/A"
        ll = f"{report['log_loss']:.4f}" if report.get("log_loss") is not None else "N/A"

        print(f"\nMetrics: ECE={ece} | MCE={mce} | Brier={brier} | Log Loss={ll}")

        # Probability Bins table
        bins = report.get("bins", [])
        if bins:
            print("\nProbability Reliability Diagram Bins:")
            bin_hdr = f"{'Bin':<5} | {'Range':<12} | {'Samples':<8} | {'Mean Confidence':<16} | {'Observed Freq':<14} | {'Gap':<10}"
            print(bin_hdr)
            print("-" * len(bin_hdr))
            for b in bins:
                m_conf = f"{b['mean_confidence']:.4f}" if b.get("mean_confidence") is not None else "EMPTY"
                o_freq = f"{b['observed_frequency']:.4f}" if b.get("observed_frequency") is not None else "EMPTY"
                gap = f"{b['calibration_gap']:.4f}" if b.get("calibration_gap") is not None else "-"
                print(f"#{b.get('bin_index', 0):<4} | {b.get('bin_range', 'N/A'):<12} | {b.get('sample_count', 0):<8} | {m_conf:<16} | {o_freq:<14} | {gap:<10}")

        # Confidence vs error buckets
        buckets = report.get("confidence_error_analysis", {}).get("buckets", [])
        if buckets:
            print("\nConfidence vs Observed Error:")
            bkt_hdr = f"{'Bucket':<10} | {'Samples':<8} | {'Avg Confidence':<16} | {'Error Rate':<12} | {'Accuracy':<10} | {'Gap':<8}"
            print(bkt_hdr)
            print("-" * len(bkt_hdr))
            for bkt in buckets:
                a_conf = f"{bkt['average_confidence']:.4f}" if bkt.get("average_confidence") is not None else "EMPTY"
                e_rate = f"{bkt['error_rate'] * 100:.1f}%" if bkt.get("error_rate") is not None else "EMPTY"
                acc = f"{bkt['accuracy'] * 100:.1f}%" if bkt.get("accuracy") is not None else "EMPTY"
                c_gap = f"{bkt['calibration_gap']:.4f}" if bkt.get("calibration_gap") is not None else "-"
                print(f"{bkt.get('bucket', 'N/A'):<10} | {bkt.get('sample_count', 0):<8} | {a_conf:<16} | {e_rate:<12} | {acc:<10} | {c_gap:<8}")

        print(f"\nInterpretation: {report.get('interpretation')}")
        print("=" * 90)

    elif args.command == "compare-calibration":
        report = ModelCalibrationRegistry.get_report(args.report_id)
        if not report:
            print(f"Error: Calibration report '{args.report_id}' not found.")
            sys.exit(1)

        method_comp = report.get("method_comparison", {})
        if not method_comp or not method_comp.get("applicable"):
            print(f"No calibration method comparison available for report '{args.report_id}'.")
            return

        print("=" * 95)
        print(f" CALIBRATION METHOD COMPARISON: {args.report_id} ({report.get('model_name')})")
        print("=" * 95)
        tbl_hdr = f"{'Method':<14} | {'ECE (lower)':<12} | {'MCE':<8} | {'Brier':<8} | {'Accuracy':<10} | {'F1 Score':<10} | {'Status':<20}"
        print(tbl_hdr)
        print("-" * len(tbl_hdr))
        for m in method_comp.get("methods_evaluated", []):
            ece_val = f"{m['ece']:.4f}" if m.get("ece") is not None else "N/A"
            mce_val = f"{m['mce']:.4f}" if m.get("mce") is not None else "N/A"
            brier_val = f"{m['brier_score']:.4f}" if m.get("brier_score") is not None else "N/A"
            print(f"{m['method'].upper():<14} | {ece_val:<12} | {mce_val:<8} | {brier_val:<8} | {m.get('accuracy', 0.0):<10.4f} | {m.get('f1_score', 0.0):<10.4f} | {m.get('calibration_status', 'N/A'):<20}")

        print("\nTrade-Off Narratives:")
        for t in method_comp.get("trade_offs", []):
            print(f"  * {t.get('trade_off_narrative')}")
        print("=" * 95)

    elif args.command == "selective-prediction":
        print("=" * 80)
        print(" DATAINSIGHT AI — PREDICTION RISK & SELECTIVE PREDICTION ENGINE")
        print("=" * 80)
        try:
            report = SelectivePredictionService.run_and_save_selective_evaluation(
                reference_version_id=args.reference,
                model_name=args.model,
                task_type=args.task,
                target_col=args.target,
                benchmark_id=args.benchmark,
                calibration_report_id=args.calibration,
                evaluation_version_id=args.evaluation,
                cv_folds=args.folds,
                random_seed=args.seed,
                run_method_comparison=args.method_comparison,
                run_robustness=args.robustness
            )
        except Exception as e:
            print(f"Error during selective prediction evaluation: {e}")
            sys.exit(1)

        rep_id = report.get("report_id", "SR-????")
        print(f"\n SELECTIVE PREDICTION REPORT: {rep_id}")
        print(f"Model Name           : {report.get('model_name')}")
        print(f"Task Type            : {report.get('task_type')}")
        print(f"Reference Version    : {report.get('reference_version_id')}")
        print(f"Evaluation Mode      : {report.get('evaluation_mode')}")
        print(f"Sample Size (N)      : {report.get('sample_size')}")
        print(f"Status               : {report.get('status')}")

        if not report.get("success"):
            print(f"\nNotice: {report.get('message')}")
            print("=" * 80)
            return

        aurc = f"{report.get('aurc', 0.0):.4f}" if report.get("aurc") is not None else "N/A"
        norm_aurc = f"{report.get('normalized_aurc', 0.0):.4f}" if report.get("normalized_aurc") is not None else "N/A"
        full_risk = f"{report.get('full_coverage_risk', 0.0) * 100:.2f}%" if report.get("full_coverage_risk") is not None else "N/A"
        full_metrics = report.get("full_coverage_metrics", {})
        full_acc = f"{full_metrics.get('accuracy', 0.0) * 100:.2f}%" if full_metrics.get("accuracy") is not None else "N/A"

        print(f"\nPrimary Metrics:")
        print(f"  * Area Under Risk-Coverage (AURC)  : {aurc}")
        print(f"  * Normalized AURC                  : {norm_aurc}")
        print(f"  * Full Coverage Risk (100% cov)    : {full_risk}")
        print(f"  * Full Coverage Accuracy           : {full_acc}")

        checkpoints = report.get("key_checkpoints", {})
        if checkpoints:
            print(f"\nKey Coverage Checkpoints:")
            for k_name, ck in checkpoints.items():
                cov_pct = int(ck["target_coverage"] * 100)
                risk_pct = f"{ck['selective_risk'] * 100:.2f}%"
                red_pct = f"{ck['observed_risk_reduction'] * 100:+.1f}%"
                print(f"  * Risk @ {cov_pct:>3}% Coverage : {risk_pct:<8} (Risk Reduction: {red_pct})")

        ops = report.get("observed_operating_points", {})
        best_f1 = ops.get("best_f1_operating_point")
        if best_f1:
            print(f"\nObserved Benchmark Operating Point (Best F1):")
            print(f"  * Confidence Threshold             : >= {best_f1['confidence_threshold']:.2f}")
            print(f"  * Observed Coverage                : {best_f1['coverage'] * 100:.1f}% (Abstention: {best_f1['abstention_rate'] * 100:.1f}%)")
            print(f"  * Selective Risk                   : {best_f1['selective_risk'] * 100:.2f}%")
            if best_f1.get("f1") is not None:
                print(f"  * Observed F1                      : {best_f1['f1']:.4f}")

        joint = report.get("joint_performance_gain", {})
        if joint and joint.get("joint_interpretation"):
            print(f"\nJoint Trade-Off Summary:\n  {joint['joint_interpretation']}")

        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
            print(f"\nSaved selective prediction report JSON to: {args.output}")

        print("=" * 80)

    elif args.command == "list-selective":
        reports = SelectivePredictionRegistry.list_reports(
            reference_version_id=args.reference,
            model_name=args.model,
            task_type=args.task,
            status=args.status,
            limit=args.limit
        )
        if not reports:
            print("No selective prediction reports found in registry.")
            return

        print("=" * 95)
        print(" HISTORICAL SELECTIVE PREDICTION & ABSTENTION REPORTS")
        print("=" * 95)
        header = f"{'Report ID':<10} | {'Ref Version':<12} | {'Model Name':<24} | {'Task':<12} | {'AURC':<8} | {'Full Risk':<10} | {'Status':<16}"
        print(header)
        print("-" * len(header))
        for r in reports:
            aurc_str = f"{r['aurc']:.4f}" if r.get("aurc") is not None else "N/A"
            risk_str = f"{r['full_coverage_risk'] * 100:.1f}%" if r.get("full_coverage_risk") is not None else "N/A"
            print(f"{r['report_id']:<10} | {r.get('reference_version_id', 'N/A'):<12} | {r.get('model_name', 'N/A'):<24} | {r.get('task_type', 'N/A'):<12} | {aurc_str:<8} | {risk_str:<10} | {r.get('status', 'N/A'):<16}")
        print("=" * 95)

    elif args.command == "show-selective":
        report = SelectivePredictionRegistry.get_report(args.report_id)
        if not report:
            print(f"Error: Selective prediction report '{args.report_id}' not found.")
            sys.exit(1)

        if args.json:
            print(json.dumps(report, indent=2))
            return

        print("=" * 90)
        print(f" SELECTIVE PREDICTION REPORT: {args.report_id}")
        print("=" * 90)
        print(f"Model Name           : {report.get('model_name')}")
        print(f"Task Type            : {report.get('task_type')}")
        print(f"Reference Version    : {report.get('reference_version_id')}")
        print(f"Sample Size (N)      : {report.get('sample_size')}")
        print(f"AURC                 : {report.get('aurc')}")
        print(f"Normalized AURC      : {report.get('normalized_aurc')}")
        print(f"Status               : {report.get('status')}")

        print("\nRisk-Coverage Curve:")
        rc_hdr = f"{'Target Cov':<10} | {'Actual Cov':<10} | {'Abstention':<10} | {'Accepted N':<10} | {'Selective Risk':<14} | {'Accuracy':<10}"
        print(rc_hdr)
        print("-" * len(rc_hdr))
        for p in report.get("risk_coverage_curve", []):
            acc_str = f"{p['accuracy'] * 100:.1f}%" if p.get("accuracy") is not None else "-"
            print(f"{p['target_coverage']:<10.2f} | {p['coverage']:<10.4f} | {p['abstention_rate']:<10.4f} | {p['accepted_count']:<10} | {p['selective_risk']:<14.4f} | {acc_str:<10}")

        print("\nAbstention Threshold Sweep (Confidence >= tau):")
        th_hdr = f"{'Threshold':<10} | {'Coverage':<10} | {'Abstention':<10} | {'Accepted N':<10} | {'Selective Risk':<14} | {'Accuracy':<10} | {'Status':<16}"
        print(th_hdr)
        print("-" * len(th_hdr))
        for t in report.get("threshold_sweep", []):
            acc_str = f"{t['accuracy'] * 100:.1f}%" if t.get("accuracy") is not None else "-"
            risk_str = f"{t['selective_risk'] * 100:.1f}%" if t.get("selective_risk") is not None else "-"
            print(f"{t['confidence_threshold']:<10.2f} | {t['coverage']:<10.4f} | {t['abstention_rate']:<10.4f} | {t['accepted_count']:<10} | {risk_str:<14} | {acc_str:<10} | {t.get('support_status', 'N/A'):<16}")

        review_q = report.get("review_queue", [])
        if review_q:
            print(f"\nTop Human Review Queue Flags ({len(review_q)} items):")
            for item in review_q[:5]:
                print(f"  * [{item['observation_id']}] Conf: {item['confidence']:.2f} | Reason: {item['risk_reason']} -> {item['recommended_review_reason']}")

        print("=" * 90)

    elif args.command == "compare-selective":
        report = SelectivePredictionRegistry.get_report(args.report_id)
        if not report:
            print(f"Error: Selective report '{args.report_id}' not found.")
            sys.exit(1)

        print("=" * 95)
        print(f" SELECTIVE COMPARISON ANALYSIS: {args.report_id} ({report.get('model_name')})")
        print("=" * 95)
        m_comp = report.get("method_comparison")
        if m_comp and m_comp.get("methods_comparison"):
            print("\nCalibration Methods × Selective Comparison:")
            hdr = f"{'Method':<12} | {'ECE':<8} | {'Brier':<8} | {'Accuracy':<10} | {'F1':<10} | {'Calibration Status':<20}"
            print(hdr)
            print("-" * len(hdr))
            for m in m_comp["methods_comparison"]:
                print(f"{m['method'].upper():<12} | {m.get('ece', 0.0):<8.4f} | {m.get('brier_score', 0.0):<8.4f} | {m.get('accuracy', 0.0):<10.4f} | {m.get('f1_score', 0.0):<10.4f} | {m.get('calibration_status', 'N/A'):<20}")

        rob_comp = report.get("robustness_comparison")
        if rob_comp and not rob_comp.get("error"):
            print(f"\nRobustness Perturbation Impact ({rob_comp.get('scenario')} intensity {rob_comp.get('intensity')}):")
            print(f"  * Baseline AURC   : {rob_comp.get('baseline_aurc')}")
            print(f"  * Perturbed AURC  : {rob_comp.get('perturbed_aurc')} (Delta: {rob_comp.get('delta_aurc'):+.4f})")
            print(f"  * Interpretation  : {rob_comp.get('interpretation')}")

        drift_c = report.get("drift_context")
        if drift_c:
            print(f"\nAssociated Drift Context:")
            print(f"  * Drift Report ID : {drift_c.get('drift_report_id')}")
            print(f"  * Overall Drift   : {drift_c.get('overall_drift_score')}")
            print(f"  * Drift Level     : {drift_c.get('drift_level')}")

        print("=" * 95)

    elif args.command == "problem-intelligence":
        svc = ProblemIntelligenceService()
        spec = svc.analyze_problem(args.prompt)
        if args.json:
            print(spec.model_dump_json(indent=2))
            return

        print("=" * 80)
        print(f" PROBLEM INTELLIGENCE SPECIFICATION: {spec.problem_id}")
        print("=" * 80)
        print(f"Problem ID          : {spec.problem_id}")
        print(f"Domain              : {spec.domain}")
        if spec.subdomain:
            print(f"Subdomain           : {spec.subdomain}")
        print(f"Learning Paradigm   : {spec.ml_paradigm}")
        print(f"Task Type           : {spec.task_type}")
        print(f"Target Concept      : {spec.target_concept or 'None'}")
        print(f"Target Status       : {spec.target_status}")
        print(f"Data Modality       : {spec.data_modality}")
        print(f"Interpretation Status: {spec.interpretation_status}")
        print(f"Overall Confidence  : {spec.overall_confidence:.2f}")

        print(f"\nObjective:\n  {spec.objective}")
        print(f"\nProblem Statement:\n  {spec.problem_statement}")

        if spec.input_concepts:
            print(f"\nInput Concepts ({len(spec.input_concepts)}):")
            for inp in spec.input_concepts:
                print(f"  * {inp.name} ({inp.explicit_or_inferred})")

        if spec.unknowns:
            print(f"\nWhat is Unknown ({len(spec.unknowns)}):")
            for unk in spec.unknowns:
                print(f"  ? {unk}")

        if spec.ambiguities:
            print(f"\nAmbiguities Detected ({len(spec.ambiguities)}):")
            for amb in spec.ambiguities:
                print(f"  ! {amb}")

        if spec.clarification_questions:
            print(f"\nClarification Questions ({len(spec.clarification_questions)}):")
            for q in spec.clarification_questions:
                opts = f" [{', '.join(q.options)}]" if q.options else ""
                print(f"  [{q.priority}] {q.question}{opts}")

        print("=" * 80)

    elif args.command == "list-problems":
        svc = ProblemIntelligenceService()
        problems = svc.list_problems(limit=args.limit)
        print("=" * 95)
        print(f" REGISTERED PROBLEM SPECIFICATIONS ({len(problems)})")
        print("=" * 95)
        if not problems:
            print("No problem specifications found in registry.")
        else:
            hdr = f"{'Problem ID':<10} | {'Domain':<18} | {'Paradigm':<22} | {'Task Type':<25} | {'Status':<15}"
            print(hdr)
            print("-" * len(hdr))
            for p in problems:
                print(f"{p['problem_id']:<10} | {p['domain']:<18} | {p['ml_paradigm']:<22} | {p['task_type']:<25} | {p['interpretation_status']:<15}")
        print("=" * 95)

    elif args.command == "show-problem":
        pid = args.flag_problem_id or args.problem_id
        if not pid:
            print("Error: Problem ID must be provided.")
            sys.exit(1)
        svc = ProblemIntelligenceService()
        spec = svc.get_problem_by_id(pid)
        if not spec:
            print(f"Error: Problem specification '{pid}' not found.")
            sys.exit(1)

        if args.json:
            print(spec.model_dump_json(indent=2))
            return

        print("=" * 85)
        print(f" PROBLEM SPECIFICATION: {spec.problem_id}")
        print("=" * 85)
        print(f"Prompt              : \"{spec.original_user_prompt}\"")
        print(f"Domain              : {spec.domain} ({spec.subdomain or 'N/A'})")
        print(f"Learning Paradigm   : {spec.ml_paradigm}")
        print(f"Task Type           : {spec.task_type}")
        print(f"Target Concept      : {spec.target_concept or 'None'}")
        print(f"Target Type         : {spec.target_type}")
        print(f"Data Modality       : {spec.data_modality}")
        print(f"Label Requirements  : {spec.label_requirements}")
        print(f"Label Availability  : {spec.label_availability}")
        print(f"Interpretation Status: {spec.interpretation_status}")
        print(f"Overall Confidence  : {spec.overall_confidence:.2f}")

        print(f"\nObjective:\n  {spec.objective}")
        print(f"\nProblem Statement:\n  {spec.problem_statement}")

        if spec.input_concepts:
            print(f"\nInput Concepts:")
            for inp in spec.input_concepts:
                print(f"  * {inp.name:<25} [{inp.explicit_or_inferred}] Conf: {inp.confidence:.2f}")

        if spec.field_confidence:
            print("\nField Confidence & Evidence Breakdown:")
            hdr = f"{'Field':<18} | {'Value':<25} | {'Confidence':<10} | {'Evidence Level':<16}"
            print(hdr)
            print("-" * len(hdr))
            for f_name, fc in spec.field_confidence.items():
                val_str = str(fc.value)[:24]
                print(f"{f_name:<18} | {val_str:<25} | {fc.confidence * 100:.0f}%      | {fc.evidence_level:<16}")

        if spec.clarification_questions:
            print(f"\nClarification Questions:")
            for q in spec.clarification_questions:
                print(f"  * [{q.priority}] {q.question}")

        if spec.refinement_history:
            print(f"\nRefinement History ({len(spec.refinement_history)} steps):")
            for i, step in enumerate(spec.refinement_history, 1):
                print(f"  {i}. [{step.timestamp}] Updated: {step.updated_fields} | Status: {step.previous_status} -> {step.new_status}")
                print(f"     Input: \"{step.user_input}\"")

        print("=" * 85)

    elif args.command == "refine-problem":
        pid = args.flag_problem_id or args.problem_id
        if not pid:
            print("Error: Problem ID must be provided.")
            sys.exit(1)
        svc = ProblemIntelligenceService()
        updated = svc.refine_problem(problem_id=pid, refinement_text=args.refinement)
        if args.json:
            print(updated.model_dump_json(indent=2))
            return

        print("=" * 80)
        print(f" REFINED PROBLEM SPECIFICATION: {updated.problem_id}")
        print("=" * 80)
        print(f"New Status          : {updated.interpretation_status}")
        print(f"Paradigm            : {updated.ml_paradigm}")
        print(f"Task Type           : {updated.task_type}")
        print(f"Target Concept      : {updated.target_concept}")
        print(f"Prediction Horizon  : {updated.expected_prediction_horizon}")
        print(f"Refinement Steps    : {len(updated.refinement_history)}")
        print("=" * 80)

    # -------------------------------------------------------------------------
    # Phase 20 Command Handlers
    # -------------------------------------------------------------------------
    elif args.command == "generate-requirements":
        svc = DataRequirementService()
        drs = svc.generate_requirements(problem_id=args.problem_id)
        if args.json:
            print(drs.model_dump_json(indent=2))
            return

        print("=" * 85)
        print(f" DATASET REQUIREMENT SPECIFICATION: {drs.requirement_id}")
        print("=" * 85)
        print(f"Source Problem ID   : {drs.problem_id}")
        print(f"Readiness Status    : {drs.requirement_readiness}")
        print(f"Overall Confidence  : {drs.overall_confidence:.2f}")
        print(f"Primary Modality    : {drs.modality_requirements.primary_modality}")
        print(f"Task Type           : {drs.task_type} ({drs.ml_paradigm})")
        print(f"Target Required     : {drs.target_requirements.target_required} ({drs.target_requirements.target_name or 'N/A'})")
        print(f"Labels Required     : {drs.label_requirements.labels_required} (Availability: {drs.label_requirements.label_availability})")
        print(f"\nSummary:\n  {drs.requirement_summary}")
        print(f"\nAcquisition Objective:\n  {drs.data_acquisition_objective}")

        if drs.entities:
            print("\nRequired Entities:")
            for e in drs.entities:
                print(f"  * {e.entity_name:<18} [{e.entity_type}] Required: {e.required}")

        if drs.features:
            print("\nFeature Requirements:")
            for f in drs.features:
                print(f"  * {f.concept:<22} [{f.semantic_type}] {f.requiredness} - Role: {f.expected_role}")

        if drs.temporal_requirements.has_temporal_component:
            print(f"\nTemporal Requirements:")
            print(f"  * Horizon: {drs.temporal_requirements.prediction_horizon or 'N/A'}")
            print(f"  * Lookback: {drs.temporal_requirements.historical_window or 'N/A'}")
            print(f"  * Sampling Frequency: {drs.temporal_requirements.sampling_frequency or 'N/A'}")

        if drs.sample_size_guidance.sample_size_status != "UNSPECIFIED":
            print(f"\nSample Size Guidance:")
            print(f"  * Minimum: {drs.sample_size_guidance.minimum_samples or 'N/A'}")
            print(f"  * Preferred: {drs.sample_size_guidance.preferred_samples or 'N/A'}")
            print(f"  * Basis: {drs.sample_size_guidance.sample_size_basis}")
            print(f"  * Scientific Caveat: {drs.sample_size_guidance.scientific_caveat}")

        if drs.identified_unknowns:
            print(f"\nIdentified Unknowns ({len(drs.identified_unknowns)}):")
            for u in drs.identified_unknowns:
                print(f"  - {u}")

        if drs.conflicts:
            print(f"\nRequirement Conflicts ({len(drs.conflicts)}):")
            for c in drs.conflicts:
                print(f"  ! [{c.severity}] {c.explanation}")

        print("=" * 85)

    elif args.command == "list-requirements":
        svc = DataRequirementService()
        items = svc.list_requirements(limit=args.limit)
        if not items:
            print("No dataset requirement specifications found in registry.")
            return

        hdr = f"{'Req ID':<12} | {'Problem ID':<12} | {'Readiness':<22} | {'Confidence':<10} | {'Updated At':<20}"
        print("=" * len(hdr))
        print(" DATASET REQUIREMENT SPECIFICATIONS REGISTRY")
        print("=" * len(hdr))
        print(hdr)
        print("-" * len(hdr))
        for row in items:
            print(f"{row['requirement_id']:<12} | {row['problem_id']:<12} | {row['readiness']:<22} | {row['overall_confidence'] * 100:.0f}%      | {row['updated_at'][:19]:<20}")
        print("=" * len(hdr))

    elif args.command == "show-requirements":
        rid = args.flag_req_id or args.requirement_id
        if not rid:
            print("Error: Requirement ID must be provided.")
            sys.exit(1)
        svc = DataRequirementService()
        drs = svc.get_requirement(rid)
        if not drs:
            print(f"Error: Requirement specification '{rid}' not found.")
            sys.exit(1)
        if args.json:
            print(drs.model_dump_json(indent=2))
            return

        print("=" * 85)
        print(f" DATASET REQUIREMENT SPECIFICATION: {drs.requirement_id}")
        print("=" * 85)
        print(f"Source Problem ID   : {drs.problem_id}")
        print(f"Readiness Status    : {drs.requirement_readiness}")
        print(f"Overall Confidence  : {drs.overall_confidence:.2f}")
        print(f"Primary Modality    : {drs.modality_requirements.primary_modality}")
        print(f"Task Family         : {drs.task_family} ({drs.task_type})")
        print(f"Summary             : {drs.requirement_summary}")
        print("=" * 85)

    elif args.command == "refine-requirements":
        rid = args.flag_req_id or args.requirement_id
        if not rid:
            print("Error: Requirement ID must be provided.")
            sys.exit(1)
        svc = DataRequirementService()
        updated = svc.refine_requirements(rid, args.refinement)
        if args.json:
            print(updated.model_dump_json(indent=2))
            return

        print("=" * 80)
        print(f" REFINED REQUIREMENT SPECIFICATION: {updated.requirement_id}")
        print("=" * 80)
        print(f"New Readiness Status: {updated.requirement_readiness}")
        print(f"Horizon             : {updated.temporal_requirements.prediction_horizon}")
        print(f"Label Availability  : {updated.label_requirements.label_availability}")
        print(f"Refinement Steps    : {len(updated.refinement_history)}")
        print("=" * 80)

    # -------------------------------------------------------------------------
    # Phase 21 Handlers
    # -------------------------------------------------------------------------

    elif args.command == "discover-datasets":
        rid = args.flag_req_id or args.requirement_id
        if not rid:
            print("Error: Requirement ID must be provided (e.g. DRS-0001).")
            sys.exit(1)
        from src.services.dataset_discovery_service import DatasetDiscoveryService
        svc = DatasetDiscoveryService()
        prov_list = [p.strip() for p in args.providers.split(",") if p.strip()] if args.providers else None
        session = svc.discover(
            requirement_id=rid,
            providers=prov_list,
            max_results_per_provider=args.max_results,
            max_queries_per_provider=args.max_queries,
            use_cache=not args.no_cache
        )
        if args.json:
            print(session.model_dump_json(indent=2))
            return

        print("=" * 90)
        print(f" DATASET DISCOVERY SESSION: {session.discovery_id}")
        print("=" * 90)
        print(f"Source Requirement ID  : {session.requirement_id}")
        print(f"Discovery Status       : {session.status}")
        print(f"Message                : {session.message}")
        print(f"Providers Queried      : {', '.join(session.providers_requested)}")
        print(f"Providers Succeeded    : {', '.join(session.providers_succeeded) if session.providers_succeeded else 'None'}")
        print(f"Queries Executed       : {session.query_count}")
        print(f"Total Candidates Found : {session.candidate_count}")
        print(f"Unique Candidates      : {session.unique_candidate_count} (Duplicates grouped: {session.duplicate_count})")
        print("=" * 90)
        if session.candidates:
            print(f"\n{'Candidate ID':<16} | {'Provider':<12} | {'Dataset Name':<30} | {'Format':<8} | {'Rows':<8} | {'License':<14}")
            print("-" * 90)
            for c in session.candidates[:15]:
                name_trunc = (c.name[:28] + "..") if len(c.name) > 30 else c.name
                rows_str = str(c.row_count) if c.row_count is not None else "-"
                lic_str = (c.license[:12] + "..") if c.license and len(c.license) > 14 else (c.license or "-")
                fmt_str = c.format or "-"
                print(f"{c.candidate_id:<16} | {c.provider:<12} | {name_trunc:<30} | {fmt_str:<8} | {rows_str:<8} | {lic_str:<14}")
            if len(session.candidates) > 15:
                print(f"... and {len(session.candidates) - 15} more candidates. Use 'show-discovery {session.discovery_id}' for full list.")
        print("=" * 90)

    elif args.command == "list-discoveries":
        from src.services.dataset_discovery_service import DatasetDiscoveryService
        svc = DatasetDiscoveryService()
        sessions = svc.list_discoveries(limit=args.limit)
        if args.json:
            import json
            print(json.dumps(sessions, indent=2))
            return

        hdr = f"{'Discovery ID':<12} | {'Requirement ID':<14} | {'Status':<16} | {'Candidates':<10} | {'Created At':<20}"
        print("=" * len(hdr))
        print(" DATASET DISCOVERY SESSIONS REGISTRY")
        print("=" * len(hdr))
        print(hdr)
        print("-" * len(hdr))
        for s in sessions:
            print(f"{s['discovery_id']:<12} | {s['requirement_id']:<14} | {s['status']:<16} | {s['unique_candidate_count']:<10} | {s['created_at'][:19]:<20}")
        print("=" * len(hdr))

    elif args.command == "show-discovery":
        did = args.flag_disc_id or args.discovery_id
        if not did:
            print("Error: Discovery ID must be provided.")
            sys.exit(1)
        from src.services.dataset_discovery_service import DatasetDiscoveryService
        svc = DatasetDiscoveryService()
        session = svc.get_discovery(did)
        if not session:
            print(f"Error: Discovery session '{did}' not found.")
            sys.exit(1)
        if args.json:
            print(session.model_dump_json(indent=2))
            return

        print("=" * 90)
        print(f" DISCOVERY SESSION DETAILS: {session.discovery_id}")
        print("=" * 90)
        print(f"Requirement ID    : {session.requirement_id}")
        print(f"Status            : {session.status}")
        print(f"Started At        : {session.started_at}")
        print(f"Completed At      : {session.completed_at}")
        print(f"Candidates Found  : {session.unique_candidate_count} unique ({session.candidate_count} raw)")
        print(f"Providers Status  : {session.provider_statuses}")
        print("=" * 90)
        print("\nCandidates:")
        for c in session.candidates:
            print(f"  [{c.provider}] {c.candidate_id}: {c.name} (License: {c.license or 'Unknown'})")
            print(f"    URL: {c.canonical_url}")
            if c.description:
                print(f"    Description: {c.description[:100]}...")
            print(f"    Matched terms: {c.matched_query_terms}")
        print("=" * 90)

    elif args.command == "list-candidates":
        did = args.flag_disc_id or args.discovery_id
        if not did:
            print("Error: Discovery ID must be provided.")
            sys.exit(1)
        from src.services.dataset_discovery_service import DatasetDiscoveryService
        svc = DatasetDiscoveryService()
        candidates = svc.get_candidates(did)
        if args.json:
            import json
            print(json.dumps([c.model_dump() for c in candidates], indent=2))
            return

        print("=" * 90)
        print(f" CANDIDATES FOR DISCOVERY: {did} ({len(candidates)} found)")
        print("=" * 90)
        for c in candidates:
            print(f"  - {c.candidate_id:<16} | {c.provider:<10} | {c.name:<30} | {c.canonical_url}")
        print("=" * 90)

    elif args.command == "show-candidate":
        cid = args.flag_cand_id or args.candidate_id
        if not cid:
            print("Error: Candidate ID must be provided.")
            sys.exit(1)
        from src.services.dataset_discovery_service import DatasetDiscoveryService
        svc = DatasetDiscoveryService()
        candidate = svc.get_candidate(cid)
        if not candidate:
            print(f"Error: Candidate '{cid}' not found.")
            sys.exit(1)
        if args.json:
            print(candidate.model_dump_json(indent=2))
            return

        print("=" * 85)
        print(f" CANDIDATE DATASET: {candidate.candidate_id}")
        print("=" * 85)
        print(f"Canonical ID        : {candidate.canonical_dataset_id}")
        print(f"Provider            : {candidate.provider}")
        print(f"Name / Title        : {candidate.title or candidate.name}")
        print(f"Owner / Author      : {candidate.owner or 'Unknown'}")
        print(f"Canonical URL       : {candidate.canonical_url}")
        print(f"License             : {candidate.license or 'Unknown'}")
        print(f"Access Type         : {candidate.access_type} (Gated: {candidate.gated})")
        print(f"Format & Files      : {candidate.format or 'Unknown'} ({', '.join(candidate.file_types)})")
        print(f"Dimensions          : Rows={candidate.row_count or 'Unknown'} | Cols={candidate.column_count or 'Unknown'} | Size={candidate.size_bytes or 'Unknown'} bytes")
        print(f"Task Tags           : {', '.join(candidate.task_tags)}")
        print(f"Modality Tags       : {', '.join(candidate.modality_tags)}")
        print(f"Metadata Ratio      : {candidate.metadata_completeness * 100:.1f}% (Descriptive completeness)")
        print(f"Source Query ID     : {candidate.source_query_id}")
        print(f"Retrieved At        : {candidate.retrieved_at}")
        if candidate.possible_duplicate_group:
            print(f"Duplicate Group     : {candidate.possible_duplicate_group} ({candidate.duplicate_status})")
        if candidate.description:
            print(f"\nDescription:\n{candidate.description}")
        print("=" * 85)

    elif args.command == "list-providers":
        from src.services.dataset_discovery_service import DatasetDiscoveryService
        svc = DatasetDiscoveryService()
        providers = svc.list_providers()
        if args.json:
            import json
            print(json.dumps([p.model_dump() for p in providers], indent=2))
            return

        print("=" * 80)
        print(" REGISTERED DATASET SOURCE PROVIDERS")
        print("=" * 80)
        for p in providers:
            print(f"Provider ID   : {p.provider_id} ({p.provider_name})")
            print(f"Type          : {p.provider_type}")
            print(f"Auth Required : {p.authentication_required}")
            print(f"Modalities    : {', '.join(p.supported_modalities)}")
            print(f"Rate Policy   : {p.rate_limit_policy}")
            print("-" * 80)

    elif args.command == "provider-health":
        from src.services.dataset_discovery_service import DatasetDiscoveryService
        svc = DatasetDiscoveryService()
        pid = args.flag_prov_id or args.provider_id
        if pid:
            health = svc.check_provider_health(pid)
            if args.json:
                print(health.model_dump_json(indent=2))
                return
            print(f"Provider: {health.provider_id:<14} | Status: {health.status:<12} | Latency: {health.latency_ms}ms | Auth: {health.authenticated}")
        else:
            registry = svc.registry
            health_list = registry.check_all_health()
            if args.json:
                import json
                print(json.dumps([h.model_dump() for h in health_list], indent=2))
                return
            print("=" * 75)
            print(" DATASET SOURCE PROVIDERS HEALTH STATUS")
            print("=" * 75)
            for h in health_list:
                print(f"Provider: {h.provider_id:<14} | Status: {h.status:<12} | Latency: {h.latency_ms}ms | Auth: {h.authenticated}")
            print("=" * 75)

    # =========================================================================
    # PHASE 22: DATASET VERIFICATION & EVIDENCE HANDLERS
    # =========================================================================

    elif args.command == "verify-dataset":
        cid = args.flag_cand_id or args.candidate_id
        if not cid:
            print("Error: Candidate ID must be provided.")
            sys.exit(1)
        scope = [s.strip() for s in args.scope.split(",")] if args.scope else None
        from src.services.dataset_verification_service import DatasetVerificationService
        svc = DatasetVerificationService(offline_mode=args.offline)
        try:
            record = svc.verify_candidate(
                candidate_id=cid,
                verification_scope=scope,
                allow_bounded_network=not args.offline
            )
        except KeyError as ke:
            print(f"Error: {str(ke)}")
            sys.exit(1)

        if args.json:
            print(record.model_dump_json(indent=2))
            return

        print("=" * 90)
        print(f" DATASET VERIFICATION RECORD: {record.verification_id} (Version {record.version_index})")
        print("=" * 90)
        print(f"Candidate ID       : {record.candidate_id}")
        print(f"Provider           : {record.provider} ({record.provider_dataset_id})")
        print(f"Overall Status     : {record.verification_status.value}")
        print(f"Verified At        : {record.verified_at}")
        print(f"Evidence Items     : {len(record.evidence_items)}")
        print(f"Conflicts Detected : {len(record.conflicts)}")
        print("=" * 90)
        print(f"\nVerification Summary:\n{record.verification_summary}")

        if record.accessibility:
            print(f"\nAccessibility : {record.accessibility.access_state.value} (HTTP {record.accessibility.http_status or 'N/A'}, Auth Required: {record.accessibility.authentication_required})")
        if record.license_info:
            print(f"License       : {record.license_info.normalized_license} (Status: {record.license_info.license_status.value}, Source: {record.license_info.license_source})")
        if record.modality_info:
            print(f"Modality      : Observed={record.modality_info.observed_modality.value} (Declared={record.modality_info.declared_modality})")
        if record.temporal_info:
            print(f"Temporal Data : Has Temporal={record.temporal_info.has_temporal_component} (Columns: {record.temporal_info.timestamp_columns})")
        if record.target_info:
            print(f"Target Info   : Target Status={record.target_info.target_status.value} (Confirmed: {record.target_info.confirmed_target_column or 'None'})")
        if record.schema_info:
            print(f"Schema Info   : Status={record.schema_info.schema_status.value}, Columns Count={len(record.schema_info.columns)}")

        if record.conflicts:
            print("\n" + "!" * 90)
            print(f" CONFLICTING EVIDENCE DETECTED ({len(record.conflicts)} conflicts):")
            for cf in record.conflicts:
                print(f"  - [{cf.claim_type.value}:{cf.field}] {cf.source_a} ({cf.value_a}) vs {cf.source_b} ({cf.value_b}) -> {cf.resolution_status.value}")
            print("!" * 90)

        print("=" * 90)

    elif args.command == "list-verifications":
        from src.services.dataset_verification_service import DatasetVerificationService
        svc = DatasetVerificationService()
        records = svc.list_verifications(limit=args.limit, candidate_id=args.candidate_id)
        if args.json:
            import json
            print(json.dumps(records, indent=2))
            return

        print("=" * 90)
        print(" DATASET VERIFICATION AUDIT TRAIL")
        print("=" * 90)
        hdr = f"{'VERIFICATION ID':<16} | {'CANDIDATE ID':<16} | {'PROVIDER':<12} | {'STATUS':<20} | {'VER':<4} | {'VERIFIED AT':<20}"
        print(hdr)
        print("-" * len(hdr))
        for r in records:
            print(f"{r['verification_id']:<16} | {r['candidate_id']:<16} | {r['provider']:<12} | {r['verification_status']:<20} | v{r['version_index']:<3} | {r['verified_at'][:19]:<20}")
        print("=" * len(hdr))

    elif args.command == "show-verification":
        vid = args.flag_ver_id or args.verification_id
        if not vid:
            print("Error: Verification ID must be provided.")
            sys.exit(1)
        from src.services.dataset_verification_service import DatasetVerificationService
        svc = DatasetVerificationService()
        rec = svc.get_verification(vid)
        if not rec:
            print(f"Error: Verification record '{vid}' not found.")
            sys.exit(1)
        if args.json:
            print(rec.model_dump_json(indent=2))
            return

        print("=" * 90)
        print(f" VERIFICATION AUDIT RECORD: {rec.verification_id} (Version {rec.version_index})")
        print("=" * 90)
        print(f"Candidate ID       : {rec.candidate_id}")
        print(f"Canonical ID       : {rec.canonical_dataset_id}")
        print(f"Provider           : {rec.provider} ({rec.provider_dataset_id})")
        print(f"Status             : {rec.verification_status.value}")
        print(f"Verified At        : {rec.verified_at}")
        print(f"Verification Methods: {', '.join([m.value for m in rec.verification_methods])}")
        print("=" * 90)
        print(f"\nSummary:\n{rec.verification_summary}")
        if rec.identity:
            print(f"\nIdentity Match     : {rec.identity.identity_status.value} (Canonical URL: {rec.identity.canonical_url})")
        if rec.accessibility:
            print(f"Accessibility      : {rec.accessibility.access_state.value} (HTTP {rec.accessibility.http_status or 'N/A'})")
        if rec.license_info:
            print(f"License Status     : {rec.license_info.license_status.value} (Normalized: {rec.license_info.normalized_license})")
        if rec.format_size:
            print(f"Format & Size      : Declared={rec.format_size.declared_format}, Observed={rec.format_size.observed_format}, Size={rec.format_size.observed_size_bytes or rec.format_size.declared_size_bytes or 'UNKNOWN'}")
        if rec.schema_info:
            print(f"Schema Status      : {rec.schema_info.schema_status.value} ({len(rec.schema_info.columns)} columns verified)")
        if rec.target_info:
            print(f"Target Role Status : {rec.target_info.target_status.value} (Confirmed: {rec.target_info.confirmed_target_column or 'None'})")
        if rec.modality_info:
            print(f"Modality Status    : {rec.modality_info.modality_status.value} (Observed: {rec.modality_info.observed_modality.value})")
        if rec.temporal_info:
            print(f"Temporal Status    : {rec.temporal_info.temporal_status.value} (Has Temporal: {rec.temporal_info.has_temporal_component})")
        if rec.documentation:
            print(f"Documentation      : {rec.documentation.doc_status.value} (Available: {rec.documentation.documentation_available})")
        print("=" * 90)

    elif args.command == "show-evidence":
        vid = args.flag_ver_id or args.verification_id
        if not vid:
            print("Error: Verification ID must be provided.")
            sys.exit(1)
        from src.services.dataset_verification_service import DatasetVerificationService
        svc = DatasetVerificationService()
        items = svc.get_evidence(vid)
        if args.json:
            import json
            print(json.dumps([item.model_dump() for item in items], indent=2))
            return

        print("=" * 95)
        print(f" AUDITABLE EVIDENCE TRAIL FOR VERIFICATION: {vid} ({len(items)} items)")
        print("=" * 95)
        for idx, it in enumerate(items, 1):
            print(f"{idx:02d}. [{it.claim_type.value}:{it.claim_key}] -> Observed: '{it.observed_value}'")
            print(f"    Normalized : {it.normalized_value or 'N/A'}")
            print(f"    Strength   : {it.evidence_strength.value} | Method: {it.evidence_method.value} | Source: {it.source_provider}")
            print(f"    URL/Ref    : {it.source_url or 'N/A'}")
            print(f"    Supports   : {it.supports_claim} | Retrieved: {it.retrieved_at}")
            if it.notes:
                print(f"    Notes      : {it.notes}")
            print("-" * 95)

    elif args.command == "show-verification-conflicts":
        vid = args.flag_ver_id or args.verification_id
        if not vid:
            print("Error: Verification ID must be provided.")
            sys.exit(1)
        from src.services.dataset_verification_service import DatasetVerificationService
        svc = DatasetVerificationService()
        conflicts = svc.get_conflicts(vid)
        if args.json:
            import json
            print(json.dumps([c.model_dump() for c in conflicts], indent=2))
            return

        print("=" * 90)
        print(f" VERIFICATION CONTRADICTIONS / CONFLICTS: {vid} ({len(conflicts)} detected)")
        print("=" * 90)
        if not conflicts:
            print("No cross-source contradictions detected. Evidence is consistent.")
        else:
            for c in conflicts:
                print(f"Conflict ID : {c.conflict_id}")
                print(f"Claim Type  : {c.claim_type.value} (Field: {c.field})")
                print(f"Severity    : {c.severity.value}")
                print(f"Source A    : {c.source_a} -> Value: {c.value_a}")
                print(f"Source B    : {c.source_b} -> Value: {c.value_b}")
                print(f"Resolution  : {c.resolution_status.value} (Rule: {c.resolution_rule or 'None'})")
                if c.notes:
                    print(f"Notes       : {c.notes}")
                print("-" * 90)
        print("=" * 90)

    elif args.command == "refresh-verification":
        vid = args.flag_ver_id or args.verification_id
        if not vid:
            print("Error: Verification ID must be provided.")
            sys.exit(1)
        from src.services.dataset_verification_service import DatasetVerificationService
        svc = DatasetVerificationService()
        try:
            new_rec = svc.refresh_verification(vid)
            if args.json:
                print(new_rec.model_dump_json(indent=2))
                return
            print("=" * 80)
            print(" VERIFICATION RECORD REFRESHED")
            print("=" * 80)
            print(f"Previous Record ID : {vid}")
            print(f"New Record ID      : {new_rec.verification_id} (Version {new_rec.version_index})")
            print(f"Candidate ID       : {new_rec.candidate_id}")
            print(f"Status             : {new_rec.verification_status.value}")
            print(f"Verified At        : {new_rec.verified_at}")
            print(f"Summary            : {new_rec.verification_summary}")
            print("=" * 80)
        except KeyError as ke:
            print(f"Error: {str(ke)}")
            sys.exit(1)

    elif args.command == "verify-provider":
        from src.services.dataset_verification_service import DatasetVerificationService
        svc = DatasetVerificationService()
        provs = svc.list_providers()
        if args.json:
            import json
            print(json.dumps([p.model_dump() for p in provs], indent=2))
            return

        print("=" * 85)
        print(" PROVIDER VERIFICATION CAPABILITIES DECLARATION")
        print("=" * 85)
        for p in provs:
            print(f"Provider: {p.provider:<14} | Live Verification: {p.live_verification_supported}")
            print(f"  Capabilities : {p.capabilities}")
            print(f"  Notes        : {p.notes}")
            print("-" * 85)

    elif args.command == "match-dataset":
        from src.services.dataset_matching_service import DatasetMatchingService
        svc = DatasetMatchingService()
        try:
            record = svc.match_candidate(
                problem_id=args.problem_id.strip(),
                requirement_id=args.requirement_id.strip(),
                candidate_id=args.candidate_id.strip(),
                verification_id=args.verification_id.strip(),
            )
            if args.json:
                print(record.model_dump_json(indent=2))
                return
            print("=" * 90)
            print(" PROBLEM–DATASET MATCH EVALUATION RECORD")
            print("=" * 90)
            print(f"Match ID          : {record.match_id}")
            print(f"Problem ID        : {record.problem_id}")
            print(f"Requirement ID    : {record.requirement_id}")
            print(f"Candidate ID      : {record.candidate_id}")
            print(f"Verification ID   : {record.verification_id}")
            print(f"Match Status      : {record.match_status.value}")
            print(f"Generated At      : {record.generated_at}")
            print("-" * 90)
            print("REQUIREMENTS COVERAGE SUMMARY:")
            print(f"  Total Requirements : {record.coverage_summary.total_requirements}")
            print(f"  Satisfied          : {record.coverage_summary.satisfied_count}")
            print(f"  Partially Satisfied: {record.coverage_summary.partially_satisfied_count}")
            print(f"  Not Satisfied      : {record.coverage_summary.not_satisfied_count}")
            print(f"  Unknown            : {record.coverage_summary.unknown_count}")
            print(f"  Conflicting        : {record.coverage_summary.conflicting_count}")
            print(f"  Blocking Failures  : {record.coverage_summary.blocking_failure_count}")
            print(f"  Requirement Cov %  : {record.coverage_summary.requirement_coverage_pct:.1f}%")
            print(f"  Evidence Cov %     : {record.coverage_summary.evidence_coverage_pct:.1f}%")
            print("-" * 90)
            if record.blocking_issues:
                print("BLOCKING ISSUES:")
                for b in record.blocking_issues:
                    print(f"  [!] {b}")
                print("-" * 90)
            if record.missing_information:
                print("MISSING INFORMATION (UNKNOWN):")
                for m in record.missing_information:
                    print(f"  [?] {m}")
                print("-" * 90)
            print("EXPLANATION:")
            for k, v in record.explanation.items():
                if isinstance(v, list) and v:
                    print(f"  {k.upper()}:")
                    for item in v:
                        print(f"    - {item}")
                elif isinstance(v, str):
                    print(f"  {k.upper()}: {v}")
            print("=" * 90)
        except Exception as e:
            print(f"Error evaluating dataset match: {str(e)}")
            sys.exit(1)

    elif args.command == "match-datasets":
        from src.services.dataset_matching_service import DatasetMatchingService
        svc = DatasetMatchingService()
        cids = [c.strip() for c in args.candidate_ids.split(",") if c.strip()]
        try:
            records = svc.batch_match(
                problem_id=args.problem_id.strip(),
                requirement_id=args.requirement_id.strip(),
                candidate_ids=cids,
            )
            if args.json:
                import json
                print(json.dumps([r.model_dump() for r in records], indent=2))
                return
            print("=" * 95)
            print(f" BATCH PROBLEM–DATASET MATCH EVALUATION ({len(records)} candidates evaluated independently)")
            print(" (Notice: Candidates are evaluated independently against requirements; no ranking or winner is asserted)")
            print("=" * 95)
            for r in records:
                print(f"Candidate: {r.candidate_id:<16} | Status: {r.match_status.value:<20} | Match ID: {r.match_id}")
                print(f"  Satisfied: {r.coverage_summary.satisfied_count} | Partial: {r.coverage_summary.partially_satisfied_count} | Not Satisfied: {r.coverage_summary.not_satisfied_count} | Unknown: {r.coverage_summary.unknown_count}")
                if r.blocking_issues:
                    print(f"  Blocking Issues: {', '.join(r.blocking_issues[:2])}")
                print("-" * 95)
            print("=" * 95)
        except Exception as e:
            print(f"Error in batch dataset matching: {str(e)}")
            sys.exit(1)

    elif args.command == "list-matches":
        from src.services.dataset_matching_service import DatasetMatchingService
        svc = DatasetMatchingService()
        if args.problem_id:
            matches = svc.get_matches_by_problem(args.problem_id.strip())
        elif args.candidate_id:
            matches = svc.get_matches_by_candidate(args.candidate_id.strip())
        else:
            matches = svc.list_matches(limit=args.limit)

        if args.json:
            import json
            print(json.dumps([m.model_dump() for m in matches], indent=2))
            return
        print("=" * 105)
        print(" DATASET MATCH EVALUATION RECORDS")
        print("=" * 105)
        if not matches:
            print("No match records found.")
        else:
            print(f"{'Match ID':<16} {'Problem ID':<14} {'Candidate ID':<16} {'Status':<22} {'Generated At':<22}")
            print("-" * 105)
            for m in matches:
                print(f"{m.match_id:<16} {m.problem_id:<14} {m.candidate_id:<16} {m.match_status.value:<22} {m.generated_at[:19]:<22}")
        print("=" * 105)

    elif args.command == "show-match":
        mid = args.flag_match_id or args.match_id
        if not mid:
            print("Error: Match ID must be provided.")
            sys.exit(1)
        from src.services.dataset_matching_service import DatasetMatchingService
        svc = DatasetMatchingService()
        rec = svc.get_match(mid)
        if not rec:
            print(f"Error: Match record '{mid}' not found.")
            sys.exit(1)
        if args.json:
            print(rec.model_dump_json(indent=2))
            return
        print("=" * 90)
        print(f" MATCH RECORD DETAILS: {rec.match_id} (Version {rec.version_index})")
        print("=" * 90)
        print(f"Problem ID      : {rec.problem_id}")
        print(f"Requirement ID  : {rec.requirement_id}")
        print(f"Candidate ID    : {rec.candidate_id}")
        print(f"Verification ID : {rec.verification_id}")
        print(f"Match Status    : {rec.match_status.value}")
        print(f"Generated At    : {rec.generated_at}")
        print("-" * 90)
        print("COVERAGE SUMMARY:")
        print(f"  Requirements : Total {rec.coverage_summary.total_requirements} | Satisfied {rec.coverage_summary.satisfied_count} | Partial {rec.coverage_summary.partially_satisfied_count} | Failed {rec.coverage_summary.not_satisfied_count} | Unknown {rec.coverage_summary.unknown_count}")
        print(f"  Coverage %   : Requirement {rec.coverage_summary.requirement_coverage_pct:.1f}% | Evidence {rec.coverage_summary.evidence_coverage_pct:.1f}%")
        print("-" * 90)
        if rec.blocking_issues:
            print("BLOCKING ISSUES:")
            for b in rec.blocking_issues:
                print(f"  [X] {b}")
            print("-" * 90)
        if rec.missing_information:
            print("MISSING INFORMATION:")
            for m in rec.missing_information:
                print(f"  [?] {m}")
            print("-" * 90)
        print("EXPLANATION BREAKDOWN:")
        for k, v in rec.explanation.items():
            if isinstance(v, list) and v:
                print(f"  {k}:")
                for item in v:
                    print(f"    - {item}")
            elif isinstance(v, str):
                print(f"  {k}: {v}")
        print("=" * 90)

    elif args.command == "show-match-requirements":
        mid = args.flag_match_id or args.match_id
        if not mid:
            print("Error: Match ID must be provided.")
            sys.exit(1)
        from src.services.dataset_matching_service import DatasetMatchingService
        svc = DatasetMatchingService()
        rec = svc.get_match(mid)
        if not rec:
            print(f"Error: Match record '{mid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps([r.model_dump() for r in rec.requirement_evaluations], indent=2))
            return
        print("=" * 110)
        print(f" REQUIREMENT EVALUATION MATRIX: {rec.match_id}")
        print("=" * 110)
        print(f"{'Requirement Key':<26} {'Category':<14} {'Status':<20} {'Blocking':<10} {'Evidence IDs':<18}")
        print("-" * 110)
        for r in rec.requirement_evaluations:
            eids = ",".join(r.evidence_ids) if r.evidence_ids else "—"
            print(f"{r.requirement_key:<26} {r.requirement_category.value:<14} {r.evaluation_status.value:<20} {str(r.is_blocking):<10} {eids:<18}")
            print(f"  Rationale: {r.rationale}")
            if r.unknown_reason:
                print(f"  Unknown Reason: {r.unknown_reason}")
            print("-" * 110)
        print("=" * 110)

    elif args.command == "show-match-evidence":
        mid = args.flag_match_id or args.match_id
        if not mid:
            print("Error: Match ID must be provided.")
            sys.exit(1)
        from src.services.dataset_matching_service import DatasetMatchingService
        svc = DatasetMatchingService()
        rec = svc.get_match(mid)
        if not rec:
            print(f"Error: Match record '{mid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(rec.evidence_summary, indent=2))
            return
        print("=" * 90)
        print(f" SUPPORTING EVIDENCE CITED IN MATCH: {rec.match_id} ({len(rec.evidence_summary)} items)")
        print("=" * 90)
        for ev in rec.evidence_summary:
            print(f"Evidence ID : {ev.get('evidence_id', 'UNKNOWN')}")
            print(f"Claim Type  : {ev.get('claim_type', 'UNKNOWN')}")
            print(f"Method      : {ev.get('evidence_method', 'UNKNOWN')} (Strength: {ev.get('evidence_strength', 'UNKNOWN')})")
            print(f"Summary     : {ev.get('summary', 'N/A')}")
            print("-" * 90)
        print("=" * 90)

    elif args.command == "show-match-conflicts":
        mid = args.flag_match_id or args.match_id
        if not mid:
            print("Error: Match ID must be provided.")
            sys.exit(1)
        from src.services.dataset_matching_service import DatasetMatchingService
        svc = DatasetMatchingService()
        rec = svc.get_match(mid)
        if not rec:
            print(f"Error: Match record '{mid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(rec.conflict_summary, indent=2))
            return
        print("=" * 90)
        print(f" CONFLICTS AFFECTING MATCH: {rec.match_id} ({len(rec.conflict_summary)} recorded)")
        print("=" * 90)
        if not rec.conflict_summary:
            print("No evidence conflicts affected this match determination.")
        else:
            for c in rec.conflict_summary:
                print(f"Conflict ID : {c.get('conflict_id', 'UNKNOWN')}")
                print(f"Field       : {c.get('field', 'UNKNOWN')}")
                print(f"Severity    : {c.get('severity', 'UNKNOWN')}")
                print(f"Resolution  : {c.get('resolution_status', 'UNKNOWN')}")
                print(f"Notes       : {c.get('notes', 'N/A')}")
                print("-" * 90)
        print("=" * 90)

    elif args.command == "refresh-match":
        mid = args.flag_match_id or args.match_id
        if not mid:
            print("Error: Match ID must be provided.")
            sys.exit(1)
        from src.services.dataset_matching_service import DatasetMatchingService
        svc = DatasetMatchingService()
        try:
            new_rec = svc.refresh_match(mid)
            if args.json:
                print(new_rec.model_dump_json(indent=2))
                return
            print("=" * 80)
            print(" MATCH RECORD REFRESHED")
            print("=" * 80)
            print(f"Previous Record ID : {mid}")
            print(f"New Record ID      : {new_rec.match_id} (Version {new_rec.version_index})")
            print(f"Status             : {new_rec.match_status.value}")
            print(f"Generated At       : {new_rec.generated_at}")
            print(f"Requirements Cov   : {new_rec.coverage_summary.requirement_coverage_pct:.1f}%")
            print("=" * 80)
        except Exception as e:
            print(f"Error refreshing match: {str(e)}")
            sys.exit(1)

    # =========================================================================
    # PHASE 24: DATASET BUNDLE COMMAND HANDLERS
    # =========================================================================

    elif args.command == "evaluate-dataset-bundle":
        cids = [c.strip() for c in args.candidate_ids.split(",") if c.strip()]
        if len(cids) < 2:
            print("Error: Must provide at least 2 comma-separated candidate IDs.")
            sys.exit(1)
        from src.services.dataset_bundle_service import DatasetBundleService
        svc = DatasetBundleService()
        try:
            bundle = svc.evaluate_bundle(
                problem_id=args.problem_id.strip(),
                requirement_id=args.requirement_id.strip(),
                candidate_ids=cids
            )
            if args.json:
                print(bundle.model_dump_json(indent=2))
                return
            print("=" * 80)
            print(" DATASET BUNDLE COMPATIBILITY EVALUATION")
            print("=" * 80)
            print(f"Bundle ID          : {bundle.bundle_id} (Version {bundle.version_index})")
            print(f"Problem ID         : {bundle.problem_id}")
            print(f"Requirement ID     : {bundle.requirement_id}")
            print(f"Bundle Status      : {bundle.bundle_status}")
            print(f"Member Count       : {len(bundle.members)}")
            print(f"Relationships      : {len(bundle.relationships)} pairwise edges evaluated")
            print(f"Coverage           : {bundle.coverage_summary.coverage_percentage:.1f}%")
            print(f"Governance         : {bundle.governance_compatibility}")
            print("=" * 80)
            print("EXPLANATION & BREAKDOWN:")
            print(bundle.explanation)
            print("=" * 80)
        except Exception as e:
            print(f"Error evaluating dataset bundle: {str(e)}")
            sys.exit(1)

    elif args.command == "list-dataset-bundles":
        from src.services.dataset_bundle_service import DatasetBundleService
        svc = DatasetBundleService()
        bundles = svc.list_bundles(limit=args.limit, problem_id=args.problem_id)
        if args.json:
            import json
            print(json.dumps([b.model_dump() for b in bundles], indent=2))
            return
        print("=" * 90)
        print(f" DATASET BUNDLE REGISTRY ({len(bundles)} records)")
        print("=" * 90)
        if not bundles:
            print("No dataset bundle records registered in database.")
        else:
            for b in bundles:
                members_str = ", ".join(m.candidate_id for m in b.members)
                print(f"Bundle ID    : {b.bundle_id} (v{b.version_index})")
                print(f"Problem ID   : {b.problem_id}")
                print(f"Members      : {members_str}")
                print(f"Status       : {b.bundle_status}")
                print(f"Generated At : {b.generated_at}")
                print("-" * 90)
        print("=" * 90)

    elif args.command == "show-dataset-bundle":
        bid = args.flag_bnd_id or args.bundle_id
        if not bid:
            print("Error: Bundle ID must be provided.")
            sys.exit(1)
        from src.services.dataset_bundle_service import DatasetBundleService
        svc = DatasetBundleService()
        b = svc.get_bundle(bid)
        if not b:
            print(f"Error: Dataset bundle '{bid}' not found in registry.")
            sys.exit(1)
        if args.json:
            print(b.model_dump_json(indent=2))
            return
        print("=" * 80)
        print(f" DATASET BUNDLE: {b.bundle_id}")
        print("=" * 80)
        print(f"Problem ID     : {b.problem_id}")
        print(f"Requirement ID : {b.requirement_id}")
        print(f"Status         : {b.bundle_status}")
        print(f"Members        : {len(b.members)} datasets")
        for m in b.members:
            print(f"  - [{m.role}] {m.dataset_name} ({m.candidate_id})")
        print(f"Governance     : {b.governance_compatibility}")
        print(f"Schema Comp    : {b.schema_compatibility}")
        print(f"Generated At   : {b.generated_at}")
        print("=" * 80)
        print("EXPLANATION:")
        print(b.explanation)
        print("=" * 80)

    elif args.command == "show-bundle-members":
        bid = args.flag_bnd_id or args.bundle_id
        if not bid:
            print("Error: Bundle ID must be provided.")
            sys.exit(1)
        from src.services.dataset_bundle_service import DatasetBundleService
        svc = DatasetBundleService()
        b = svc.get_bundle(bid)
        if not b:
            print(f"Error: Dataset bundle '{bid}' not found in registry.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps([m.model_dump() for m in b.members], indent=2))
            return
        print("=" * 80)
        print(f" BUNDLE MEMBERS: {b.bundle_id} ({len(b.members)} members)")
        print("=" * 80)
        for m in b.members:
            print(f"Member ID   : {m.member_id}")
            print(f"Candidate   : {m.dataset_name} ({m.candidate_id})")
            print(f"Role        : {m.role}")
            print(f"Provider    : {m.provider}")
            print(f"URL         : {m.canonical_url}")
            print("-" * 80)
        print("=" * 80)

    elif args.command == "show-bundle-relationships":
        bid = args.flag_bnd_id or args.bundle_id
        if not bid:
            print("Error: Bundle ID must be provided.")
            sys.exit(1)
        from src.services.dataset_bundle_service import DatasetBundleService
        svc = DatasetBundleService()
        b = svc.get_bundle(bid)
        if not b:
            print(f"Error: Dataset bundle '{bid}' not found in registry.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps([r.model_dump() for r in b.relationships], indent=2))
            return
        print("=" * 90)
        print(f" PAIRWISE RELATIONSHIP GRAPH: {b.bundle_id} ({len(b.relationships)} edges)")
        print("=" * 90)
        for rel in b.relationships:
            print(f"Relationship ID : {rel.relationship_id}")
            print(f"Edge            : {rel.source_candidate_id} ↔ {rel.target_candidate_id}")
            print(f"Types           : {', '.join(rel.relationship_types)}")
            print(f"Entity Align    : {rel.entity_alignment}")
            print(f"Temporal Align  : {rel.temporal_alignment}")
            print(f"Spatial Align   : {rel.spatial_alignment}")
            if rel.join_keys:
                print("Join Keys       :")
                for jk in rel.join_keys:
                    print(f"  * {jk.source_column} ↔ {jk.target_column} [{jk.match_type}] ({jk.cardinality})")
            if rel.risks:
                print(f"Risks           : {', '.join(rel.risks)}")
            print("-" * 90)
        print("=" * 90)

    elif args.command == "show-bundle-conflicts":
        bid = args.flag_bnd_id or args.bundle_id
        if not bid:
            print("Error: Bundle ID must be provided.")
            sys.exit(1)
        from src.services.dataset_bundle_service import DatasetBundleService
        svc = DatasetBundleService()
        b = svc.get_bundle(bid)
        if not b:
            print(f"Error: Dataset bundle '{bid}' not found in registry.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(b.duplication_conflicts, indent=2))
            return
        print("=" * 90)
        print(f" BUNDLE CONFLICTS: {b.bundle_id} ({len(b.duplication_conflicts)} conflicts)")
        print("=" * 90)
        if not b.duplication_conflicts:
            print("No schema, duplication, or governance conflicts detected for this bundle.")
        else:
            for cf in b.duplication_conflicts:
                print(f"Conflict Type : {cf.get('conflict_type', 'GENERAL_CONFLICT')}")
                print(f"Details       : {cf.get('details', str(cf))}")
                print("-" * 90)
        print("=" * 90)

    elif args.command == "show-bundle-plan":
        bid = args.flag_bnd_id or args.bundle_id
        if not bid:
            print("Error: Bundle ID must be provided.")
            sys.exit(1)
        from src.services.dataset_bundle_service import DatasetBundleService
        svc = DatasetBundleService()
        b = svc.get_bundle(bid)
        if not b:
            print(f"Error: Dataset bundle '{bid}' not found in registry.")
            sys.exit(1)
        if args.json:
            print(b.compatibility_plan.model_dump_json(indent=2))
            return
        print("=" * 80)
        print(f" BUNDLE COMPATIBILITY PLAN: {b.bundle_id} (NON-EXECUTING)")
        print("=" * 80)
        plan = b.compatibility_plan
        print(f"Required Operations      : {', '.join(plan.required_operations) if plan.required_operations else 'None'}")
        print("\nJoin Operations:")
        for j in plan.join_operations or ["None"]:
            print(f"  - {j}")
        print("\nNormalization Requirements:")
        for n in plan.normalization_requirements or ["None"]:
            print(f"  - {n}")
        print("\nAlignment Requirements:")
        for a in plan.alignment_requirements or ["None"]:
            print(f"  - {a}")
        print("\nRisk Flags:")
        for r in plan.risk_flags or ["None"]:
            print(f"  - {r}")
        print("\nUnresolved Questions:")
        for u in plan.unresolved_questions or ["None"]:
            print(f"  - {u}")
        print("=" * 80)

    elif args.command == "refresh-dataset-bundle":
        bid = args.flag_bnd_id or args.bundle_id
        if not bid:
            print("Error: Bundle ID must be provided.")
            sys.exit(1)
        from src.services.dataset_bundle_service import DatasetBundleService
        svc = DatasetBundleService()
        try:
            new_b = svc.refresh_bundle(bid)
            if args.json:
                print(new_b.model_dump_json(indent=2))
                return
            print("=" * 80)
            print(" DATASET BUNDLE REFRESHED")
            print("=" * 80)
            print(f"Previous Bundle ID : {bid}")
            print(f"New Bundle ID      : {new_b.bundle_id} (Version {new_b.version_index})")
            print(f"Status             : {new_b.bundle_status}")
            print(f"Generated At       : {new_b.generated_at}")
            print("=" * 80)
        except Exception as e:
            print(f"Error refreshing dataset bundle: {str(e)}")
            sys.exit(1)

    # =========================================================================
    # PHASE 25: ALGORITHM CAPABILITY REGISTRY COMMAND HANDLERS
    # =========================================================================

    elif args.command == "list-algorithms":
        from src.services.algorithm_registry_service import AlgorithmRegistryService
        svc = AlgorithmRegistryService()
        algs = svc.list_algorithms(
            family=args.family,
            paradigm=args.paradigm,
            task=args.task,
            modality=args.modality,
            status=args.status,
            limit=args.limit
        )
        if args.json:
            import json
            print(json.dumps([a.model_dump() for a in algs], indent=2))
            return
        print("=" * 95)
        print(f" ALGORITHM CAPABILITY REGISTRY ({len(algs)} algorithms)")
        print("=" * 95)
        print(f"{'Algorithm ID':<38} | {'Canonical Name':<28} | {'Families':<15} | {'Status':<8}")
        print("-" * 95)
        for a in algs:
            fam_str = ", ".join([f.value if hasattr(f, "value") else str(f) for f in a.families])[:15]
            status_str = a.registry_status.value if hasattr(a.registry_status, "value") else str(a.registry_status)
            print(f"{a.algorithm_id:<38} | {a.canonical_name:<28} | {fam_str:<15} | {status_str:<8}")
        print("=" * 95)

    elif args.command == "show-algorithm":
        aid = args.flag_alg_id or args.algorithm_id
        if not aid:
            print("Error: Algorithm ID must be provided.")
            sys.exit(1)
        from src.services.algorithm_registry_service import AlgorithmRegistryService
        svc = AlgorithmRegistryService()
        rec = svc.get_algorithm(aid)
        if not rec:
            print(f"Error: Algorithm '{aid}' not found in registry.")
            sys.exit(1)
        if args.json:
            print(rec.model_dump_json(indent=2))
            return
        print("=" * 90)
        print(f" ALGORITHM CAPABILITY SPECIFICATION: {rec.algorithm_id}")
        print("=" * 90)
        print(f"Canonical Name     : {rec.canonical_name}")
        print(f"Display Name       : {rec.display_name}")
        print(f"Aliases            : {', '.join(rec.aliases) if rec.aliases else 'None'}")
        print(f"Families           : {', '.join([f.value if hasattr(f, 'value') else str(f) for f in rec.families])}")
        print(f"Paradigms          : {', '.join([p.value if hasattr(p, 'value') else str(p) for p in rec.paradigms])}")
        print(f"Supported Tasks    : {', '.join([t.value if hasattr(t, 'value') else str(t) for t in rec.supported_tasks])}")
        print(f"Native Modalities  : {', '.join([m.value if hasattr(m, 'value') else str(m) for m in rec.modality_capabilities.native_modalities])}")
        print(f"Missing Values     : {rec.preprocessing.missing_value_behavior.value if hasattr(rec.preprocessing.missing_value_behavior, 'value') else rec.preprocessing.missing_value_behavior}")
        print(f"Scaling Required   : {rec.preprocessing.scaling_requirement.value if hasattr(rec.preprocessing.scaling_requirement, 'value') else rec.preprocessing.scaling_requirement}")
        print(f"Probabilities      : {rec.output_characteristics.probability_support.value if hasattr(rec.output_characteristics.probability_support, 'value') else rec.output_characteristics.probability_support} (Calibrated Native: {rec.output_characteristics.calibrated_probability_native})")
        print(f"Interpretable      : {rec.interpretability.inherently_interpretable}")
        print(f"Registry Status    : {rec.registry_status.value if hasattr(rec.registry_status, 'value') else rec.registry_status}")
        print("=" * 90)

    elif args.command == "show-algorithm-capabilities":
        aid = args.flag_alg_id or args.algorithm_id
        if not aid:
            print("Error: Algorithm ID must be provided.")
            sys.exit(1)
        from src.services.algorithm_registry_service import AlgorithmRegistryService
        svc = AlgorithmRegistryService()
        caps = svc.get_algorithm_capabilities(aid)
        if not caps:
            print(f"Error: Algorithm '{aid}' not found in registry.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(caps, indent=2))
            return
        print("=" * 90)
        print(f" CAPABILITY DIMENSIONS: {aid}")
        print("=" * 90)
        import json
        print(json.dumps(caps, indent=2))
        print("=" * 90)

    elif args.command == "show-algorithm-requirements":
        aid = args.flag_alg_id or args.algorithm_id
        if not aid:
            print("Error: Algorithm ID must be provided.")
            sys.exit(1)
        from src.services.algorithm_registry_service import AlgorithmRegistryService
        svc = AlgorithmRegistryService()
        reqs = svc.get_algorithm_requirements(aid)
        if not reqs:
            print(f"Error: Algorithm '{aid}' not found in registry.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(reqs, indent=2))
            return
        print("=" * 90)
        print(f" ALGORITHM REQUIREMENTS: {aid}")
        print("=" * 90)
        import json
        print(json.dumps(reqs, indent=2))
        print("=" * 90)

    elif args.command == "show-algorithm-limitations":
        aid = args.flag_alg_id or args.algorithm_id
        if not aid:
            print("Error: Algorithm ID must be provided.")
            sys.exit(1)
        from src.services.algorithm_registry_service import AlgorithmRegistryService
        svc = AlgorithmRegistryService()
        lims = svc.get_algorithm_limitations(aid)
        if not lims:
            print(f"Error: Algorithm '{aid}' not found in registry.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(lims, indent=2))
            return
        print("=" * 90)
        print(f" ALGORITHM LIMITATIONS: {aid}")
        print("=" * 90)
        import json
        print(json.dumps(lims, indent=2))
        print("=" * 90)

    elif args.command == "show-algorithm-implementations":
        aid = args.flag_alg_id or args.algorithm_id
        if not aid:
            print("Error: Algorithm ID must be provided.")
            sys.exit(1)
        from src.services.algorithm_registry_service import AlgorithmRegistryService
        svc = AlgorithmRegistryService()
        impls = svc.get_algorithm_implementations(aid)
        if not impls:
            print(f"Error: Algorithm '{aid}' not found in registry.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(impls, indent=2))
            return
        print("=" * 90)
        print(f" LIBRARY IMPLEMENTATIONS: {aid}")
        print("=" * 90)
        import json
        print(json.dumps(impls, indent=2))
        print("=" * 90)

    elif args.command == "show-algorithm-evidence":
        aid = args.flag_alg_id or args.algorithm_id
        if not aid:
            print("Error: Algorithm ID must be provided.")
            sys.exit(1)
        from src.services.algorithm_registry_service import AlgorithmRegistryService
        svc = AlgorithmRegistryService()
        evi = svc.get_algorithm_evidence(aid)
        if not evi:
            print(f"Error: Algorithm '{aid}' not found in registry.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(evi, indent=2))
            return
        print("=" * 90)
        print(f" ALGORITHM EVIDENCE CITATIONS: {aid}")
        print("=" * 90)
        import json
        print(json.dumps(evi, indent=2))
        print("=" * 90)

    elif args.command == "show-algorithm-provenance":
        aid = args.flag_alg_id or args.algorithm_id
        if not aid:
            print("Error: Algorithm ID must be provided.")
            sys.exit(1)
        from src.services.algorithm_registry_service import AlgorithmRegistryService
        svc = AlgorithmRegistryService()
        prov = svc.get_algorithm_provenance(aid)
        if not prov:
            print(f"Error: Algorithm '{aid}' not found in registry.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(prov, indent=2))
            return
        print("=" * 90)
        print(f" ALGORITHM PROVENANCE & CONFLICTS: {aid}")
        print("=" * 90)
        import json
        print(json.dumps(prov, indent=2))
        print("=" * 90)

    elif args.command == "list-algorithm-families":
        from src.services.algorithm_registry_service import AlgorithmRegistryService
        svc = AlgorithmRegistryService()
        fams = svc.list_families()
        if args.json:
            import json
            print(json.dumps(fams, indent=2))
            return
        print("=" * 60)
        print(f" ALGORITHM FAMILIES TAXONOMY ({len(fams)} families)")
        print("=" * 60)
        for f in fams:
            print(f"  - {f}")
        print("=" * 60)

    elif args.command == "list-algorithm-tasks":
        from src.services.algorithm_registry_service import AlgorithmRegistryService
        svc = AlgorithmRegistryService()
        tasks = svc.list_tasks()
        if args.json:
            import json
            print(json.dumps(tasks, indent=2))
            return
        print("=" * 60)
        print(f" SUPPORTED ML TASK CAPABILITY TYPES ({len(tasks)} tasks)")
        print("=" * 60)
        for t in tasks:
            print(f"  - {t}")
        print("=" * 60)

    elif args.command == "list-algorithm-snapshots":
        from src.services.algorithm_registry_service import AlgorithmRegistryService
        svc = AlgorithmRegistryService()
        snaps = svc.list_snapshots()
        if args.json:
            import json
            print(json.dumps([s.model_dump() for s in snaps], indent=2))
            return
        print("=" * 80)
        print(f" ALGORITHM REGISTRY SNAPSHOTS ({len(snaps)} snapshots)")
        print("=" * 80)
        for s in snaps:
            print(f"Snapshot ID : {s.snapshot_id}")
            print(f"Version     : {s.registry_version}")
            print(f"Algorithms  : {s.algorithm_count}")
            print(f"Created At  : {s.created_at}")
            print("-" * 80)
        print("=" * 80)

    elif args.command == "refresh-algorithm-registry":
        from src.services.algorithm_registry_service import AlgorithmRegistryService
        svc = AlgorithmRegistryService()
        snap = svc.refresh_registry()
        if args.json:
            print(snap.model_dump_json(indent=2))
            return
        print("=" * 80)
        print(" ALGORITHM REGISTRY REFRESHED & SNAPSHOTTED")
        print("=" * 80)
        print(f"Snapshot ID      : {snap.snapshot_id}")
        print(f"Registry Version : {snap.registry_version}")
        print(f"Algorithm Count  : {snap.algorithm_count}")
        print(f"Created At       : {snap.created_at}")
        print("=" * 80)

    # =========================================================================
    # PHASE 26: PROBLEM–DATASET–ALGORITHM INTELLIGENCE CLI HANDLERS
    # =========================================================================

    elif args.command == "pda-list":
        from src.services.problem_dataset_algorithm_service import ProblemDatasetAlgorithmService
        svc = ProblemDatasetAlgorithmService()
        analyses = svc.list_analyses(
            problem_id=args.problem_id,
            dataset_id=args.dataset_id,
            algorithm_id=args.algorithm_id,
            status=args.status,
            limit=args.limit
        )
        if args.json:
            import json
            print(json.dumps([a.model_dump() for a in analyses], indent=2))
            return
        print("=" * 105)
        print(f" PROBLEM–DATASET–ALGORITHM COMPATIBILITY ANALYSES ({len(analyses)} records)")
        print("=" * 105)
        print(f"{'Analysis ID':<16} | {'Problem ID':<16} | {'Dataset ID':<16} | {'Algorithm ID':<30} | {'Status':<16}")
        print("-" * 105)
        for a in analyses:
            stat_str = a.overall_status.value if hasattr(a.overall_status, "value") else str(a.overall_status)
            print(f"{a.analysis_id:<16} | {a.problem_id:<16} | {a.dataset_id:<16} | {a.algorithm_id:<30} | {stat_str:<16}")
        print("=" * 105)

    elif args.command == "pda-show":
        aid = args.flag_pda_id or args.analysis_id
        if not aid:
            print("Error: Analysis ID must be provided.")
            sys.exit(1)
        from src.services.problem_dataset_algorithm_service import ProblemDatasetAlgorithmService
        svc = ProblemDatasetAlgorithmService()
        rec = svc.get_analysis(aid)
        if not rec:
            print(f"Error: Compatibility analysis '{aid}' not found.")
            sys.exit(1)
        if args.json:
            print(rec.model_dump_json(indent=2))
            return
        print("=" * 95)
        print(f" PROBLEM–DATASET–ALGORITHM COMPATIBILITY ANALYSIS: {rec.analysis_id}")
        print("=" * 95)
        print(f"Problem ID          : {rec.problem_id}")
        print(f"Requirement ID      : {rec.requirement_id}")
        print(f"Dataset ID          : {rec.dataset_id}")
        print(f"Verification ID     : {rec.verification_id}")
        print(f"Match ID            : {rec.match_id}")
        print(f"Bundle ID           : {rec.bundle_id or 'None (Single Dataset)'}")
        print(f"Algorithm ID        : {rec.algorithm_id}")
        print(f"Implementation ID   : {rec.implementation_id or 'Canonical Abstract'}")
        print(f"Registry Snapshot   : {rec.algorithm_registry_snapshot_id}")
        print(f"Overall Status      : {rec.overall_status.value if hasattr(rec.overall_status, 'value') else rec.overall_status}")
        print(f"Evidence State      : {rec.evidence_state}")
        print(f"Evaluations Count   : {len(rec.requirement_evaluations)}")
        print(f"Conflicts Count     : {len(rec.conflicts)}")
        print(f"Unresolved Questions: {len(rec.unresolved_questions)}")
        print(f"Prerequisites       : {len(rec.conditions_and_prerequisites)}")
        print("-" * 95)
        print(f"Summary Explanation : {rec.explanation_summary}")
        print("=" * 95)

    elif args.command == "pda-analyze":
        from src.services.problem_dataset_algorithm_service import ProblemDatasetAlgorithmService
        from src.ml.problem_dataset_algorithm.pda_schemas import ProblemDatasetAlgorithmAnalysisInput
        pda_input = ProblemDatasetAlgorithmAnalysisInput(
            problem_specification_id=args.problem_id,
            dataset_requirement_specification_id=args.requirement_id,
            dataset_candidate_id=args.candidate_id,
            dataset_verification_id=args.verification_id,
            dataset_match_id=args.match_id,
            algorithm_id=args.algorithm_id,
            algorithm_registry_snapshot_id=args.snapshot_id,
            dataset_bundle_id=args.bundle_id,
            implementation_id=args.implementation_id,
        )
        svc = ProblemDatasetAlgorithmService()
        rec = svc.analyze(pda_input)
        if args.json:
            print(rec.model_dump_json(indent=2))
            return
        print("=" * 95)
        print(f" COMPATIBILITY ANALYSIS COMPLETED: {rec.analysis_id}")
        print("=" * 95)
        print(f"Overall Status      : {rec.overall_status.value if hasattr(rec.overall_status, 'value') else rec.overall_status}")
        print(f"Evidence State      : {rec.evidence_state}")
        print(f"Summary Explanation : {rec.explanation_summary}")
        print("=" * 95)

    elif args.command == "pda-requirements":
        aid = args.flag_pda_id or args.analysis_id
        if not aid:
            print("Error: Analysis ID must be provided.")
            sys.exit(1)
        from src.services.problem_dataset_algorithm_service import ProblemDatasetAlgorithmService
        svc = ProblemDatasetAlgorithmService()
        reqs = svc.get_requirements(aid)
        if reqs is None:
            print(f"Error: Analysis '{aid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(reqs, indent=2))
            return
        print("=" * 105)
        print(f" REQUIREMENT EVALUATIONS: {aid}")
        print("=" * 105)
        for r in reqs:
            print(f"[{r['requirement_type']}] -> Status: {r['compatibility_state']} (Blocking: {r['blocking']})")
            print(f"  Problem: {r['problem_value']} | Dataset: {r['dataset_value']} | Algorithm: {r['algorithm_value']}")
            print(f"  Explanation: {r['explanation']}")
            if r.get('prerequisites'):
                print(f"  Prerequisites: {', '.join(r['prerequisites'])}")
            print("-" * 105)
        print("=" * 105)

    elif args.command == "pda-features":
        aid = args.flag_pda_id or args.analysis_id
        if not aid:
            print("Error: Analysis ID must be provided.")
            sys.exit(1)
        from src.services.problem_dataset_algorithm_service import ProblemDatasetAlgorithmService
        svc = ProblemDatasetAlgorithmService()
        feats = svc.get_features(aid)
        if feats is None:
            print(f"Error: Analysis '{aid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(feats, indent=2))
            return
        print("=" * 100)
        print(f" FEATURE EVALUATIONS & IDENTIFIER GUARDS: {aid}")
        print("=" * 100)
        for f in feats:
            print(f"Feature: {f['feature_name']} (Type: {f['dataset_feature_type']}) -> Status: {f['compatibility_state']} | Match: {f['feature_match_type']}")
            if f.get('is_identifier_risk'):
                print("  [ALERT] Identifier surrogate detected attempting to satisfy conceptual feature.")
            print(f"  Explanation: {f['explanation']}")
            print("-" * 100)
        print("=" * 100)

    elif args.command == "pda-target":
        aid = args.flag_pda_id or args.analysis_id
        if not aid:
            print("Error: Analysis ID must be provided.")
            sys.exit(1)
        from src.services.problem_dataset_algorithm_service import ProblemDatasetAlgorithmService
        svc = ProblemDatasetAlgorithmService()
        targs = svc.get_target(aid)
        if targs is None:
            print(f"Error: Analysis '{aid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(targs, indent=2))
            return
        print("=" * 90)
        print(f" TARGET EVALUATIONS: {aid}")
        print("=" * 90)
        for t in targs:
            print(f"Target: {t.get('target_name') or 'N/A'} -> Status: {t['compatibility_state']}")
            print(f"  Problem Type: {t['problem_target_type']} | Dataset Type: {t['dataset_target_type']}")
            print(f"  Explanation : {t['explanation']}")
            print("-" * 90)
        print("=" * 90)

    elif args.command == "pda-capabilities":
        aid = args.flag_pda_id or args.analysis_id
        if not aid:
            print("Error: Analysis ID must be provided.")
            sys.exit(1)
        from src.services.problem_dataset_algorithm_service import ProblemDatasetAlgorithmService
        svc = ProblemDatasetAlgorithmService()
        caps = svc.get_capabilities(aid)
        if caps is None:
            print(f"Error: Analysis '{aid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(caps, indent=2))
            return
        print("=" * 95)
        print(f" CAPABILITY DIMENSION EVALUATIONS: {aid}")
        print("=" * 95)
        for c in caps:
            print(f"Dimension: {c['dimension']} -> Status: {c['compatibility_state']}")
            print(f"  Required: {c['required_capability']} | Observed: {c['observed_dataset_property']} | Algo: {c['algorithm_capability_state']}")
            print(f"  Explanation: {c['explanation']}")
            print("-" * 95)
        print("=" * 95)

    elif args.command == "pda-evidence":
        aid = args.flag_pda_id or args.analysis_id
        if not aid:
            print("Error: Analysis ID must be provided.")
            sys.exit(1)
        from src.services.problem_dataset_algorithm_service import ProblemDatasetAlgorithmService
        svc = ProblemDatasetAlgorithmService()
        evi = svc.get_evidence(aid)
        if evi is None:
            print(f"Error: Analysis '{aid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(evi, indent=2))
            return
        print("=" * 80)
        print(f" EVIDENCE & PROVENANCE CITATIONS: {aid}")
        print("=" * 80)
        print(f"Evidence State : {evi['evidence_state']}")
        print(f"Evidence IDs   : {', '.join(evi['all_evidence_ids']) if evi['all_evidence_ids'] else 'None'}")
        print(f"Provenance IDs : {', '.join(evi['all_provenance_ids']) if evi['all_provenance_ids'] else 'None'}")
        print("=" * 80)

    elif args.command == "pda-conflicts":
        aid = args.flag_pda_id or args.analysis_id
        if not aid:
            print("Error: Analysis ID must be provided.")
            sys.exit(1)
        from src.services.problem_dataset_algorithm_service import ProblemDatasetAlgorithmService
        svc = ProblemDatasetAlgorithmService()
        confs = svc.get_conflicts(aid)
        if confs is None:
            print(f"Error: Analysis '{aid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(confs, indent=2))
            return
        print("=" * 85)
        print(f" DOCUMENTED EVIDENCE CONFLICTS ({len(confs)} conflicts): {aid}")
        print("=" * 85)
        for c in confs:
            print(f"Conflict ID: {c['conflict_id']} | Property: {c['property_name']} | Severity: {c['severity']}")
            print(f"  Sources : {', '.join(c['conflicting_sources'])}")
            print(f"  Values  : {', '.join(c['conflicting_values'])}")
            print(f"  Status  : {c['resolution_status']} (Notes: {c.get('resolution_notes') or 'None'})")
            print("-" * 85)
        print("=" * 85)

    elif args.command == "pda-unresolved":
        aid = args.flag_pda_id or args.analysis_id
        if not aid:
            print("Error: Analysis ID must be provided.")
            sys.exit(1)
        from src.services.problem_dataset_algorithm_service import ProblemDatasetAlgorithmService
        svc = ProblemDatasetAlgorithmService()
        unres = svc.get_unresolved(aid)
        if unres is None:
            print(f"Error: Analysis '{aid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(unres, indent=2))
            return
        print("=" * 85)
        print(f" UNRESOLVED QUESTIONS & UNKNOWNS ({len(unres)} questions): {aid}")
        print("=" * 85)
        for q in unres:
            print(f"Question ID: {q['question_id']} | Domain: {q['domain']}")
            print(f"  Question : {q['question']}")
            print(f"  Impact   : {q['potential_impact']}")
            print("-" * 85)
        print("=" * 85)

    elif args.command == "pda-snapshot":
        aid = args.flag_pda_id or args.analysis_id
        if not aid:
            print("Error: Analysis ID must be provided.")
            sys.exit(1)
        from src.services.problem_dataset_algorithm_service import ProblemDatasetAlgorithmService
        svc = ProblemDatasetAlgorithmService()
        snap = svc.get_snapshot(aid)
        if snap is None:
            print(f"Error: Snapshot for analysis '{aid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(snap, indent=2))
            return
        print("=" * 85)
        print(f" IMMUTABLE ANALYSIS SNAPSHOT: {snap['snapshot_id']}")
        print("=" * 85)
        print(f"Analysis ID       : {snap['analysis_id']}")
        print(f"Problem Version   : {snap['problem_specification_version']}")
        print(f"DRS Version       : {snap['dataset_requirement_version']}")
        print(f"Verification Ver  : {snap['dataset_verification_version']}")
        print(f"Match Version     : {snap['dataset_match_version']}")
        print(f"Bundle Version    : {snap.get('bundle_version') or 'N/A'}")
        print(f"Algorithm Snapshot: {snap['algorithm_registry_snapshot_id']}")
        print(f"Implementation Ver: {snap.get('implementation_version') or 'N/A'}")
        print(f"Overall Status    : {snap['overall_status']}")
        print(f"Created At        : {snap['created_at']}")
        print("=" * 85)

    elif args.command == "pda-refresh":
        aid = args.flag_pda_id or args.analysis_id
        if not aid:
            print("Error: Analysis ID must be provided.")
            sys.exit(1)
        from src.services.problem_dataset_algorithm_service import ProblemDatasetAlgorithmService
        svc = ProblemDatasetAlgorithmService()
        try:
            rec = svc.refresh_analysis(aid)
            if args.json:
                print(rec.model_dump_json(indent=2))
                return
            print("=" * 85)
            print(f" COMPATIBILITY ANALYSIS REFRESHED: {rec.analysis_id}")
            print("=" * 85)
            print(f"Overall Status      : {rec.overall_status.value if hasattr(rec.overall_status, 'value') else rec.overall_status}")
            print(f"Evidence State      : {rec.evidence_state}")
            print(f"Summary Explanation : {rec.explanation_summary}")
            print("=" * 85)
        except Exception as e:
            print(f"Error: Refresh failed - {str(e)}")
            sys.exit(1)

    # -------------------------------------------------------------------------
    # Phase 27 / Phase 29 Decision Command Handlers
    # -------------------------------------------------------------------------
    elif args.command == "decision-list":
        from src.services.model_decision_service import ModelDecisionService
        p29_svc = ModelDecisionService()
        p29_analyses = p29_svc.list_analyses()

        from src.services.algorithm_decision_service import AlgorithmDecisionService
        svc = AlgorithmDecisionService()
        items = svc.search_decisions(query=args.query, status=args.status)
        if args.json:
            import json
            print(json.dumps({"empirical_analyses": p29_analyses, "suitability_decisions": items}, indent=2))
            return
        if not items and not p29_analyses:
            print("No algorithm decision analyses found.")
            return
        hdr = f"{'Analysis/Decision ID':<22} | {'Problem ID':<14} | {'Dataset ID':<14} | {'Algorithms/Experiments':<25} | {'Created At':<20}"
        print("=" * len(hdr))
        print(" ALGORITHM DECISION ANALYSES (UNRANKED / EVIDENCE-FIRST)")
        print("=" * len(hdr))
        print(hdr)
        print("-" * len(hdr))
        for row in p29_analyses[:args.limit]:
            exps_str = ", ".join(row.get("experiment_ids", []))
            if len(exps_str) > 23:
                exps_str = exps_str[:20] + "..."
            print(f"{row['analysis_id']:<22} | {row['problem_id']:<14} | {row['dataset_id']:<14} | {exps_str:<25} | {row['created_at'][:19]:<20}")
        for row in items[:args.limit]:
            algos_str = ", ".join(row["candidate_algorithms"])
            if len(algos_str) > 23:
                algos_str = algos_str[:20] + "..."
            print(f"{row['decision_id']:<22} | {row['problem_id']:<14} | {row['dataset_id']:<14} | {algos_str:<25} | {row['created_at'][:19]:<20}")
        print("=" * len(hdr))

    elif args.command == "decision-show":
        did = getattr(args, "flag_analysis_id", None) or getattr(args, "flag_dec_id", None) or getattr(args, "decision_id", None) or getattr(args, "analysis_id", None)
        if not did:
            print("Error: Decision/Analysis ID must be provided.")
            sys.exit(1)
        # Check Phase 29 Empirical Decision Intelligence first
        from src.services.model_decision_service import ModelDecisionService
        p29_svc = ModelDecisionService()
        p29_rec = p29_svc.get_analysis(did)
        if p29_rec:
            if args.json:
                import json
                print(json.dumps(p29_rec, indent=2))
                return
            print("=" * 95)
            print(f" EMPIRICAL DECISION ANALYSIS RECORD: {p29_rec['analysis_id']}")
            print("=" * 95)
            print(f"Problem ID     : {p29_rec.get('problem_id')}")
            print(f"Dataset ID     : {p29_rec.get('dataset_id')} (v{p29_rec.get('dataset_version')})")
            print(f"Analysis Status: {p29_rec.get('analysis_status')}")
            print(f"Experiments    : {', '.join(p29_rec.get('experiment_ids', []))}")
            print(f"Snapshot ID    : {p29_rec.get('decision_snapshot_id')}")
            print(f"Created At     : {p29_rec.get('created_at')}")
            print("-" * 95)
            print(" SYNTHESIZED DECISION ALTERNATIVES (NO RANKING / NO SINGLE SCORE):")
            for alt in p29_rec.get("decision_alternatives", []):
                pareto_str = "[PARETO NON-DOMINATED]" if alt.get("is_pareto_optimal") else "[PARETO DOMINATED]"
                print(f"  * Algorithm: {alt.get('algorithm_id'):<20} | Status: {alt.get('eligibility_status')} {pareto_str}")
                for m_id, stats in alt.get("performance_profile", {}).items():
                    print(f"    - Metric {m_id:<16}: Mean={stats.get('mean_value', 0):.4f} +/- {stats.get('std_value', 0):.4f}")
            if p29_rec.get("tradeoffs"):
                print("-" * 95)
                print(f" IDENTIFIED EMPIRICAL TRADE-OFFS ({len(p29_rec['tradeoffs'])}):")
                for t in p29_rec["tradeoffs"]:
                    print(f"  ! {t.get('summary')}")
            print("=" * 95)
            return

        from src.services.algorithm_decision_service import AlgorithmDecisionService
        svc = AlgorithmDecisionService()
        rec = svc.get_decision(did)
        if not rec:
            print(f"Error: Decision/Analysis '{did}' not found.")
            sys.exit(1)
        if args.json:
            print(rec.model_dump_json(indent=2))
            return
        print("=" * 95)
        print(f" ALGORITHM DECISION RECORD: {rec.decision_id}")
        print("=" * 95)
        print(f"Problem ID     : {rec.decision_profile.problem_id}")
        print(f"Dataset ID     : {rec.decision_profile.dataset_id}")
        print(f"Candidate Algos: {', '.join(rec.decision_profile.candidate_algorithms)}")
        print(f"Criteria Count : {len(rec.decision_profile.criteria_profile.criteria)}")
        print(f"Snapshot ID    : {rec.snapshot_id}")
        print(f"Created At     : {rec.created_at}")
        print("-" * 95)
        print(" DECISION SUPPORT SUMMARIES (NO RANKING / NO BEST ALGORITHM):")
        for algo_id, summary in rec.summaries.items():
            print(f"  * Algorithm: {algo_id:<20} -> Suitability: {summary.overall_suitability_state.value}")
            print(f"    - Satisfied Criteria   : {', '.join(summary.satisfied_criteria) or 'None'}")
            print(f"    - Partial Criteria     : {', '.join(summary.partially_satisfied_criteria) or 'None'}")
            if summary.unmet_hard_constraints:
                print(f"    - Unmet Hard Constraints: {', '.join(summary.unmet_hard_constraints)}")
            if summary.unknown_criteria:
                print(f"    - Unknown Criteria     : {', '.join(summary.unknown_criteria)}")
            if summary.conflicting_criteria:
                print(f"    - Conflicting Criteria : {', '.join(summary.conflicting_criteria)}")
            print(f"    - Explanation          : {summary.explanation}")
        if rec.tradeoffs:
            print("-" * 95)
            print(f" IDENTIFIED MULTI-CRITERIA TRADE-OFFS ({len(rec.tradeoffs)}):")
            for t in rec.tradeoffs:
                print(f"  ! {t.explanation}")
        print("=" * 95)

    elif args.command in ["decision-create", "decision-evaluate"]:
        from src.services.algorithm_decision_service import AlgorithmDecisionService
        svc = AlgorithmDecisionService()
        algo_list = [a.strip() for a in args.algorithms.split(",") if a.strip()]
        
        # Parse criteria
        criteria_list = []
        if os.path.exists(args.criteria):
            import json
            with open(args.criteria, "r") as f:
                criteria_list = json.load(f)
        else:
            for c_name in [c.strip() for c in args.criteria.split(",") if c.strip()]:
                criteria_list.append({"name": c_name})

        pda_ids = [p.strip() for p in args.pda_ids.split(",") if p.strip()] if args.pda_ids else None

        try:
            rec = svc.create_and_evaluate_decision(
                problem_id=args.problem_id,
                dataset_id=args.dataset_id,
                candidate_algorithms=algo_list,
                criteria=criteria_list,
                pda_analysis_ids=pda_ids,
                bundle_id=args.bundle_id,
                decision_id=args.decision_id,
            )
            if args.json:
                print(rec.model_dump_json(indent=2))
                return
            print("=" * 95)
            print(f" ALGORITHM DECISION ANALYSIS COMPLETED: {rec.decision_id}")
            print("=" * 95)
            for algo_id, summary in rec.summaries.items():
                print(f"Algorithm: {algo_id:<20} | Suitability: {summary.overall_suitability_state.value}")
                print(f"  Satisfied: {len(summary.satisfied_criteria)} | Partial: {len(summary.partially_satisfied_criteria)} | Unknown: {len(summary.unknown_criteria)}")
                print(f"  Reasoning: {summary.explanation}")
                print("-" * 95)
            print(f"Trade-offs Identified: {len(rec.tradeoffs)}")
            print(f"Snapshot ID          : {rec.snapshot_id}")
            print("=" * 95)
        except Exception as e:
            print(f"Error: Decision evaluation failed - {str(e)}")
            sys.exit(1)

    elif args.command == "decision-criteria":
        did = getattr(args, "flag_analysis_id", None) or getattr(args, "flag_dec_id", None) or getattr(args, "decision_id", None) or getattr(args, "analysis_id", None)
        if not did:
            print("Error: Analysis ID or Decision ID must be provided.")
            sys.exit(1)
        from src.services.model_decision_service import ModelDecisionService
        p29_svc = ModelDecisionService()
        p29_crit = p29_svc.get_criteria(did)
        if p29_crit is not None:
            if args.json:
                import json
                print(json.dumps(p29_crit, indent=2))
                return
            print("=" * 105)
            print(f" EMPIRICAL DECISION CRITERIA EVALUATIONS ({len(p29_crit)}): {did}")
            print("=" * 105)
            if not p29_crit:
                print("No explicit Phase 27 criteria evaluated for this analysis.")
            for c in p29_crit:
                hard_str = "[HARD]" if c.get("hard_constraint") else "[SOFT]"
                obs_str = f"{c.get('observed_value', 0):.4f}" if c.get('observed_value') is not None else "UNKNOWN"
                req_str = f"{c.get('threshold_operator', '>=')} {c.get('target_threshold', 0):.4f}" if c.get('target_threshold') is not None else "N/A"
                print(f"Algo: {c.get('algorithm_id'):<18} | Crit: {c.get('criterion_name'):<16} {hard_str:<7} | Status: {c.get('status'):<14} | Obs: {obs_str} | Req: {req_str}")
            print("=" * 105)
            return

        from src.services.algorithm_decision_service import AlgorithmDecisionService
        svc = AlgorithmDecisionService()
        criteria = svc.get_criteria(did)
        if criteria is None:
            print(f"Error: Decision/Analysis '{did}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps([c.model_dump() for c in criteria], indent=2))
            return
        print("=" * 95)
        print(f" DECISION CRITERIA PROFILE: {did}")
        print("=" * 95)
        for c in criteria:
            hard_str = "[HARD CONSTRAINT]" if c.hard_constraint else "[SOFT]"
            print(f"Criterion: {c.name:<25} {hard_str:<18} Priority: {c.priority.value:<10} Category: {c.category.value}")
            print(f"  Description: {c.description}")
            if c.target_value:
                print(f"  Target Constraint: {c.target_value} {c.unit or ''}")
            print("-" * 95)
        print("=" * 95)

    elif args.command == "decision-evaluations":
        did = getattr(args, "flag_analysis_id", None) or getattr(args, "flag_dec_id", None) or getattr(args, "decision_id", None) or getattr(args, "analysis_id", None)
        if not did:
            print("Error: Decision ID must be provided.")
            sys.exit(1)
        from src.services.algorithm_decision_service import AlgorithmDecisionService
        svc = AlgorithmDecisionService()
        evals = svc.get_evaluations(did, algorithm_id=args.algorithm_id)
        if evals is None:
            print(f"Error: Decision '{did}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps([e.model_dump() for e in evals], indent=2))
            return
        print("=" * 105)
        print(f" GRANULAR SUITABILITY EVALUATIONS: {did}")
        print("=" * 105)
        for e in evals:
            print(f"Algo: {e.algorithm_id:<18} | Crit: {e.criterion_id:<14} | Alignment: {e.criterion_alignment.value:<18} | Priority: {e.priority.value}")
            print(f"  Observed: {e.observed_value} | Required: {e.required_value}")
            print(f"  Explanation: {e.explanation}")
            print("-" * 105)
        print("=" * 105)

    elif args.command == "decision-tradeoffs":
        did = getattr(args, "flag_analysis_id", None) or getattr(args, "flag_dec_id", None) or getattr(args, "decision_id", None) or getattr(args, "analysis_id", None)
        if not did:
            print("Error: Analysis ID or Decision ID must be provided.")
            sys.exit(1)
        from src.services.model_decision_service import ModelDecisionService
        p29_svc = ModelDecisionService()
        p29_trade = p29_svc.get_tradeoffs(did)
        if p29_trade is not None:
            if args.json:
                import json
                print(json.dumps(p29_trade, indent=2))
                return
            print("=" * 95)
            print(f" EMPIRICAL DECISION TRADE-OFFS ({len(p29_trade)}): {did}")
            print("=" * 95)
            if not p29_trade:
                print("No multi-criteria trade-offs identified among candidate algorithms.")
            for t in p29_trade:
                print(f"Trade-off: {t.get('tradeoff_id')} [{t.get('tradeoff_type')}] -> {t.get('algorithm_a')} vs {t.get('algorithm_b')}")
                print(f"  Metrics: {t.get('metric_a')} vs {t.get('metric_b')} | Status: {t.get('tradeoff_status')}")
                print(f"  Summary: {t.get('summary')}")
                print("-" * 95)
            print("=" * 95)
            return

        from src.services.algorithm_decision_service import AlgorithmDecisionService
        svc = AlgorithmDecisionService()
        tradeoffs = svc.get_tradeoffs(did)
        if tradeoffs is None:
            print(f"Error: Decision/Analysis '{did}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps([t.model_dump() for t in tradeoffs], indent=2))
            return
        print("=" * 95)
        print(f" IDENTIFIED MULTI-CRITERIA TRADE-OFFS ({len(tradeoffs)}): {did}")
        print("=" * 95)
        if not tradeoffs:
            print("No multi-criteria trade-offs identified among candidate algorithms.")
        for t in tradeoffs:
            print(f"Trade-off: {t.tradeoff_id} -> {t.algorithm_a} vs {t.algorithm_b}")
            print(f"  Criteria  : {t.criterion_a} vs {t.criterion_b}")
            print(f"  Comparison: {t.algorithm_a} ({t.alignment_a_crit_a.value} on {t.criterion_a}, {t.alignment_a_crit_b.value} on {t.criterion_b}) vs {t.algorithm_b} ({t.alignment_b_crit_a.value} on {t.criterion_a}, {t.alignment_b_crit_b.value} on {t.criterion_b})")
            print(f"  Summary   : {t.explanation}")
            print("-" * 95)
        print("=" * 95)

    elif args.command == "decision-evidence":
        did = getattr(args, "flag_analysis_id", None) or getattr(args, "flag_dec_id", None) or getattr(args, "decision_id", None) or getattr(args, "analysis_id", None)
        if not did:
            print("Error: Decision ID must be provided.")
            sys.exit(1)
        from src.services.model_decision_service import ModelDecisionService
        p29_svc = ModelDecisionService()
        p29_evi = p29_svc.get_evidence(did)
        if p29_evi is not None:
            if args.json:
                import json
                print(json.dumps(p29_evi, indent=2))
                return
            print("=" * 85)
            print(f" EMPIRICAL DECISION EVIDENCE LINKS ({len(p29_evi)}): {did}")
            print("=" * 85)
            if not p29_evi:
                print("No empirical evidence links found.")
            for e in p29_evi:
                print(f"  * [{e.get('source_type')}] {e.get('claim_id')}: {e.get('claim_description')}")
            print("=" * 85)
            return

        from src.services.algorithm_decision_service import AlgorithmDecisionService
        svc = AlgorithmDecisionService()
        evi = svc.get_evidence(did)
        if evi is None:
            print(f"Error: Decision/Analysis '{did}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(evi, indent=2))
            return
        print("=" * 85)
        print(f" DECISION EVIDENCE GRAPH & CITATIONS: {did}")
        print("=" * 85)
        graph = evi.get("evidence_graph", {})
        nodes = graph.get("nodes", [])
        edges = graph.get("edges", [])
        print(f"Evidence Graph: {len(nodes)} nodes, {len(edges)} directed edges")
        print("\nNode Types:")
        for n in nodes[:15]:
            print(f"  * [{n['node_type']}] {n['label']}")
        print("=" * 85)

    elif args.command == "decision-conflicts":
        did = getattr(args, "flag_analysis_id", None) or getattr(args, "flag_dec_id", None) or getattr(args, "decision_id", None) or getattr(args, "analysis_id", None)
        if not did:
            print("Error: Decision ID must be provided.")
            sys.exit(1)
        from src.services.algorithm_decision_service import AlgorithmDecisionService
        svc = AlgorithmDecisionService()
        conf = svc.get_conflicts(did)
        if conf is None:
            print(f"Error: Decision '{did}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps([c.model_dump() for c in conf], indent=2))
            return
        print("=" * 85)
        print(f" DOCUMENTED SUITABILITY CONFLICTS ({len(conf)}): {did}")
        print("=" * 85)
        if not conf:
            print("No conflicting evidence documented.")
        for c in conf:
            print(f"Conflict ID: {c.conflict_id} | Algo: {c.algorithm_id} | Crit: {c.criterion_id}")
            print(f"  Conflicting Values: {c.conflicting_values}")
            print(f"  Resolution Status : {c.resolution_status.value}")
            print("-" * 85)
        print("=" * 85)

    elif args.command == "decision-unresolved":
        did = getattr(args, "flag_analysis_id", None) or getattr(args, "flag_dec_id", None) or getattr(args, "decision_id", None) or getattr(args, "analysis_id", None)
        if not did:
            print("Error: Decision ID must be provided.")
            sys.exit(1)
        from src.services.algorithm_decision_service import AlgorithmDecisionService
        svc = AlgorithmDecisionService()
        unres = svc.get_unresolved(did)
        if unres is None:
            print(f"Error: Decision '{did}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(unres, indent=2))
            return
        print("=" * 85)
        print(f" UNRESOLVED QUESTIONS ({len(unres)}): {did}")
        print("=" * 85)
        for q in unres:
            print(f"  - {q}")
        print("=" * 85)

    elif args.command == "decision-snapshot":
        did = getattr(args, "flag_analysis_id", None) or getattr(args, "flag_dec_id", None) or getattr(args, "decision_id", None) or getattr(args, "analysis_id", None)
        if not did:
            print("Error: Analysis ID or Decision ID must be provided.")
            sys.exit(1)
        from src.services.model_decision_service import ModelDecisionService
        p29_svc = ModelDecisionService()
        p29_snap = p29_svc.get_snapshot(did)
        if p29_snap is not None:
            if args.json:
                import json
                print(json.dumps(p29_snap, indent=2))
                return
            print("=" * 85)
            print(f" IMMUTABLE EMPIRICAL DECISION SNAPSHOT: {p29_snap.get('snapshot_id')}")
            print("=" * 85)
            print(f"Analysis ID      : {p29_snap.get('analysis_id')}")
            print(f"Snapshot SHA-256 : {p29_snap.get('snapshot_sha256')}")
            print(f"Dataset Version  : {p29_snap.get('dataset_version')}")
            print(f"Decision Profile : {p29_snap.get('decision_profile_id')}")
            print(f"Experiments ({len(p29_snap.get('experiment_ids', []))}): {', '.join(p29_snap.get('experiment_ids', []))}")
            print(f"Created At       : {p29_snap.get('created_at')}")
            print("=" * 85)
            return

        from src.services.algorithm_decision_service import AlgorithmDecisionService
        svc = AlgorithmDecisionService()
        snap = svc.get_snapshot(did)
        if snap is None:
            print(f"Error: Snapshot for decision/analysis '{did}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(snap, indent=2))
            return
        print("=" * 85)
        print(f" IMMUTABLE DECISION SNAPSHOT: {snap['snapshot_id']}")
        print("=" * 85)
        print(f"Decision ID       : {snap['decision_id']}")
        print(f"Created At        : {snap['created_at']}")
        print(f"Is Immutable      : {snap['is_immutable']}")
        print(f"Upstream Snapshots: {snap['upstream_snapshot_ids']}")
        print("=" * 85)

    elif args.command == "decision-refresh":
        did = args.flag_dec_id or args.decision_id
        if not did:
            print("Error: Decision ID must be provided.")
            sys.exit(1)
        from src.services.algorithm_decision_service import AlgorithmDecisionService
        svc = AlgorithmDecisionService()
        try:
            rec = svc.refresh_decision(did)
            if not rec:
                print(f"Error: Decision '{did}' not found.")
                sys.exit(1)
            if args.json:
                print(rec.model_dump_json(indent=2))
                return
            print("=" * 85)
            print(f" DECISION ANALYSIS REFRESHED: {rec.decision_id}")
            print("=" * 85)
            print(f"Snapshot ID: {rec.snapshot_id}")
            for algo_id, summary in rec.summaries.items():
                print(f"Algorithm: {algo_id:<20} -> Suitability: {summary.overall_suitability_state.value}")
            print("=" * 85)
        except Exception as e:
            print(f"Error: Refresh failed - {str(e)}")
            sys.exit(1)

    # ==========================================
    # PHASE 28: EMPIRICAL ALGORITHM EVALUATION HANDLERS
    # ==========================================

    elif args.command == "experiment-list":
        from src.services.algorithm_evaluation_service import AlgorithmEvaluationService
        svc = AlgorithmEvaluationService()
        experiments = svc.list_experiments()
        if args.json:
            import json
            print(json.dumps(experiments, indent=2))
            return
        print("=" * 85)
        print(f" ALGORITHM EXPERIMENTS ({len(experiments)})")
        print("=" * 85)
        print(f"{'Experiment ID':<16} {'Algorithm':<20} {'Task':<22} {'Split':<16} {'Status':<12}")
        print("-" * 85)
        for exp in experiments:
            print(f"{exp['experiment_id']:<16} {exp['algorithm_id']:<20} {exp['task_type']:<22} {exp['split_strategy']:<16} {exp['experiment_status']:<12}")
        print("=" * 85)

    elif args.command == "experiment-show":
        eid = args.flag_exp_id or args.experiment_id
        if not eid:
            print("Error: Experiment ID must be provided.")
            sys.exit(1)
        from src.services.algorithm_evaluation_service import AlgorithmEvaluationService
        svc = AlgorithmEvaluationService()
        exp = svc.get_experiment(eid)
        if not exp:
            print(f"Error: Experiment '{eid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(exp, indent=2))
            return
        print("=" * 85)
        print(f" ALGORITHM EXPERIMENT RECORD: {exp['experiment_id']}")
        print("=" * 85)
        print(f"Algorithm ID    : {exp['algorithm_id']} (v{exp['algorithm_version']})")
        print(f"Task Type       : {exp['task_type']}")
        print(f"Dataset ID      : {exp['dataset_id']}")
        print(f"Split Strategy  : {exp['split_strategy']} ({exp['validation_strategy']})")
        print(f"Status          : {exp['experiment_status']}")
        print(f"Snapshot ID     : {exp.get('snapshot_id', 'N/A')}")
        print("\nEmpirical Metrics:")
        for m_id, stats in exp.get("metric_results", {}).items():
            print(f"  - {m_id:<18} : Mean={stats.get('mean', 0.0):.4f}, Std={stats.get('std', 0.0):.4f}, Median={stats.get('median', 0.0):.4f}")
        print("=" * 85)

    elif args.command == "experiment-create":
        from src.services.algorithm_evaluation_service import AlgorithmEvaluationService
        svc = AlgorithmEvaluationService()
        payload = {
            "problem_id": args.problem,
            "dataset_id": args.dataset,
            "algorithm_id": args.algorithm,
            "task_type": args.task,
            "split_strategy": args.split,
            "fold_count": args.folds,
            "random_seed": args.seed,
        }
        res = svc.create_experiment(payload)
        if args.json:
            import json
            print(json.dumps(res, indent=2))
            return
        print("=" * 85)
        print(f" EXPERIMENT PLANNED: {res['experiment_id']}")
        print("=" * 85)
        print(f"Algorithm : {res['algorithm_id']}")
        print(f"Protocol  : {res['experiment_protocol_id']}")
        print(f"Status    : {res['experiment_status']}")
        print("=" * 85)

    elif args.command == "experiment-validate":
        from src.services.algorithm_evaluation_service import AlgorithmEvaluationService
        svc = AlgorithmEvaluationService()
        payload = {
            "algorithm_id": args.algorithm,
            "task_type": args.task,
            "split_strategy": args.split,
            "compatibility_status": args.compatibility,
            "suitability_status": args.suitability,
        }
        res = svc.validate_experiment(payload)
        if args.json:
            import json
            print(json.dumps(res, indent=2))
            return
        print("=" * 85)
        print(f" EXPERIMENT VALIDATION: {res['status']}")
        print("=" * 85)
        print(f"Eligibility Status : {res['eligibility_record']['eligibility_status']}")
        if res["validation_errors"]:
            print("Errors:")
            for err in res["validation_errors"]:
                print(f"  - [X] {err}")
        if res["validation_warnings"]:
            print("Warnings:")
            for w in res["validation_warnings"]:
                print(f"  - [!] {w}")
        print("=" * 85)

    elif args.command == "experiment-run":
        from src.services.algorithm_evaluation_service import AlgorithmEvaluationService
        svc = AlgorithmEvaluationService()
        payload = {
            "experiment_id": args.experiment_id,
            "algorithm_id": args.algorithm,
            "task_type": args.task,
            "split_strategy": args.split,
            "fold_count": args.folds,
            "random_seed": args.seed,
            "target_column": args.target,
        }
        df = None
        if args.dataset_file:
            df = pd.read_csv(args.dataset_file)
        try:
            res = svc.run_experiment(payload, df=df)
            if args.json:
                import json
                print(json.dumps(res, indent=2))
                return
            print("=" * 85)
            print(f" EXPERIMENT EXECUTED: {res['experiment_id']}")
            print("=" * 85)
            print(f"Algorithm : {res['algorithm_id']}")
            print(f"Status    : {res['experiment_status']}")
            print(f"Snapshot  : {res.get('snapshot_id')}")
            print("\nObserved Empirical Metrics:")
            for m_id, stats in res.get("metric_results", {}).items():
                print(f"  {m_id:<18} : Mean={stats.get('mean', 0.0):.4f} +/- {stats.get('std', 0.0):.4f} (Median={stats.get('median', 0.0):.4f})")
            print("=" * 85)
        except Exception as exc:
            print(f"Error: Experiment run failed - {str(exc)}")
            sys.exit(1)

    elif args.command == "experiment-protocol":
        eid = args.flag_exp_id or args.experiment_id
        if not eid:
            print("Error: Experiment ID must be provided.")
            sys.exit(1)
        from src.services.algorithm_evaluation_service import AlgorithmEvaluationService
        svc = AlgorithmEvaluationService()
        proto = svc.get_protocol(eid)
        if not proto:
            print(f"Error: Protocol for experiment '{eid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(proto, indent=2))
            return
        print("=" * 85)
        print(f" EXPERIMENTAL PROTOCOL: {proto['protocol_id']}")
        print("=" * 85)
        print(f"Task Type      : {proto['task_type']}")
        print(f"Target Column  : {proto['target_definition']}")
        print(f"Split Strategy : {proto['split_config'].get('split_strategy')}")
        print(f"Folds / Seed   : {proto['split_config'].get('fold_count')} / {proto['split_config'].get('random_seed')}")
        print(f"Protocol Hash  : {proto['protocol_hash']}")
        print("=" * 85)

    elif args.command == "experiment-metrics":
        eid = args.flag_exp_id or args.experiment_id
        if not eid:
            print("Error: Experiment ID must be provided.")
            sys.exit(1)
        from src.services.algorithm_evaluation_service import AlgorithmEvaluationService
        svc = AlgorithmEvaluationService()
        metrics = svc.get_metrics(eid)
        if args.json:
            import json
            print(json.dumps(metrics, indent=2))
            return
        print("=" * 85)
        print(f" EMPIRICAL METRICS: {eid}")
        print("=" * 85)
        for m_id, stats in metrics.items():
            print(f"  - {m_id:<18} : Mean={stats.get('mean_value', 0.0):.4f} Std={stats.get('std_value', 0.0):.4f} Median={stats.get('median_value', 0.0):.4f}")
        print("=" * 85)

    elif args.command == "experiment-folds":
        eid = args.flag_exp_id or args.experiment_id
        if not eid:
            print("Error: Experiment ID must be provided.")
            sys.exit(1)
        from src.services.algorithm_evaluation_service import AlgorithmEvaluationService
        svc = AlgorithmEvaluationService()
        folds = svc.get_folds(eid)
        if args.json:
            import json
            print(json.dumps(folds, indent=2))
            return
        print("=" * 85)
        print(f" FOLD RESULTS ({len(folds)}): {eid}")
        print("=" * 85)
        for f in folds:
            print(f"  Fold {f['fold_id']:<3} : TrainSize={f['train_size']}, ValSize={f['validation_size']}, FitTime={f.get('fit_time_seconds', 0.0):.4f}s, Metrics={f.get('metrics')}")
        print("=" * 85)

    elif args.command == "experiment-runs":
        eid = args.flag_exp_id or args.experiment_id
        if not eid:
            print("Error: Experiment ID must be provided.")
            sys.exit(1)
        from src.services.algorithm_evaluation_service import AlgorithmEvaluationService
        svc = AlgorithmEvaluationService()
        runs = svc.get_runs(eid)
        if args.json:
            import json
            print(json.dumps(runs, indent=2))
            return
        print("=" * 85)
        print(f" RUN RESULTS ({len(runs)}): {eid}")
        print("=" * 85)
        for r in runs:
            print(f"  Run ID: {r['run_id']} | Folds: {r['fold_count']}")
        print("=" * 85)

    elif args.command == "experiment-resources":
        eid = args.flag_exp_id or args.experiment_id
        if not eid:
            print("Error: Experiment ID must be provided.")
            sys.exit(1)
        from src.services.algorithm_evaluation_service import AlgorithmEvaluationService
        svc = AlgorithmEvaluationService()
        res = svc.get_resources(eid)
        if args.json:
            import json
            print(json.dumps(res, indent=2))
            return
        print("=" * 85)
        print(f" RESOURCE TELEMETRY: {eid}")
        print("=" * 85)
        if not res:
            print("  Status: UNKNOWN (Telemetry not measured)")
        else:
            print(f"  Measurement ID : {res.get('measurement_id')}")
            print(f"  Wall Time      : {res.get('wall_time_seconds')}s")
            print(f"  CPU Time       : {res.get('cpu_time_seconds')}s")
            print(f"  Hardware       : {res.get('hardware_identifier')}")
        print("=" * 85)

    elif args.command == "experiment-evidence":
        eid = args.flag_exp_id or args.experiment_id
        if not eid:
            print("Error: Experiment ID must be provided.")
            sys.exit(1)
        from src.services.algorithm_evaluation_service import AlgorithmEvaluationService
        svc = AlgorithmEvaluationService()
        evi = svc.get_evidence(eid)
        if args.json:
            import json
            print(json.dumps(evi, indent=2))
            return
        print("=" * 85)
        print(f" EMPIRICAL EVIDENCE ({len(evi)}): {eid}")
        print("=" * 85)
        for e in evi:
            print(f"  - [{e['evidence_id']}] {e['claim_type']} ({e['metric_name']}): {e['observed_value']} [Source: {e['source_type']}]")
        print("=" * 85)

    elif args.command == "experiment-snapshot":
        eid = args.flag_exp_id or args.experiment_id
        if not eid:
            print("Error: Experiment ID must be provided.")
            sys.exit(1)
        from src.services.algorithm_evaluation_service import AlgorithmEvaluationService
        svc = AlgorithmEvaluationService()
        snap = svc.get_snapshot(eid)
        if not snap:
            print(f"Error: Snapshot for experiment '{eid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(snap, indent=2))
            return
        print("=" * 85)
        print(f" IMMUTABLE EXPERIMENT SNAPSHOT: {snap['snapshot_id']}")
        print("=" * 85)
        print(f"Experiment ID    : {snap['experiment_id']}")
        print(f"Snapshot SHA-256 : {snap['snapshot_sha256']}")
        print(f"Dataset Hash     : {snap['dataset_hash']}")
        print(f"Protocol Hash    : {snap['protocol_hash']}")
        print(f"Random Seed      : {snap['random_seed']}")
        print(f"Created At       : {snap['created_at']}")
        print("=" * 85)

    # ==========================================
    # PHASE 29: EMPIRICAL EVIDENCE SYNTHESIS & DECISION INTELLIGENCE HANDLERS
    # ==========================================

    elif args.command == "decision-validate":
        from src.services.model_decision_service import ModelDecisionService
        svc = ModelDecisionService()
        exp_ids = [e.strip() for e in args.experiments.split(",") if e.strip()]
        res = svc.validate_analysis({"experiment_ids": exp_ids, "dataset_version": args.dataset_version})
        if args.json:
            import json
            print(json.dumps(res, indent=2))
            return
        print("=" * 85)
        print(f" DECISION ANALYSIS VALIDATION (Eligible: {res['is_valid']})")
        print("=" * 85)
        print("Eligibility Assessments:")
        for eid, el in res["eligibility_assessments"].items():
            print(f"  - {eid:<16} : Overall={el['overall_status']:<10} Eligible={el['is_eligible']}")
        print("\nComparability Records:")
        for comp in res["comparability_records"]:
            print(f"  - {comp['experiment_id_a']} vs {comp['experiment_id_b']} : {comp['status']}")
        print("=" * 85)

    elif args.command == "decision-eligibility":
        aid = getattr(args, "flag_analysis_id", None) or getattr(args, "analysis_id", None)
        if not aid:
            print("Error: Analysis ID must be provided.")
            sys.exit(1)
        from src.services.model_decision_service import ModelDecisionService
        svc = ModelDecisionService()
        el_list = svc.get_eligibility(aid)
        if el_list is None:
            print(f"Error: Decision analysis '{aid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(el_list, indent=2))
            return
        print("=" * 85)
        print(f" DECISION EXPERIMENT ELIGIBILITY ({len(el_list)}): {aid}")
        print("=" * 85)
        for el in el_list:
            print(f"  Experiment: {el.get('experiment_id')} | Status: {el.get('overall_status')} | Eligible: {el.get('is_eligible')}")
        print("=" * 85)

    elif args.command == "decision-comparability":
        aid = getattr(args, "flag_analysis_id", None) or getattr(args, "analysis_id", None)
        if not aid:
            print("Error: Analysis ID must be provided.")
            sys.exit(1)
        from src.services.model_decision_service import ModelDecisionService
        svc = ModelDecisionService()
        comp_list = svc.get_comparability(aid)
        if comp_list is None:
            print(f"Error: Decision analysis '{aid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(comp_list, indent=2))
            return
        print("=" * 85)
        print(f" EXPERIMENT COMPARABILITY ({len(comp_list)}): {aid}")
        print("=" * 85)
        for c in comp_list:
            print(f"  {c.get('experiment_id_a')} vs {c.get('experiment_id_b')} -> Status: {c.get('status')}")
        print("=" * 85)

    elif args.command == "decision-performance":
        aid = getattr(args, "flag_analysis_id", None) or getattr(args, "analysis_id", None)
        if not aid:
            print("Error: Analysis ID must be provided.")
            sys.exit(1)
        from src.services.model_decision_service import ModelDecisionService
        svc = ModelDecisionService()
        perf_list = svc.get_performance(aid)
        if perf_list is None:
            print(f"Error: Decision analysis '{aid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(perf_list, indent=2))
            return
        print("=" * 85)
        print(f" SYNTHESIZED PERFORMANCE SUMMARIES ({len(perf_list)}): {aid}")
        print("=" * 85)
        for p in perf_list:
            mean_str = f"{p.get('mean_value'):.4f}" if p.get('mean_value') is not None else "UNKNOWN"
            std_str = f"+/- {p.get('std_value'):.4f}" if p.get('std_value') is not None else ""
            print(f"  {p.get('algorithm_id'):<20} | {p.get('metric_name'):<16} : Mean={mean_str} {std_str} (N={p.get('n_folds')} folds)")
        print("=" * 85)

    elif args.command == "decision-uncertainty":
        aid = getattr(args, "flag_analysis_id", None) or getattr(args, "analysis_id", None)
        if not aid:
            print("Error: Analysis ID must be provided.")
            sys.exit(1)
        from src.services.model_decision_service import ModelDecisionService
        svc = ModelDecisionService()
        unc_list = svc.get_uncertainty(aid)
        if unc_list is None:
            print(f"Error: Decision analysis '{aid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(unc_list, indent=2))
            return
        print("=" * 85)
        print(f" SYNTHESIZED UNCERTAINTY INTERVALS ({len(unc_list)}): {aid}")
        print("=" * 85)
        for u in unc_list:
            if u.get('is_unknown'):
                ci_str = "UNKNOWN"
            else:
                ci_str = f"[{u.get('ci_lower', 0):.4f}, {u.get('ci_upper', 0):.4f}] ({u.get('confidence_level', 0.95)*100:.0f}% CI)"
            print(f"  {u.get('algorithm_id'):<20} | {u.get('metric_name'):<16} : {ci_str} [Method: {u.get('uncertainty_method')}]")
        print("=" * 85)

    elif args.command == "decision-resources":
        aid = getattr(args, "flag_analysis_id", None) or getattr(args, "analysis_id", None)
        if not aid:
            print("Error: Analysis ID must be provided.")
            sys.exit(1)
        from src.services.model_decision_service import ModelDecisionService
        svc = ModelDecisionService()
        res_list = svc.get_resources(aid)
        if res_list is None:
            print(f"Error: Decision analysis '{aid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(res_list, indent=2))
            return
        print("=" * 85)
        print(f" SYNTHESIZED RESOURCE TELEMETRY ({len(res_list)}): {aid}")
        print("=" * 85)
        for r in res_list:
            val_str = f"{r.get('observed_value'):.4f} {r.get('unit')}" if r.get('observed_value') is not None else "UNKNOWN"
            print(f"  {r.get('algorithm_id'):<20} | {r.get('dimension'):<18} : {val_str}")
    elif args.command == "decision-status":
        aid = getattr(args, "flag_analysis_id", None) or getattr(args, "analysis_id", None) or getattr(args, "decision_id", None)
        if not aid:
            print("Error: Analysis ID must be provided.")
            sys.exit(1)
        from src.services.model_decision_service import ModelDecisionService
        svc = ModelDecisionService()
        rec = svc.get_analysis(aid)
        if not rec:
            print(f"Error: Decision analysis '{aid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps({"analysis_id": aid, "analysis_status": rec.get("analysis_status")}, indent=2))
            return
        print("=" * 85)
        print(f" DECISION ANALYSIS STATUS: {aid}")
        print("=" * 85)
        print(f"  Analysis ID : {aid}")
        print(f"  Status      : {rec.get('analysis_status')}")
        print("=" * 85)

    elif args.command == "decision-alternatives":
        aid = getattr(args, "flag_analysis_id", None) or getattr(args, "analysis_id", None) or getattr(args, "decision_id", None)
        if not aid:
            print("Error: Analysis ID must be provided.")
            sys.exit(1)
        from src.services.model_decision_service import ModelDecisionService
        svc = ModelDecisionService()
        alts = svc.get_alternatives(aid)
        if alts is None:
            print(f"Error: Decision analysis '{aid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(alts, indent=2))
            return
        print("=" * 95)
        print(f" SYNTHESIZED DECISION ALTERNATIVES ({len(alts)}): {aid}")
        print("=" * 95)
        for a in alts:
            pareto_str = "[PARETO NON-DOMINATED]" if a.get("is_pareto_optimal") else "[PARETO DOMINATED]"
            print(f"  * Algorithm: {a.get('algorithm_id'):<20} | Status: {a.get('eligibility_status')} {pareto_str}")
            print(f"    Evidence Count: {len(a.get('evidence_ids', []))} | Trade-off IDs: {len(a.get('tradeoff_ids', []))}")
        print("=" * 95)

    # ==========================================
    # PHASE 30: MODEL SELECTION, APPROVAL & READINESS COMMAND HANDLERS
    # ==========================================

    elif args.command == "selection-list":
        from src.services.model_selection_service import ModelSelectionService
        svc = ModelSelectionService()
        records = svc.list_selections(args.dataset_id)
        if args.json:
            import json
            print(json.dumps([r.model_dump() for r in records], indent=2))
            return
        print("=" * 110)
        print(f" MODEL SELECTION DECISIONS ({len(records)})")
        print("=" * 110)
        if not records:
            print("  No model selection records found. Run 'python main.py selection-create --analysis-id <ID>' to start.")
        else:
            for r in records:
                alg = r.algorithm_id or "UNSELECTED"
                print(f"  * Selection ID: {r.selection_id:<36} | DA: {r.decision_analysis_id:<12} | Model: {alg:<16} | Status: {r.selection_status.value:<10} | Appr: {r.approval_status.value:<12} | Ready: {r.deployment_readiness_status.value}")
        print("=" * 110)

    elif args.command == "selection-show":
        sid = getattr(args, "flag_selection_id", None) or getattr(args, "selection_id", None)
        if not sid:
            print("Error: Selection ID must be provided.")
            sys.exit(1)
        from src.services.model_selection_service import ModelSelectionService
        svc = ModelSelectionService()
        rec = svc.get_selection(sid)
        if not rec:
            print(f"Error: Model selection record '{sid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(rec.model_dump(), indent=2))
            return
        print("=" * 95)
        print(f" MODEL SELECTION RECORD: {rec.selection_id}")
        print("=" * 95)
        print(f"  Decision Analysis ID : {rec.decision_analysis_id}")
        print(f"  Problem ID           : {rec.problem_id}")
        print(f"  Dataset ID & Version : {rec.dataset_id} (v{rec.dataset_version})")
        print(f"  Selected Algorithm   : {rec.algorithm_id or 'NONE'}")
        print(f"  Selection Status     : {rec.selection_status.value}")
        print(f"  Approval Status      : {rec.approval_status.value}")
        print(f"  Deployment Readiness : {rec.deployment_readiness_status.value}")
        print(f"  Candidate Count      : {len(rec.candidate_alternatives)}")
        print(f"  Blocker Count        : {len(rec.deployment_blockers)}")
        print(f"  Risk Count           : {len(rec.risk_evaluations)}")
        if rec.human_decision:
            print("-" * 95)
            print(f"  Human Selection Decision by: {rec.human_decision.decision_maker} ({rec.human_decision.decision_timestamp})")
            print(f"  Reason: {rec.human_decision.selection_reason}")
        print("=" * 95)

    elif args.command == "selection-create":
        from src.services.model_selection_service import ModelSelectionService
        from src.ml.model_selection.selection_policy import SelectionPolicyEngine
        svc = ModelSelectionService()
        policy = SelectionPolicyEngine.create_default_policy(name=args.policy_name)
        rec = svc.create_selection(
            decision_analysis_id=args.analysis_id,
            problem_id=args.problem_id,
            dataset_id=args.dataset_id,
            dataset_version=args.dataset_version,
            selection_policy=policy,
            actor=args.actor,
        )
        if args.json:
            import json
            print(json.dumps(rec.model_dump(), indent=2))
            return
        print("=" * 95)
        print(f" MODEL SELECTION WORKFLOW CREATED: {rec.selection_id}")
        print("=" * 95)
        print(f"  Analysis ID       : {rec.decision_analysis_id}")
        print(f"  Selection Status  : {rec.selection_status.value}")
        print(f"  Candidates Loaded : {len(rec.candidate_alternatives)}")
        print(f"  Policy ID         : {rec.selection_policy_id}")
        print("=" * 95)

    elif args.command == "selection-validate":
        sid = getattr(args, "flag_selection_id", None) or getattr(args, "selection_id", None)
        if not sid:
            print("Error: Selection ID must be provided.")
            sys.exit(1)
        from src.services.model_selection_service import ModelSelectionService
        from src.ml.model_selection.selection_validation import SelectionValidationEngine
        svc = ModelSelectionService()
        rec = svc.get_selection(sid)
        if not rec:
            print(f"Error: Model selection record '{sid}' not found.")
            sys.exit(1)
        policy = svc.store.get_policy(rec.selection_policy_id)
        val = SelectionValidationEngine.validate_selection_inputs(
            decision_analysis={"analysis_id": rec.decision_analysis_id},
            candidate_alternatives=rec.candidate_alternatives,
            selection_policy=policy.model_dump() if policy else {"policy_id": "default"},
        )
        if args.json:
            import json
            print(json.dumps(val, indent=2))
            return
        print("=" * 85)
        print(f" SELECTION VALIDATION REPORT: {sid}")
        print("=" * 85)
        print(f"  Valid              : {val['valid']}")
        print(f"  Candidates Checked : {val['candidate_count']}")
        print(f"  Errors             : {val['errors']}")
        print(f"  Warnings           : {val['warnings']}")
        print("=" * 85)

    elif args.command == "selection-evaluate":
        sid = getattr(args, "flag_selection_id", None) or getattr(args, "selection_id", None)
        if not sid:
            print("Error: Selection ID must be provided.")
            sys.exit(1)
        from src.services.model_selection_service import ModelSelectionService
        svc = ModelSelectionService()
        eval_res = svc.evaluate_selection(sid)
        if args.json:
            import json
            print(json.dumps(eval_res.model_dump(), indent=2))
            return
        print("=" * 95)
        print(f" MACHINE SELECTION EVALUATION: {sid}")
        print("=" * 95)
        print(f"  Policy Version: {eval_res.policy_version} | Tie Detected: {eval_res.tie_detected}")
        for c in eval_res.evaluated_candidates:
            print(f"  * {c.algorithm_name:<20} : {c.result.value:<24} | {c.evaluation_summary}")
        print("=" * 95)

    elif args.command == "selection-decide":
        sid = getattr(args, "flag_selection_id", None) or getattr(args, "selection_id", None)
        if not sid:
            print("Error: Selection ID must be provided.")
            sys.exit(1)
        from src.services.model_selection_service import ModelSelectionService
        svc = ModelSelectionService()
        try:
            rec = svc.record_human_selection(
                selection_id=sid,
                selected_algorithm_id=args.algorithm_id,
                selected_implementation_id="default",
                decision_maker=args.decision_maker,
                selection_reason=args.reason,
            )
        except Exception as e:
            print(f"Error: {e}")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(rec.model_dump(), indent=2))
            return
        print("=" * 95)
        print(f" HUMAN SELECTION DECISION RECORDED: {sid}")
        print("=" * 95)
        print(f"  Selected Algorithm : {rec.algorithm_id}")
        print(f"  Decision Maker     : {args.decision_maker}")
        print(f"  Reason             : {args.reason}")
        print(f"  Selection Status   : {rec.selection_status.value}")
        print("=" * 95)

    elif args.command == "selection-approve":
        sid = getattr(args, "flag_selection_id", None) or getattr(args, "selection_id", None)
        if not sid:
            print("Error: Selection ID must be provided.")
            sys.exit(1)
        from src.services.model_selection_service import ModelSelectionService
        svc = ModelSelectionService()
        try:
            if args.action == "request":
                rec = svc.request_approval(sid, args.reviewer, args.comment)
            elif args.action == "approve":
                rec = svc.approve_selection(sid, args.reviewer, args.comment)
            elif args.action == "reject":
                rec = svc.reject_selection(sid, args.reviewer, args.comment)
            elif args.action == "revoke":
                rec = svc.revoke_approval(sid, args.reviewer, args.comment)
        except Exception as e:
            print(f"Error: {e}")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(rec.model_dump(), indent=2))
            return
        print("=" * 95)
        print(f" GOVERNANCE APPROVAL ACTION ({args.action.upper()}): {sid}")
        print("=" * 95)
        print(f"  Reviewer        : {args.reviewer}")
        print(f"  Approval Status : {rec.approval_status.value}")
        print(f"  Comment         : {args.comment}")
        print("=" * 95)

    elif args.command == "selection-readiness":
        sid = getattr(args, "flag_selection_id", None) or getattr(args, "selection_id", None)
        if not sid:
            print("Error: Selection ID must be provided.")
            sys.exit(1)
        from src.services.model_selection_service import ModelSelectionService
        svc = ModelSelectionService()
        res = svc.evaluate_readiness(sid)
        if args.json:
            import json
            print(json.dumps(res.model_dump(), indent=2))
            return
        print("=" * 95)
        print(f" DEPLOYMENT READINESS ASSESSMENT: {sid}")
        print("=" * 95)
        print(f"  Overall Status: {res.overall_status.value} (Blockers: {len(res.blockers)}, Risks: {len(res.risks)})")
        print("-" * 95)
        for chk in res.dimension_checks:
            print(f"  * {chk.dimension.value:<24} : {chk.evaluation.value:<12} | {chk.details}")
        print("=" * 95)

    elif args.command == "selection-blockers":
        sid = getattr(args, "flag_selection_id", None) or getattr(args, "selection_id", None)
        if not sid:
            print("Error: Selection ID must be provided.")
            sys.exit(1)
        from src.services.model_selection_service import ModelSelectionService
        svc = ModelSelectionService()
        rec = svc.get_selection(sid)
        if not rec:
            print(f"Error: Model selection '{sid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps([b.model_dump() for b in rec.deployment_blockers], indent=2))
            return
        print("=" * 95)
        print(f" HARD DEPLOYMENT BLOCKERS ({len(rec.deployment_blockers)}): {sid}")
        print("=" * 95)
        if not rec.deployment_blockers:
            print("  Zero deployment blockers identified.")
        else:
            for b in rec.deployment_blockers:
                print(f"  * [{b.severity.value}] {b.category.value:<26} : {b.description}")
        print("=" * 95)

    elif args.command == "selection-risks":
        sid = getattr(args, "flag_selection_id", None) or getattr(args, "selection_id", None)
        if not sid:
            print("Error: Selection ID must be provided.")
            sys.exit(1)
        from src.services.model_selection_service import ModelSelectionService
        svc = ModelSelectionService()
        rec = svc.get_selection(sid)
        if not rec:
            print(f"Error: Model selection '{sid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps([r.model_dump() for r in rec.risk_evaluations], indent=2))
            return
        print("=" * 95)
        print(f" DEPLOYMENT RISK REGISTER ({len(rec.risk_evaluations)}): {sid}")
        print("=" * 95)
        if not rec.risk_evaluations:
            print("  No deployment risks recorded.")
        else:
            for r in rec.risk_evaluations:
                print(f"  * [{r.severity.value}] {r.category:<20} : {r.description} (Mitigation: {r.mitigation or 'None'})")
        print("=" * 95)

    elif args.command == "selection-audit":
        sid = getattr(args, "flag_selection_id", None) or getattr(args, "selection_id", None)
        from src.services.model_selection_service import ModelSelectionService
        svc = ModelSelectionService()
        entries = svc.list_audit_entries(sid)
        if args.json:
            import json
            print(json.dumps([e.model_dump() for e in entries], indent=2))
            return
        print("=" * 110)
        print(f" IMMUTABLE AUDIT LOG ({len(entries)})")
        print("=" * 110)
        for e in entries:
            print(f"  {e.timestamp[:19]} | Action: {e.action:<20} | Actor: {e.actor:<12} | Reason: {e.reason}")
        print("=" * 110)

    elif args.command == "selection-snapshot":
        sid = getattr(args, "flag_selection_id", None) or getattr(args, "selection_id", None)
        if not sid:
            print("Error: Selection ID must be provided.")
            sys.exit(1)
        from src.services.model_selection_service import ModelSelectionService
        svc = ModelSelectionService()
        snap = svc.create_snapshot(sid)
        if args.json:
            import json
            print(json.dumps(snap.model_dump(), indent=2))
            return
        print("=" * 95)
        print(f" IMMUTABLE SELECTION SNAPSHOT: {snap.snapshot_id}")
        print("=" * 95)
        print(f"  Selection ID        : {snap.selection_id}")
        print(f"  Snapshot SHA-256    : {snap.snapshot_hash}")
        print(f"  Created At          : {snap.created_at}")
        print("=" * 95)

    # ==========================================
    # PHASE 31 CLI HANDLERS (12 Canonical Commands)
    # ==========================================

    elif args.command == "lifecycle-list":
        from src.services.model_lifecycle_service import ModelLifecycleService
        svc = ModelLifecycleService()
        recs = svc.list_lifecycles()
        if args.json:
            import json
            print(json.dumps([r.model_dump() for r in recs], indent=2))
            return
        print("=" * 110)
        print(f" MODEL LIFECYCLE MONITORING RECORDS ({len(recs)})")
        print("=" * 110)
        for r in recs:
            print(f"  ID: {r.lifecycle_id:<36} | Model: {r.algorithm_id:<16} (v{r.algorithm_version}) | Status: {r.lifecycle_status.value:<12} | Health: {r.health_status.value}")
        print("=" * 110)

    elif args.command == "lifecycle-show":
        lid = getattr(args, "flag_lifecycle_id", None) or getattr(args, "lifecycle_id", None)
        if not lid:
            print("Error: Lifecycle ID must be provided.")
            sys.exit(1)
        from src.services.model_lifecycle_service import ModelLifecycleService
        svc = ModelLifecycleService()
        rec = svc.get_lifecycle(lid)
        if not rec:
            print(f"Error: Model lifecycle '{lid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(rec.model_dump(), indent=2))
            return
        print("=" * 95)
        print(f" MODEL LIFECYCLE RECORD: {lid}")
        print("=" * 95)
        print(f"  Model ID           : {rec.model_id} ({rec.algorithm_id} v{rec.algorithm_version})")
        print(f"  Deployment ID      : {rec.deployment_id} ({rec.environment_id})")
        print(f"  Lifecycle Status   : {rec.lifecycle_status.value}")
        print(f"  Health Status      : {rec.health_status.value}")
        print(f"  Active Alerts      : {len(rec.alerts)}")
        print(f"  Active Incidents   : {len(rec.incidents)}")
        print(f"  Baseline Snapshot  : {rec.baseline_snapshot_id}")
        print("=" * 95)

    elif args.command == "lifecycle-register":
        from src.services.model_lifecycle_service import ModelLifecycleService
        svc = ModelLifecycleService()
        rec = svc.register_lifecycle(
            selection_id=args.selection_id,
            approval_id=args.approval_id,
            model_id=args.model_id,
            algorithm_id=args.algorithm_id,
            algorithm_version=args.algorithm_version,
            deployment_id=args.deployment_id,
            environment_id=args.environment_id,
        )
        if args.json:
            import json
            print(json.dumps(rec.model_dump(), indent=2))
            return
        print("=" * 95)
        print(f" MODEL DEPLOYMENT REGISTERED INTO MONITORING: {rec.lifecycle_id}")
        print("=" * 95)
        print(f"  Algorithm ID       : {rec.algorithm_id} (v{rec.algorithm_version})")
        print(f"  Environment        : {rec.environment_id}")
        print(f"  Lifecycle Status   : {rec.lifecycle_status.value}")
        print("=" * 95)

    elif args.command == "lifecycle-status":
        lid = getattr(args, "flag_lifecycle_id", None) or getattr(args, "lifecycle_id", None)
        if not lid:
            print("Error: Lifecycle ID must be provided.")
            sys.exit(1)
        from src.services.model_lifecycle_service import ModelLifecycleService
        from src.ml.model_lifecycle.lifecycle_enums import LifecycleStatus
        from src.ml.model_lifecycle.lifecycle_engine import LifecycleEngine
        svc = ModelLifecycleService()
        rec = svc.get_lifecycle(lid)
        if not rec:
            print(f"Error: Model lifecycle '{lid}' not found.")
            sys.exit(1)
        if args.transition:
            try:
                target = LifecycleStatus(args.transition.upper())
                rec = LifecycleEngine.transition_lifecycle(rec, target, args.reason)
                svc.store.save_lifecycle_record(rec)
            except Exception as e:
                print(f"Error: {e}")
                sys.exit(1)
        if args.json:
            import json
            print(json.dumps(rec.model_dump(), indent=2))
            return
        print(f"Lifecycle Status for {lid}: {rec.lifecycle_status.value}")

    elif args.command == "lifecycle-health":
        lid = getattr(args, "flag_lifecycle_id", None) or getattr(args, "lifecycle_id", None)
        if not lid:
            print("Error: Lifecycle ID must be provided.")
            sys.exit(1)
        from src.services.model_lifecycle_service import ModelLifecycleService
        svc = ModelLifecycleService()
        health = svc.evaluate_health(lid)
        if args.json:
            import json
            print(json.dumps(health.model_dump(), indent=2))
            return
        print("=" * 95)
        print(f" MULTI-DIMENSIONAL MODEL HEALTH: {lid}")
        print("=" * 95)
        print(f"  Overall Status     : {health.overall_status.value}")
        print(f"  Data Quality       : {health.data_quality_status.value}")
        print(f"  Distribution Drift : {health.drift_status.value}")
        print(f"  Performance Status : {health.performance_status.value}")
        print(f"  Operations Telemetry: {health.operational_status.value}")
        print(f"  Incident Status    : {health.incident_status.value}")
        print("=" * 95)

    elif args.command == "lifecycle-drift":
        lid = getattr(args, "flag_lifecycle_id", None) or getattr(args, "lifecycle_id", None)
        if not lid:
            print("Error: Lifecycle ID must be provided.")
            sys.exit(1)
        from src.services.model_lifecycle_service import ModelLifecycleService
        from src.ml.model_lifecycle.lifecycle_enums import DriftMethod
        svc = ModelLifecycleService()
        dummy_current = {"sample_size": 100, "distribution": [10.0, 15.0, 25.0, 30.0, 20.0]}
        res = svc.evaluate_drift(
            lifecycle_id=lid,
            feature_name=args.feature,
            current_data=dummy_current,
            method=DriftMethod(args.method.upper()),
            threshold=args.threshold,
        )
        if args.json:
            import json
            print(json.dumps(res.model_dump(), indent=2))
            return
        print(f"Drift Evaluation: {res.feature_name} -> {res.drift_result.value} (stat={res.statistic}, thresh={res.threshold})")

    elif args.command == "lifecycle-data-quality":
        lid = getattr(args, "flag_lifecycle_id", None) or getattr(args, "lifecycle_id", None)
        if not lid:
            print("Error: Lifecycle ID must be provided.")
            sys.exit(1)
        from src.services.model_lifecycle_service import ModelLifecycleService
        svc = ModelLifecycleService()
        dummy_obs = {"sample_size": 100, "null_rate": 0.02, "duplicate_rate": 0.01, "schema_violation_rate": 0.0, "outlier_rate": 0.03}
        results = svc.evaluate_quality(lid, dummy_obs)
        if args.json:
            import json
            print(json.dumps([q.model_dump() for q in results], indent=2))
            return
        print("=" * 80)
        print(f" DATA QUALITY MONITORING: {lid}")
        print("=" * 80)
        for q in results:
            print(f"  * {q.dimension:<20} : {q.status.value:<10} | {q.details}")
        print("=" * 80)

    elif args.command == "lifecycle-performance":
        lid = getattr(args, "flag_lifecycle_id", None) or getattr(args, "lifecycle_id", None)
        if not lid:
            print("Error: Lifecycle ID must be provided.")
            sys.exit(1)
        from src.services.model_lifecycle_service import ModelLifecycleService
        svc = ModelLifecycleService()
        res = svc.evaluate_performance(
            lifecycle_id=lid,
            task_type=args.task_type,
            metric_name=args.metric,
            current_value=args.value,
            sample_size=args.samples,
        )
        if args.json:
            import json
            print(json.dumps(res.model_dump(), indent=2))
            return
        print(f"Performance Monitoring: {res.metric_name} -> {res.degradation_status.value} (current={res.current_value}, baseline={res.baseline_value})")

    elif args.command == "lifecycle-operations":
        lid = getattr(args, "flag_lifecycle_id", None) or getattr(args, "lifecycle_id", None)
        if not lid:
            print("Error: Lifecycle ID must be provided.")
            sys.exit(1)
        from src.services.model_lifecycle_service import ModelLifecycleService
        svc = ModelLifecycleService()
        dummy_telemetry = {"latency_p99": 45.0, "error_rate": 0.001, "memory_mb": 1024.0, "availability": 0.999}
        results = svc.evaluate_operational_telemetry(lid, dummy_telemetry)
        if args.json:
            import json
            print(json.dumps([o.model_dump() for o in results], indent=2))
            return
        print("=" * 80)
        print(f" OPERATIONAL TELEMETRY: {lid}")
        print("=" * 80)
        for o in results:
            print(f"  * {o.dimension:<16} : {o.status.value:<10} | {o.details}")
        print("=" * 80)

    elif args.command == "lifecycle-alerts":
        lid = getattr(args, "flag_lifecycle_id", None) or getattr(args, "lifecycle_id", None)
        if not lid:
            print("Error: Lifecycle ID must be provided.")
            sys.exit(1)
        from src.services.model_lifecycle_service import ModelLifecycleService
        svc = ModelLifecycleService()
        rec = svc.get_lifecycle(lid)
        if not rec:
            print(f"Error: Model lifecycle '{lid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps([a.model_dump() for a in rec.alerts], indent=2))
            return
        print("=" * 95)
        print(f" MONITORING ALERTS ({len(rec.alerts)}): {lid}")
        print("=" * 95)
        if not rec.alerts:
            print("  Zero active alerts.")
        else:
            for a in rec.alerts:
                print(f"  * [{a.severity.value}] {a.title} ({a.status.value}, {a.occurrence_count}x) : {a.description}")
        print("=" * 95)

    elif args.command == "lifecycle-incidents":
        lid = getattr(args, "flag_lifecycle_id", None) or getattr(args, "lifecycle_id", None)
        if not lid:
            print("Error: Lifecycle ID must be provided.")
            sys.exit(1)
        from src.services.model_lifecycle_service import ModelLifecycleService
        from src.ml.model_lifecycle.lifecycle_enums import IncidentSeverity
        svc = ModelLifecycleService()
        if args.title:
            inc = svc.create_incident(
                lifecycle_id=lid,
                title=args.title,
                severity=IncidentSeverity(args.severity.upper()),
            )
            print(f"Opened Incident: {inc.incident_id} [{inc.severity.value}] - {inc.title}")
            return
        rec = svc.get_lifecycle(lid)
        if not rec:
            print(f"Error: Model lifecycle '{lid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps([i.model_dump() for i in rec.incidents], indent=2))
            return
        print("=" * 95)
        print(f" PRODUCTION MODEL INCIDENTS ({len(rec.incidents)}): {lid}")
        print("=" * 95)
        if not rec.incidents:
            print("  No active incidents.")
        else:
            for i in rec.incidents:
                print(f"  * [{i.severity.value}] {i.incident_id[:8]} - {i.title} ({i.status.value}, Root Cause: {i.root_cause_status.value})")
        print("=" * 95)

    elif args.command == "lifecycle-snapshot":
        lid = getattr(args, "flag_lifecycle_id", None) or getattr(args, "lifecycle_id", None)
        if not lid:
            print("Error: Lifecycle ID must be provided.")
            sys.exit(1)
        from src.services.model_lifecycle_service import ModelLifecycleService
        svc = ModelLifecycleService()
        snap = svc.create_snapshot(lid)
        if args.json:
            import json
            print(json.dumps(snap.model_dump(), indent=2))
            return
        print("=" * 95)
        print(f" IMMUTABLE LIFECYCLE MONITORING SNAPSHOT: {snap.snapshot_id}")
        print("=" * 95)
        print(f"  Lifecycle ID        : {snap.lifecycle_id}")
        print(f"  Snapshot SHA-256    : {snap.snapshot_hash}")
        print(f"  Created At          : {snap.created_at}")
        print("=" * 95)

    # =========================================================================
    # PHASE 32: CONTINUOUS IMPROVEMENT & MODEL CHANGE INTELLIGENCE HANDLERS
    # =========================================================================

    elif args.command == "change-list":
        from src.services.model_change_service import ModelChangeService
        svc = ModelChangeService()
        items = svc.list_change_requests(status=args.status, lifecycle_id=args.lifecycle_id, priority=args.priority)
        if args.json:
            import json
            print(json.dumps([r.model_dump() for r in items], indent=2))
            return
        print("=" * 95)
        print(f" MODEL CHANGE REQUESTS ({len(items)})")
        print("=" * 95)
        if not items:
            print("  No change requests found.")
        else:
            for r in items:
                print(f"  * {r.change_request_id:<12} [{r.priority.value:<6}] Status: {r.change_status.value:<18} | {r.problem_statement}")
        print("=" * 95)

    elif args.command == "change-show":
        cid = getattr(args, "flag_change_id", None) or getattr(args, "change_id", None)
        if not cid:
            print("Error: Change Request ID must be provided.")
            sys.exit(1)
        from src.services.model_change_service import ModelChangeService
        svc = ModelChangeService()
        req = svc.get_change_request(cid)
        if not req:
            print(f"Error: Model change request '{cid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(req.model_dump(), indent=2))
            return
        print("=" * 95)
        print(f" MODEL CHANGE REQUEST: {req.change_request_id}")
        print("=" * 95)
        print(f"  Lifecycle ID      : {req.lifecycle_id}")
        print(f"  Deployment ID     : {req.deployment_id}")
        print(f"  Model Version     : {req.current_model_version}")
        print(f"  Change Status     : {req.change_status.value}")
        print(f"  Priority          : {req.priority.value} ({req.priority_source.value})")
        print(f"  Trigger Type      : {req.trigger_type.value}")
        print(f"  Problem Statement : {req.problem_statement}")
        print(f"  Change Type       : {req.change_type.value} (Scope: {req.change_scope.value})")
        print("=" * 95)

    elif args.command == "change-create":
        from src.services.model_change_service import ModelChangeService
        svc = ModelChangeService()
        req = svc.create_change_request(
            lifecycle_id=args.lifecycle_id,
            deployment_id=args.deployment_id,
            current_model_version=args.model_version,
            trigger_type=args.trigger_type,
            observation=args.observation,
            problem_statement=args.problem,
            priority=args.priority,
            evidence_items=[{
                "metric_or_dimension": "telemetry_metric",
                "observation": args.observation,
                "current_value": 0.82,
            }],
        )
        if args.json:
            import json
            print(json.dumps(req.model_dump(), indent=2))
            return
        print(f"Created Change Request: {req.change_request_id} (Status: {req.change_status.value}, Priority: {req.priority.value})")

    elif args.command == "change-validate":
        cid = getattr(args, "flag_change_id", None) or getattr(args, "change_id", None)
        if not cid:
            print("Error: Change Request ID must be provided.")
            sys.exit(1)
        from src.services.model_change_service import ModelChangeService
        svc = ModelChangeService()
        req = svc.get_change_request(cid)
        if not req:
            print(f"Error: Model change request '{cid}' not found.")
            sys.exit(1)
        is_frozen = req.freeze.is_frozen if req.freeze else False
        has_conflicts = req.conflicts.has_conflicts if req.conflicts else False
        res = {
            "change_request_id": cid,
            "status": req.change_status.value,
            "is_frozen": is_frozen,
            "has_conflicts": has_conflicts,
            "is_valid": (not is_frozen and not has_conflicts),
        }
        if args.json:
            import json
            print(json.dumps(res, indent=2))
            return
        print(f"Validation for {cid}: {'VALID' if res['is_valid'] else 'BLOCKED/INVALID'} (Status: {res['status']})")

    elif args.command == "change-evidence":
        cid = getattr(args, "flag_change_id", None) or getattr(args, "change_id", None)
        if not cid:
            print("Error: Change Request ID must be provided.")
            sys.exit(1)
        from src.services.model_change_service import ModelChangeService
        svc = ModelChangeService()
        req = svc.get_change_request(cid)
        if not req:
            print(f"Error: Model change request '{cid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps([e.model_dump() for e in req.evidence_links], indent=2))
            return
        print("=" * 95)
        print(f" CHANGE EVIDENCE LINKS ({len(req.evidence_links)}): {cid}")
        print("=" * 95)
        for e in req.evidence_links:
            print(f"  * [{e.source_phase}] {e.metric_or_dimension:<20} : {e.observation} (delta: {e.difference})")
        print("=" * 95)

    elif args.command == "change-hypotheses":
        cid = getattr(args, "flag_change_id", None) or getattr(args, "change_id", None)
        if not cid:
            print("Error: Change Request ID must be provided.")
            sys.exit(1)
        from src.services.model_change_service import ModelChangeService
        svc = ModelChangeService()
        req = svc.get_change_request(cid)
        if not req:
            print(f"Error: Model change request '{cid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps([h.model_dump() for h in req.hypotheses], indent=2))
            return
        print("=" * 95)
        print(f" CHANGE HYPOTHESES ({len(req.hypotheses)}): {cid}")
        print("=" * 95)
        for h in req.hypotheses:
            print(f"  * [{h.hypothesis_type.value}] Status: {h.status.value:<10} | {h.rationale}")
        print("=" * 95)

    elif args.command == "change-eligibility":
        cid = getattr(args, "flag_change_id", None) or getattr(args, "change_id", None)
        if not cid:
            print("Error: Change Request ID must be provided.")
            sys.exit(1)
        from src.services.model_change_service import ModelChangeService
        svc = ModelChangeService()
        req = svc.get_change_request(cid)
        if not req:
            print(f"Error: Model change request '{cid}' not found.")
            sys.exit(1)
        res = {
            "change_request_id": cid,
            "retraining_eligibility": req.retraining_eligibility.value if req.retraining_eligibility else "UNKNOWN",
            "is_frozen": req.freeze.is_frozen if req.freeze else False,
            "has_conflicts": req.conflicts.has_conflicts if req.conflicts else False,
        }
        if args.json:
            import json
            print(json.dumps(res, indent=2))
            return
        print(f"Retraining Eligibility for {cid}: {res['retraining_eligibility']}")

    elif args.command == "change-plan":
        cid = getattr(args, "flag_change_id", None) or getattr(args, "change_id", None)
        if not cid:
            print("Error: Change Request ID must be provided.")
            sys.exit(1)
        from src.services.model_change_service import ModelChangeService
        svc = ModelChangeService()
        req = svc.get_change_request(cid)
        if not req or not req.retraining_plan:
            print(f"Error: Retraining plan not found for '{cid}'.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(req.retraining_plan.model_dump(), indent=2))
            return
        plan = req.retraining_plan
        print("=" * 95)
        print(f" RETRAINING & IMPROVEMENT PLAN: {plan.plan_id}")
        print("=" * 95)
        print(f"  Objective            : {plan.objective}")
        print(f"  Change Type          : {plan.change_type.value}")
        print(f"  Change Scope         : {plan.change_scope.value}")
        print(f"  Expected Improvement : {plan.expected_improvement_statement}")
        if plan.experiment_spec:
            print(f"  P28 Experiment Spec  : {plan.experiment_spec.spec_id} (Executed by P32: {plan.experiment_spec.is_executed_by_p32})")
        print("=" * 95)

    elif args.command == "change-risks":
        cid = getattr(args, "flag_change_id", None) or getattr(args, "change_id", None)
        if not cid:
            print("Error: Change Request ID must be provided.")
            sys.exit(1)
        from src.services.model_change_service import ModelChangeService
        svc = ModelChangeService()
        req = svc.get_change_request(cid)
        if not req:
            print(f"Error: Model change request '{cid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps([r.model_dump() for r in req.risks], indent=2))
            return
        print("=" * 95)
        print(f" MODEL CHANGE RISKS ({len(req.risks)}): {cid}")
        print("=" * 95)
        for r in req.risks:
            print(f"  * [{r.category.value}] Level: {r.risk_level.value:<8} | {r.description}")
        print("=" * 95)

    elif args.command == "change-impact":
        cid = getattr(args, "flag_change_id", None) or getattr(args, "change_id", None)
        if not cid:
            print("Error: Change Request ID must be provided.")
            sys.exit(1)
        from src.services.model_change_service import ModelChangeService
        svc = ModelChangeService()
        req = svc.get_change_request(cid)
        if not req or not req.impact:
            print(f"Error: Impact evaluation not found for '{cid}'.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(req.impact.model_dump(), indent=2))
            return
        imp = req.impact
        print("=" * 95)
        print(f" CHANGE IMPACT FOOTPRINT: {cid}")
        print("=" * 95)
        print(f"  Affected Models      : {', '.join(imp.affected_models)}")
        print(f"  Affected Features    : {', '.join(imp.affected_features) if imp.affected_features else 'None'}")
        print(f"  Affected Datasets    : {', '.join(imp.affected_datasets)}")
        print(f"  Governance Impact    : {imp.governance_impact}")
        print("=" * 95)

    elif args.command == "change-approve":
        cid = getattr(args, "flag_change_id", None) or getattr(args, "change_id", None)
        if not cid:
            print("Error: Change Request ID must be provided.")
            sys.exit(1)
        from src.services.model_change_service import ModelChangeService
        svc = ModelChangeService()
        req = svc.approve_change_request(
            change_request_id=cid,
            decision_maker=args.reviewer,
            rationale=args.reason,
            decision=args.decision,
        )
        if args.json:
            import json
            print(json.dumps(req.approval.model_dump() if req.approval else {}, indent=2))
            return
        print(f"Recorded Approval Decision for {cid}: {args.decision} by {args.reviewer}")

    elif args.command == "change-snapshot":
        cid = getattr(args, "flag_change_id", None) or getattr(args, "change_id", None)
        if not cid:
            print("Error: Change Request ID must be provided.")
            sys.exit(1)
        from src.services.model_change_service import ModelChangeService
        svc = ModelChangeService()
        snap = svc.create_snapshot(cid)
        if args.json:
            import json
            print(json.dumps(snap.model_dump(), indent=2))
            return
        print("=" * 95)
        print(f" IMMUTABLE CHANGE REQUEST SNAPSHOT: {snap.snapshot_id}")
        print("=" * 95)
        print(f"  Change Request ID   : {snap.change_request_id}")
        print(f"  Digest SHA-256      : {snap.digest_sha256}")
        print(f"  Created At          : {snap.created_at}")
        print("=" * 95)

    # =========================================================================
    # PHASE 33: CHANGE VALIDATION & RELEASE INTELLIGENCE HANDLERS (12 Canonical)
    # =========================================================================

    elif args.command == "validation-list":
        from src.services.model_validation_service import ModelValidationService
        svc = ModelValidationService()
        items = svc.list_validations(status=args.status, change_request_id=args.change_id)
        if args.json:
            import json
            print(json.dumps([v.model_dump() for v in items], indent=2))
            return
        print("=" * 95)
        print(f" CHANGE VALIDATION RECORDS ({len(items)})")
        print("=" * 95)
        if not items:
            print("  No validation records found.")
        else:
            for v in items:
                print(f"  * {v.validation_id:<14} [Release: {v.actual_release_id:<12}] Status: {v.status.value:<18} | Model: {v.actual_model_version}")
        print("=" * 95)

    elif args.command == "validation-show":
        vid = getattr(args, "flag_val_id", None) or getattr(args, "validation_id", None)
        if not vid:
            print("Error: Validation ID must be provided.")
            sys.exit(1)
        from src.services.model_validation_service import ModelValidationService
        svc = ModelValidationService()
        rec = svc.get_validation(vid)
        if not rec:
            print(f"Error: Change validation record '{vid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(rec.model_dump(), indent=2))
            return
        print("=" * 95)
        print(f" CHANGE VALIDATION RECORD: {rec.validation_id}")
        print("=" * 95)
        print(f"  Change Request ID   : {rec.change_request_id}")
        print(f"  Selection ID        : {rec.selection_id}")
        print(f"  Release ID          : {rec.actual_release_id} (Version: {rec.actual_model_version})")
        print(f"  Validation Status   : {rec.status.value}")
        print(f"  Baseline Type       : {rec.baseline_type.value}")
        print(f"  Acceptance Criteria : {len(rec.acceptance_criteria)} defined")
        print(f"  Regressions Found   : {len(rec.regression_findings)}")
        print(f"  Human Decision      : {rec.human_decision.decision.value if rec.human_decision else 'NOT_DECIDED'}")
        print("=" * 95)

    elif args.command == "validation-create":
        from src.services.model_validation_service import ModelValidationService
        svc = ModelValidationService()
        feats = [f.strip() for f in args.features.split(",") if f.strip()]
        rec = svc.create_validation(
            change_request_id=args.change_id,
            selection_id=args.selection_id,
            approval_id=args.approval_id,
            actual_release_id=args.release_id,
            actual_model_version=args.model_version,
            actual_dataset_version=args.dataset_version,
            actual_feature_schema=feats,
            baseline_type=args.baseline_type,
            baseline_version=args.baseline_version,
            target_metric=args.target_metric,
        )
        if args.json:
            import json
            print(json.dumps(rec.model_dump(), indent=2))
            return
        print(f"Created Change Validation Record: {rec.validation_id} [Status: {rec.status.value}]")

    elif args.command == "validation-validate":
        vid = getattr(args, "flag_val_id", None) or getattr(args, "validation_id", None)
        if not vid:
            print("Error: Validation ID must be provided.")
            sys.exit(1)
        from src.services.model_validation_service import ModelValidationService
        svc = ModelValidationService()
        rec = svc.get_validation(vid)
        if not rec:
            print(f"Error: Change validation record '{vid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps({
                "validation_id": rec.validation_id,
                "status": rec.status.value,
                "identity_checks": [ic.model_dump() for ic in rec.identity_checks],
                "security_results": [s.model_dump() for s in rec.security_results],
                "data_quality_results": [dq.model_dump() for dq in rec.data_quality_results],
            }, indent=2))
            return
        print("=" * 95)
        print(f" VALIDATION INTEGRITY CHECKS: {vid} [{rec.status.value}]")
        print("=" * 95)
        for ic in rec.identity_checks:
            print(f"  Identity [{ic.component:<18}]: {ic.match_status.value:<8} | {ic.notes}")
        for s in rec.security_results:
            print(f"  Security [{s.check_name:<18}]: {s.status.value:<8} | {s.details}")
        print("=" * 95)

    elif args.command == "validation-release":
        vid = getattr(args, "flag_val_id", None) or getattr(args, "validation_id", None)
        if not vid:
            print("Error: Validation ID must be provided.")
            sys.exit(1)
        from src.services.model_validation_service import ModelValidationService
        svc = ModelValidationService()
        rec = svc.get_validation(vid)
        if not rec:
            print(f"Error: Change validation record '{vid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps({
                "release_contract": rec.release_contract.model_dump() if rec.release_contract else None,
                "identity_checks": [ic.model_dump() for ic in rec.identity_checks],
            }, indent=2))
            return
        print("=" * 95)
        print(f" RELEASE CONTRACT & IDENTITY: {vid}")
        print("=" * 95)
        if rec.release_contract:
            rc = rec.release_contract
            print(f"  Approved Model ID   : {rc.approved_model_id} (v{rc.approved_model_version})")
            print(f"  Approved Dataset    : {rc.approved_dataset_version}")
            print(f"  Intended Objective  : {rc.intended_objective}")
        print("=" * 95)

    elif args.command == "validation-baseline":
        vid = getattr(args, "flag_val_id", None) or getattr(args, "validation_id", None)
        if not vid:
            print("Error: Validation ID must be provided.")
            sys.exit(1)
        from src.services.model_validation_service import ModelValidationService
        svc = ModelValidationService()
        rec = svc.get_validation(vid)
        if not rec:
            print(f"Error: Change validation record '{vid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps({
                "baseline_type": rec.baseline_type.value,
                "baseline_version": rec.baseline_version,
            }, indent=2))
            return
        print(f"Baseline for {vid}: Type={rec.baseline_type.value}, Version={rec.baseline_version}")

    elif args.command == "validation-criteria":
        vid = getattr(args, "flag_val_id", None) or getattr(args, "validation_id", None)
        if not vid:
            print("Error: Validation ID must be provided.")
            sys.exit(1)
        from src.services.model_validation_service import ModelValidationService
        svc = ModelValidationService()
        rec = svc.get_validation(vid)
        if not rec:
            print(f"Error: Change validation record '{vid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps([c.model_dump() for c in rec.acceptance_criteria], indent=2))
            return
        print("=" * 95)
        print(f" ACCEPTANCE CRITERIA ({len(rec.acceptance_criteria)}): {vid}")
        print("=" * 95)
        for c in rec.acceptance_criteria:
            print(f"  * {c.name:<30} [{c.status.value:<14}] | {c.evaluation_rationale}")
        print("=" * 95)

    elif args.command == "validation-objectives":
        vid = getattr(args, "flag_val_id", None) or getattr(args, "validation_id", None)
        if not vid:
            print("Error: Validation ID must be provided.")
            sys.exit(1)
        from src.services.model_validation_service import ModelValidationService
        svc = ModelValidationService()
        rec = svc.get_validation(vid)
        if not rec:
            print(f"Error: Change validation record '{vid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps([o.model_dump() for o in rec.objective_results], indent=2))
            return
        print("=" * 95)
        print(f" OBJECTIVE EVALUATION: {vid}")
        print("=" * 95)
        for o in rec.objective_results:
            print(f"  * {o.target_metric:<12} Base: {o.baseline_value} -> Observed: {o.observed_value} (Delta: {o.delta}) | Status: {o.criterion_status.value} | Causality: {o.causality_status.value}")
        print("=" * 95)

    elif args.command == "validation-performance":
        vid = getattr(args, "flag_val_id", None) or getattr(args, "validation_id", None)
        if not vid:
            print("Error: Validation ID must be provided.")
            sys.exit(1)
        from src.services.model_validation_service import ModelValidationService
        svc = ModelValidationService()
        rec = svc.get_validation(vid)
        if not rec:
            print(f"Error: Change validation record '{vid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps({
                "objective_results": [o.model_dump() for o in rec.objective_results],
                "evidence_links": [e.model_dump() for e in rec.evidence_links],
            }, indent=2))
            return
        print(f"Performance for {vid}: {len(rec.objective_results)} objective results, {len(rec.evidence_links)} evidence items.")

    elif args.command == "validation-regressions":
        vid = getattr(args, "flag_val_id", None) or getattr(args, "validation_id", None)
        if not vid:
            print("Error: Validation ID must be provided.")
            sys.exit(1)
        from src.services.model_validation_service import ModelValidationService
        svc = ModelValidationService()
        rec = svc.get_validation(vid)
        if not rec:
            print(f"Error: Change validation record '{vid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps([r.model_dump() for r in rec.regression_findings], indent=2))
            return
        print("=" * 95)
        print(f" REGRESSION SCAN FINDINGS ({len(rec.regression_findings)}): {vid}")
        print("=" * 95)
        if not rec.regression_findings:
            print("  No regressions detected.")
        else:
            for r in rec.regression_findings:
                print(f"  ! [{r.category.value:<25}] {r.metric_or_dimension:<15} Severity: {r.regression_severity:<8} | {r.description}")
        print("=" * 95)

    elif args.command == "validation-decide":
        vid = getattr(args, "flag_val_id", None) or getattr(args, "validation_id", None)
        if not vid:
            print("Error: Validation ID must be provided.")
            sys.exit(1)
        from src.services.model_validation_service import ModelValidationService
        svc = ModelValidationService()
        rec = svc.record_decision(
            validation_id=vid,
            decision_maker=args.reviewer,
            decision=args.decision,
            reason=args.reason,
        )
        if args.json:
            import json
            print(json.dumps(rec.human_decision.model_dump() if rec.human_decision else {}, indent=2))
            return
        print(f"Recorded Human Validation Decision for {vid}: {args.decision} by {args.reviewer}")

    elif args.command == "validation-snapshot":
        vid = getattr(args, "flag_val_id", None) or getattr(args, "validation_id", None)
        if not vid:
            print("Error: Validation ID must be provided.")
            sys.exit(1)
        from src.services.model_validation_service import ModelValidationService
        svc = ModelValidationService()
        snap = svc.create_snapshot(vid)
        if args.json:
            import json
            print(json.dumps(snap.model_dump(), indent=2))
            return
        print("=" * 95)
        print(f" IMMUTABLE CHANGE VALIDATION SNAPSHOT: {snap.snapshot_id}")
        print("=" * 95)
        print(f"  Validation ID       : {snap.validation_id}")
        print(f"  Digest SHA-256      : {snap.digest_sha256}")
        print(f"  Created At          : {snap.created_at}")
        print("=" * 95)

    # =======================================================================
    # PHASE 34: MODEL FLEET & PORTFOLIO INTELLIGENCE COMMAND HANDLERS
    # =======================================================================

    elif args.command == "fleet-list":
        from src.services.model_fleet_service import ModelFleetService
        svc = ModelFleetService()
        fleets = svc.list_fleets()
        if args.json:
            import json
            print(json.dumps([f.model_dump() for f in fleets], indent=2))
            return
        print("=" * 95)
        print(" MODEL FLEETS & PORTFOLIO REGISTRY")
        print("=" * 95)
        if not fleets:
            print("  No model fleets registered.")
        else:
            print(f"  {'Fleet ID':<18} | {'Name':<28} | {'Models':<8} | {'Status':<10} | {'Created At':<20}")
            print("  " + "-" * 90)
            for fl in fleets:
                print(f"  {fl.fleet_id:<18} | {fl.fleet_name:<28} | {len(fl.models):<8} | {fl.status.value:<10} | {fl.created_at[:19]}")
        print("=" * 95)

    elif args.command == "fleet-show":
        fid = getattr(args, "flag_fleet_id", None) or getattr(args, "fleet_id", None)
        if not fid:
            print("Error: Fleet ID must be provided.")
            sys.exit(1)
        from src.services.model_fleet_service import ModelFleetService
        svc = ModelFleetService()
        fl = svc.get_fleet(fid)
        if not fl:
            print(f"Error: Model fleet '{fid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(fl.model_dump(), indent=2))
            return
        print("=" * 95)
        print(f" MODEL FLEET DETAILS: {fl.fleet_id} ({fl.fleet_name})")
        print("=" * 95)
        print(f"  Description       : {fl.description or 'N/A'}")
        print(f"  Status            : {fl.status.value}")
        print(f"  Total Models      : {len(fl.models)}")
        print(f"  Business Domains  : {', '.join(fl.business_domains) if fl.business_domains else 'None'}")
        print(f"  Products          : {', '.join(fl.products) if fl.products else 'None'}")
        print(f"  Shared Resources  : {len(fl.shared_resources)}")
        print(f"  Portfolio Risks   : {len(fl.fleet_risks)}")
        print(f"  Findings          : {len(fl.fleet_findings)}")
        print("=" * 95)

    elif args.command == "fleet-create":
        from src.services.model_fleet_service import ModelFleetService
        svc = ModelFleetService()
        fl = svc.create_fleet(
            fleet_name=args.name,
            description=args.description,
            fleet_id=args.fleet_id,
        )
        if args.json:
            import json
            print(json.dumps(fl.model_dump(), indent=2))
            return
        print(f"Created Model Fleet '{fl.fleet_name}' with ID: {fl.fleet_id}")

    elif args.command == "fleet-validate":
        fid = getattr(args, "flag_fleet_id", None) or getattr(args, "fleet_id", None)
        if not fid:
            print("Error: Fleet ID must be provided.")
            sys.exit(1)
        from src.services.model_fleet_service import ModelFleetService
        svc = ModelFleetService()
        fl = svc.get_fleet(fid)
        if not fl:
            print(f"Error: Model fleet '{fid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(fl.health_dimensions.model_dump() if fl.health_dimensions else {}, indent=2))
            return
        print("=" * 95)
        print(f" FLEET VALIDATION REPORT: {fl.fleet_id}")
        print("=" * 95)
        if fl.health_dimensions:
            hd = fl.health_dimensions
            print(f"  Inventory Health    : {hd.inventory_health.value}")
            print(f"  Lifecycle Health    : {hd.lifecycle_health.value}")
            print(f"  Governance Health   : {hd.governance_health.value}")
            print(f"  Monitoring Coverage : {hd.monitoring_coverage.value}")
            print(f"  Ownership Coverage  : {hd.ownership_coverage.value}")
            print(f"  Evidence Health     : {hd.evidence_health.value}")
            print(f"  Models with Gaps    : {hd.models_with_gaps}")
        print("=" * 95)

    elif args.command == "fleet-models":
        fid = getattr(args, "flag_fleet_id", None) or getattr(args, "fleet_id", None)
        if not fid:
            print("Error: Fleet ID must be provided.")
            sys.exit(1)
        from src.services.model_fleet_service import ModelFleetService
        svc = ModelFleetService()
        fl = svc.get_fleet(fid)
        if not fl:
            print(f"Error: Model fleet '{fid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps([m.model_dump() for m in fl.models], indent=2))
            return
        print("=" * 95)
        print(f" FLEET MODEL INVENTORY: {fl.fleet_id}")
        print("=" * 95)
        if not fl.models:
            print("  No models in fleet inventory.")
        else:
            print(f"  {'Model ID':<16} | {'Name':<24} | {'Ver':<6} | {'Lifecycle':<12} | {'Criticality':<10}")
            print("  " + "-" * 90)
            for m in fl.models:
                print(f"  {m.model_id:<16} | {m.model_name:<24} | {m.model_version:<6} | {m.lifecycle_state.value:<12} | {m.criticality_state.value:<10}")
        print("=" * 95)

    elif args.command == "fleet-owners":
        fid = getattr(args, "flag_fleet_id", None) or getattr(args, "fleet_id", None)
        if not fid:
            print("Error: Fleet ID must be provided.")
            sys.exit(1)
        from src.services.model_fleet_service import ModelFleetService
        svc = ModelFleetService()
        fl = svc.get_fleet(fid)
        if not fl:
            print(f"Error: Model fleet '{fid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps([o.model_dump() for o in fl.owners], indent=2))
            return
        print("=" * 95)
        print(f" FLEET OWNERSHIP MATRIX: {fl.fleet_id}")
        print("=" * 95)
        if not fl.owners:
            print("  No recorded ownership entries.")
        else:
            print(f"  {'Role':<18} | {'Owner ID':<16} | {'Name':<22} | {'Status':<14} | {'Team':<12}")
            print("  " + "-" * 90)
            for o in fl.owners:
                print(f"  {o.role.value:<18} | {o.owner_id:<16} | {o.owner_name:<22} | {o.status.value:<14} | {o.team or 'N/A':<12}")
        print("=" * 95)

    elif args.command == "fleet-lifecycle":
        fid = getattr(args, "flag_fleet_id", None) or getattr(args, "fleet_id", None)
        if not fid:
            print("Error: Fleet ID must be provided.")
            sys.exit(1)
        from src.services.model_fleet_service import ModelFleetService
        from src.ml.model_fleet.lifecycle_aggregation import LifecycleAggregationEngine
        svc = ModelFleetService()
        fl = svc.get_fleet(fid)
        if not fl:
            print(f"Error: Model fleet '{fid}' not found.")
            sys.exit(1)
        counts = LifecycleAggregationEngine.aggregate_lifecycle_states(fl.models)
        if args.json:
            import json
            print(json.dumps(counts, indent=2))
            return
        print("=" * 95)
        print(f" FLEET LIFECYCLE AGGREGATION: {fl.fleet_id}")
        print("=" * 95)
        for st, c in counts.items():
            if c > 0:
                print(f"  * {st:<18} : {c} models")
        print("=" * 95)

    elif args.command == "fleet-dependencies":
        fid = getattr(args, "flag_fleet_id", None) or getattr(args, "fleet_id", None)
        if not fid:
            print("Error: Fleet ID must be provided.")
            sys.exit(1)
        from src.services.model_fleet_service import ModelFleetService
        svc = ModelFleetService()
        fl = svc.get_fleet(fid)
        if not fl:
            print(f"Error: Model fleet '{fid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps([d.model_dump() for d in fl.dependencies], indent=2))
            return
        print("=" * 95)
        print(f" FLEET DEPENDENCY GRAPH: {fl.fleet_id}")
        print("=" * 95)
        if not fl.dependencies:
            print("  No recorded dependencies in fleet.")
        else:
            for d in fl.dependencies:
                print(f"  -> {d.source_model_id} --[{d.dependency_type.value}]--> {d.target_asset_name} ({d.relationship_status.value})")
        print("=" * 95)

    elif args.command == "fleet-governance":
        fid = getattr(args, "flag_fleet_id", None) or getattr(args, "fleet_id", None)
        if not fid:
            print("Error: Fleet ID must be provided.")
            sys.exit(1)
        from src.services.model_fleet_service import ModelFleetService
        svc = ModelFleetService()
        fl = svc.get_fleet(fid)
        if not fl:
            print(f"Error: Model fleet '{fid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps([cm.model_dump() for cm in fl.coverage_matrices], indent=2))
            return
        print("=" * 95)
        print(f" FLEET GOVERNANCE COVERAGE: {fl.fleet_id}")
        print("=" * 95)
        for cm in fl.coverage_matrices:
            gap_str = "GAPS: " + ", ".join(cm.missing_layers) if cm.has_governance_gaps else "COMPLETE"
            print(f"  * Model {cm.model_id:<16} | Status: {gap_str}")
        print("=" * 95)

    elif args.command == "fleet-health":
        fid = getattr(args, "flag_fleet_id", None) or getattr(args, "fleet_id", None)
        if not fid:
            print("Error: Fleet ID must be provided.")
            sys.exit(1)
        from src.services.model_fleet_service import ModelFleetService
        svc = ModelFleetService()
        fl = svc.get_fleet(fid)
        if not fl:
            print(f"Error: Model fleet '{fid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(fl.health_dimensions.model_dump() if fl.health_dimensions else {}, indent=2))
            return
        print("=" * 95)
        print(f" FLEET HEALTH BREAKDOWN: {fl.fleet_id}")
        print("=" * 95)
        if fl.health_dimensions:
            hd = fl.health_dimensions
            print(f"  Total Models        : {hd.total_models}")
            print(f"  Deployed Models     : {hd.deployed_models}")
            print(f"  Inventory Health    : {hd.inventory_health.value}")
            print(f"  Lifecycle Health    : {hd.lifecycle_health.value}")
            print(f"  Governance Health   : {hd.governance_health.value}")
            print(f"  Monitoring Coverage : {hd.monitoring_coverage.value}")
            print(f"  Ownership Coverage  : {hd.ownership_coverage.value}")
            print(f"  Dependency Coverage : {hd.dependency_coverage.value}")
            print(f"  Evidence Health     : {hd.evidence_health.value}")
        print("=" * 95)

    elif args.command == "fleet-risks":
        fid = getattr(args, "flag_fleet_id", None) or getattr(args, "fleet_id", None)
        if not fid:
            print("Error: Fleet ID must be provided.")
            sys.exit(1)
        from src.services.model_fleet_service import ModelFleetService
        svc = ModelFleetService()
        fl = svc.get_fleet(fid)
        if not fl:
            print(f"Error: Model fleet '{fid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps([r.model_dump() for r in fl.fleet_risks], indent=2))
            return
        print("=" * 95)
        print(f" PORTFOLIO RISKS: {fl.fleet_id}")
        print("=" * 95)
        if not fl.fleet_risks:
            print("  No portfolio risks identified.")
        else:
            for r in fl.fleet_risks:
                print(f"  ! [{r.risk_category.value:<25}] Severity: {r.severity.value:<8} | {r.claim}")
        print("=" * 95)

    elif args.command == "fleet-snapshot":
        fid = getattr(args, "flag_fleet_id", None) or getattr(args, "fleet_id", None)
        if not fid:
            print("Error: Fleet ID must be provided.")
            sys.exit(1)
        from src.services.model_fleet_service import ModelFleetService
        svc = ModelFleetService()
        snap = svc.create_snapshot(fid)
        if args.json:
            import json
            print(json.dumps(snap.model_dump(), indent=2))
            return
        print("=" * 95)
        print(f" IMMUTABLE MODEL FLEET SNAPSHOT: {snap.snapshot_id}")
        print("=" * 95)
        print(f"  Fleet ID            : {snap.fleet_id}")
        print(f"  Digest SHA-256      : {snap.digest_sha256}")
        print(f"  Policy Version      : {snap.policy_version}")
        print(f"  Created At          : {snap.created_at}")
        print("=" * 95)

    # =========================================================================
    # PHASE 35: GOVERNANCE CLI HANDLERS (12 COMMANDS)
    # =========================================================================

    elif args.command == "governance-list":
        from src.services.governance_service import GovernanceService
        svc = GovernanceService()
        regs = svc.list_governance_registries()
        if args.json:
            import json
            print(json.dumps([r.model_dump() for r in regs], indent=2))
            return
        print("=" * 95)
        print(" AI GOVERNANCE REGISTRIES")
        print("=" * 95)
        if not regs:
            print("  No governance registries found.")
        else:
            for r in regs:
                print(f"  * [{r.governance_id}] {r.governance_name} (Scope: {r.scope.value}, Reqs: {len(r.requirements)}, Controls: {len(r.controls)})")
        print("=" * 95)

    elif args.command == "governance-show":
        gid = getattr(args, "flag_gov_id", None) or getattr(args, "governance_id", None)
        if not gid:
            print("Error: Governance Registry ID must be provided.")
            sys.exit(1)
        from src.services.governance_service import GovernanceService
        svc = GovernanceService()
        reg = svc.get_governance_registry(gid)
        if not reg:
            print(f"Error: Governance registry '{gid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(reg.model_dump(), indent=2))
            return
        print("=" * 95)
        print(f" GOVERNANCE REGISTRY: {reg.governance_name} ({reg.governance_id})")
        print("=" * 95)
        print(f"  Scope               : {reg.scope.value}")
        print(f"  Model ID            : {reg.model_id or 'N/A'}")
        print(f"  Fleet ID            : {reg.fleet_id or 'N/A'}")
        print(f"  Requirements Count  : {len(reg.requirements)}")
        print(f"  Controls Count      : {len(reg.controls)}")
        print(f"  Evidence Count      : {len(reg.evidence_records)}")
        print(f"  Assessments Count   : {len(reg.assessments)}")
        print(f"  Findings Count      : {len(reg.findings)}")
        print(f"  Reviews Count       : {len(reg.reviews)}")
        print("=" * 95)

    elif args.command == "governance-create":
        from src.services.governance_service import GovernanceService
        from src.ml.governance.governance_enums import RequirementScope
        svc = GovernanceService()
        try:
            scope = RequirementScope(args.scope)
        except Exception:
            scope = RequirementScope.MODEL_SPECIFIC
        reg = svc.create_governance_registry(
            governance_name=args.name,
            description=args.description,
            scope=scope,
            model_id=args.model_id,
            fleet_id=args.fleet_id,
        )
        if args.json:
            import json
            print(json.dumps(reg.model_dump(), indent=2))
            return
        print(f"Created governance registry '{reg.governance_id}' successfully.")

    elif args.command == "governance-validate":
        gid = getattr(args, "flag_gov_id", None) or getattr(args, "governance_id", None)
        if not gid:
            print("Error: Governance Registry ID must be provided.")
            sys.exit(1)
        from src.services.governance_service import GovernanceService
        svc = GovernanceService()
        reg = svc.get_governance_registry(gid)
        if not reg:
            print(f"Error: Governance registry '{gid}' not found.")
            sys.exit(1)
        valid = bool(reg.governance_name and reg.governance_id)
        if args.json:
            import json
            print(json.dumps({"valid": valid, "governance_id": gid}, indent=2))
            return
        print(f"Governance Registry '{gid}' validation: {'PASSED' if valid else 'FAILED'}")

    elif args.command == "governance-requirements":
        gid = getattr(args, "flag_gov_id", None) or getattr(args, "governance_id", None)
        if not gid:
            print("Error: Governance Registry ID must be provided.")
            sys.exit(1)
        from src.services.governance_service import GovernanceService
        svc = GovernanceService()
        reqs = svc.get_requirements(gid)
        if reqs is None:
            print(f"Error: Governance registry '{gid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps([r.model_dump() for r in reqs], indent=2))
            return
        print("=" * 95)
        print(f" GOVERNANCE REQUIREMENTS: {gid}")
        print("=" * 95)
        for r in reqs:
            print(f"  * [{r.requirement_id}] {r.requirement_name} (Category: {r.category.value}, Owner: {r.owner or 'UNASSIGNED'})")
        print("=" * 95)

    elif args.command == "governance-controls":
        gid = getattr(args, "flag_gov_id", None) or getattr(args, "governance_id", None)
        if not gid:
            print("Error: Governance Registry ID must be provided.")
            sys.exit(1)
        from src.services.governance_service import GovernanceService
        svc = GovernanceService()
        ctrls = svc.get_controls(gid)
        if ctrls is None:
            print(f"Error: Governance registry '{gid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps([c.model_dump() for c in ctrls], indent=2))
            return
        print("=" * 95)
        print(f" GOVERNANCE CONTROLS: {gid}")
        print("=" * 95)
        for c in ctrls:
            print(f"  * [{c.control_id}] {c.control_name} (Status: {c.implementation_status.value}, Scope: {c.scope.value})")
        print("=" * 95)

    elif args.command == "governance-assess":
        gid = getattr(args, "flag_gov_id", None) or getattr(args, "governance_id", None)
        if not gid:
            print("Error: Governance Registry ID must be provided.")
            sys.exit(1)
        from src.services.governance_service import GovernanceService
        svc = GovernanceService()
        asmts = svc.get_assessments(gid)
        if asmts is None:
            print(f"Error: Governance registry '{gid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps([a.model_dump() for a in asmts], indent=2))
            return
        print("=" * 95)
        print(f" GOVERNANCE ASSESSMENTS: {gid}")
        print("=" * 95)
        for a in asmts:
            print(f"  * Req {a.requirement_id}: {a.status.value} (Evidence count: {len(a.evidence_ids)})")
        print("=" * 95)

    elif args.command == "governance-findings":
        gid = getattr(args, "flag_gov_id", None) or getattr(args, "governance_id", None)
        if not gid:
            print("Error: Governance Registry ID must be provided.")
            sys.exit(1)
        from src.services.governance_service import GovernanceService
        svc = GovernanceService()
        fnds = svc.get_findings(gid)
        if fnds is None:
            print(f"Error: Governance registry '{gid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps([f.model_dump() for f in fnds], indent=2))
            return
        print("=" * 95)
        print(f" ADVISORY GOVERNANCE FINDINGS: {gid}")
        print("=" * 95)
        for f in fnds:
            print(f"  ! [{f.severity.value:<8}] {f.title} ({f.finding_category.value})")
        print("=" * 95)

    elif args.command == "governance-evidence":
        gid = getattr(args, "flag_gov_id", None) or getattr(args, "governance_id", None)
        if not gid:
            print("Error: Governance Registry ID must be provided.")
            sys.exit(1)
        from src.services.governance_service import GovernanceService
        svc = GovernanceService()
        evis = svc.get_evidence(gid)
        if evis is None:
            print(f"Error: Governance registry '{gid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps([e.model_dump() for e in evis], indent=2))
            return
        print("=" * 95)
        print(f" GOVERNANCE EVIDENCE RECORDS: {gid}")
        print("=" * 95)
        for e in evis:
            print(f"  * [{e.evidence_id}] Source: {e.source} | Type: {e.source_type.value} | Strength: {e.strength.value} | Freshness: {e.freshness.value}")
        print("=" * 95)

    elif args.command == "governance-review":
        gid = getattr(args, "flag_gov_id", None) or getattr(args, "governance_id", None)
        if not gid:
            print("Error: Governance Registry ID must be provided.")
            sys.exit(1)
        from src.services.governance_service import GovernanceService
        from src.ml.governance.governance_enums import ReviewDecision
        svc = GovernanceService()
        reg = svc.engine.get_registry(gid)
        if not reg:
            print(f"Error: Governance registry '{gid}' not found.")
            sys.exit(1)
        if args.reviewer and args.reason:
            try:
                dec = ReviewDecision(args.decision)
            except Exception:
                dec = ReviewDecision.ACKNOWLEDGED
            rev = reg.record_review(
                reviewer=args.reviewer,
                decision=dec,
                reason=args.reason,
            )
            svc.engine.save_registry(reg)
            if args.json:
                import json
                print(json.dumps(rev.model_dump(), indent=2))
                return
            print(f"Recorded human review decision: {rev.decision.value} by {rev.reviewer}")
        else:
            revs = reg.record.reviews
            if args.json:
                import json
                print(json.dumps([r.model_dump() for r in revs], indent=2))
                return
            print("=" * 95)
            print(f" HUMAN GOVERNANCE REVIEWS: {gid}")
            print("=" * 95)
            for r in revs:
                print(f"  * Review by {r.reviewer} ({r.reviewer_role}): {r.decision.value} at {r.reviewed_at}")
            print("=" * 95)

    elif args.command == "governance-audit":
        gid = getattr(args, "flag_gov_id", None) or getattr(args, "governance_id", None)
        if not gid:
            print("Error: Governance Registry ID must be provided.")
            sys.exit(1)
        from src.services.governance_service import GovernanceService
        svc = GovernanceService()
        pkg = svc.get_audit_view(gid)
        if not pkg:
            print(f"Error: Governance registry '{gid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(pkg.model_dump(), indent=2))
            return
        print("=" * 95)
        print(f" REPRODUCIBLE AUDIT PACKAGE: {pkg.audit_package_id}")
        print("=" * 95)
        print(f"  Package Name        : {pkg.package_name}")
        print(f"  Digest SHA-256      : {pkg.digest_sha256}")
        print(f"  Requirements Count  : {len(pkg.requirements)}")
        print(f"  Controls Count      : {len(pkg.controls)}")
        print(f"  Evidence Count      : {len(pkg.evidence_records)}")
        print(f"  Findings Count      : {len(pkg.findings)}")
        print("=" * 95)

    elif args.command == "governance-snapshot":
        gid = getattr(args, "flag_gov_id", None) or getattr(args, "governance_id", None)
        if not gid:
            print("Error: Governance Registry ID must be provided.")
            sys.exit(1)
        from src.services.governance_service import GovernanceService
        svc = GovernanceService()
        snap = svc.get_snapshot(gid)
        if not snap:
            print(f"Error: Governance registry '{gid}' not found.")
            sys.exit(1)
        if args.json:
            import json
            print(json.dumps(snap.model_dump(), indent=2))
            return
        print("=" * 95)
        print(f" IMMUTABLE GOVERNANCE SNAPSHOT: {snap.snapshot_id}")
        print("=" * 95)
        print(f"  Governance ID       : {snap.governance_id}")
        print(f"  Content Hash SHA-256: {snap.content_hash}")
        print(f"  Created At          : {snap.created_at}")
        print("=" * 95)

    elif args.command and args.command.startswith("risk-"):
        from src.ml.model_risk.risk_service import ModelRiskService
        from src.ml.model_risk.risk_enums import RiskCategory
        service = ModelRiskService()
        if args.command == "risk-list":
            result = service.list_risk_registries()
        elif args.command == "risk-create":
            if not args.name:
                print("Error: --name is required for risk-create."); sys.exit(1)
            try: category = RiskCategory(args.category)
            except ValueError: category = RiskCategory.UNKNOWN
            result = service.create_risk_registry(args.name, category, args.description, model_id=args.model_id, fleet_id=args.fleet_id).definition
        else:
            if not args.risk_id:
                print("Error: risk_id is required."); sys.exit(1)
            lookup = {"risk-show":"get_risk_registry", "risk-validate":"validate_risk", "risk-assess":"get_assessment", "risk-impact":"get_impact", "risk-scenarios":"get_scenarios", "risk-evidence":"get_evidence", "risk-controls":"get_controls", "risk-treatment":"get_treatments", "risk-review":"get_reviews", "risk-snapshot":"get_snapshot"}[args.command]
            result = getattr(service, lookup)(args.risk_id)
            if result is None:
                print(f"Error: Risk '{args.risk_id}' not found."); sys.exit(1)
        def _serialise(item):
            if isinstance(item, list): return [_serialise(x) for x in item]
            return item.model_dump() if hasattr(item, "model_dump") else item
        payload = _serialise(result)
        print(_json.dumps(payload, indent=2, default=str) if args.json else payload)
    elif args.command and args.command.startswith("incident-"):
        from src.ml.model_incident.incident_cli import IncidentCLI
        cli = IncidentCLI()
        cmd = args.command
        try:
            if cmd == "incident-list":
                result = cli.incident_list(model_id=args.model_id, fleet_id=args.fleet_id)
            elif cmd == "incident-show":
                if not args.incident_id:
                    print("Error: incident_id is required."); sys.exit(1)
                result = cli.incident_show(args.incident_id)
            elif cmd == "incident-create":
                if not args.model_id or not args.title:
                    print("Error: --model-id and --title are required for incident-create."); sys.exit(1)
                result = cli.incident_create(
                    model_id=args.model_id,
                    title=args.title,
                    description=args.description,
                    incident_type=args.incident_type,
                    severity=args.severity,
                    fleet_id=args.fleet_id,
                )
            elif cmd == "incident-validate":
                if not args.incident_id:
                    print("Error: incident_id is required."); sys.exit(1)
                result = cli.incident_validate(args.incident_id)
            elif cmd == "incident-triage":
                if not args.incident_id or not args.new_state:
                    print("Error: incident_id and --new-state are required for incident-triage."); sys.exit(1)
                result = cli.incident_triage(args.incident_id, args.new_state)
            elif cmd == "incident-assess":
                if not args.incident_id:
                    print("Error: incident_id is required."); sys.exit(1)
                result = cli.incident_assess(args.incident_id)
            elif cmd == "incident-impact":
                if not args.incident_id:
                    print("Error: incident_id is required."); sys.exit(1)
                result = cli.incident_impact(args.incident_id, domain=args.domain, severity=args.severity)
            elif cmd == "incident-investigate":
                if not args.incident_id:
                    print("Error: incident_id is required."); sys.exit(1)
                result = cli.incident_investigate(args.incident_id, investigator=args.investigator, scope=args.scope)
            elif cmd == "incident-causality":
                if not args.incident_id:
                    print("Error: incident_id is required."); sys.exit(1)
                result = cli.incident_causality(args.incident_id, causal_claim=args.causal_claim, causality_state=args.causality_state)
            elif cmd == "incident-findings":
                if not args.incident_id:
                    print("Error: incident_id is required."); sys.exit(1)
                result = cli.incident_findings(args.incident_id)
            elif cmd == "incident-review":
                if not args.incident_id:
                    print("Error: incident_id is required."); sys.exit(1)
                result = cli.incident_review(args.incident_id, reviewer=args.reviewer, decision=args.decision, reason=args.reason)
            elif cmd == "incident-snapshot":
                if not args.incident_id:
                    print("Error: incident_id is required."); sys.exit(1)
                result = cli.incident_snapshot(args.incident_id)
            else:
                print(f"Error: Unknown incident command '{cmd}'."); sys.exit(1)

            def _serialise_inc(item):
                if isinstance(item, list): return [_serialise_inc(x) for x in item]
                return item.model_dump() if hasattr(item, "model_dump") else item

            payload = _serialise_inc(result)
            print(_json.dumps(payload, indent=2, default=str) if args.json else payload)
        except Exception as exc:
            print(f"Error: {exc}")
            sys.exit(1)
    elif args.command and args.command.startswith("resilience-"):
        from src.ml.model_resilience.resilience_cli import ResilienceCLI
        cli = ResilienceCLI()
        cmd = args.command
        try:
            if cmd == "resilience-list":
                result = cli.resilience_list(model_id=args.model_id, fleet_id=args.fleet_id)
            elif cmd == "resilience-show":
                if not args.resilience_id:
                    print("Error: resilience_id is required."); sys.exit(1)
                result = cli.resilience_show(args.resilience_id)
            elif cmd == "resilience-create":
                if not args.model_id or not args.title:
                    print("Error: --model-id and --title are required for resilience-create."); sys.exit(1)
                result = cli.resilience_create(
                    model_id=args.model_id,
                    title=args.title,
                    description=args.description,
                    fleet_id=args.fleet_id,
                )
            elif cmd == "resilience-validate":
                if not args.resilience_id:
                    print("Error: resilience_id is required."); sys.exit(1)
                result = cli.resilience_validate(args.resilience_id)
            elif cmd == "resilience-scenarios":
                if not args.resilience_id:
                    print("Error: resilience_id is required."); sys.exit(1)
                result = cli.resilience_scenarios(args.resilience_id)
            elif cmd == "resilience-capabilities":
                if not args.resilience_id:
                    print("Error: resilience_id is required."); sys.exit(1)
                result = cli.resilience_capabilities(args.resilience_id)
            elif cmd == "resilience-plans":
                if not args.resilience_id:
                    print("Error: resilience_id is required."); sys.exit(1)
                result = cli.resilience_plans(args.resilience_id)
            elif cmd == "resilience-dependencies":
                if not args.resilience_id:
                    print("Error: resilience_id is required."); sys.exit(1)
                result = cli.resilience_dependencies(args.resilience_id)
            elif cmd == "resilience-tests":
                if not args.resilience_id:
                    print("Error: resilience_id is required."); sys.exit(1)
                result = cli.resilience_tests(args.resilience_id)
            elif cmd == "resilience-assess":
                if not args.resilience_id:
                    print("Error: resilience_id is required."); sys.exit(1)
                result = cli.resilience_assess(args.resilience_id)
            elif cmd == "resilience-review":
                if not args.resilience_id:
                    print("Error: resilience_id is required."); sys.exit(1)
                result = cli.resilience_review(
                    args.resilience_id,
                    reviewer=args.reviewer,
                    decision=args.decision,
                    rationale=args.rationale,
                )
            elif cmd == "resilience-snapshot":
                if not args.resilience_id:
                    print("Error: resilience_id is required."); sys.exit(1)
                result = cli.resilience_snapshot(args.resilience_id)
            else:
                print(f"Error: Unknown resilience command '{cmd}'."); sys.exit(1)

            def _serialise_res(item):
                if isinstance(item, list): return [_serialise_res(x) for x in item]
                return item.model_dump() if hasattr(item, "model_dump") else item

            payload = _serialise_res(result)
            print(_json.dumps(payload, indent=2, default=str) if args.json else payload)
        except Exception as exc:
            print(f"Error: {exc}")
            sys.exit(1)
    elif args.command and args.command.startswith("crisis-"):
        from src.ml.model_crisis.crisis_cli import handle_crisis_cli_command
        setattr(args, "subcommand", args.command)
        sys.exit(handle_crisis_cli_command(args))
    elif args.command and args.command.startswith("operation-"):
        from src.ml.model_operations.operation_cli import handle_operations_cli_command
        setattr(args, "subcommand", args.command)
        sys.exit(handle_operations_cli_command(args))
    else:
        parser.print_help()

if __name__ == "__main__":
    main()

