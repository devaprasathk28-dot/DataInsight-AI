import os
from typing import Optional, Dict, List, Any
from pydantic import BaseModel
from fastapi import FastAPI, UploadFile, File, HTTPException, Query, Body, Form
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import io

from src.core.schema import FEATURE_COLS_V1, FEATURE_COLS_V2
from src.services.dataset_service import DatasetService
from src.services.quality_service import QualityService
from src.services.risk_service import RiskService
from src.services.recommendation_service import RecommendationService
from src.services.model_service import ModelService
from src.services.dataset_doctor_service import DatasetDoctorService
from src.services.what_if_service import WhatIfSimulationService
from src.ml.classification.binary_predictor import BinaryReadinessPredictor
from src.ml.classification.multiclass_predictor import MulticlassReadinessPredictor
from src.ml.classification.multilabel_predictor import MultilabelRiskPredictor
from src.ml.explainability.explainability_engine import ExplainabilityEngine
from src.ml.experiments.experiment_runner import ExperimentRunner
from src.ml.experiments.experiment_registry import ExperimentRegistry
from src.ml.experiments.task_detector import TaskDetector
from src.ml.leakage.leakage_detector import DataLeakageDetector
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

class WhatIfRequest(BaseModel):
    missing_values: Optional[str] = "none"
    duplicates: Optional[str] = "none"
    outliers: Optional[str] = "none"
    imbalance: Optional[str] = "none"
    correlation: Optional[str] = "none"

app = FastAPI(
    title="DataInsight AI API",
    description="Intelligent Dataset Readiness, Drift, Performance, Robustness, Model Benchmarking, Calibration, Selective Prediction & Problem Intelligence Platform API (v19.0)",
    version="19.0"
)

# Enable CORS for React frontend local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/api/health")
def health_check():
    model = ModelService.load_model()
    binary_predictor = BinaryReadinessPredictor()
    multiclass_predictor = MulticlassReadinessPredictor()
    multilabel_predictor = MultilabelRiskPredictor()
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "binary_model_loaded": binary_predictor.model is not None,
        "multiclass_model_loaded": multiclass_predictor.model is not None,
        "multilabel_model_loaded": multilabel_predictor.model is not None,
        "shap_available": ExplainabilityEngine.is_shap_available(),
        "dataset_doctor_ready": True,
        "what_if_simulator_ready": True,
        "experiment_lab_ready": True,
        "leakage_guardian_ready": True,
        "features_supported": len(FEATURE_COLS_V1),
        "features_supported_v1": len(FEATURE_COLS_V1),
        "features_supported_v2": len(FEATURE_COLS_V2)
    }

@app.post("/api/analyze")
async def analyze_dataset_endpoint(
    file: UploadFile = File(...),
    target_column: Optional[str] = Form(None)
):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV dataset uploads are supported.")
        
    file_bytes = await file.read()
    
    try:
        with DatasetService.save_temp_upload(file_bytes) as temp_path:
            full_analysis = DatasetService.profile_dataset(temp_path, target_column=target_column)
            df_raw = pd.read_csv(temp_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to profile dataset: {str(e)}")

    features_v1 = full_analysis["features"]
    features_v2 = full_analysis["features_v2"]

    # Target resolution
    resolved_target = full_analysis.get("target_analysis", {}).get("target_column")
    if not resolved_target and target_column and target_column in df_raw.columns:
        resolved_target = target_column

    # Auto Task Detection on Raw Dataset Target (safe when None)
    task_detection = TaskDetector.detect_task(df_raw, target_col=resolved_target)

    # Data Leakage Guardian Scan (safe when None)
    leakage_scan = DataLeakageDetector.scan_dataset(df_raw, target_col=resolved_target, policy="warn")

    # Load champion regression model
    model = ModelService.load_model()

    # Binary Readiness Prediction
    binary_predictor = BinaryReadinessPredictor()
    binary_res = binary_predictor.predict_from_features(features_v2)

    # Multiclass Readiness Prediction
    multiclass_predictor = MulticlassReadinessPredictor()
    multiclass_res = multiclass_predictor.predict_from_features(features_v2)

    # Multilabel Risk Prediction
    multilabel_predictor = MultilabelRiskPredictor()
    multilabel_res = multilabel_predictor.predict_from_features(features_v2)

    # Risk Analysis (Rule Engine)
    risks_v1 = RiskService.evaluate_risks(features_v1)
    risks_v1_dict = {
        "missing_risk": risks_v1[0] if len(risks_v1) > 0 else {},
        "duplicate_risk": risks_v1[1] if len(risks_v1) > 1 else {},
        "outlier_risk": risks_v1[2] if len(risks_v1) > 2 else {},
        "imbalance_risk": risks_v1[3] if len(risks_v1) > 3 else {},
        "correlation_risk": risks_v1[4] if len(risks_v1) > 4 else {},
        "variance_risk": risks_v1[5] if len(risks_v1) > 5 else {},
    }

    # Risk Consensus Layer (Rule Engine vs ML Model)
    risk_consensus = MultilabelRiskPredictor.compute_risk_consensus(risks_v1_dict, multilabel_res)

    # Explainability Engine Payloads across all 4 paradigms
    xai_regression = ExplainabilityEngine.explain_prediction("regression", features_v1, features_v2)
    xai_binary = ExplainabilityEngine.explain_prediction("binary", features_v1, features_v2)
    xai_multiclass = ExplainabilityEngine.explain_prediction("multiclass", features_v1, features_v2)
    xai_multilabel = ExplainabilityEngine.explain_prediction("multilabel", features_v1, features_v2)

    # AI Dataset Doctor Diagnosis & Action Plan
    doctor_payload = DatasetDoctorService.diagnose_dataset(
        features_v1, features_v2,
        column_profiles=full_analysis.get("column_profiles", []),
        risk_consensus=risk_consensus,
        xai_payload=xai_multiclass
    )

    # Phase 12 Dataset Versioning & Fingerprinting
    try:
        dataset_version = DatasetVersionRegistry.register_version(
            df=df_raw,
            source_filename=file.filename,
            profile_payload=full_analysis,
            risk_payload={
                "risk_score": leakage_scan.get("risk_score", 0.0),
                "severity": leakage_scan.get("severity", "LOW"),
                "risk_consensus": risk_consensus
            },
            task_type=task_detection.get("task_type"),
            target_column=target_candidate
        )
    except Exception:
        dataset_version = {
            "version_id": "DS-UNKNOWN",
            "dataset_hash": DatasetFingerprint.compute_content_hash(df_raw),
            "schema_hash": DatasetFingerprint.compute_schema_hash(df_raw)
        }

    # What-If Simulation Default Optimal Simulation
    what_if_payload = WhatIfSimulationService.run_simulation(
        features_v1,
        features_v2,
        base_dataset_version_id=dataset_version.get("version_id"),
        base_dataset_hash=dataset_version.get("dataset_hash")
    )

    # Calculate Quality Dimension Scores & Clean Potential Score (using V1 features)
    quality_scores = QualityService.compute_overall_and_clean_score(features_v1, model=model)

    # Complexity Scoring
    complexity = QualityService.compute_complexity(features_v1)

    # Preprocessing Pipeline Steps
    pipeline_steps = RecommendationService.generate_preprocessing_pipeline(features_v1)

    # Algorithm Recommendations
    recommended_algorithms = RecommendationService.generate_algorithm_recommendations(features_v1)

    # Load Feature Importances & Model Comparisons
    feature_importances = ModelService.get_feature_importances()
    model_comparisons = ModelService.get_model_comparisons()

    return {
        # Structured Intelligence Sections
        "dataset": full_analysis["dataset_summary"],
        "columns": full_analysis["column_profiles"],
        "missingness": full_analysis["missingness"],
        "cardinality": full_analysis["cardinality"],
        "numerical": full_analysis["numerical_analysis"],
        "categorical": full_analysis["categorical_analysis"],
        "target": full_analysis["target_analysis"],
        "correlation": full_analysis["correlation_analysis"],
        "outliers": {
            "outlier_percentage": full_analysis["numerical_analysis"]["outlier_percentage"],
            "columns_with_outliers": full_analysis["numerical_analysis"]["columns_with_outliers"]
        },
        "risks": risks_v1,
        
        # Feature Vectors for ML Pipelines
        "features": features_v1,
        "features_v2": features_v2,
        
        # Task Detection
        "detected_task": task_detection,

        # Phase 11 AI Data Leakage Guardian Scan Payload
        "leakage_guardian": leakage_scan,

        # Advisory & Scores (Phase 1/2 UI Compatibility)
        "quality_scores": quality_scores,
        "complexity": complexity,
        "preprocessing_pipeline": pipeline_steps,
        "recommended_algorithms": recommended_algorithms,
        "feature_importances": feature_importances,
        "model_comparisons": model_comparisons,

        # Phase 4 Binary Classification Payload
        "binary_classification": {
            "prediction": binary_res["prediction"],
            "class_id": binary_res["class_id"],
            "predicted_probability": binary_res["predicted_probability"],
            "model_name": binary_res["model_name"],
            "binary_model_comparisons": BinaryReadinessPredictor.get_binary_model_comparisons(),
            "confusion_matrix": BinaryReadinessPredictor.get_binary_confusion_matrix()
        },

        # Phase 5 Multiclass Classification Payload
        "multiclass_classification": {
            "prediction": multiclass_res["prediction"],
            "class_id": multiclass_res["class_id"],
            "class_probabilities": multiclass_res["class_probabilities"],
            "model_name": multiclass_res["model_name"],
            "multiclass_model_comparisons": MulticlassReadinessPredictor.get_multiclass_model_comparisons(),
            "confusion_matrix": MulticlassReadinessPredictor.get_multiclass_confusion_matrix(),
            "per_class_metrics": MulticlassReadinessPredictor.get_multiclass_per_class_metrics()
        },

        # Phase 6 Multilabel Risk Classification Payload
        "multilabel_classification": {
            "detected_risks": multilabel_res["detected_risks"],
            "per_label_probabilities": multilabel_res["per_label_probabilities"],
            "per_label_severity": multilabel_res["per_label_severity"],
            "model_name": multilabel_res["model_name"],
            "multilabel_model_comparisons": MultilabelRiskPredictor.get_multilabel_model_comparisons(),
            "per_label_metrics": MultilabelRiskPredictor.get_multilabel_per_label_metrics()
        },

        # Phase 6 Risk Consensus Layer (Rule Engine vs ML Model)
        "risk_consensus": risk_consensus,

        # Phase 7 Unified Explainable AI Payload
        "explainability": {
            "regression": xai_regression,
            "binary": xai_binary,
            "multiclass": xai_multiclass,
            "multilabel": xai_multilabel
        },

        # Phase 8 AI Dataset Doctor Diagnosis & Action Plan
        "dataset_doctor": doctor_payload,

        # Phase 9 What-If Simulator Payload
        "what_if": what_if_payload,

        # Phase 10 ML Experiment History List
        "experiments": ExperimentRegistry.list_experiments(),

        # Phase 12 Dataset Versioning & Reproducibility
        "dataset_version": dataset_version
    }

@app.post("/api/classification/binary")
async def binary_classification_endpoint(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV dataset uploads are supported.")

    file_bytes = await file.read()
    try:
        with DatasetService.save_temp_upload(file_bytes) as temp_path:
            full_analysis = DatasetService.profile_dataset(temp_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to profile dataset: {str(e)}")

    features_v2 = full_analysis["features_v2"]
    predictor = BinaryReadinessPredictor()
    prediction = predictor.predict_from_features(features_v2)

    return {
        "prediction": prediction["prediction"],
        "class_id": prediction["class_id"],
        "predicted_probability": prediction["predicted_probability"],
        "model_name": prediction["model_name"],
        "binary_model_comparisons": BinaryReadinessPredictor.get_binary_model_comparisons(),
        "confusion_matrix": BinaryReadinessPredictor.get_binary_confusion_matrix()
    }

@app.post("/api/classification/multiclass")
async def multiclass_classification_endpoint(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV dataset uploads are supported.")

    file_bytes = await file.read()
    try:
        with DatasetService.save_temp_upload(file_bytes) as temp_path:
            full_analysis = DatasetService.profile_dataset(temp_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to profile dataset: {str(e)}")

    features_v2 = full_analysis["features_v2"]
    predictor = MulticlassReadinessPredictor()
    prediction = predictor.predict_from_features(features_v2)

    return {
        "prediction": prediction["prediction"],
        "class_id": prediction["class_id"],
        "class_probabilities": prediction["class_probabilities"],
        "model_name": prediction["model_name"],
        "multiclass_model_comparisons": MulticlassReadinessPredictor.get_multiclass_model_comparisons(),
        "confusion_matrix": MulticlassReadinessPredictor.get_multiclass_confusion_matrix(),
        "per_class_metrics": MulticlassReadinessPredictor.get_multiclass_per_class_metrics()
    }

@app.post("/api/classification/multilabel")
async def multilabel_classification_endpoint(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV dataset uploads are supported.")

    file_bytes = await file.read()
    try:
        with DatasetService.save_temp_upload(file_bytes) as temp_path:
            full_analysis = DatasetService.profile_dataset(temp_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to profile dataset: {str(e)}")

    features_v1 = full_analysis["features"]
    features_v2 = full_analysis["features_v2"]

    predictor = MultilabelRiskPredictor()
    prediction = predictor.predict_from_features(features_v2)

    risks_v1 = RiskService.evaluate_risks(features_v1)
    risks_v1_dict = {
        "missing_risk": risks_v1[0] if len(risks_v1) > 0 else {},
        "duplicate_risk": risks_v1[1] if len(risks_v1) > 1 else {},
        "outlier_risk": risks_v1[2] if len(risks_v1) > 2 else {},
        "imbalance_risk": risks_v1[3] if len(risks_v1) > 3 else {},
        "correlation_risk": risks_v1[4] if len(risks_v1) > 4 else {},
        "variance_risk": risks_v1[5] if len(risks_v1) > 5 else {},
    }

    consensus = MultilabelRiskPredictor.compute_risk_consensus(risks_v1_dict, prediction)

    return {
        "detected_risks": prediction["detected_risks"],
        "per_label_probabilities": prediction["per_label_probabilities"],
        "per_label_severity": prediction["per_label_severity"],
        "model_name": prediction["model_name"],
        "risk_consensus": consensus,
        "multilabel_model_comparisons": MultilabelRiskPredictor.get_multilabel_model_comparisons(),
        "per_label_metrics": MultilabelRiskPredictor.get_multilabel_per_label_metrics()
    }

@app.post("/api/explain")
async def explain_prediction_endpoint(
    file: UploadFile = File(...),
    model_type: str = Query("multiclass", description="Model engine to explain: 'regression', 'binary', 'multiclass', or 'multilabel'")
):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV dataset uploads are supported.")

    if model_type not in ["regression", "binary", "multiclass", "multilabel"]:
        raise HTTPException(status_code=400, detail=f"Invalid model_type '{model_type}'. Must be one of: 'regression', 'binary', 'multiclass', 'multilabel'.")

    file_bytes = await file.read()
    try:
        with DatasetService.save_temp_upload(file_bytes) as temp_path:
            full_analysis = DatasetService.profile_dataset(temp_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to profile dataset: {str(e)}")

    features_v1 = full_analysis["features"]
    features_v2 = full_analysis["features_v2"]

    explanation = ExplainabilityEngine.explain_prediction(model_type, features_v1, features_v2)
    return explanation

@app.post("/api/dataset-doctor")
async def dataset_doctor_endpoint(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV dataset uploads are supported.")

    file_bytes = await file.read()
    try:
        with DatasetService.save_temp_upload(file_bytes) as temp_path:
            full_analysis = DatasetService.profile_dataset(temp_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to profile dataset: {str(e)}")

    features_v1 = full_analysis["features"]
    features_v2 = full_analysis["features_v2"]

    multilabel_predictor = MultilabelRiskPredictor()
    multilabel_res = multilabel_predictor.predict_from_features(features_v2)

    risks_v1 = RiskService.evaluate_risks(features_v1)
    risks_v1_dict = {
        "missing_risk": risks_v1[0] if len(risks_v1) > 0 else {},
        "duplicate_risk": risks_v1[1] if len(risks_v1) > 1 else {},
        "outlier_risk": risks_v1[2] if len(risks_v1) > 2 else {},
        "imbalance_risk": risks_v1[3] if len(risks_v1) > 3 else {},
        "correlation_risk": risks_v1[4] if len(risks_v1) > 4 else {},
        "variance_risk": risks_v1[5] if len(risks_v1) > 5 else {},
    }
    risk_consensus = MultilabelRiskPredictor.compute_risk_consensus(risks_v1_dict, multilabel_res)

    doctor_diagnosis = DatasetDoctorService.diagnose_dataset(
        features_v1, features_v2,
        column_profiles=full_analysis.get("column_profiles", []),
        risk_consensus=risk_consensus
    )

    return doctor_diagnosis

@app.post("/api/what-if")
async def what_if_simulation_endpoint(
    file: UploadFile = File(...),
    missing_values: str = Query("none"),
    duplicates: str = Query("none"),
    outliers: str = Query("none"),
    imbalance: str = Query("none"),
    correlation: str = Query("none")
):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV dataset uploads are supported.")

    interventions = {
        "missing_values": missing_values,
        "duplicates": duplicates,
        "outliers": outliers,
        "imbalance": imbalance,
        "correlation": correlation
    }

    file_bytes = await file.read()
    try:
        with DatasetService.save_temp_upload(file_bytes) as temp_path:
            full_analysis = DatasetService.profile_dataset(temp_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to profile dataset: {str(e)}")

    features_v1 = full_analysis["features"]
    features_v2 = full_analysis["features_v2"]

    simulation_res = WhatIfSimulationService.run_simulation(features_v1, features_v2, interventions)
    return simulation_res

# Phase 11 AI Data Leakage Guardian Scan Endpoint
@app.post("/api/leakage/scan")
async def leakage_scan_endpoint(
    file: UploadFile = File(...),
    target_column: Optional[str] = Query(None),
    policy: str = Query("warn")
):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV dataset uploads are supported.")

    file_bytes = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(file_bytes))
        scan_res = DataLeakageDetector.scan_dataset(df, target_col=target_column, policy=policy)
        try:
            ver = DatasetVersionRegistry.register_version(df, source_filename=file.filename)
            scan_res["dataset_version_id"] = ver.get("version_id")
            scan_res["dataset_hash"] = ver.get("dataset_hash")
            scan_id = f"LEAK-{int(pd.Timestamp.now().timestamp())}"
            DatasetVersionRegistry.add_lineage_link(
                source_type="dataset_version",
                source_id=ver["version_id"],
                relationship="SCANNED_LEAKAGE",
                target_type="leakage_scan",
                target_id=scan_id
            )
        except Exception:
            pass
        return scan_res
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to scan dataset for leakage: {str(e)}")

# Phase 10 REST API Endpoints for ML Experiment Lab
@app.get("/api/experiments")
def list_experiments_endpoint():
    return ExperimentRegistry.list_experiments()

@app.get("/api/experiments/compare")
def compare_experiments_endpoint():
    all_exps = ExperimentRegistry.list_experiments()
    return {"experiments_count": len(all_exps), "experiments": all_exps}

@app.get("/api/experiments/{exp_id}")
def get_experiment_endpoint(exp_id: str):
    exp = ExperimentRegistry.get_experiment(exp_id)
    if not exp:
        raise HTTPException(status_code=404, detail=f"Experiment '{exp_id}' not found.")
    return exp

@app.post("/api/experiments/run")
async def run_experiment_endpoint(
    file: UploadFile = File(...),
    target_column: Optional[str] = Query(None),
    task_type: Optional[str] = Query(None),
    scenario_label: str = Query("Raw Dataset Baseline"),
    cv_folds: int = Query(5),
    leakage_policy: str = Query("warn")
):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV dataset uploads are supported.")

    file_bytes = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(file_bytes))
        target_col = target_column or df.columns[-1]

        # Perform Pre-Experiment Data Leakage Guardian Scan
        leakage_res = DataLeakageDetector.scan_dataset(df, target_col=target_col, policy=leakage_policy)
        if not leakage_res["experiment_allowed"]:
            raise HTTPException(
                status_code=400,
                detail=f"Experiment blocked by Data Leakage Guardian Policy ({leakage_policy}). Risk score: {leakage_res['risk_score']:.1f}/100 ({leakage_res['severity']})."
            )

        report = ExperimentRunner.run_experiment_on_dataframe(
            df=df,
            target_col=target_col,
            task_type=task_type,
            scenario_label=scenario_label,
            cv_folds=cv_folds,
            source_filename=file.filename
        )
        report["leakage_scan"] = leakage_res
        return report
    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to run ML experiment: {str(e)}")

# Phase 12 Dataset Versioning & Reproducibility API Endpoints

@app.post("/api/datasets/versions")
async def register_dataset_version_endpoint(
    file: UploadFile = File(...),
    parent_version_id: Optional[str] = Query(None),
    tags: Optional[str] = Query(None, description="Comma-separated tags"),
    notes: Optional[str] = Query(None)
):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV dataset uploads are supported.")

    file_bytes = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(file_bytes))
        tag_list = [t.strip() for t in tags.split(",") if t.strip()] if tags else []
        version_record = DatasetVersionRegistry.register_version(
            df=df,
            source_filename=file.filename,
            parent_version_id=parent_version_id,
            tags=tag_list,
            notes=notes
        )
        return version_record
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to register dataset version: {str(e)}")

@app.get("/api/datasets/versions")
def list_dataset_versions_endpoint(
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    source_type: Optional[str] = Query(None, description="Filter by source_type (USER_UPLOADED, USER_IMPORTED, CURATED_EXAMPLE, EXTERNAL_DISCOVERY_CANDIDATE, TEST_FIXTURE, UNKNOWN)"),
    lifecycle_state: Optional[str] = Query(None, description="Filter by lifecycle_state (ACTIVE, NEEDS_REVIEW, ARCHIVED, DEPRECATED, UNKNOWN)"),
    verification_state: Optional[str] = Query(None, description="Filter by verification_state (UNVERIFIED, VERIFIED, REJECTED, IN_PROGRESS, UNKNOWN)"),
    include_fixtures: bool = Query(True, description="Include test fixtures and archived versions in the results (default: True)"),
    search_query: Optional[str] = Query(None, description="Search query string matching version ID, filename, or notes")
):
    try:
        return DatasetVersionRegistry.list_versions(
            limit=limit,
            offset=offset,
            source_type=source_type,
            lifecycle_state=lifecycle_state,
            verification_state=verification_state,
            include_fixtures=include_fixtures,
            search_query=search_query
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list dataset versions: {str(e)}")

@app.get("/api/datasets/versions/{version_id}")
def get_dataset_version_endpoint(version_id: str):
    ver = DatasetVersionRegistry.get_version(version_id)
    if not ver:
        raise HTTPException(status_code=404, detail=f"Dataset version '{version_id}' not found.")
    lineage = DatasetVersionRegistry.get_lineage(version_id)
    ver["lineage"] = lineage
    return ver

@app.get("/api/datasets/compare")
def compare_dataset_versions_endpoint(
    version_a: str = Query(..., description="Base version ID (e.g. DS-0001)"),
    version_b: str = Query(..., description="Target version ID to compare against (e.g. DS-0002)")
):
    try:
        from src.services.dataset_workspace_service import DatasetWorkspaceService
        comparison = DatasetWorkspaceService.compare_versions_advanced(version_a, version_b)
        return comparison
    except ValueError as ve:
        raise HTTPException(status_code=404, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to compare dataset versions: {str(e)}")

@app.get("/api/datasets/versions/{version_id}/lineage")
def get_dataset_version_lineage_endpoint(version_id: str):
    ver = DatasetVersionRegistry.get_version(version_id)
    if not ver:
        raise HTTPException(status_code=404, detail=f"Dataset version '{version_id}' not found.")
    return DatasetVersionRegistry.get_lineage(version_id)

# Phase 13 Dataset Drift & Monitoring API Endpoints

@app.post("/api/drift/analyze")
async def analyze_drift_endpoint(
    reference_version_id: Optional[str] = Form(None),
    current_version_id: Optional[str] = Form(None),
    target_column: Optional[str] = Form(None),
    reference_file: Optional[UploadFile] = File(None),
    current_file: Optional[UploadFile] = File(None)
):
    """
    Executes a comprehensive multi-vector dataset drift analysis comparing Current vs Reference.
    Accepts version IDs (resolving files from disk) and/or direct CSV file uploads.
    """
    import os
    from pathlib import Path

    df_ref = None
    df_cur = None
    ref_id = reference_version_id
    cur_id = current_version_id

    # Handle reference dataset input
    if reference_file:
        ref_bytes = await reference_file.read()
        df_ref = pd.read_csv(io.BytesIO(ref_bytes))
        if not ref_id:
            ref_rec = DatasetVersionRegistry.register_version(
                df=df_ref, source_filename=reference_file.filename, tags=["drift_reference"]
            )
            ref_id = ref_rec["version_id"]
    elif ref_id:
        rec = DatasetVersionRegistry.get_version(ref_id)
        if not rec:
            raise HTTPException(status_code=404, detail=f"Reference dataset version '{ref_id}' not found in registry.")
        fn = rec.get("source_filename")
        if fn and os.path.exists(fn):
            df_ref = pd.read_csv(fn)
        elif fn and os.path.exists(os.path.join("data", os.path.basename(fn))):
            df_ref = pd.read_csv(os.path.join("data", os.path.basename(fn)))
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Underlying CSV for reference version '{ref_id}' ({fn}) is not on disk. Please upload reference_file."
            )
    else:
        raise HTTPException(status_code=400, detail="Must provide reference_version_id or reference_file.")

    # Handle current dataset input
    if current_file:
        cur_bytes = await current_file.read()
        df_cur = pd.read_csv(io.BytesIO(cur_bytes))
        if not cur_id:
            cur_rec = DatasetVersionRegistry.register_version(
                df=df_cur, source_filename=current_file.filename, tags=["drift_current"]
            )
            cur_id = cur_rec["version_id"]
    elif cur_id:
        rec = DatasetVersionRegistry.get_version(cur_id)
        if not rec:
            raise HTTPException(status_code=404, detail=f"Current dataset version '{cur_id}' not found in registry.")
        fn = rec.get("source_filename")
        if fn and os.path.exists(fn):
            df_cur = pd.read_csv(fn)
        elif fn and os.path.exists(os.path.join("data", os.path.basename(fn))):
            df_cur = pd.read_csv(os.path.join("data", os.path.basename(fn)))
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Underlying CSV for current version '{cur_id}' ({fn}) is not on disk. Please upload current_file."
            )
    else:
        raise HTTPException(status_code=400, detail="Must provide current_version_id or current_file.")

    try:
        report = DriftService.run_drift_analysis(
            df_ref=df_ref,
            df_cur=df_cur,
            reference_version_id=ref_id or "REF",
            current_version_id=cur_id or "CUR",
            target_column=target_column,
            persist=True
        )
        return report
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Drift analysis failed: {str(e)}")

@app.get("/api/drift")
def list_drift_reports_endpoint(
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0)
):
    """Lists historical drift reports ordered by creation timestamp descending."""
    try:
        return DriftRegistry.list_reports(limit=limit, offset=offset)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list drift reports: {str(e)}")

@app.get("/api/drift/{report_id}")
def get_drift_report_endpoint(report_id: str):
    """Retrieves full serialized Drift Report by its report_id."""
    report = DriftRegistry.get_report(report_id)
    if not report:
        raise HTTPException(status_code=404, detail=f"Drift report '{report_id}' not found.")
    return report

# Phase 14 Empirical Model Performance Monitoring Endpoints

@app.post("/api/monitoring/performance")
async def monitor_performance_endpoint(
    reference_version_id: Optional[str] = Form(None),
    current_version_id: Optional[str] = Form(None),
    experiment_id: Optional[str] = Form(None),
    model_name: Optional[str] = Form(None),
    target_column: Optional[str] = Form(None),
    task_type: Optional[str] = Form(None),
    bootstrap_iterations: int = Form(1000),
    confidence_level: float = Form(0.95),
    random_seed: int = Form(42),
    reference_file: Optional[UploadFile] = File(None),
    current_file: Optional[UploadFile] = File(None)
):
    """
    Executes an empirical model performance comparison between Reference and Current datasets.
    Joins with Phase 13 statistical drift to compute an Impact Assessment and non-causal recommendations.
    """
    import os
    df_ref = None
    df_cur = None
    ref_id = reference_version_id
    cur_id = current_version_id

    # Resolve Reference DataFrame
    if reference_file:
        ref_bytes = await reference_file.read()
        df_ref = pd.read_csv(io.BytesIO(ref_bytes))
        if not ref_id:
            ref_rec = DatasetVersionRegistry.register_version(
                df=df_ref, source_filename=reference_file.filename, tags=["performance_reference"]
            )
            ref_id = ref_rec["version_id"]
    elif ref_id:
        rec = DatasetVersionRegistry.get_version(ref_id)
        if not rec:
            raise HTTPException(status_code=404, detail=f"Reference dataset version '{ref_id}' not found.")
        fn = rec.get("source_filename")
        for p in [fn, os.path.join("data", os.path.basename(fn or ""))]:
            if p and os.path.exists(p):
                df_ref = pd.read_csv(p)
                break
        if df_ref is None:
            raise HTTPException(status_code=400, detail=f"Reference CSV file '{fn}' not found on disk. Please upload reference_file.")
    else:
        raise HTTPException(status_code=400, detail="Must provide reference_version_id or reference_file.")

    # Resolve Current DataFrame
    if current_file:
        cur_bytes = await current_file.read()
        df_cur = pd.read_csv(io.BytesIO(cur_bytes))
        if not cur_id:
            cur_rec = DatasetVersionRegistry.register_version(
                df=df_cur, source_filename=current_file.filename, tags=["performance_current"]
            )
            cur_id = cur_rec["version_id"]
    elif cur_id:
        rec = DatasetVersionRegistry.get_version(cur_id)
        if not rec:
            raise HTTPException(status_code=404, detail=f"Current dataset version '{cur_id}' not found.")
        fn = rec.get("source_filename")
        for p in [fn, os.path.join("data", os.path.basename(fn or ""))]:
            if p and os.path.exists(p):
                df_cur = pd.read_csv(p)
                break
        if df_cur is None:
            raise HTTPException(status_code=400, detail=f"Current CSV file '{fn}' not found on disk. Please upload current_file.")
    else:
        raise HTTPException(status_code=400, detail="Must provide current_version_id or current_file.")

    try:
        report = PerformanceMonitoringService.run_performance_monitoring(
            df_ref=df_ref,
            df_cur=df_cur,
            reference_version_id=ref_id or "REF",
            current_version_id=cur_id or "CUR",
            experiment_id=experiment_id,
            model_name=model_name,
            target_column=target_column,
            task_type=task_type,
            n_bootstrap=bootstrap_iterations,
            confidence_level=confidence_level,
            random_seed=random_seed,
            persist=True
        )
        return report
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Performance monitoring evaluation failed: {str(e)}")

@app.get("/api/monitoring/performance")
def list_performance_reports_endpoint(
    reference_version_id: Optional[str] = Query(None),
    current_version_id: Optional[str] = Query(None),
    experiment_id: Optional[str] = Query(None),
    impact_level: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0)
):
    """Lists historical model performance monitoring reports ordered by creation timestamp descending."""
    try:
        return PerformanceRegistry.list_reports(
            reference_version_id=reference_version_id,
            current_version_id=current_version_id,
            experiment_id=experiment_id,
            impact_level=impact_level,
            limit=limit,
            offset=offset
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list performance reports: {str(e)}")

@app.get("/api/monitoring/performance/{report_id}")
def get_performance_report_endpoint(report_id: str):
    """Retrieves full serialized Performance Monitoring Report by its report_id."""
    report = PerformanceRegistry.get_report(report_id)
    if not report:
        raise HTTPException(status_code=404, detail=f"Performance report '{report_id}' not found.")
    return report


# ============================================================================
# Phase 15: Model Robustness & Resilience Benchmark Endpoints
# ============================================================================

@app.post("/api/monitoring/robustness")
async def run_robustness_benchmark_endpoint(
    reference_version_id: Optional[str] = Form(None),
    reference_file: Optional[UploadFile] = File(None),
    evaluation_version_id: Optional[str] = Form(None),
    evaluation_file: Optional[UploadFile] = File(None),
    experiment_id: Optional[str] = Form(None),
    model_name: str = Form("Random Forest"),
    target_column: Optional[str] = Form(None),
    task_type: Optional[str] = Form(None),
    scenarios: Optional[str] = Form(None),
    bootstrap_iterations: int = Form(1000),
    random_seed: int = Form(42)
):
    """
    Executes a controlled, reproducible Model Robustness & Resilience Benchmark.
    Applies 6 controlled perturbation scenarios to evaluation data copies and measures empirical degradation.
    """
    import os
    import json
    df_ref = None
    df_eval = None
    ref_id = reference_version_id
    eval_id = evaluation_version_id

    # Resolve Reference DataFrame
    if reference_file:
        ref_bytes = await reference_file.read()
        df_ref = pd.read_csv(io.BytesIO(ref_bytes))
        if not ref_id:
            ref_rec = DatasetVersionRegistry.register_version(
                df=df_ref, source_filename=reference_file.filename, tags=["robustness_reference"]
            )
            ref_id = ref_rec["version_id"]
    elif ref_id:
        rec = DatasetVersionRegistry.get_version(ref_id)
        if not rec:
            raise HTTPException(status_code=404, detail=f"Reference dataset version '{ref_id}' not found.")
        fn = rec.get("source_filename")
        for p in [fn, os.path.join("data", os.path.basename(fn or ""))]:
            if p and os.path.exists(p):
                df_ref = pd.read_csv(p)
                break
        if df_ref is None:
            raise HTTPException(status_code=400, detail=f"Reference CSV file '{fn}' not found on disk. Please upload reference_file.")
    else:
        raise HTTPException(status_code=400, detail="Must provide reference_version_id or reference_file.")

    # Resolve Optional Evaluation DataFrame
    if evaluation_file:
        eval_bytes = await evaluation_file.read()
        df_eval = pd.read_csv(io.BytesIO(eval_bytes))
        if not eval_id:
            eval_rec = DatasetVersionRegistry.register_version(
                df=df_eval, source_filename=evaluation_file.filename, tags=["robustness_eval"]
            )
            eval_id = eval_rec["version_id"]
    elif eval_id:
        rec = DatasetVersionRegistry.get_version(eval_id)
        if rec:
            fn = rec.get("source_filename")
            for p in [fn, os.path.join("data", os.path.basename(fn or ""))]:
                if p and os.path.exists(p):
                    df_eval = pd.read_csv(p)
                    break

    # Parse scenarios list if provided
    scenario_list = None
    if scenarios:
        try:
            scenario_list = json.loads(scenarios)
        except Exception:
            scenario_list = [s.strip() for s in scenarios.split(",") if s.strip()]

    try:
        benchmark = RobustnessService.run_benchmark(
            df_ref=df_ref,
            df_eval=df_eval,
            reference_version_id=ref_id or "REF",
            evaluation_version_id=eval_id,
            experiment_id=experiment_id,
            model_name=model_name,
            target_column=target_column,
            task_type=task_type,
            scenarios=scenario_list,
            n_bootstrap=bootstrap_iterations,
            random_seed=random_seed,
            persist=True
        )
        return benchmark
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Robustness benchmark failed: {str(e)}")


@app.get("/api/monitoring/robustness")
def list_robustness_benchmarks_endpoint(
    reference_version_id: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0)
):
    """Lists historical model robustness benchmarks ordered by creation timestamp descending."""
    try:
        return RobustnessRegistry.list_benchmarks(
            reference_version_id=reference_version_id,
            status=status,
            limit=limit,
            offset=offset
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list robustness benchmarks: {str(e)}")


@app.get("/api/monitoring/robustness/{benchmark_id}")
def get_robustness_benchmark_endpoint(benchmark_id: str):
    """Retrieves full serialized Robustness Benchmark by its benchmark_id."""
    bench = RobustnessRegistry.get_benchmark(benchmark_id)
    if not bench:
        raise HTTPException(status_code=404, detail=f"Robustness benchmark '{benchmark_id}' not found.")
    return bench


@app.get("/api/monitoring/robustness/{benchmark_id}/scenarios")
def get_robustness_scenarios_endpoint(benchmark_id: str):
    """Retrieves detailed scenario results for a specific robustness benchmark."""
    results = RobustnessRegistry.get_scenarios_for_benchmark(benchmark_id)
    if not results:
        # Check if benchmark exists
        bench = RobustnessRegistry.get_benchmark(benchmark_id)
        if not bench:
            raise HTTPException(status_code=404, detail=f"Robustness benchmark '{benchmark_id}' not found.")
    return results


# =========================================================================================
# PHASE 16: MODEL BENCHMARKING & SELECTION INTELLIGENCE ENDPOINTS
# =========================================================================================

@app.get("/api/model-benchmarks/candidates/{task_type}")
def get_model_candidates_endpoint(task_type: str):
    """Lists registered candidate models and metadata for a specified task family."""
    models = ModelCandidateRegistry.get_supported_models(task_type)
    details = {}
    for m in models:
        meta = ModelCandidateRegistry.get_model_metadata_serializable(task_type, m)
        if meta:
            details[m] = meta
    return {
        "task_type": task_type,
        "models": models,
        "details": details
    }


@app.post("/api/model-benchmarks")
async def run_model_benchmark_endpoint(
    reference_version_id: Optional[str] = Form(None),
    evaluation_version_id: Optional[str] = Form(None),
    task_type: Optional[str] = Form(None),
    target_column: Optional[str] = Form(None),
    candidate_models: Optional[str] = Form(None),
    cv_folds: int = Form(5),
    random_seed: int = Form(42),
    run_robustness: bool = Form(False),
    run_xai: bool = Form(True),
    file: Optional[UploadFile] = File(None)
):
    """
    Executes a multi-model cross-validation benchmark with data-leakage protection,
    robustness integration, stability evaluation, and Pareto trade-off synthesis.
    """
    df_ref = None
    ref_id = reference_version_id

    if file and file.filename:
        if not file.filename.endswith(".csv"):
            raise HTTPException(status_code=400, detail="Only CSV datasets are supported.")
        content = await file.read()
        try:
            df_ref = pd.read_csv(io.BytesIO(content))
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to parse uploaded CSV: {str(e)}")

        registered = DatasetVersionRegistry.register_version(
            df=df_ref,
            source_filename=file.filename,
            task_type=task_type,
            target_column=target_column
        )
        ref_id = registered["version_id"]

    elif reference_version_id:
        ver = DatasetVersionRegistry.get_version(reference_version_id)
        if not ver:
            raise HTTPException(status_code=404, detail=f"Reference version '{reference_version_id}' not found.")
        df_ref = DatasetVersionRegistry.get_version_dataframe(reference_version_id)
    else:
        raise HTTPException(status_code=400, detail="Must provide either 'reference_version_id' or a CSV file.")

    # Parse candidate models
    cands = None
    if candidate_models:
        cands = [m.strip() for m in candidate_models.split(",") if m.strip()]

    try:
        benchmark = ModelBenchmarkService.run_benchmark(
            df_ref=df_ref,
            reference_version_id=ref_id,
            evaluation_version_id=evaluation_version_id,
            task_type=task_type,
            target_column=target_column,
            candidate_models=cands,
            cv_folds=cv_folds,
            random_seed=random_seed,
            run_robustness=run_robustness,
            run_xai=run_xai,
            persist=True
        )
        return benchmark
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model benchmark execution failed: {str(e)}")


@app.get("/api/model-benchmarks")
def list_model_benchmarks_endpoint(
    reference_version_id: Optional[str] = Query(None),
    task_type: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0)
):
    """Lists historical model benchmarks with optional filtering."""
    try:
        return ModelBenchmarkRegistry.list_benchmarks(
            reference_version_id=reference_version_id,
            task_type=task_type,
            status=status,
            limit=limit,
            offset=offset
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list model benchmarks: {str(e)}")


@app.get("/api/model-benchmarks/{benchmark_id}")
def get_model_benchmark_endpoint(benchmark_id: str):
    """Retrieves complete serialized Model Benchmark report by ID."""
    bench = ModelBenchmarkRegistry.get_benchmark(benchmark_id)
    if not bench:
        raise HTTPException(status_code=404, detail=f"Model benchmark '{benchmark_id}' not found.")
    return bench


@app.get("/api/model-benchmarks/{benchmark_id}/models")
def get_model_benchmark_candidates_endpoint(benchmark_id: str):
    """Retrieves ranked candidate model results for a specific benchmark."""
    models = ModelBenchmarkRegistry.get_models_for_benchmark(benchmark_id)
    if not models:
        bench = ModelBenchmarkRegistry.get_benchmark(benchmark_id)
        if not bench:
            raise HTTPException(status_code=404, detail=f"Model benchmark '{benchmark_id}' not found.")
    return models


@app.get("/api/model-benchmarks/{benchmark_id}/models/{model_name}")
def get_model_benchmark_detail_endpoint(benchmark_id: str, model_name: str):
    """Retrieves detailed result data, fold breakdowns, and diagnostics for a specific candidate model."""
    detail = ModelBenchmarkRegistry.get_model_details(benchmark_id, model_name)
    if not detail:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found in benchmark '{benchmark_id}'.")
    return detail


# =========================================================================================
# PHASE 17: MODEL CALIBRATION & DECISION RELIABILITY ENDPOINTS
# =========================================================================================

class CalibrationRequest(BaseModel):
    reference_version_id: Optional[str] = None
    model_name: Optional[str] = None
    task_type: Optional[str] = None
    target: Optional[str] = None
    multilabel_cols: Optional[List[str]] = None
    benchmark_id: Optional[str] = None
    evaluation_version_id: Optional[str] = None
    cv_folds: Optional[int] = 5
    random_seed: Optional[int] = 42
    n_bins: Optional[int] = 10
    run_method_comparison: Optional[bool] = True
    run_robustness_calibration: Optional[bool] = False
    robustness_scenario: Optional[str] = "gaussian_noise"
    robustness_intensity: Optional[float] = 0.25


@app.post("/api/model-calibration")
async def run_model_calibration_endpoint(
    reference_version_id: Optional[str] = Form(None),
    model_name: Optional[str] = Form(None),
    task_type: Optional[str] = Form(None),
    target: Optional[str] = Form(None),
    benchmark_id: Optional[str] = Form(None),
    experiment_id: Optional[str] = Form(None),
    evaluation_version_id: Optional[str] = Form(None),
    cv_folds: int = Form(5, ge=2, le=20),
    random_seed: int = Form(42),
    n_bins: int = Form(10, ge=1, le=100),
    run_method_comparison: bool = Form(True),
    run_robustness_calibration: bool = Form(False),
    robustness_scenario: str = Form("gaussian_noise"),
    robustness_intensity: float = Form(0.25, ge=0.0, le=1.0),
    file: Optional[UploadFile] = File(None)
):
    """
    Executes a model calibration and decision reliability evaluation.
    Supports either registered version ID or direct file upload.
    """
    valid_tasks = {"binary", "multiclass", "multilabel", "regression"}
    if task_type is not None and task_type not in valid_tasks:
        raise HTTPException(status_code=400, detail=f"Unsupported task_type '{task_type}'.")
    if task_type and model_name and not ModelCandidateRegistry.get_model_metadata(task_type, model_name):
        raise HTTPException(
            status_code=400,
            detail=f"Model '{model_name}' is not registered for task '{task_type}'."
        )

    try:
        uploaded_df = None
        if file is not None:
            content = await file.read()
            uploaded_df = pd.read_csv(io.BytesIO(content))
            version_meta = DatasetVersionRegistry.register_version(
                df=uploaded_df,
                source_filename=file.filename or "uploaded_dataset.csv",
                notes="Ad-hoc upload for Phase 17 Calibration"
            )
            reference_version_id = version_meta["version_id"]
            os.makedirs("data", exist_ok=True)
            uploaded_df.to_csv(os.path.join("data", f"{reference_version_id}.csv"), index=False)

        if not reference_version_id:
            raise HTTPException(status_code=400, detail="reference_version_id or file upload is required.")
        if not model_name:
            raise HTTPException(status_code=400, detail="model_name is required.")
        if not task_type:
            raise HTTPException(status_code=400, detail="task_type is required (binary, multiclass, multilabel, regression).")

        report = ModelCalibrationService.run_and_save_calibration(
            reference_version_id=reference_version_id,
            model_name=model_name,
            task_type=task_type,
            target_col=target,
            benchmark_id=benchmark_id,
            experiment_id=experiment_id,
            evaluation_version_id=evaluation_version_id,
            df_ref=uploaded_df,
            cv_folds=cv_folds,
            random_seed=random_seed,
            n_bins=n_bins,
            run_method_comparison=run_method_comparison,
            run_robustness_calibration=run_robustness_calibration,
            robustness_scenario=robustness_scenario,
            robustness_intensity=robustness_intensity
        )
        return report

    except HTTPException:
        raise
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model calibration evaluation failed: {str(e)}")


@app.get("/api/model-calibration")
def list_model_calibrations_endpoint(
    reference_version_id: Optional[str] = Query(None),
    model_name: Optional[str] = Query(None),
    task_type: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0)
):
    """Lists historical model calibration reports with optional query filters."""
    try:
        return ModelCalibrationRegistry.list_reports(
            reference_version_id=reference_version_id,
            model_name=model_name,
            task_type=task_type,
            status=status,
            limit=limit,
            offset=offset
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list model calibration reports: {str(e)}")


@app.get("/api/model-calibration/{report_id}")
def get_model_calibration_endpoint(report_id: str):
    """Retrieves complete serialized Model Calibration report by ID."""
    report = ModelCalibrationRegistry.get_report(report_id)
    if not report:
        raise HTTPException(status_code=404, detail=f"Model calibration report '{report_id}' not found.")
    return report


@app.get("/api/model-calibration/{report_id}/bins")
def get_model_calibration_bins_endpoint(report_id: str):
    """Retrieves probability bins and empirical accuracy breakdown for a calibration report."""
    bins = ModelCalibrationRegistry.get_bins(report_id)
    if not bins:
        report = ModelCalibrationRegistry.get_report(report_id)
        if not report:
            raise HTTPException(status_code=404, detail=f"Model calibration report '{report_id}' not found.")
    return bins


@app.get("/api/model-calibration/{report_id}/thresholds")
def get_model_calibration_thresholds_endpoint(report_id: str):
    """Retrieves decision threshold evaluation sweep for a calibration report."""
    thresholds = ModelCalibrationRegistry.get_thresholds(report_id)
    if not thresholds:
        report = ModelCalibrationRegistry.get_report(report_id)
        if not report:
            raise HTTPException(status_code=404, detail=f"Model calibration report '{report_id}' not found.")
    return thresholds


@app.get("/api/model-calibration/{report_id}/comparison")
def get_model_calibration_comparison_endpoint(report_id: str):
    """Retrieves calibration method comparison or cross-version comparison data."""
    report = ModelCalibrationRegistry.get_report(report_id)
    if not report:
        raise HTTPException(status_code=404, detail=f"Model calibration report '{report_id}' not found.")
    return {
        "calibration_report_id": report_id,
        "model_name": report.get("model_name"),
        "method_comparison": report.get("method_comparison", {}),
        "version_comparison": report.get("version_comparison"),
        "robustness_calibration": report.get("robustness_calibration"),
        "benchmark_context": report.get("benchmark_context"),
        "drift_comparison": report.get("drift_comparison"),
        "performance_comparison": report.get("performance_comparison")
    }


# =============================================================================
# PHASE 18: SELECTIVE PREDICTION & ABSTENTION INTELLIGENCE ENDPOINTS
# =============================================================================

@app.post("/api/selective-prediction/evaluate")
async def evaluate_selective_prediction_endpoint(
    reference_version_id: Optional[str] = Form(None),
    model_name: Optional[str] = Form(None),
    task_type: Optional[str] = Form(None),
    target: Optional[str] = Form(None),
    benchmark_id: Optional[str] = Form(None),
    calibration_report_id: Optional[str] = Form(None),
    evaluation_version_id: Optional[str] = Form(None),
    cv_folds: int = Form(5, ge=2, le=20),
    random_seed: int = Form(42),
    run_method_comparison: bool = Form(False),
    run_robustness: bool = Form(False),
    robustness_scenario: str = Form("gaussian_noise"),
    robustness_intensity: float = Form(0.25, ge=0.0, le=1.0),
    file: Optional[UploadFile] = File(None)
):
    """
    Executes selective prediction & abstention intelligence evaluation.
    Supports either registered version ID or direct file upload.
    """
    valid_tasks = {"binary", "multiclass", "multilabel", "regression"}
    if task_type is not None and task_type not in valid_tasks:
        raise HTTPException(status_code=400, detail=f"Unsupported task_type '{task_type}'.")
    if task_type and model_name and not ModelCandidateRegistry.get_model_metadata(task_type, model_name):
        raise HTTPException(
            status_code=400,
            detail=f"Model '{model_name}' is not registered for task '{task_type}'."
        )

    try:
        uploaded_df = None
        if file is not None:
            content = await file.read()
            uploaded_df = pd.read_csv(io.BytesIO(content))
            version_meta = DatasetVersionRegistry.register_version(
                df=uploaded_df,
                source_filename=file.filename or "uploaded_dataset.csv",
                notes="Ad-hoc upload for Phase 18 Selective Prediction"
            )
            reference_version_id = version_meta["version_id"]
            os.makedirs("data", exist_ok=True)
            uploaded_df.to_csv(os.path.join("data", f"{reference_version_id}.csv"), index=False)

        if not reference_version_id:
            raise HTTPException(status_code=400, detail="reference_version_id or file upload is required.")
        if not model_name:
            raise HTTPException(status_code=400, detail="model_name is required.")
        if not task_type:
            raise HTTPException(status_code=400, detail="task_type is required (binary, multiclass, multilabel, regression).")

        report = SelectivePredictionService.run_and_save_selective_evaluation(
            reference_version_id=reference_version_id,
            model_name=model_name,
            task_type=task_type,
            target_col=target,
            benchmark_id=benchmark_id,
            calibration_report_id=calibration_report_id,
            evaluation_version_id=evaluation_version_id,
            df_ref=uploaded_df,
            cv_folds=cv_folds,
            random_seed=random_seed,
            run_method_comparison=run_method_comparison,
            run_robustness=run_robustness,
            robustness_scenario=robustness_scenario,
            robustness_intensity=robustness_intensity
        )
        return report

    except HTTPException:
        raise
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Selective prediction evaluation failed: {str(e)}")


@app.get("/api/selective-prediction")
def list_selective_predictions_endpoint(
    reference_version_id: Optional[str] = Query(None),
    model_name: Optional[str] = Query(None),
    task_type: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200)
):
    """Lists historical selective prediction reports with optional query filters."""
    try:
        return SelectivePredictionRegistry.list_reports(
            reference_version_id=reference_version_id,
            model_name=model_name,
            task_type=task_type,
            status=status,
            limit=limit
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list selective prediction reports: {str(e)}")


@app.get("/api/selective-prediction/{report_id}")
def get_selective_prediction_endpoint(report_id: str):
    """Retrieves complete serialized Selective Prediction report by ID."""
    report = SelectivePredictionRegistry.get_report(report_id)
    if not report:
        raise HTTPException(status_code=404, detail=f"Selective prediction report '{report_id}' not found.")
    return report


@app.get("/api/selective-prediction/{report_id}/risk-coverage")
def get_selective_risk_coverage_endpoint(report_id: str):
    """Retrieves Risk-Coverage curve points for a report."""
    curve = SelectivePredictionRegistry.get_risk_coverage(report_id)
    if not curve:
        report = SelectivePredictionRegistry.get_report(report_id)
        if not report:
            raise HTTPException(status_code=404, detail=f"Selective prediction report '{report_id}' not found.")
    return curve


@app.get("/api/selective-prediction/{report_id}/thresholds")
def get_selective_thresholds_endpoint(report_id: str):
    """Retrieves abstention threshold evaluation sweep for a report."""
    thresholds = SelectivePredictionRegistry.get_thresholds(report_id)
    if not thresholds:
        report = SelectivePredictionRegistry.get_report(report_id)
        if not report:
            raise HTTPException(status_code=404, detail=f"Selective prediction report '{report_id}' not found.")
    return thresholds


@app.get("/api/selective-prediction/{report_id}/classes")
def get_selective_classes_endpoint(report_id: str):
    """Retrieves class-specific selective prediction metrics for a report."""
    classes = SelectivePredictionRegistry.get_class_results(report_id)
    if not classes:
        report = SelectivePredictionRegistry.get_report(report_id)
        if not report:
            raise HTTPException(status_code=404, detail=f"Selective prediction report '{report_id}' not found.")
    return classes


@app.get("/api/selective-prediction/{report_id}/review-flags")
def get_selective_review_flags_endpoint(report_id: str):
    """Retrieves human review queue entries for a report."""
    flags = SelectivePredictionRegistry.get_review_flags(report_id)
    if not flags:
        report = SelectivePredictionRegistry.get_report(report_id)
        if not report:
            raise HTTPException(status_code=404, detail=f"Selective prediction report '{report_id}' not found.")
    return flags


@app.get("/api/selective-prediction/{report_id}/comparison")
def get_selective_comparison_endpoint(report_id: str):
    """Retrieves calibration comparison, robustness perturbation, and drift context for a report."""
    report = SelectivePredictionRegistry.get_report(report_id)
    if not report:
        raise HTTPException(status_code=404, detail=f"Selective prediction report '{report_id}' not found.")
    return {
        "report_id": report_id,
        "model_name": report.get("model_name"),
        "method_comparison": report.get("method_comparison"),
        "robustness_comparison": report.get("robustness_comparison"),
        "calibration_context": report.get("calibration_context"),
        "benchmark_context": report.get("benchmark_context"),
        "drift_context": report.get("drift_context"),
        "joint_performance_gain": report.get("joint_performance_gain"),
        "observed_operating_points": report.get("observed_operating_points")
    }


# ============================================================
# Phase 19 Problem Intelligence Engine Endpoints
# ============================================================

class ProblemAnalyzeRequest(BaseModel):
    prompt: str

class ProblemRefineRequest(BaseModel):
    refinement_text: str
    answers: Optional[Dict[str, str]] = None


@app.post("/api/problem-intelligence/analyze")
def analyze_problem_endpoint(request: ProblemAnalyzeRequest):
    """Formulates a natural-language problem description into a machine-readable ProblemSpecification."""
    if not request.prompt or not request.prompt.strip():
        raise HTTPException(status_code=400, detail="Problem description prompt cannot be empty.")
    try:
        svc = ProblemIntelligenceService()
        spec = svc.analyze_problem(request.prompt)
        return {
            "problem_id": spec.problem_id,
            "interpretation_status": spec.interpretation_status,
            "problem_specification": spec.model_dump(),
            "clarification_questions": [q.model_dump() for q in spec.clarification_questions]
        }
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Problem analysis failed: {str(e)}")


@app.get("/api/problem-intelligence")
def list_problems_endpoint(limit: int = Query(50, ge=1, le=200)):
    """Lists previously formulated problem specifications."""
    try:
        svc = ProblemIntelligenceService()
        return svc.list_problems(limit=limit)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list problems: {str(e)}")


@app.get("/api/problem-intelligence/{problem_id}")
def get_problem_endpoint(problem_id: str):
    """Retrieves full ProblemSpecification by ID."""
    svc = ProblemIntelligenceService()
    spec = svc.get_problem_by_id(problem_id)
    if not spec:
        raise HTTPException(status_code=404, detail=f"Problem specification '{problem_id}' not found.")
    return spec.model_dump()


@app.post("/api/problem-intelligence/{problem_id}/refine")
def refine_problem_endpoint(problem_id: str, request: ProblemRefineRequest):
    """Refines an existing ProblemSpecification based on user answers or additional natural-language context."""
    if not request.refinement_text or not request.refinement_text.strip():
        raise HTTPException(status_code=400, detail="Refinement text cannot be empty.")
    try:
        svc = ProblemIntelligenceService()
        updated = svc.refine_problem(
            problem_id=problem_id,
            refinement_text=request.refinement_text,
            answers=request.answers
        )
        return {
            "problem_id": updated.problem_id,
            "interpretation_status": updated.interpretation_status,
            "problem_specification": updated.model_dump(),
            "clarification_questions": [q.model_dump() for q in updated.clarification_questions]
        }
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Problem refinement failed: {str(e)}")


@app.get("/api/problem-intelligence/{problem_id}/evidence")
def get_problem_evidence_endpoint(problem_id: str):
    """Retrieves confidence decomposition and evidence spans for a problem specification."""
    try:
        svc = ProblemIntelligenceService()
        return svc.get_evidence(problem_id)
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve evidence: {str(e)}")


@app.get("/api/problem-intelligence/{problem_id}/questions")
def get_problem_questions_endpoint(problem_id: str):
    """Retrieves clarification questions for a problem specification."""
    try:
        svc = ProblemIntelligenceService()
        return svc.get_questions(problem_id)
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve questions: {str(e)}")


# -----------------------------------------------------------------------------
# Phase 20: Data Requirement Intelligence Endpoints
# -----------------------------------------------------------------------------

class GenerateRequirementsRequest(BaseModel):
    problem_id: str


class RefineRequirementsRequest(BaseModel):
    refinement_text: str


@app.post("/api/data-requirements/generate")
def generate_requirements_endpoint(request: GenerateRequirementsRequest):
    """Transforms a Phase 19 ProblemSpecification into a canonical DatasetRequirementSpecification."""
    if not request.problem_id or not request.problem_id.strip():
        raise HTTPException(status_code=400, detail="problem_id is required.")
    try:
        svc = DataRequirementService()
        drs = svc.generate_requirements(problem_id=request.problem_id.strip())
        return drs.model_dump()
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate dataset requirements: {str(e)}")


@app.get("/api/data-requirements")
def list_requirements_endpoint(limit: int = Query(50, ge=1, le=200)):
    """Lists summary of previously generated DatasetRequirementSpecifications."""
    try:
        svc = DataRequirementService()
        return svc.list_requirements(limit=limit)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list dataset requirements: {str(e)}")


@app.get("/api/data-requirements/{requirement_id}")
def get_requirement_endpoint(requirement_id: str):
    """Retrieves complete DatasetRequirementSpecification by ID."""
    svc = DataRequirementService()
    drs = svc.get_requirement(requirement_id)
    if not drs:
        raise HTTPException(status_code=404, detail=f"Requirement specification '{requirement_id}' not found.")
    return drs.model_dump()


@app.get("/api/data-requirements/problem/{problem_id}")
def get_requirement_by_problem_endpoint(problem_id: str):
    """Retrieves DatasetRequirementSpecification linked to a specific problem_id."""
    svc = DataRequirementService()
    drs = svc.get_by_problem_id(problem_id)
    if not drs:
        raise HTTPException(status_code=404, detail=f"No dataset requirements found for problem '{problem_id}'.")
    return drs.model_dump()


@app.post("/api/data-requirements/{requirement_id}/refine")
def refine_requirement_endpoint(requirement_id: str, request: RefineRequirementsRequest):
    """Non-destructively refines a DatasetRequirementSpecification based on user clarification."""
    if not request.refinement_text or not request.refinement_text.strip():
        raise HTTPException(status_code=400, detail="Refinement text cannot be empty.")
    try:
        svc = DataRequirementService()
        updated = svc.refine_requirements(requirement_id=requirement_id, refinement_text=request.refinement_text.strip())
        return updated.model_dump()
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to refine requirements: {str(e)}")


@app.get("/api/data-requirements/{requirement_id}/conflicts")
def get_requirement_conflicts_endpoint(requirement_id: str):
    """Retrieves conflict detections for a DatasetRequirementSpecification."""
    try:
        svc = DataRequirementService()
        return svc.get_conflicts(requirement_id)
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve conflicts: {str(e)}")


@app.get("/api/data-requirements/{requirement_id}/questions")
def get_requirement_questions_endpoint(requirement_id: str):
    """Retrieves clarification questions associated with a DatasetRequirementSpecification."""
    try:
        svc = DataRequirementService()
        return svc.get_questions(requirement_id)
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve questions: {str(e)}")


# -----------------------------------------------------------------------------
# Phase 21: Dataset Discovery & Source Aggregation Endpoints
# -----------------------------------------------------------------------------

from src.ml.dataset_discovery.discovery_schema import DiscoverySearchRequest
from src.services.dataset_discovery_service import DatasetDiscoveryService
from src.services.dataset_download_service import (
    DatasetDownloadService, SSRFSecurityError, DownloadQuotaExceededError
)


class CandidateDownloadRequest(BaseModel):
    max_size_bytes: Optional[int] = 100 * 1024 * 1024
    timeout_seconds: Optional[float] = 30.0


class CandidatePreviewRequest(BaseModel):
    stage_id: Optional[str] = None
    max_preview_rows: Optional[int] = 50


class CandidateImportRequest(BaseModel):
    stage_id: Optional[str] = None
    expected_sha256: str
    dataset_name: Optional[str] = None
    description: Optional[str] = None
    tags: Optional[List[str]] = None
    target_column: Optional[str] = None


@app.post("/api/dataset-discovery/search")
def discover_datasets_endpoint(request: DiscoverySearchRequest):
    """Executes multi-source dataset discovery based on a DatasetRequirementSpecification."""
    if not request.requirement_id or not request.requirement_id.strip():
        raise HTTPException(status_code=400, detail="requirement_id is required.")
    try:
        svc = DatasetDiscoveryService()
        session = svc.discover(
            requirement_id=request.requirement_id.strip(),
            providers=request.providers,
            max_results_per_provider=request.max_results_per_provider,
            max_queries_per_provider=request.max_queries_per_provider,
            use_cache=request.use_cache
        )
        return session.model_dump()
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Dataset discovery failed: {str(e)}")


@app.get("/api/dataset-discovery")
def list_discoveries_endpoint(limit: int = Query(50, ge=1, le=200)):
    """Lists historical dataset discovery sessions."""
    try:
        svc = DatasetDiscoveryService()
        return svc.list_discoveries(limit=limit)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list discovery sessions: {str(e)}")


@app.get("/api/dataset-discovery/providers")
def list_discovery_providers_endpoint():
    """Lists all registered dataset source providers and declared capabilities."""
    try:
        svc = DatasetDiscoveryService()
        return [p.model_dump() for p in svc.list_providers()]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list providers: {str(e)}")


@app.post("/api/dataset-discovery/providers/{provider_id}/health")
def check_provider_health_endpoint(provider_id: str):
    """Runs a real-time health check on a specific provider."""
    try:
        svc = DatasetDiscoveryService()
        health = svc.check_provider_health(provider_id)
        return health.model_dump()
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Provider health check failed: {str(e)}")


@app.get("/api/dataset-discovery/candidates/{candidate_id}")
def get_candidate_endpoint(candidate_id: str):
    """Retrieves a specific dataset candidate by its candidate_id."""
    svc = DatasetDiscoveryService()
    cand = svc.get_candidate(candidate_id)
    if not cand:
        raise HTTPException(status_code=404, detail=f"Dataset candidate '{candidate_id}' not found.")
    return cand.model_dump()


@app.post("/api/dataset-discovery/candidates/{candidate_id}/download")
def download_candidate_endpoint(
    candidate_id: str,
    request: Optional[CandidateDownloadRequest] = None
):
    """Securely downloads and stages a candidate dataset with SSRF protection and stream quotas."""
    max_size = request.max_size_bytes if request and request.max_size_bytes else 100 * 1024 * 1024
    timeout = request.timeout_seconds if request and request.timeout_seconds else 30.0
    try:
        res = DatasetDownloadService.download_candidate(
            candidate_id=candidate_id,
            max_size_bytes=max_size,
            timeout_seconds=timeout
        )
        return res
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke))
    except (SSRFSecurityError, DownloadQuotaExceededError, ValueError) as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Download failed: {str(e)}")


@app.post("/api/dataset-discovery/candidates/{candidate_id}/preview")
def preview_candidate_endpoint(
    candidate_id: str,
    request: CandidatePreviewRequest
):
    """Inspects and generates a preview of a staged candidate dataset up to 50 rows."""
    if not request.stage_id:
        raise HTTPException(status_code=400, detail="stage_id is required in request body.")
    try:
        res = DatasetDownloadService.preview_staged(
            stage_id=request.stage_id,
            max_preview_rows=request.max_preview_rows or 50
        )
        return res.model_dump(by_alias=True)
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Preview failed: {str(e)}")


@app.post("/api/dataset-discovery/staged/{stage_id}/preview")
def preview_staged_endpoint(
    stage_id: str,
    max_preview_rows: int = Query(50, ge=1, le=100)
):
    """Inspects and generates a preview of a staged candidate dataset up to 50 rows."""
    try:
        res = DatasetDownloadService.preview_staged(
            stage_id=stage_id,
            max_preview_rows=max_preview_rows
        )
        return res.model_dump(by_alias=True)
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Preview failed: {str(e)}")


@app.post("/api/dataset-discovery/candidates/{candidate_id}/import")
def import_candidate_endpoint(
    candidate_id: str,
    request: CandidateImportRequest
):
    """Explicitly registers a staged, previewed candidate dataset into the Dataset Workspace."""
    if not request.stage_id:
        raise HTTPException(status_code=400, detail="stage_id is required in request body.")
    if not request.expected_sha256:
        raise HTTPException(status_code=400, detail="expected_sha256 is required.")
    try:
        res = DatasetDownloadService.import_staged_to_workspace(
            stage_id=request.stage_id,
            expected_sha256=request.expected_sha256,
            dataset_name=request.dataset_name,
            description=request.description,
            tags=request.tags,
            target_column=request.target_column
        )
        return res
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Registration failed: {str(e)}")


@app.post("/api/dataset-discovery/staged/{stage_id}/import")
def import_staged_endpoint(
    stage_id: str,
    request: CandidateImportRequest
):
    """Explicitly registers a staged, previewed candidate dataset into the Dataset Workspace."""
    sid = request.stage_id or stage_id
    if not request.expected_sha256:
        raise HTTPException(status_code=400, detail="expected_sha256 is required.")
    try:
        res = DatasetDownloadService.import_staged_to_workspace(
            stage_id=sid,
            expected_sha256=request.expected_sha256,
            dataset_name=request.dataset_name,
            description=request.description,
            tags=request.tags,
            target_column=request.target_column
        )
        return res
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Registration failed: {str(e)}")


@app.get("/api/dataset-discovery/{discovery_id}")
def get_discovery_endpoint(discovery_id: str):
    """Retrieves complete DiscoverySession by ID."""
    svc = DatasetDiscoveryService()
    session = svc.get_discovery(discovery_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Discovery session '{discovery_id}' not found.")
    return session.model_dump()


@app.get("/api/dataset-discovery/{discovery_id}/candidates")
def get_discovery_candidates_endpoint(discovery_id: str):
    """Retrieves candidates discovered in a specific session."""
    try:
        svc = DatasetDiscoveryService()
        session = svc.get_discovery(discovery_id)
        if not session:
            raise HTTPException(status_code=404, detail=f"Discovery session '{discovery_id}' not found.")
        candidates = svc.get_candidates(discovery_id)
        return [c.model_dump() for c in candidates]
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve candidates: {str(e)}")


@app.get("/api/dataset-discovery/{discovery_id}/queries")
def get_discovery_queries_endpoint(discovery_id: str):
    """Retrieves execution queries and provenance for a discovery session."""
    try:
        svc = DatasetDiscoveryService()
        return svc.get_queries(discovery_id)
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve discovery queries: {str(e)}")


@app.get("/api/dataset-discovery/{discovery_id}/errors")
def get_discovery_errors_endpoint(discovery_id: str):
    """Retrieves normalized provider errors for a discovery session."""
    try:
        svc = DatasetDiscoveryService()
        return svc.get_errors(discovery_id)
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke))


# -----------------------------------------------------------------------------
# Phase 22: Dataset Verification & Evidence Endpoints
# -----------------------------------------------------------------------------

from src.ml.dataset_verification.verification_schema import DatasetVerificationRequest
from src.services.dataset_verification_service import DatasetVerificationService


@app.post("/api/dataset-verification/verify")
def verify_dataset_endpoint(request: DatasetVerificationRequest):
    """Verifies factual claims about a discovered dataset candidate and creates an auditable evidence record."""
    if not request.candidate_id or not request.candidate_id.strip():
        raise HTTPException(status_code=400, detail="candidate_id is required.")
    try:
        svc = DatasetVerificationService()
        record = svc.verify_candidate(
            candidate_id=request.candidate_id.strip(),
            verification_scope=request.verification_scope,
            allow_bounded_network=request.allow_bounded_network
        )
        return record.model_dump()
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Dataset verification failed: {str(e)}")


@app.get("/api/dataset-verification")
def list_verifications_endpoint(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    candidate_id: Optional[str] = None
):
    """Lists historical dataset verification records."""
    try:
        svc = DatasetVerificationService()
        return svc.list_verifications(limit=limit, offset=offset, candidate_id=candidate_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list verifications: {str(e)}")


@app.get("/api/dataset-verification/providers")
def list_verification_providers_endpoint():
    """Lists verification capability declarations across all supported providers."""
    try:
        svc = DatasetVerificationService()
        return [p.model_dump() for p in svc.list_providers()]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list verification provider capabilities: {str(e)}")


@app.get("/api/dataset-verification/candidate/{candidate_id}")
def get_verifications_by_candidate_endpoint(candidate_id: str):
    """Retrieves all verification snapshots (including historical versions) for a specific candidate."""
    try:
        svc = DatasetVerificationService()
        records = svc.get_verifications_for_candidate(candidate_id)
        return [r.model_dump() for r in records]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve verifications for candidate: {str(e)}")


@app.get("/api/dataset-verification/{verification_id}")
def get_verification_endpoint(verification_id: str):
    """Retrieves a complete DatasetVerificationRecord by ID."""
    svc = DatasetVerificationService()
    rec = svc.get_verification(verification_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Verification record '{verification_id}' not found.")
    return rec.model_dump()


@app.get("/api/dataset-verification/{verification_id}/evidence")
def get_verification_evidence_endpoint(verification_id: str):
    """Retrieves discrete evidence items for a verification record."""
    try:
        svc = DatasetVerificationService()
        items = svc.get_evidence(verification_id)
        return [item.model_dump() for item in items]
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve evidence items: {str(e)}")


@app.get("/api/dataset-verification/{verification_id}/conflicts")
def get_verification_conflicts_endpoint(verification_id: str):
    """Retrieves detected cross-source conflicts for a verification record."""
    try:
        svc = DatasetVerificationService()
        conflicts = svc.get_conflicts(verification_id)
        return [c.model_dump() for c in conflicts]
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve conflicts: {str(e)}")


@app.get("/api/dataset-verification/{verification_id}/access")
def get_verification_access_endpoint(verification_id: str):
    """Retrieves accessibility verification check results for a verification record."""
    try:
        svc = DatasetVerificationService()
        access = svc.get_access(verification_id)
        if not access:
            raise HTTPException(status_code=404, detail="No accessibility verification details found.")
        return access.model_dump()
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve access verification: {str(e)}")


@app.get("/api/dataset-verification/{verification_id}/schema")
def get_verification_schema_endpoint(verification_id: str):
    """Retrieves schema verification evidence for a verification record."""
    try:
        svc = DatasetVerificationService()
        schema_info = svc.get_schema(verification_id)
        if not schema_info:
            raise HTTPException(status_code=404, detail="No schema verification details found.")
        return schema_info.model_dump()
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve schema verification: {str(e)}")


@app.post("/api/dataset-verification/{verification_id}/refresh")
def refresh_verification_endpoint(verification_id: str):
    """Re-verifies mutable metadata and creates a new versioned verification snapshot."""
    try:
        svc = DatasetVerificationService()
        new_record = svc.refresh_verification(verification_id=verification_id)
        return new_record.model_dump()
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Verification refresh failed: {str(e)}")


# -----------------------------------------------------------------------------
# Phase 23: Problem–Dataset Matching Intelligence Endpoints
# -----------------------------------------------------------------------------

from src.ml.dataset_matching.matching_schema import DatasetMatchRequest, BatchMatchRequest
from src.services.dataset_matching_service import DatasetMatchingService, DatasetMatchingRegistry


@app.post("/api/dataset-matching/match")
def match_dataset_endpoint(request: DatasetMatchRequest):
    """
    Evaluates how well a verified dataset satisfies problem requirements,
    producing an auditable DatasetMatchRecord.
    """
    try:
        svc = DatasetMatchingService()
        record = svc.match_candidate(
            problem_id=request.problem_id.strip(),
            requirement_id=request.requirement_id.strip(),
            candidate_id=request.candidate_id.strip(),
            verification_id=request.verification_id.strip(),
        )
        return record.model_dump()
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Dataset matching failed: {str(e)}")


@app.get("/api/dataset-matching")
def list_matches_endpoint(
    limit: int = Query(50, ge=1, le=200),
    problem_id: Optional[str] = None,
    candidate_id: Optional[str] = None
):
    """Lists historical dataset match evaluation records."""
    try:
        svc = DatasetMatchingService()
        if problem_id:
            matches = svc.get_matches_by_problem(problem_id)
        elif candidate_id:
            matches = svc.get_matches_by_candidate(candidate_id)
        else:
            matches = svc.list_matches(limit=limit)
        return {"matches": [m.model_dump() for m in matches]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list matches: {str(e)}")


@app.get("/api/dataset-matching/{match_id}")
def get_match_endpoint(match_id: str):
    """Retrieves a complete DatasetMatchRecord by ID."""
    svc = DatasetMatchingService()
    rec = svc.get_match(match_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Match record '{match_id}' not found.")
    return rec.model_dump()


@app.get("/api/dataset-matching/problem/{problem_id}")
def get_matches_by_problem_endpoint(problem_id: str):
    """Retrieves all match evaluations for a given problem."""
    try:
        svc = DatasetMatchingService()
        matches = svc.get_matches_by_problem(problem_id)
        return {"matches": [m.model_dump() for m in matches]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve problem matches: {str(e)}")


@app.get("/api/dataset-matching/candidate/{candidate_id}")
def get_matches_by_candidate_endpoint(candidate_id: str):
    """Retrieves all match evaluations for a specific dataset candidate."""
    try:
        svc = DatasetMatchingService()
        matches = svc.get_matches_by_candidate(candidate_id)
        return {"matches": [m.model_dump() for m in matches]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve candidate matches: {str(e)}")


@app.get("/api/dataset-matching/{match_id}/requirements")
def get_match_requirements_endpoint(match_id: str):
    """Retrieves detailed requirement evaluations matrix for a match record."""
    svc = DatasetMatchingService()
    rec = svc.get_match(match_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Match record '{match_id}' not found.")
    return {"match_id": match_id, "requirements": [req.model_dump() for req in rec.requirement_evaluations]}


@app.get("/api/dataset-matching/{match_id}/evidence")
def get_match_evidence_endpoint(match_id: str):
    """Retrieves evidence items cited across requirement evaluations for a match record."""
    svc = DatasetMatchingService()
    rec = svc.get_match(match_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Match record '{match_id}' not found.")
    return {"match_id": match_id, "evidence_summary": rec.evidence_summary}


@app.get("/api/dataset-matching/{match_id}/conflicts")
def get_match_conflicts_endpoint(match_id: str):
    """Retrieves conflicts that affected match determinations for a match record."""
    svc = DatasetMatchingService()
    rec = svc.get_match(match_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Match record '{match_id}' not found.")
    return {"match_id": match_id, "conflicts": [c.model_dump() for c in rec.conflicts_affecting_match]}


@app.post("/api/dataset-matching/{match_id}/refresh")
def refresh_match_endpoint(match_id: str):
    """Re-evaluates match with the latest verification record, creating an immutable new snapshot version."""
    try:
        svc = DatasetMatchingService()
        new_record = svc.refresh_match(match_id)
        return new_record.model_dump()
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Match refresh failed: {str(e)}")


@app.get("/api/dataset-matching/{match_id}/explanation")
def get_match_explanation_endpoint(match_id: str):
    """Retrieves structured explanation and breakdown for a match record."""
    svc = DatasetMatchingService()
    rec = svc.get_match(match_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Match record '{match_id}' not found.")
    return {"match_id": match_id, "explanation": rec.explanation}


@app.post("/api/dataset-matching/batch")
def batch_match_endpoint(request: BatchMatchRequest):
    """
    Evaluates multiple candidates independently against a problem requirement specification.
    Does NOT rank or sort candidates.
    """
    try:
        svc = DatasetMatchingService()
        cand_ids = [c.strip() for c in request.candidate_ids if c.strip()]
        if not cand_ids and request.candidate_verification_pairs:
            cand_ids = [pair.candidate_id.strip() for pair in request.candidate_verification_pairs if pair.candidate_id.strip()]
        records = svc.batch_match(
            problem_id=request.problem_id.strip(),
            requirement_id=request.requirement_id.strip(),
            candidate_ids=cand_ids,
        )
        return {"matches": [r.model_dump() for r in records]}
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch matching failed: {str(e)}")


# -----------------------------------------------------------------------------
# PHASE 24: DATASET BUNDLE & COMPATIBILITY INTELLIGENCE ENDPOINTS
# -----------------------------------------------------------------------------

@app.post("/api/dataset-bundles/evaluate")
def evaluate_bundle_endpoint(request: Dict[str, Any]):
    """
    Evaluates compatibility across multiple candidate datasets to form a coherent bundle.
    Does NOT rank or optimize bundles.
    """
    try:
        from src.services.dataset_bundle_service import DatasetBundleService
        problem_id = request.get("problem_id", "").strip()
        requirement_id = request.get("requirement_id", "").strip()
        candidate_ids = [c.strip() for c in request.get("candidate_ids", []) if c.strip()]
        verification_ids = request.get("verification_ids")
        match_ids = request.get("match_ids")

        if not problem_id or not requirement_id or not candidate_ids:
            raise HTTPException(status_code=400, detail="Must provide problem_id, requirement_id, and at least 2 candidate_ids.")

        svc = DatasetBundleService()
        record = svc.evaluate_bundle(
            problem_id=problem_id,
            requirement_id=requirement_id,
            candidate_ids=candidate_ids,
            verification_ids=verification_ids,
            match_ids=match_ids
        )
        return record.model_dump()
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Dataset bundle evaluation failed: {str(e)}")


@app.get("/api/dataset-bundles")
def list_bundles_endpoint(
    limit: int = Query(50, ge=1, le=200),
    problem_id: Optional[str] = None
):
    """Lists historical dataset bundle compatibility evaluation records."""
    try:
        from src.services.dataset_bundle_service import DatasetBundleService
        svc = DatasetBundleService()
        bundles = svc.list_bundles(limit=limit, problem_id=problem_id)
        return {"bundles": [b.model_dump() for b in bundles]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list bundles: {str(e)}")


@app.get("/api/dataset-bundles/{bundle_id}")
def get_bundle_endpoint(bundle_id: str):
    """Retrieves a complete DatasetBundleRecord by ID."""
    from src.services.dataset_bundle_service import DatasetBundleService
    svc = DatasetBundleService()
    rec = svc.get_bundle(bundle_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Bundle record '{bundle_id}' not found.")
    return rec.model_dump()


@app.get("/api/dataset-bundles/{bundle_id}/members")
def get_bundle_members_endpoint(bundle_id: str):
    """Retrieves participating candidate members and their roles for a bundle."""
    from src.services.dataset_bundle_service import DatasetBundleService
    svc = DatasetBundleService()
    rec = svc.get_bundle(bundle_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Bundle record '{bundle_id}' not found.")
    return {"bundle_id": bundle_id, "members": [m.model_dump() for m in rec.members]}


@app.get("/api/dataset-bundles/{bundle_id}/relationships")
def get_bundle_relationships_endpoint(bundle_id: str):
    """Retrieves pairwise relationship graph edges and join key evaluations for a bundle."""
    from src.services.dataset_bundle_service import DatasetBundleService
    svc = DatasetBundleService()
    rec = svc.get_bundle(bundle_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Bundle record '{bundle_id}' not found.")
    return {"bundle_id": bundle_id, "relationships": [r.model_dump() for r in rec.relationships]}


@app.get("/api/dataset-bundles/{bundle_id}/requirements")
def get_bundle_requirements_endpoint(bundle_id: str):
    """Retrieves collective requirement coverage evaluations for a bundle."""
    from src.services.dataset_bundle_service import DatasetBundleService
    svc = DatasetBundleService()
    rec = svc.get_bundle(bundle_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Bundle record '{bundle_id}' not found.")
    return {"bundle_id": bundle_id, "requirement_evaluations": [e.model_dump() for e in rec.requirement_evaluations]}


@app.get("/api/dataset-bundles/{bundle_id}/conflicts")
def get_bundle_conflicts_endpoint(bundle_id: str):
    """Retrieves schema, duplication, or license conflicts identified for a bundle."""
    from src.services.dataset_bundle_service import DatasetBundleService
    svc = DatasetBundleService()
    rec = svc.get_bundle(bundle_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Bundle record '{bundle_id}' not found.")
    return {"bundle_id": bundle_id, "conflicts": rec.duplication_conflicts}


@app.get("/api/dataset-bundles/{bundle_id}/evidence")
def get_bundle_evidence_endpoint(bundle_id: str):
    """Retrieves evidence references cited across bundle relationships."""
    from src.services.dataset_bundle_service import DatasetBundleService
    svc = DatasetBundleService()
    rec = svc.get_bundle(bundle_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Bundle record '{bundle_id}' not found.")
    return {"bundle_id": bundle_id, "evidence_summary": rec.evidence_summary}


@app.get("/api/dataset-bundles/{bundle_id}/plan")
def get_bundle_plan_endpoint(bundle_id: str):
    """Retrieves the non-executing bundle compatibility plan, required operations, and risks."""
    from src.services.dataset_bundle_service import DatasetBundleService
    svc = DatasetBundleService()
    rec = svc.get_bundle(bundle_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Bundle record '{bundle_id}' not found.")
    return {"bundle_id": bundle_id, "plan": rec.compatibility_plan.model_dump()}


@app.post("/api/dataset-bundles/{bundle_id}/refresh")
def refresh_bundle_endpoint(bundle_id: str):
    """Re-evaluates a dataset bundle with the latest verification records, creating a new immutable snapshot."""
    try:
        from src.services.dataset_bundle_service import DatasetBundleService
        svc = DatasetBundleService()
        new_rec = svc.refresh_bundle(bundle_id)
        return new_rec.model_dump()
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Bundle refresh failed: {str(e)}")


# ==============================================================================
# PHASE 25: ALGORITHM CAPABILITY REGISTRY ENDPOINTS
# ==============================================================================

@app.get("/api/algorithm-registry")
def list_algorithms_endpoint(
    family: Optional[str] = None,
    paradigm: Optional[str] = None,
    task: Optional[str] = None,
    modality: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = Query(100, ge=1, le=500)
):
    """
    Lists algorithm capability records with neutral, descriptive metadata.
    Does NOT rank, recommend, or calculate suitability scores.
    """
    try:
        from src.services.algorithm_registry_service import AlgorithmRegistryService
        svc = AlgorithmRegistryService()
        algs = svc.list_algorithms(
            family=family,
            paradigm=paradigm,
            task=task,
            modality=modality,
            status=status,
            limit=limit
        )
        return {"algorithms": [a.model_dump() for a in algs]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list algorithms: {str(e)}")


@app.get("/api/algorithm-registry/search")
def search_algorithms_endpoint(
    q: str = Query(..., min_length=1, description="Keyword search query"),
    limit: int = Query(50, ge=1, le=200)
):
    """Searches algorithm records by keyword without ranking or recommending."""
    try:
        from src.services.algorithm_registry_service import AlgorithmRegistryService
        svc = AlgorithmRegistryService()
        results = svc.search_algorithms(query=q, limit=limit)
        return {"query": q, "count": len(results), "results": [r.model_dump() for r in results]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Algorithm search failed: {str(e)}")


@app.get("/api/algorithm-registry/families")
def list_algorithm_families_endpoint():
    """Lists all controlled algorithm families."""
    from src.services.algorithm_registry_service import AlgorithmRegistryService
    svc = AlgorithmRegistryService()
    return {"families": svc.list_families()}


@app.get("/api/algorithm-registry/tasks")
def list_algorithm_tasks_endpoint():
    """Lists all supported ML task capability types."""
    from src.services.algorithm_registry_service import AlgorithmRegistryService
    svc = AlgorithmRegistryService()
    return {"tasks": svc.list_tasks()}


@app.get("/api/algorithm-registry/modalities")
def list_algorithm_modalities_endpoint():
    """Lists all data modalities supported in registry taxonomy."""
    from src.services.algorithm_registry_service import AlgorithmRegistryService
    svc = AlgorithmRegistryService()
    return {"modalities": svc.list_modalities()}


@app.get("/api/algorithm-registry/snapshots")
def list_algorithm_snapshots_endpoint():
    """Lists historical immutable snapshots of the algorithm registry."""
    from src.services.algorithm_registry_service import AlgorithmRegistryService
    svc = AlgorithmRegistryService()
    snapshots = svc.list_snapshots()
    return {"snapshots": [s.model_dump() for s in snapshots]}


@app.post("/api/algorithm-registry/refresh")
def refresh_algorithm_registry_endpoint():
    """Re-seeds or updates algorithm definitions and creates an immutable registry snapshot."""
    try:
        from src.services.algorithm_registry_service import AlgorithmRegistryService
        svc = AlgorithmRegistryService()
        snapshot = svc.refresh_registry()
        return snapshot.model_dump()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to refresh algorithm registry: {str(e)}")


@app.get("/api/algorithm-registry/{algorithm_id}")
def get_algorithm_endpoint(algorithm_id: str):
    """Retrieves a full AlgorithmCapabilityRecord by ID or alias."""
    from src.services.algorithm_registry_service import AlgorithmRegistryService
    svc = AlgorithmRegistryService()
    rec = svc.get_algorithm(algorithm_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Algorithm '{algorithm_id}' not found in registry.")
    return rec.model_dump()


@app.get("/api/algorithm-registry/{algorithm_id}/capabilities")
def get_algorithm_capabilities_endpoint(algorithm_id: str):
    """Retrieves capability dimensions for an algorithm."""
    from src.services.algorithm_registry_service import AlgorithmRegistryService
    svc = AlgorithmRegistryService()
    caps = svc.get_algorithm_capabilities(algorithm_id)
    if not caps:
        raise HTTPException(status_code=404, detail=f"Algorithm '{algorithm_id}' not found in registry.")
    return caps


@app.get("/api/algorithm-registry/{algorithm_id}/requirements")
def get_algorithm_requirements_endpoint(algorithm_id: str):
    """Retrieves input, target, and data requirements for an algorithm."""
    from src.services.algorithm_registry_service import AlgorithmRegistryService
    svc = AlgorithmRegistryService()
    reqs = svc.get_algorithm_requirements(algorithm_id)
    if not reqs:
        raise HTTPException(status_code=404, detail=f"Algorithm '{algorithm_id}' not found in registry.")
    return reqs


@app.get("/api/algorithm-registry/{algorithm_id}/constraints")
def get_algorithm_constraints_endpoint(algorithm_id: str):
    """Retrieves constraints and contraindications for an algorithm."""
    from src.services.algorithm_registry_service import AlgorithmRegistryService
    svc = AlgorithmRegistryService()
    cons = svc.get_algorithm_constraints(algorithm_id)
    if not cons:
        raise HTTPException(status_code=404, detail=f"Algorithm '{algorithm_id}' not found in registry.")
    return cons


@app.get("/api/algorithm-registry/{algorithm_id}/limitations")
def get_algorithm_limitations_endpoint(algorithm_id: str):
    """Retrieves documented limitations and caveats for an algorithm."""
    from src.services.algorithm_registry_service import AlgorithmRegistryService
    svc = AlgorithmRegistryService()
    lims = svc.get_algorithm_limitations(algorithm_id)
    if not lims:
        raise HTTPException(status_code=404, detail=f"Algorithm '{algorithm_id}' not found in registry.")
    return lims


@app.get("/api/algorithm-registry/{algorithm_id}/implementations")
def get_algorithm_implementations_endpoint(algorithm_id: str):
    """Retrieves library-specific implementation records for an algorithm."""
    from src.services.algorithm_registry_service import AlgorithmRegistryService
    svc = AlgorithmRegistryService()
    impls = svc.get_algorithm_implementations(algorithm_id)
    if not impls:
        raise HTTPException(status_code=404, detail=f"Algorithm '{algorithm_id}' not found in registry.")
    return impls


@app.get("/api/algorithm-registry/{algorithm_id}/evidence")
def get_algorithm_evidence_endpoint(algorithm_id: str):
    """Retrieves empirical and documentation citations for an algorithm."""
    from src.services.algorithm_registry_service import AlgorithmRegistryService
    svc = AlgorithmRegistryService()
    evi = svc.get_algorithm_evidence(algorithm_id)
    if not evi:
        raise HTTPException(status_code=404, detail=f"Algorithm '{algorithm_id}' not found in registry.")
    return evi


@app.get("/api/algorithm-registry/{algorithm_id}/provenance")
def get_algorithm_provenance_endpoint(algorithm_id: str):
    """Retrieves source provenance and conflict records for an algorithm."""
    from src.services.algorithm_registry_service import AlgorithmRegistryService
    svc = AlgorithmRegistryService()
    prov = svc.get_algorithm_provenance(algorithm_id)
    if not prov:
        raise HTTPException(status_code=404, detail=f"Algorithm '{algorithm_id}' not found in registry.")
    return prov



@app.get("/api/algorithm-registry/{algorithm_id}/versions")
def get_algorithm_versions_endpoint(algorithm_id: str):
    """Retrieves version history and registration metadata for an algorithm."""
    from src.services.algorithm_registry_service import AlgorithmRegistryService
    svc = AlgorithmRegistryService()
    vers = svc.get_algorithm_versions(algorithm_id)
    if not vers:
        raise HTTPException(status_code=404, detail=f"Algorithm '{algorithm_id}' not found in registry.")
    return vers


# ==============================================================================
# PHASE 26: PROBLEM–DATASET–ALGORITHM INTELLIGENCE ENDPOINTS
# ==============================================================================

@app.get("/api/problem-dataset-algorithm")
@app.get("/api/pda")
def list_pda_analyses_endpoint(
    problem_id: Optional[str] = None,
    dataset_id: Optional[str] = None,
    algorithm_id: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = Query(100, ge=1, le=500)
):
    """
    Lists Problem–Dataset–Algorithm compatibility analyses.
    Does NOT rank, sort by suitability score, or recommend.
    """
    try:
        from src.services.problem_dataset_algorithm_service import ProblemDatasetAlgorithmService
        svc = ProblemDatasetAlgorithmService()
        analyses = svc.list_analyses(
            problem_id=problem_id,
            dataset_id=dataset_id,
            algorithm_id=algorithm_id,
            status=status,
            limit=limit
        )
        return {"analyses": [a.model_dump() for a in analyses]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list compatibility analyses: {str(e)}")


@app.get("/api/problem-dataset-algorithm/statuses")
@app.get("/api/pda/statuses")
def list_pda_statuses_endpoint():
    """Lists canonical compatibility status vocabulary for Phase 26."""
    from src.services.problem_dataset_algorithm_service import ProblemDatasetAlgorithmService
    svc = ProblemDatasetAlgorithmService()
    return {"statuses": svc.list_statuses()}


@app.get("/api/problem-dataset-algorithm/requirements/types")
@app.get("/api/pda/requirements/types")
def list_pda_requirement_types_endpoint():
    """Lists evaluated requirement and capability dimension types."""
    from src.services.problem_dataset_algorithm_service import ProblemDatasetAlgorithmService
    svc = ProblemDatasetAlgorithmService()
    return {"requirement_types": svc.list_requirement_types()}


@app.get("/api/problem-dataset-algorithm/search")
@app.get("/api/pda/search")
def search_pda_analyses_endpoint(
    q: str = Query(..., min_length=1, description="Search query"),
    limit: int = Query(50, ge=1, le=200)
):
    """Searches compatibility analyses by keyword without ranking or recommending."""
    try:
        from src.services.problem_dataset_algorithm_service import ProblemDatasetAlgorithmService
        svc = ProblemDatasetAlgorithmService()
        results = svc.search_analyses(query=q, limit=limit)
        return {"query": q, "count": len(results), "results": [r.model_dump() for r in results]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis search failed: {str(e)}")


@app.post("/api/problem-dataset-algorithm/analyze")
@app.post("/api/pda/analyze")
def analyze_pda_endpoint(input_data: dict = Body(...)):
    """
    Executes a deterministic compatibility analysis across Problem, Dataset, and Algorithm layers.
    Validates that referenced upstream entities exist.
    """
    try:
        from src.ml.problem_dataset_algorithm.pda_schemas import ProblemDatasetAlgorithmAnalysisInput
        from src.services.problem_dataset_algorithm_service import ProblemDatasetAlgorithmService

        pda_input = ProblemDatasetAlgorithmAnalysisInput.model_validate(input_data)
        svc = ProblemDatasetAlgorithmService()
        record = svc.analyze(pda_input)
        return record.model_dump()
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Compatibility analysis failed: {str(e)}")


@app.post("/api/problem-dataset-algorithm/refresh")
@app.post("/api/pda/refresh")
def refresh_pda_endpoint(input_payload: dict = Body(...)):
    """Re-runs compatibility analysis for an existing record with latest snapshots."""
    try:
        from src.services.problem_dataset_algorithm_service import ProblemDatasetAlgorithmService
        analysis_id = input_payload.get("analysis_id")
        if not analysis_id:
            raise HTTPException(status_code=400, detail="Missing 'analysis_id' in refresh payload.")
        svc = ProblemDatasetAlgorithmService()
        record = svc.refresh_analysis(analysis_id)
        return record.model_dump()
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Refresh failed: {str(e)}")


@app.get("/api/problem-dataset-algorithm/{analysis_id}")
@app.get("/api/pda/{analysis_id}")
def get_pda_analysis_endpoint(analysis_id: str):
    """Retrieves full ProblemDatasetAlgorithmAnalysisRecord by analysis ID."""
    from src.services.problem_dataset_algorithm_service import ProblemDatasetAlgorithmService
    svc = ProblemDatasetAlgorithmService()
    rec = svc.get_analysis(analysis_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Analysis '{analysis_id}' not found.")
    return rec.model_dump()


@app.get("/api/problem-dataset-algorithm/{analysis_id}/requirements")
@app.get("/api/pda/{analysis_id}/requirements")
def get_pda_requirements_endpoint(analysis_id: str):
    """Retrieves granular requirement evaluations for an analysis."""
    from src.services.problem_dataset_algorithm_service import ProblemDatasetAlgorithmService
    svc = ProblemDatasetAlgorithmService()
    reqs = svc.get_requirements(analysis_id)
    if reqs is None:
        raise HTTPException(status_code=404, detail=f"Analysis '{analysis_id}' not found.")
    return {"analysis_id": analysis_id, "requirement_evaluations": reqs}


@app.get("/api/problem-dataset-algorithm/{analysis_id}/features")
@app.get("/api/pda/{analysis_id}/features")
def get_pda_features_endpoint(analysis_id: str):
    """Retrieves feature-level evaluations and identifier risk checks."""
    from src.services.problem_dataset_algorithm_service import ProblemDatasetAlgorithmService
    svc = ProblemDatasetAlgorithmService()
    feats = svc.get_features(analysis_id)
    if feats is None:
        raise HTTPException(status_code=404, detail=f"Analysis '{analysis_id}' not found.")
    return {"analysis_id": analysis_id, "feature_evaluations": feats}


@app.get("/api/problem-dataset-algorithm/{analysis_id}/target")
@app.get("/api/pda/{analysis_id}/target")
def get_pda_target_endpoint(analysis_id: str):
    """Retrieves target-level compatibility evaluations."""
    from src.services.problem_dataset_algorithm_service import ProblemDatasetAlgorithmService
    svc = ProblemDatasetAlgorithmService()
    targ = svc.get_target(analysis_id)
    if targ is None:
        raise HTTPException(status_code=404, detail=f"Analysis '{analysis_id}' not found.")
    return {"analysis_id": analysis_id, "target_evaluations": targ}


@app.get("/api/problem-dataset-algorithm/{analysis_id}/capabilities")
@app.get("/api/pda/{analysis_id}/capabilities")
def get_pda_capabilities_endpoint(analysis_id: str):
    """Retrieves algorithm capability evaluations for an analysis."""
    from src.services.problem_dataset_algorithm_service import ProblemDatasetAlgorithmService
    svc = ProblemDatasetAlgorithmService()
    caps = svc.get_capabilities(analysis_id)
    if caps is None:
        raise HTTPException(status_code=404, detail=f"Analysis '{analysis_id}' not found.")
    return {"analysis_id": analysis_id, "capability_evaluations": caps}


@app.get("/api/problem-dataset-algorithm/{analysis_id}/evidence")
@app.get("/api/pda/{analysis_id}/evidence")
def get_pda_evidence_endpoint(analysis_id: str):
    """Retrieves aggregated evidence citations and provenance links."""
    from src.services.problem_dataset_algorithm_service import ProblemDatasetAlgorithmService
    svc = ProblemDatasetAlgorithmService()
    evi = svc.get_evidence(analysis_id)
    if evi is None:
        raise HTTPException(status_code=404, detail=f"Analysis '{analysis_id}' not found.")
    return evi


@app.get("/api/problem-dataset-algorithm/{analysis_id}/conflicts")
@app.get("/api/pda/{analysis_id}/conflicts")
def get_pda_conflicts_endpoint(analysis_id: str):
    """Retrieves documented evidence conflicts without silent resolution."""
    from src.services.problem_dataset_algorithm_service import ProblemDatasetAlgorithmService
    svc = ProblemDatasetAlgorithmService()
    conf = svc.get_conflicts(analysis_id)
    if conf is None:
        raise HTTPException(status_code=404, detail=f"Analysis '{analysis_id}' not found.")
    return {"analysis_id": analysis_id, "conflicts": conf}


@app.get("/api/problem-dataset-algorithm/{analysis_id}/unresolved")
@app.get("/api/pda/{analysis_id}/unresolved")
def get_pda_unresolved_endpoint(analysis_id: str):
    """Retrieves unresolved questions and unknown dimensions."""
    from src.services.problem_dataset_algorithm_service import ProblemDatasetAlgorithmService
    svc = ProblemDatasetAlgorithmService()
    unres = svc.get_unresolved(analysis_id)
    if unres is None:
        raise HTTPException(status_code=404, detail=f"Analysis '{analysis_id}' not found.")
    return {"analysis_id": analysis_id, "unresolved_questions": unres}


@app.get("/api/problem-dataset-algorithm/{analysis_id}/snapshot")
@app.get("/api/pda/{analysis_id}/snapshot")
def get_pda_snapshot_endpoint(analysis_id: str):
    """Retrieves immutable snapshot metadata for reproducibility."""
    from src.services.problem_dataset_algorithm_service import ProblemDatasetAlgorithmService
    svc = ProblemDatasetAlgorithmService()
    snap = svc.get_snapshot(analysis_id)
    if snap is None:
        raise HTTPException(status_code=404, detail=f"Snapshot for analysis '{analysis_id}' not found.")
    return snap


# ============================================================
# PHASE 27: ALGORITHM SUITABILITY & DECISION INTELLIGENCE ENDPOINTS
# ============================================================

class AlgorithmDecisionCreateRequest(BaseModel):
    problem_id: str
    dataset_id: str
    candidate_algorithms: List[str]
    criteria: List[Dict[str, Any]]
    pda_analysis_ids: Optional[List[str]] = None
    bundle_id: Optional[str] = None
    decision_id: Optional[str] = None


@app.get("/api/algorithm-decision")
@app.get("/api/ad")
def list_algorithm_decisions_endpoint():
    """Lists all registered decision analyses (unranked)."""
    from src.services.algorithm_decision_service import AlgorithmDecisionService
    svc = AlgorithmDecisionService()
    return {"decisions": svc.list_decisions()}


@app.get("/api/algorithm-decision/statuses")
@app.get("/api/ad/statuses")
def get_decision_statuses_endpoint():
    """Retrieves controlled vocabulary of suitability states and criteria priorities."""
    from src.services.algorithm_decision_service import AlgorithmDecisionService
    svc = AlgorithmDecisionService()
    return svc.get_statuses()


@app.get("/api/algorithm-decision/criteria/types")
@app.get("/api/ad/criteria/types")
def get_decision_criteria_types_endpoint():
    """Retrieves catalog of standard decision criteria."""
    from src.services.algorithm_decision_service import AlgorithmDecisionService
    svc = AlgorithmDecisionService()
    return {"standard_criteria": svc.get_criteria_types()}


@app.get("/api/algorithm-decision/search")
@app.get("/api/ad/search")
def search_algorithm_decisions_endpoint(
    query: Optional[str] = Query(None, description="Unranked keyword search"),
    status: Optional[str] = Query(None, description="Suitability status filter"),
):
    """Searches decisions using unranked filtering."""
    from src.services.algorithm_decision_service import AlgorithmDecisionService
    svc = AlgorithmDecisionService()
    return {"results": svc.search_decisions(query=query, status=status)}


@app.post("/api/algorithm-decision/create")
@app.post("/api/ad/create")
def create_algorithm_decision_endpoint(req: AlgorithmDecisionCreateRequest):
    """Creates DecisionProfile and executes complete multi-criteria suitability analysis."""
    from src.services.algorithm_decision_service import AlgorithmDecisionService
    svc = AlgorithmDecisionService()
    try:
        record = svc.create_and_evaluate_decision(
            problem_id=req.problem_id,
            dataset_id=req.dataset_id,
            candidate_algorithms=req.candidate_algorithms,
            criteria=req.criteria,
            pda_analysis_ids=req.pda_analysis_ids,
            bundle_id=req.bundle_id,
            decision_id=req.decision_id,
        )
        return record
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/algorithm-decision/evaluate")
@app.post("/api/ad/evaluate")
def evaluate_algorithm_decision_endpoint(req: AlgorithmDecisionCreateRequest):
    """Evaluates candidate algorithms against explicit decision criteria profile."""
    from src.services.algorithm_decision_service import AlgorithmDecisionService
    svc = AlgorithmDecisionService()
    try:
        record = svc.create_and_evaluate_decision(
            problem_id=req.problem_id,
            dataset_id=req.dataset_id,
            candidate_algorithms=req.candidate_algorithms,
            criteria=req.criteria,
            pda_analysis_ids=req.pda_analysis_ids,
            bundle_id=req.bundle_id,
            decision_id=req.decision_id,
        )
        return record
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/algorithm-decision/refresh")
@app.post("/api/ad/refresh")
def refresh_algorithm_decision_endpoint(decision_id: str = Body(..., embed=True)):
    """Refreshes an existing decision analysis against upstream state."""
    from src.services.algorithm_decision_service import AlgorithmDecisionService
    svc = AlgorithmDecisionService()
    refreshed = svc.refresh_decision(decision_id)
    if not refreshed:
        raise HTTPException(status_code=404, detail=f"Decision '{decision_id}' not found.")
    return refreshed


@app.get("/api/algorithm-decision/{decision_id}")
@app.get("/api/ad/{decision_id}")
def get_algorithm_decision_endpoint(decision_id: str):
    """Retrieves complete AlgorithmDecisionRecord by ID."""
    from src.services.algorithm_decision_service import AlgorithmDecisionService
    svc = AlgorithmDecisionService()
    rec = svc.get_decision(decision_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Decision '{decision_id}' not found.")
    return rec


@app.get("/api/algorithm-decision/{decision_id}/criteria")
@app.get("/api/ad/{decision_id}/criteria")
def get_decision_criteria_endpoint(decision_id: str):
    """Retrieves explicit criteria profile for a decision."""
    from src.services.algorithm_decision_service import AlgorithmDecisionService
    svc = AlgorithmDecisionService()
    criteria = svc.get_criteria(decision_id)
    if criteria is None:
        raise HTTPException(status_code=404, detail=f"Decision '{decision_id}' not found.")
    return {"decision_id": decision_id, "criteria": criteria}


@app.get("/api/algorithm-decision/{decision_id}/evaluations")
@app.get("/api/ad/{decision_id}/evaluations")
def get_decision_evaluations_endpoint(
    decision_id: str,
    algorithm_id: Optional[str] = Query(None, description="Optional algorithm filter")
):
    """Retrieves granular suitability evaluations."""
    from src.services.algorithm_decision_service import AlgorithmDecisionService
    svc = AlgorithmDecisionService()
    evals = svc.get_evaluations(decision_id, algorithm_id=algorithm_id)
    if evals is None:
        raise HTTPException(status_code=404, detail=f"Decision '{decision_id}' not found.")
    return {"decision_id": decision_id, "evaluations": evals}


@app.get("/api/algorithm-decision/{decision_id}/tradeoffs")
@app.get("/api/ad/{decision_id}/tradeoffs")
def get_decision_tradeoffs_endpoint(decision_id: str):
    """Retrieves multi-criteria trade-offs between candidate algorithms."""
    from src.services.algorithm_decision_service import AlgorithmDecisionService
    svc = AlgorithmDecisionService()
    tradeoffs = svc.get_tradeoffs(decision_id)
    if tradeoffs is None:
        raise HTTPException(status_code=404, detail=f"Decision '{decision_id}' not found.")
    return {"decision_id": decision_id, "tradeoffs": tradeoffs}


@app.get("/api/algorithm-decision/{decision_id}/evidence")
@app.get("/api/ad/{decision_id}/evidence")
def get_decision_evidence_endpoint(decision_id: str):
    """Retrieves decision evidence graph and citations."""
    from src.services.algorithm_decision_service import AlgorithmDecisionService
    svc = AlgorithmDecisionService()
    evi = svc.get_evidence(decision_id)
    if evi is None:
        raise HTTPException(status_code=404, detail=f"Decision '{decision_id}' not found.")
    return evi


@app.get("/api/algorithm-decision/{decision_id}/conflicts")
@app.get("/api/ad/{decision_id}/conflicts")
def get_decision_conflicts_endpoint(decision_id: str):
    """Retrieves conflicting evidence records."""
    from src.services.algorithm_decision_service import AlgorithmDecisionService
    svc = AlgorithmDecisionService()
    conf = svc.get_conflicts(decision_id)
    if conf is None:
        raise HTTPException(status_code=404, detail=f"Decision '{decision_id}' not found.")
    return {"decision_id": decision_id, "conflicts": conf}


@app.get("/api/algorithm-decision/{decision_id}/unresolved")
@app.get("/api/ad/{decision_id}/unresolved")
def get_decision_unresolved_endpoint(decision_id: str):
    """Retrieves unresolved questions and unknown dimensions."""
    from src.services.algorithm_decision_service import AlgorithmDecisionService
    svc = AlgorithmDecisionService()
    unres = svc.get_unresolved(decision_id)
    if unres is None:
        raise HTTPException(status_code=404, detail=f"Decision '{decision_id}' not found.")
    return {"decision_id": decision_id, "unresolved_questions": unres}


@app.get("/api/algorithm-decision/{decision_id}/snapshot")
@app.get("/api/ad/{decision_id}/snapshot")
def get_decision_snapshot_endpoint(decision_id: str):
    """Retrieves immutable decision snapshot metadata."""
    from src.services.algorithm_decision_service import AlgorithmDecisionService
    svc = AlgorithmDecisionService()
    snap = svc.get_snapshot(decision_id)
    if snap is None:
        raise HTTPException(status_code=404, detail=f"Snapshot for decision '{decision_id}' not found.")
    return snap


# ==========================================
# PHASE 28: EMPIRICAL ALGORITHM EVALUATION & EXPERIMENTS
# ==========================================

@app.get("/api/algorithm-experiments/metrics/catalog")
def get_algorithm_experiments_metrics_catalog(task_type: Optional[str] = Query(None)):
    """15. GET /api/algorithm-experiments/metrics/catalog — List supported evaluation metrics."""
    from src.services.algorithm_evaluation_service import AlgorithmEvaluationService
    svc = AlgorithmEvaluationService()
    return svc.get_metrics_catalog(task_type=task_type)


@app.get("/api/algorithm-experiments")
def list_algorithm_experiments():
    """1. GET /api/algorithm-experiments — List all recorded experiments."""
    from src.services.algorithm_evaluation_service import AlgorithmEvaluationService
    svc = AlgorithmEvaluationService()
    return svc.list_experiments()


@app.post("/api/algorithm-experiments/create")
def create_algorithm_experiment(payload: Dict[str, Any] = Body(...)):
    """12. POST /api/algorithm-experiments/create — Plan and register a new experiment."""
    from src.services.algorithm_evaluation_service import AlgorithmEvaluationService
    svc = AlgorithmEvaluationService()
    try:
        return svc.create_experiment(payload)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/algorithm-experiments/validate")
def validate_algorithm_experiment(payload: Dict[str, Any] = Body(...)):
    """13. POST /api/algorithm-experiments/validate — Validate feasibility and eligibility."""
    from src.services.algorithm_evaluation_service import AlgorithmEvaluationService
    svc = AlgorithmEvaluationService()
    try:
        return svc.validate_experiment(payload)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/algorithm-experiments/run")
def run_algorithm_experiment(payload: Dict[str, Any] = Body(...)):
    """14. POST /api/algorithm-experiments/run — Execute controlled empirical evaluation."""
    from src.services.algorithm_evaluation_service import AlgorithmEvaluationService
    svc = AlgorithmEvaluationService()
    try:
        return svc.run_experiment(payload)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/algorithm-experiments/{experiment_id}")
def get_algorithm_experiment(experiment_id: str):
    """2. GET /api/algorithm-experiments/{experiment_id} — Get experiment record."""
    from src.services.algorithm_evaluation_service import AlgorithmEvaluationService
    svc = AlgorithmEvaluationService()
    exp = svc.get_experiment(experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail=f"Experiment '{experiment_id}' not found.")
    return exp


@app.get("/api/algorithm-experiments/{experiment_id}/protocol")
def get_algorithm_experiment_protocol(experiment_id: str):
    """3. GET /api/algorithm-experiments/{experiment_id}/protocol — Get experiment protocol."""
    from src.services.algorithm_evaluation_service import AlgorithmEvaluationService
    svc = AlgorithmEvaluationService()
    proto = svc.get_protocol(experiment_id)
    if not proto:
        raise HTTPException(status_code=404, detail=f"Protocol for experiment '{experiment_id}' not found.")
    return proto


@app.get("/api/algorithm-experiments/{experiment_id}/metrics")
def get_algorithm_experiment_metrics(experiment_id: str):
    """4. GET /api/algorithm-experiments/{experiment_id}/metrics — Get aggregated metrics."""
    from src.services.algorithm_evaluation_service import AlgorithmEvaluationService
    svc = AlgorithmEvaluationService()
    metrics = svc.get_metrics(experiment_id)
    return {"experiment_id": experiment_id, "metrics": metrics}


@app.get("/api/algorithm-experiments/{experiment_id}/folds")
def get_algorithm_experiment_folds(experiment_id: str):
    """5. GET /api/algorithm-experiments/{experiment_id}/folds — Get fold observations."""
    from src.services.algorithm_evaluation_service import AlgorithmEvaluationService
    svc = AlgorithmEvaluationService()
    folds = svc.get_folds(experiment_id)
    return {"experiment_id": experiment_id, "folds": folds}


@app.get("/api/algorithm-experiments/{experiment_id}/runs")
def get_algorithm_experiment_runs(experiment_id: str):
    """6. GET /api/algorithm-experiments/{experiment_id}/runs — Get run summaries."""
    from src.services.algorithm_evaluation_service import AlgorithmEvaluationService
    svc = AlgorithmEvaluationService()
    runs = svc.get_runs(experiment_id)
    return {"experiment_id": experiment_id, "runs": runs}


@app.get("/api/algorithm-experiments/{experiment_id}/resources")
def get_algorithm_experiment_resources(experiment_id: str):
    """7. GET /api/algorithm-experiments/{experiment_id}/resources — Get resource telemetry."""
    from src.services.algorithm_evaluation_service import AlgorithmEvaluationService
    svc = AlgorithmEvaluationService()
    res = svc.get_resources(experiment_id)
    if not res:
        return {"experiment_id": experiment_id, "resource_measurements": "UNKNOWN"}
    return res


@app.get("/api/algorithm-experiments/{experiment_id}/failures")
def get_algorithm_experiment_failures(experiment_id: str):
    """8. GET /api/algorithm-experiments/{experiment_id}/failures — Get failure events."""
    from src.services.algorithm_evaluation_service import AlgorithmEvaluationService
    svc = AlgorithmEvaluationService()
    fails = svc.get_failures(experiment_id)
    return {"experiment_id": experiment_id, "failures": fails}


@app.get("/api/algorithm-experiments/{experiment_id}/evidence")
def get_algorithm_experiment_evidence(experiment_id: str):
    """9. GET /api/algorithm-experiments/{experiment_id}/evidence — Get evidence items."""
    from src.services.algorithm_evaluation_service import AlgorithmEvaluationService
    svc = AlgorithmEvaluationService()
    evi = svc.get_evidence(experiment_id)
    return {"experiment_id": experiment_id, "evidence": evi}


@app.get("/api/algorithm-experiments/{experiment_id}/provenance")
def get_algorithm_experiment_provenance(experiment_id: str):
    """10. GET /api/algorithm-experiments/{experiment_id}/provenance — Get provenance lineage."""
    from src.services.algorithm_evaluation_service import AlgorithmEvaluationService
    svc = AlgorithmEvaluationService()
    return svc.get_provenance(experiment_id)


@app.get("/api/algorithm-experiments/{experiment_id}/snapshot")
def get_algorithm_experiment_snapshot(experiment_id: str):
    """11. GET /api/algorithm-experiments/{experiment_id}/snapshot — Get reproducibility snapshot."""
    from src.services.algorithm_evaluation_service import AlgorithmEvaluationService
    svc = AlgorithmEvaluationService()
    snap = svc.get_snapshot(experiment_id)
    if not snap:
        raise HTTPException(status_code=404, detail=f"Snapshot for experiment '{experiment_id}' not found.")
    return snap


# =============================================================================
# PHASE 29: EMPIRICAL EVIDENCE SYNTHESIS & MODEL DECISION INTELLIGENCE ENDPOINTS
# =============================================================================

@app.get("/api/decision-analyses")
def list_decision_analyses_endpoint():
    """1. GET /api/decision-analyses — List all recorded empirical decision analyses."""
    from src.services.model_decision_service import ModelDecisionService
    svc = ModelDecisionService()
    return svc.list_analyses()


@app.post("/api/decision-analyses/create")
def create_decision_analysis_endpoint(payload: Dict[str, Any] = Body(...)):
    """POST /api/decision-analyses/create — Create/synthesize an empirical decision analysis."""
    if not payload.get("problem_id") or not payload.get("dataset_id"):
        raise HTTPException(status_code=400, detail="Fields 'problem_id' and 'dataset_id' are required.")
    if not payload.get("experiment_ids") and not payload.get("experiments"):
        raise HTTPException(status_code=400, detail="Either 'experiment_ids' or 'experiments' must be provided.")
    from src.services.model_decision_service import ModelDecisionService
    svc = ModelDecisionService()
    try:
        return svc.create_analysis(payload)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/decision-analyses/validate")
def validate_decision_analysis_endpoint(payload: Dict[str, Any] = Body(...)):
    """POST /api/decision-analyses/validate — Validate experiment eligibility and comparability."""
    from src.services.model_decision_service import ModelDecisionService
    svc = ModelDecisionService()
    try:
        return svc.validate_analysis(payload)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/decision-analyses/{analysis_id}")
def get_decision_analysis_endpoint(analysis_id: str):
    """2. GET /api/decision-analyses/{analysis_id} — Get complete decision analysis record."""
    from src.services.model_decision_service import ModelDecisionService
    svc = ModelDecisionService()
    rec = svc.get_analysis(analysis_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Decision analysis '{analysis_id}' not found.")
    return rec


@app.get("/api/decision-analyses/{analysis_id}/status")
def get_decision_analysis_status_endpoint(analysis_id: str):
    """GET /api/decision-analyses/{analysis_id}/status — Get decision analysis status."""
    from src.services.model_decision_service import ModelDecisionService
    svc = ModelDecisionService()
    rec = svc.get_analysis(analysis_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Decision analysis '{analysis_id}' not found.")
    return {"analysis_id": analysis_id, "analysis_status": rec.get("analysis_status")}


@app.get("/api/decision-analyses/{analysis_id}/alternatives")
def get_decision_analysis_alternatives_endpoint(analysis_id: str):
    """GET /api/decision-analyses/{analysis_id}/alternatives — Get decision alternatives."""
    from src.services.model_decision_service import ModelDecisionService
    svc = ModelDecisionService()
    res = svc.get_alternatives(analysis_id)
    if res is None:
        raise HTTPException(status_code=404, detail=f"Decision analysis '{analysis_id}' not found.")
    return {"analysis_id": analysis_id, "decision_alternatives": res}


@app.get("/api/decision-analyses/{analysis_id}/eligibility")
def get_decision_analysis_eligibility_endpoint(analysis_id: str):
    """3. GET /api/decision-analyses/{analysis_id}/eligibility — Get experiment eligibility assessments."""
    from src.services.model_decision_service import ModelDecisionService
    svc = ModelDecisionService()
    res = svc.get_eligibility(analysis_id)
    if res is None:
        raise HTTPException(status_code=404, detail=f"Decision analysis '{analysis_id}' not found.")
    return {"analysis_id": analysis_id, "eligibility_assessments": res}


@app.get("/api/decision-analyses/{analysis_id}/comparability")
def get_decision_analysis_comparability_endpoint(analysis_id: str):
    """4. GET /api/decision-analyses/{analysis_id}/comparability — Get experiment comparability records."""
    from src.services.model_decision_service import ModelDecisionService
    svc = ModelDecisionService()
    res = svc.get_comparability(analysis_id)
    if res is None:
        raise HTTPException(status_code=404, detail=f"Decision analysis '{analysis_id}' not found.")
    return {"analysis_id": analysis_id, "comparability_records": res}


@app.get("/api/decision-analyses/{analysis_id}/performance")
def get_decision_analysis_performance_endpoint(analysis_id: str):
    """5. GET /api/decision-analyses/{analysis_id}/performance — Get synthesized performance metrics."""
    from src.services.model_decision_service import ModelDecisionService
    svc = ModelDecisionService()
    res = svc.get_performance(analysis_id)
    if res is None:
        raise HTTPException(status_code=404, detail=f"Decision analysis '{analysis_id}' not found.")
    return {"analysis_id": analysis_id, "performance_summaries": res}


@app.get("/api/decision-analyses/{analysis_id}/uncertainty")
def get_decision_analysis_uncertainty_endpoint(analysis_id: str):
    """6. GET /api/decision-analyses/{analysis_id}/uncertainty — Get synthesized uncertainty intervals."""
    from src.services.model_decision_service import ModelDecisionService
    svc = ModelDecisionService()
    res = svc.get_uncertainty(analysis_id)
    if res is None:
        raise HTTPException(status_code=404, detail=f"Decision analysis '{analysis_id}' not found.")
    return {"analysis_id": analysis_id, "uncertainty_summaries": res}


@app.get("/api/decision-analyses/{analysis_id}/resources")
def get_decision_analysis_resources_endpoint(analysis_id: str):
    """7. GET /api/decision-analyses/{analysis_id}/resources — Get synthesized resource telemetry."""
    from src.services.model_decision_service import ModelDecisionService
    svc = ModelDecisionService()
    res = svc.get_resources(analysis_id)
    if res is None:
        raise HTTPException(status_code=404, detail=f"Decision analysis '{analysis_id}' not found.")
    return {"analysis_id": analysis_id, "resource_summaries": res}


@app.get("/api/decision-analyses/{analysis_id}/failures")
def get_decision_analysis_failures_endpoint(analysis_id: str):
    """8. GET /api/decision-analyses/{analysis_id}/failures — Get synthesized failure telemetry."""
    from src.services.model_decision_service import ModelDecisionService
    svc = ModelDecisionService()
    res = svc.get_failures(analysis_id)
    if res is None:
        raise HTTPException(status_code=404, detail=f"Decision analysis '{analysis_id}' not found.")
    return {"analysis_id": analysis_id, "failure_summaries": res}


@app.get("/api/decision-analyses/{analysis_id}/robustness")
def get_decision_analysis_robustness_endpoint(analysis_id: str):
    """9. GET /api/decision-analyses/{analysis_id}/robustness — Get synthesized robustness evidence."""
    from src.services.model_decision_service import ModelDecisionService
    svc = ModelDecisionService()
    res = svc.get_robustness(analysis_id)
    if res is None:
        raise HTTPException(status_code=404, detail=f"Decision analysis '{analysis_id}' not found.")
    return {"analysis_id": analysis_id, "robustness_summaries": res}


@app.get("/api/decision-analyses/{analysis_id}/criteria")
def get_decision_analysis_criteria_endpoint(analysis_id: str):
    """10. GET /api/decision-analyses/{analysis_id}/criteria — Get empirical criteria evaluations."""
    from src.services.model_decision_service import ModelDecisionService
    svc = ModelDecisionService()
    res = svc.get_criteria(analysis_id)
    if res is None:
        raise HTTPException(status_code=404, detail=f"Decision analysis '{analysis_id}' not found.")
    return {"analysis_id": analysis_id, "criterion_evaluations": res}


@app.get("/api/decision-analyses/{analysis_id}/tradeoffs")
def get_decision_analysis_tradeoffs_endpoint(analysis_id: str):
    """11. GET /api/decision-analyses/{analysis_id}/tradeoffs — Get multi-criteria trade-offs."""
    from src.services.model_decision_service import ModelDecisionService
    svc = ModelDecisionService()
    res = svc.get_tradeoffs(analysis_id)
    if res is None:
        raise HTTPException(status_code=404, detail=f"Decision analysis '{analysis_id}' not found.")
    return {"analysis_id": analysis_id, "tradeoffs": res}


@app.get("/api/decision-analyses/{analysis_id}/pareto")
def get_decision_analysis_pareto_endpoint(analysis_id: str):
    """12. GET /api/decision-analyses/{analysis_id}/pareto — Get Pareto frontier analysis."""
    from src.services.model_decision_service import ModelDecisionService
    svc = ModelDecisionService()
    res = svc.get_pareto(analysis_id)
    if res is None:
        return {"analysis_id": analysis_id, "pareto_analysis": None}
    return {"analysis_id": analysis_id, "pareto_analysis": res}


@app.get("/api/decision-analyses/{analysis_id}/evidence")
def get_decision_analysis_evidence_endpoint(analysis_id: str):
    """13. GET /api/decision-analyses/{analysis_id}/evidence — Get decision evidence links."""
    from src.services.model_decision_service import ModelDecisionService
    svc = ModelDecisionService()
    res = svc.get_evidence(analysis_id)
    if res is None:
        raise HTTPException(status_code=404, detail=f"Decision analysis '{analysis_id}' not found.")
    return {"analysis_id": analysis_id, "evidence_links": res}


@app.get("/api/decision-analyses/{analysis_id}/provenance")
def get_decision_analysis_provenance_endpoint(analysis_id: str):
    """14. GET /api/decision-analyses/{analysis_id}/provenance — Get analysis audit provenance."""
    from src.services.model_decision_service import ModelDecisionService
    svc = ModelDecisionService()
    res = svc.get_provenance(analysis_id)
    if not res:
        raise HTTPException(status_code=404, detail=f"Provenance for decision analysis '{analysis_id}' not found.")
    return res


@app.get("/api/decision-analyses/{analysis_id}/snapshot")
def get_decision_analysis_snapshot_endpoint(analysis_id: str):
    """15. GET /api/decision-analyses/{analysis_id}/snapshot — Get deterministic SHA-256 snapshot."""
    from src.services.model_decision_service import ModelDecisionService
    svc = ModelDecisionService()
    snap = svc.get_snapshot(analysis_id)
    if not snap:
        raise HTTPException(status_code=404, detail=f"Snapshot for decision analysis '{analysis_id}' not found.")
    return snap


# ==========================================
# PHASE 30: MODEL SELECTION, APPROVAL & DEPLOYMENT READINESS REST API
# ==========================================

class CreateSelectionRequest(BaseModel):
    decision_analysis_id: str
    problem_id: Optional[str] = "problem_default"
    dataset_id: Optional[str] = "dataset_default"
    dataset_version: Optional[str] = "1.0.0"
    candidate_alternatives: Optional[List[Dict[str, Any]]] = None
    selection_policy: Optional[Dict[str, Any]] = None
    actor: Optional[str] = "system"


class HumanDecisionRequest(BaseModel):
    selected_algorithm_id: str
    selected_implementation_id: Optional[str] = "default"
    decision_maker: str
    selection_reason: str
    acknowledged_risks: Optional[List[str]] = None
    acknowledged_unknowns: Optional[List[str]] = None


class ApprovalActionRequest(BaseModel):
    reviewer: str
    comment: str
    conditions: Optional[List[Dict[str, Any]]] = None


class ReadinessEvaluateRequest(BaseModel):
    feature_contract: Optional[Dict[str, Any]] = None
    preprocessing_contract: Optional[Dict[str, Any]] = None
    environment_manifest: Optional[Dict[str, Any]] = None
    monitoring_contract: Optional[Dict[str, Any]] = None
    rollback_contract: Optional[Dict[str, Any]] = None
    model_artifact_metadata: Optional[Dict[str, Any]] = None
    deployment_dataset_metadata: Optional[Dict[str, Any]] = None
    operational_telemetry: Optional[Dict[str, Any]] = None
    latency_constraint_ms: Optional[float] = 50.0
    memory_constraint_mb: Optional[float] = 512.0
    security_verified: Optional[bool] = True


@app.get("/api/model-selections")
def list_model_selections_endpoint(dataset_id: Optional[str] = None):
    """1. GET /api/model-selections — List all model selection records."""
    from src.services.model_selection_service import ModelSelectionService
    svc = ModelSelectionService()
    selections = svc.list_selections(dataset_id)
    return {"selections": [s.model_dump() for s in selections], "count": len(selections)}


@app.post("/api/model-selections")
def create_model_selection_endpoint(req: CreateSelectionRequest):
    """Create a new model selection record."""
    from src.services.model_selection_service import ModelSelectionService
    from src.ml.model_selection.selection_schemas import SelectionPolicy
    svc = ModelSelectionService()
    policy = SelectionPolicy(**req.selection_policy) if req.selection_policy else None
    rec = svc.create_selection(
        decision_analysis_id=req.decision_analysis_id,
        problem_id=req.problem_id or "problem_default",
        dataset_id=req.dataset_id or "dataset_default",
        dataset_version=req.dataset_version or "1.0.0",
        candidate_alternatives=req.candidate_alternatives,
        selection_policy=policy,
        actor=req.actor or "system",
    )
    return rec.model_dump()


@app.get("/api/model-selections/{selection_id}")
def get_model_selection_endpoint(selection_id: str):
    """2. GET /api/model-selections/{selection_id} — Get details of a model selection record."""
    from src.services.model_selection_service import ModelSelectionService
    svc = ModelSelectionService()
    rec = svc.get_selection(selection_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Model selection '{selection_id}' not found.")
    return rec.model_dump()


@app.get("/api/model-selections/{selection_id}/candidates")
def get_model_selection_candidates_endpoint(selection_id: str):
    """3. GET /api/model-selections/{selection_id}/candidates — Get candidate alternatives."""
    from src.services.model_selection_service import ModelSelectionService
    svc = ModelSelectionService()
    rec = svc.get_selection(selection_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Model selection '{selection_id}' not found.")
    return {"selection_id": selection_id, "candidates": rec.candidate_alternatives}


@app.get("/api/model-selections/{selection_id}/policy")
def get_model_selection_policy_endpoint(selection_id: str):
    """4. GET /api/model-selections/{selection_id}/policy — Get explicit selection policy."""
    from src.services.model_selection_service import ModelSelectionService
    svc = ModelSelectionService()
    rec = svc.get_selection(selection_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Model selection '{selection_id}' not found.")
    policy = svc.store.get_policy(rec.selection_policy_id)
    if not policy:
        raise HTTPException(status_code=404, detail=f"Policy '{rec.selection_policy_id}' not found.")
    return policy.model_dump()


@app.get("/api/model-selections/{selection_id}/evaluation")
def get_model_selection_evaluation_endpoint(selection_id: str):
    """5. GET /api/model-selections/{selection_id}/evaluation — Get machine candidate evaluations."""
    from src.services.model_selection_service import ModelSelectionService
    svc = ModelSelectionService()
    try:
        eval_res = svc.evaluate_selection(selection_id)
        return eval_res.model_dump()
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/api/model-selections/{selection_id}/decision")
def get_model_selection_decision_endpoint(selection_id: str):
    """6. GET /api/model-selections/{selection_id}/decision — Get recorded human selection decision."""
    from src.services.model_selection_service import ModelSelectionService
    svc = ModelSelectionService()
    rec = svc.get_selection(selection_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Model selection '{selection_id}' not found.")
    if not rec.human_decision:
        return {"selection_id": selection_id, "human_decision": None, "selection_status": rec.selection_status.value}
    return rec.human_decision.model_dump()


@app.post("/api/model-selections/{selection_id}/decide")
def record_human_decision_endpoint(selection_id: str, req: HumanDecisionRequest):
    """Record explicit human model selection decision."""
    from src.services.model_selection_service import ModelSelectionService
    svc = ModelSelectionService()
    try:
        rec = svc.record_human_selection(
            selection_id=selection_id,
            selected_algorithm_id=req.selected_algorithm_id,
            selected_implementation_id=req.selected_implementation_id or "default",
            decision_maker=req.decision_maker,
            selection_reason=req.selection_reason,
            acknowledged_risks=req.acknowledged_risks,
            acknowledged_unknowns=req.acknowledged_unknowns,
        )
        return rec.model_dump()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/model-selections/{selection_id}/approval")
def get_model_selection_approval_endpoint(selection_id: str):
    """7. GET /api/model-selections/{selection_id}/approval — Get governance approval status & history."""
    from src.services.model_selection_service import ModelSelectionService
    svc = ModelSelectionService()
    rec = svc.get_selection(selection_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Model selection '{selection_id}' not found.")
    return {
        "selection_id": selection_id,
        "approval_status": rec.approval_status.value,
        "approval_history": [h.model_dump() for h in rec.approval_history],
    }


@app.post("/api/model-selections/{selection_id}/approval/request")
def request_approval_endpoint(selection_id: str, requester: str = Body(..., embed=True), comment: str = Body("Review requested", embed=True)):
    """Request governance review for a selected model."""
    from src.services.model_selection_service import ModelSelectionService
    svc = ModelSelectionService()
    try:
        rec = svc.request_approval(selection_id, requester, comment)
        return rec.model_dump()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/model-selections/{selection_id}/approval/approve")
def approve_selection_endpoint(selection_id: str, req: ApprovalActionRequest):
    """Approve a model selection."""
    from src.services.model_selection_service import ModelSelectionService
    from src.ml.model_selection.selection_schemas import ApprovalCondition
    svc = ModelSelectionService()
    conditions = [ApprovalCondition(**c) for c in req.conditions] if req.conditions else None
    try:
        rec = svc.approve_selection(selection_id, req.reviewer, req.comment, conditions)
        return rec.model_dump()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/model-selections/{selection_id}/approval/reject")
def reject_selection_endpoint(selection_id: str, reviewer: str = Body(..., embed=True), reason: str = Body(..., embed=True)):
    """Reject a model selection in governance review."""
    from src.services.model_selection_service import ModelSelectionService
    svc = ModelSelectionService()
    try:
        rec = svc.reject_selection(selection_id, reviewer, reason)
        return rec.model_dump()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/model-selections/{selection_id}/approval/revoke")
def revoke_approval_endpoint(selection_id: str, actor: str = Body(..., embed=True), reason: str = Body(..., embed=True)):
    """Revoke an approval."""
    from src.services.model_selection_service import ModelSelectionService
    svc = ModelSelectionService()
    try:
        rec = svc.revoke_approval(selection_id, actor, reason)
        return rec.model_dump()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/model-selections/{selection_id}/readiness")
def get_model_selection_readiness_endpoint(selection_id: str):
    """8. GET /api/model-selections/{selection_id}/readiness — Get deployment readiness status & dimension checks."""
    from src.services.model_selection_service import ModelSelectionService
    svc = ModelSelectionService()
    rec = svc.get_selection(selection_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Model selection '{selection_id}' not found.")
    res = svc.evaluate_readiness(selection_id)
    return res.model_dump()


@app.post("/api/model-selections/{selection_id}/readiness/evaluate")
def evaluate_model_selection_readiness_endpoint(selection_id: str, req: ReadinessEvaluateRequest):
    """Evaluate or re-evaluate deployment readiness across all 18 dimensions."""
    from src.services.model_selection_service import ModelSelectionService
    from src.ml.model_selection.selection_schemas import (
        FeatureContract, PreprocessingContract, EnvironmentManifest, MonitoringContract, RollbackContract
    )
    svc = ModelSelectionService()
    fc = FeatureContract(**req.feature_contract) if req.feature_contract else None
    pc = PreprocessingContract(**req.preprocessing_contract) if req.preprocessing_contract else None
    em = EnvironmentManifest(**req.environment_manifest) if req.environment_manifest else None
    mc = MonitoringContract(**req.monitoring_contract) if req.monitoring_contract else None
    rc = RollbackContract(**req.rollback_contract) if req.rollback_contract else None

    try:
        res = svc.evaluate_readiness(
            selection_id=selection_id,
            feature_contract=fc,
            preprocessing_contract=pc,
            environment_manifest=em,
            monitoring_contract=mc,
            rollback_contract=rc,
            model_artifact_metadata=req.model_artifact_metadata,
            deployment_dataset_metadata=req.deployment_dataset_metadata,
            operational_telemetry=req.operational_telemetry,
            latency_constraint_ms=req.latency_constraint_ms,
            memory_constraint_mb=req.memory_constraint_mb,
            security_verified=req.security_verified if req.security_verified is not None else True,
        )
        return res.model_dump()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/model-selections/{selection_id}/blockers")
def get_model_selection_blockers_endpoint(selection_id: str):
    """9. GET /api/model-selections/{selection_id}/blockers — Get deployment blockers."""
    from src.services.model_selection_service import ModelSelectionService
    svc = ModelSelectionService()
    rec = svc.get_selection(selection_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Model selection '{selection_id}' not found.")
    return {"selection_id": selection_id, "blockers": [b.model_dump() for b in rec.deployment_blockers]}


@app.get("/api/model-selections/{selection_id}/risks")
def get_model_selection_risks_endpoint(selection_id: str):
    """10. GET /api/model-selections/{selection_id}/risks — Get deployment risk register."""
    from src.services.model_selection_service import ModelSelectionService
    svc = ModelSelectionService()
    rec = svc.get_selection(selection_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Model selection '{selection_id}' not found.")
    return {"selection_id": selection_id, "risks": [r.model_dump() for r in rec.risk_evaluations]}


@app.get("/api/model-selections/{selection_id}/contracts")
def get_model_selection_contracts_endpoint(selection_id: str):
    """11. GET /api/model-selections/{selection_id}/contracts — Get feature, preprocessing, environment, and monitoring contracts."""
    from src.services.model_selection_service import ModelSelectionService
    from src.ml.model_selection.feature_contract import FeatureContractEngine
    from src.ml.model_selection.preprocessing_contract import PreprocessingContractEngine
    from src.ml.model_selection.environment_manifest import EnvironmentManifestEngine
    from src.ml.model_selection.monitoring_contract import MonitoringContractEngine
    from src.ml.model_selection.rollback_engine import RollbackEngine

    svc = ModelSelectionService()
    rec = svc.get_selection(selection_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Model selection '{selection_id}' not found.")

    return {
        "selection_id": selection_id,
        "feature_contract": FeatureContractEngine.create_contract(rec.dataset_id, rec.dataset_version, []).model_dump(),
        "preprocessing_contract": PreprocessingContractEngine.create_contract([]).model_dump(),
        "environment_manifest": EnvironmentManifestEngine.capture_current_environment().model_dump(),
        "monitoring_contract": MonitoringContractEngine.create_contract().model_dump(),
        "rollback_contract": RollbackEngine.create_contract().model_dump(),
    }


@app.get("/api/model-selections/{selection_id}/evidence")
def get_model_selection_evidence_endpoint(selection_id: str):
    """12. GET /api/model-selections/{selection_id}/evidence — Get selection evidence links."""
    from src.services.model_selection_service import ModelSelectionService
    svc = ModelSelectionService()
    rec = svc.get_selection(selection_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Model selection '{selection_id}' not found.")
    return {"selection_id": selection_id, "evidence_links": rec.evidence_links}


@app.get("/api/model-selections/{selection_id}/provenance")
def get_model_selection_provenance_endpoint(selection_id: str):
    """13. GET /api/model-selections/{selection_id}/provenance — Get cryptographic SHA-256 provenance."""
    from src.services.model_selection_service import ModelSelectionService
    from src.ml.model_selection.selection_provenance import SelectionProvenanceEngine
    svc = ModelSelectionService()
    rec = svc.get_selection(selection_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Model selection '{selection_id}' not found.")
    
    policy = svc.store.get_policy(rec.selection_policy_id)
    prov = SelectionProvenanceEngine.compute_selection_provenance(
        selection_id=selection_id,
        policy_dict=policy.model_dump() if policy else {},
        candidate_list=rec.candidate_alternatives,
        human_decision_dict=rec.human_decision.model_dump() if rec.human_decision else None,
        approval_dict={"status": rec.approval_status.value},
    )
    return prov


@app.get("/api/model-selections/{selection_id}/audit")
def get_model_selection_audit_endpoint(selection_id: str):
    """14. GET /api/model-selections/{selection_id}/audit — Get append-only audit trail."""
    from src.services.model_selection_service import ModelSelectionService
    svc = ModelSelectionService()
    entries = svc.list_audit_entries(selection_id)
    return {"selection_id": selection_id, "audit_log": [e.model_dump() for e in entries]}


@app.get("/api/model-selections/{selection_id}/snapshot")
def get_model_selection_snapshot_endpoint(selection_id: str):
    """15. GET /api/model-selections/{selection_id}/snapshot — Get or generate immutable snapshot."""
    from src.services.model_selection_service import ModelSelectionService
    svc = ModelSelectionService()
    rec = svc.get_selection(selection_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Model selection '{selection_id}' not found.")
    snap = svc.create_snapshot(selection_id)
    return snap.model_dump()


@app.get("/api/model-selections/{selection_id}/card")
def get_model_selection_card_endpoint(selection_id: str):
    """Get synthesized Model Decision Card."""
    from src.services.model_selection_service import ModelSelectionService
    svc = ModelSelectionService()
    try:
        card = svc.generate_decision_card(selection_id)
        return card.model_dump()
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))


# -----------------------------------------------------------------------------
# Phase 31: Model Lifecycle & Post-Deployment Monitoring Intelligence Endpoints
# -----------------------------------------------------------------------------

class RegisterLifecycleRequest(BaseModel):
    selection_id: str
    approval_id: str
    model_id: str = "model-001"
    algorithm_id: str = "random_forest"
    algorithm_version: str = "1.0.0"
    deployment_id: str = "deploy-001"
    environment_id: str = "prod-us-east"


class EvaluateDriftRequest(BaseModel):
    feature_name: str
    current_data: Dict[str, Any]
    method: str = "PSI"
    threshold: float = 0.2


class CreateAlertRequest(BaseModel):
    dimension: str
    target_name: str
    trigger_condition: str
    title: str
    description: str
    severity: str = "MEDIUM"


class CreateIncidentRequest(BaseModel):
    title: str
    severity: str = "MEDIUM"
    trigger_alert_ids: Optional[List[str]] = None
    initial_observations: Optional[List[str]] = None


class RecordInterventionRequest(BaseModel):
    action_type: str = "INVESTIGATE"
    trigger: str
    reason: str
    actor: Optional[str] = None
    outcome: str = "RECOMMENDED"


@app.post("/api/model-lifecycle")
def register_model_lifecycle_endpoint(request: RegisterLifecycleRequest):
    """Register a new model lifecycle record into active monitoring."""
    from src.services.model_lifecycle_service import ModelLifecycleService
    svc = ModelLifecycleService()
    try:
        rec = svc.register_lifecycle(
            selection_id=request.selection_id,
            approval_id=request.approval_id,
            model_id=request.model_id,
            algorithm_id=request.algorithm_id,
            algorithm_version=request.algorithm_version,
            deployment_id=request.deployment_id,
            environment_id=request.environment_id,
        )
        return rec.model_dump()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/model-lifecycle")
def list_model_lifecycles_endpoint():
    """1. GET /api/model-lifecycle — List all monitored lifecycles."""
    from src.services.model_lifecycle_service import ModelLifecycleService
    svc = ModelLifecycleService()
    recs = svc.list_lifecycles()
    return {"lifecycles": [r.model_dump() for r in recs]}


@app.get("/api/model-lifecycle/{lifecycle_id}")
def get_model_lifecycle_endpoint(lifecycle_id: str):
    """2. GET /api/model-lifecycle/{lifecycle_id} — Get lifecycle details."""
    from src.services.model_lifecycle_service import ModelLifecycleService
    svc = ModelLifecycleService()
    rec = svc.get_lifecycle(lifecycle_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Model lifecycle '{lifecycle_id}' not found.")
    return rec.model_dump()


@app.get("/api/model-lifecycle/{lifecycle_id}/versions")
def get_model_lifecycle_versions_endpoint(lifecycle_id: str):
    """3. GET /api/model-lifecycle/{lifecycle_id}/versions — Get model version graph."""
    from src.services.model_lifecycle_service import ModelLifecycleService
    svc = ModelLifecycleService()
    rec = svc.get_lifecycle(lifecycle_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Model lifecycle '{lifecycle_id}' not found.")
    return {
        "lifecycle_id": lifecycle_id,
        "current_version": rec.algorithm_version,
        "versions": [
            {"version_id": "v1.0.0", "status": "ACTIVE", "algorithm_id": rec.algorithm_id}
        ]
    }


@app.get("/api/model-lifecycle/{lifecycle_id}/deployments")
def get_model_lifecycle_deployments_endpoint(lifecycle_id: str):
    """4. GET /api/model-lifecycle/{lifecycle_id}/deployments — Get deployments."""
    from src.services.model_lifecycle_service import ModelLifecycleService
    svc = ModelLifecycleService()
    rec = svc.get_lifecycle(lifecycle_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Model lifecycle '{lifecycle_id}' not found.")
    return {
        "lifecycle_id": lifecycle_id,
        "deployments": [
            {
                "deployment_id": rec.deployment_id,
                "version": rec.deployment_version,
                "environment": rec.environment_id,
                "status": rec.lifecycle_status.value
            }
        ]
    }


@app.get("/api/model-lifecycle/{lifecycle_id}/health")
def get_model_lifecycle_health_endpoint(lifecycle_id: str):
    """5. GET /api/model-lifecycle/{lifecycle_id}/health — Multi-dimensional health."""
    from src.services.model_lifecycle_service import ModelLifecycleService
    svc = ModelLifecycleService()
    try:
        health = svc.evaluate_health(lifecycle_id)
        return health.model_dump()
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/api/model-lifecycle/{lifecycle_id}/drift")
def get_model_lifecycle_drift_endpoint(lifecycle_id: str):
    """6. GET /api/model-lifecycle/{lifecycle_id}/drift — Get drift results."""
    from src.services.model_lifecycle_service import ModelLifecycleService
    svc = ModelLifecycleService()
    rec = svc.get_lifecycle(lifecycle_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Model lifecycle '{lifecycle_id}' not found.")
    return {"lifecycle_id": lifecycle_id, "drift_results": [d.model_dump() for d in rec.current_drift]}


@app.post("/api/model-lifecycle/{lifecycle_id}/drift")
def evaluate_model_lifecycle_drift_endpoint(lifecycle_id: str, request: EvaluateDriftRequest):
    """Evaluate and record drift for a feature."""
    from src.services.model_lifecycle_service import ModelLifecycleService
    from src.ml.model_lifecycle.lifecycle_enums import DriftMethod
    svc = ModelLifecycleService()
    try:
        res = svc.evaluate_drift(
            lifecycle_id=lifecycle_id,
            feature_name=request.feature_name,
            current_data=request.current_data,
            method=DriftMethod(request.method.upper()),
            threshold=request.threshold,
        )
        return res.model_dump()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/model-lifecycle/{lifecycle_id}/data-quality")
def get_model_lifecycle_data_quality_endpoint(lifecycle_id: str):
    """7. GET /api/model-lifecycle/{lifecycle_id}/data-quality — Get quality results."""
    from src.services.model_lifecycle_service import ModelLifecycleService
    svc = ModelLifecycleService()
    rec = svc.get_lifecycle(lifecycle_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Model lifecycle '{lifecycle_id}' not found.")
    return {"lifecycle_id": lifecycle_id, "data_quality": [q.model_dump() for q in rec.current_data_quality]}


@app.get("/api/model-lifecycle/{lifecycle_id}/performance")
def get_model_lifecycle_performance_endpoint(lifecycle_id: str):
    """8. GET /api/model-lifecycle/{lifecycle_id}/performance — Get performance results."""
    from src.services.model_lifecycle_service import ModelLifecycleService
    svc = ModelLifecycleService()
    rec = svc.get_lifecycle(lifecycle_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Model lifecycle '{lifecycle_id}' not found.")
    return {"lifecycle_id": lifecycle_id, "metrics": rec.current_metrics}


@app.get("/api/model-lifecycle/{lifecycle_id}/operations")
def get_model_lifecycle_operations_endpoint(lifecycle_id: str):
    """9. GET /api/model-lifecycle/{lifecycle_id}/operations — Get operational telemetry."""
    from src.services.model_lifecycle_service import ModelLifecycleService
    svc = ModelLifecycleService()
    rec = svc.get_lifecycle(lifecycle_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Model lifecycle '{lifecycle_id}' not found.")
    return {"lifecycle_id": lifecycle_id, "operations": [o.model_dump() for o in rec.current_operational_health]}


@app.get("/api/model-lifecycle/{lifecycle_id}/alerts")
def get_model_lifecycle_alerts_endpoint(lifecycle_id: str):
    """10. GET /api/model-lifecycle/{lifecycle_id}/alerts — Get active alerts."""
    from src.services.model_lifecycle_service import ModelLifecycleService
    svc = ModelLifecycleService()
    rec = svc.get_lifecycle(lifecycle_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Model lifecycle '{lifecycle_id}' not found.")
    return {"lifecycle_id": lifecycle_id, "alerts": [a.model_dump() for a in rec.alerts]}


@app.post("/api/model-lifecycle/{lifecycle_id}/alerts")
def create_model_lifecycle_alert_endpoint(lifecycle_id: str, request: CreateAlertRequest):
    """Create or deduplicate a monitoring alert."""
    from src.services.model_lifecycle_service import ModelLifecycleService
    from src.ml.model_lifecycle.lifecycle_enums import AlertSeverity
    svc = ModelLifecycleService()
    try:
        alert = svc.create_alert(
            lifecycle_id=lifecycle_id,
            dimension=request.dimension,
            target_name=request.target_name,
            trigger_condition=request.trigger_condition,
            title=request.title,
            description=request.description,
            severity=AlertSeverity(request.severity.upper()),
        )
        return alert.model_dump()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/model-lifecycle/{lifecycle_id}/incidents")
def get_model_lifecycle_incidents_endpoint(lifecycle_id: str):
    """11. GET /api/model-lifecycle/{lifecycle_id}/incidents — Get incidents."""
    from src.services.model_lifecycle_service import ModelLifecycleService
    svc = ModelLifecycleService()
    rec = svc.get_lifecycle(lifecycle_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Model lifecycle '{lifecycle_id}' not found.")
    return {"lifecycle_id": lifecycle_id, "incidents": [i.model_dump() for i in rec.incidents]}


@app.post("/api/model-lifecycle/{lifecycle_id}/incidents")
def create_model_lifecycle_incident_endpoint(lifecycle_id: str, request: CreateIncidentRequest):
    """Open a production incident."""
    from src.services.model_lifecycle_service import ModelLifecycleService
    from src.ml.model_lifecycle.lifecycle_enums import IncidentSeverity
    svc = ModelLifecycleService()
    try:
        inc = svc.create_incident(
            lifecycle_id=lifecycle_id,
            title=request.title,
            severity=IncidentSeverity(request.severity.upper()),
            trigger_alert_ids=request.trigger_alert_ids,
            initial_observations=request.initial_observations,
        )
        return inc.model_dump()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/model-lifecycle/{lifecycle_id}/signals")
def get_model_lifecycle_signals_endpoint(lifecycle_id: str):
    """12. GET /api/model-lifecycle/{lifecycle_id}/signals — Retraining & rollback advisory signals."""
    from src.services.model_lifecycle_service import ModelLifecycleService
    svc = ModelLifecycleService()
    try:
        signals = svc.evaluate_signals(lifecycle_id)
        return signals
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/api/model-lifecycle/{lifecycle_id}/interventions")
def get_model_lifecycle_interventions_endpoint(lifecycle_id: str):
    """13. GET /api/model-lifecycle/{lifecycle_id}/interventions — Get intervention recommendations and history."""
    from src.services.model_lifecycle_service import ModelLifecycleService
    svc = ModelLifecycleService()
    rec = svc.get_lifecycle(lifecycle_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Model lifecycle '{lifecycle_id}' not found.")
    return {"lifecycle_id": lifecycle_id, "interventions": [i.model_dump() for i in rec.interventions]}


@app.post("/api/model-lifecycle/{lifecycle_id}/interventions")
def record_model_lifecycle_intervention_endpoint(lifecycle_id: str, request: RecordInterventionRequest):
    """Record a human intervention."""
    from src.services.model_lifecycle_service import ModelLifecycleService
    from src.ml.model_lifecycle.lifecycle_enums import InterventionType
    svc = ModelLifecycleService()
    try:
        record = svc.record_intervention(
            lifecycle_id=lifecycle_id,
            action_type=InterventionType(request.action_type.upper()),
            trigger=request.trigger,
            reason=request.reason,
            actor=request.actor or "",
            outcome=request.outcome,
        )
        return record.model_dump()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/model-lifecycle/{lifecycle_id}/evidence")
def get_model_lifecycle_evidence_endpoint(lifecycle_id: str):
    """14. GET /api/model-lifecycle/{lifecycle_id}/evidence — Lineage and evidence links."""
    from src.services.model_lifecycle_service import ModelLifecycleService
    from src.ml.model_lifecycle.evidence_graph import LifecycleEvidenceGraph
    svc = ModelLifecycleService()
    rec = svc.get_lifecycle(lifecycle_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Model lifecycle '{lifecycle_id}' not found.")
    chain = LifecycleEvidenceGraph.build_evidence_chain(
        deployment_id=rec.deployment_id,
        model_version=rec.algorithm_version,
        window_id="window-current",
        drift_results=[d.model_dump() for d in rec.current_drift],
        quality_results=[q.model_dump() for q in rec.current_data_quality],
        operational_results=[o.model_dump() for o in rec.current_operational_health],
        alert_ids=[a.alert_id for a in rec.alerts],
        incident_ids=[i.incident_id for i in rec.incidents],
        signal_ids=[],
    )
    return {"lifecycle_id": lifecycle_id, "evidence_chain": chain, "links": rec.evidence_links}


@app.get("/api/model-lifecycle/{lifecycle_id}/snapshot")
def get_model_lifecycle_snapshot_endpoint(lifecycle_id: str):
    """15. GET /api/model-lifecycle/{lifecycle_id}/snapshot — Immutable monitoring snapshot."""
    from src.services.model_lifecycle_service import ModelLifecycleService
    svc = ModelLifecycleService()
    try:
        snap = svc.create_snapshot(lifecycle_id)
        return snap.model_dump()
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))


# ===========================================================================
# PHASE 32: CONTINUOUS IMPROVEMENT & MODEL CHANGE INTELLIGENCE REST ENDPOINTS
# ===========================================================================

class CreateChangeRequestPayload(BaseModel):
    lifecycle_id: str
    deployment_id: str
    current_model_version: str
    trigger_type: str = "PERFORMANCE_DEGRADATION"
    observation: str = "Empirical performance degradation observed."
    problem_statement: str = "Macro F1 dropped below threshold."
    severity: str = "MEDIUM"
    priority: str = "MEDIUM"
    priority_source: str = "POLICY"
    change_type: str = "RETRAIN_MODEL"
    change_scope: str = "MODEL_AND_DATA"
    evidence_items: Optional[List[Dict[str, Any]]] = None
    ground_truth_available: bool = True
    is_target_modified: bool = False
    proposed_target_definition: Optional[str] = None
    proposed_feature_changes: Optional[List[Dict[str, Any]]] = None
    candidate_datasets: Optional[List[str]] = None
    candidate_algorithms: Optional[List[str]] = None
    is_frozen: bool = False
    has_conflicts: bool = False


class ApproveChangeRequestPayload(BaseModel):
    decision_maker: str
    rationale: str
    decision: str = "APPROVED"


@app.get("/api/model-changes")
def list_model_changes_endpoint(
    status: Optional[str] = Query(None),
    lifecycle_id: Optional[str] = Query(None),
    priority: Optional[str] = Query(None),
):
    """1. GET /api/model-changes — Lists all Model Change Requests with optional filters."""
    from src.services.model_change_service import ModelChangeService
    svc = ModelChangeService()
    items = svc.list_change_requests(status=status, lifecycle_id=lifecycle_id, priority=priority)
    return [item.model_dump() for item in items]


@app.post("/api/model-changes")
def create_model_change_endpoint(payload: CreateChangeRequestPayload):
    """POST /api/model-changes — Creates and evaluates a new Model Change Request."""
    from src.services.model_change_service import ModelChangeService
    svc = ModelChangeService()
    try:
        req = svc.create_change_request(
            lifecycle_id=payload.lifecycle_id,
            deployment_id=payload.deployment_id,
            current_model_version=payload.current_model_version,
            trigger_type=payload.trigger_type,
            observation=payload.observation,
            problem_statement=payload.problem_statement,
            severity=payload.severity,
            priority=payload.priority,
            priority_source=payload.priority_source,
            change_type=payload.change_type,
            change_scope=payload.change_scope,
            evidence_items=payload.evidence_items or [{
                "metric_or_dimension": "telemetry_metric",
                "observation": payload.observation,
                "current_value": 0.85,
            }],
            ground_truth_available=payload.ground_truth_available,
            is_target_modified=payload.is_target_modified,
            proposed_target_definition=payload.proposed_target_definition,
            proposed_feature_changes=payload.proposed_feature_changes,
            candidate_datasets=payload.candidate_datasets,
            candidate_algorithms=payload.candidate_algorithms,
            is_frozen=payload.is_frozen,
            has_conflicts=payload.has_conflicts,
        )
        return req.model_dump()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/model-changes/{change_id}")
def get_model_change_endpoint(change_id: str):
    """2. GET /api/model-changes/{change_id} — Retrieves a specific Model Change Request."""
    from src.services.model_change_service import ModelChangeService
    svc = ModelChangeService()
    req = svc.get_change_request(change_id)
    if not req:
        raise HTTPException(status_code=404, detail=f"Model change request '{change_id}' not found.")
    return req.model_dump()


@app.get("/api/model-changes/{change_id}/triggers")
def get_model_change_triggers_endpoint(change_id: str):
    """3. GET /api/model-changes/{change_id}/triggers — Ingested triggers initiating change."""
    from src.services.model_change_service import ModelChangeService
    svc = ModelChangeService()
    req = svc.get_change_request(change_id)
    if not req:
        raise HTTPException(status_code=404, detail=f"Model change request '{change_id}' not found.")
    return [t.model_dump() for t in req.triggers]


@app.get("/api/model-changes/{change_id}/evidence")
def get_model_change_evidence_endpoint(change_id: str):
    """4. GET /api/model-changes/{change_id}/evidence — Immutable evidence references."""
    from src.services.model_change_service import ModelChangeService
    svc = ModelChangeService()
    req = svc.get_change_request(change_id)
    if not req:
        raise HTTPException(status_code=404, detail=f"Model change request '{change_id}' not found.")
    return [e.model_dump() for e in req.evidence_links]


@app.get("/api/model-changes/{change_id}/hypotheses")
def get_model_change_hypotheses_endpoint(change_id: str):
    """5. GET /api/model-changes/{change_id}/hypotheses — Change hypotheses with uncertainty states."""
    from src.services.model_change_service import ModelChangeService
    svc = ModelChangeService()
    req = svc.get_change_request(change_id)
    if not req:
        raise HTTPException(status_code=404, detail=f"Model change request '{change_id}' not found.")
    return [h.model_dump() for h in req.hypotheses]


@app.get("/api/model-changes/{change_id}/eligibility")
def get_model_change_eligibility_endpoint(change_id: str):
    """6. GET /api/model-changes/{change_id}/eligibility — Retraining eligibility evaluation."""
    from src.services.model_change_service import ModelChangeService
    svc = ModelChangeService()
    req = svc.get_change_request(change_id)
    if not req:
        raise HTTPException(status_code=404, detail=f"Model change request '{change_id}' not found.")
    return {
        "change_request_id": change_id,
        "retraining_eligibility": req.retraining_eligibility.value if req.retraining_eligibility else "UNKNOWN",
        "is_frozen": req.freeze.is_frozen if req.freeze else False,
        "has_conflicts": req.conflicts.has_conflicts if req.conflicts else False,
    }


@app.get("/api/model-changes/{change_id}/plan")
def get_model_change_plan_endpoint(change_id: str):
    """7. GET /api/model-changes/{change_id}/plan — Multi-component improvement plan and P28 spec."""
    from src.services.model_change_service import ModelChangeService
    svc = ModelChangeService()
    req = svc.get_change_request(change_id)
    if not req:
        raise HTTPException(status_code=404, detail=f"Model change request '{change_id}' not found.")
    if not req.retraining_plan:
        raise HTTPException(status_code=404, detail=f"No retraining plan for '{change_id}'.")
    return req.retraining_plan.model_dump()


@app.get("/api/model-changes/{change_id}/data-impact")
def get_model_change_data_impact_endpoint(change_id: str):
    """8. GET /api/model-changes/{change_id}/data-impact — Proposed data layer modifications."""
    from src.services.model_change_service import ModelChangeService
    svc = ModelChangeService()
    req = svc.get_change_request(change_id)
    if not req:
        raise HTTPException(status_code=404, detail=f"Model change request '{change_id}' not found.")
    data_plan = req.retraining_plan.data_plan if req.retraining_plan else None
    return data_plan.model_dump() if data_plan else {"operation": "NO_DATA_CHANGE", "is_executed": False}


@app.get("/api/model-changes/{change_id}/feature-impact")
def get_model_change_feature_impact_endpoint(change_id: str):
    """9. GET /api/model-changes/{change_id}/feature-impact — Proposed feature engineering modifications."""
    from src.services.model_change_service import ModelChangeService
    svc = ModelChangeService()
    req = svc.get_change_request(change_id)
    if not req:
        raise HTTPException(status_code=404, detail=f"Model change request '{change_id}' not found.")
    feature_plan = req.retraining_plan.feature_plan if req.retraining_plan else None
    return feature_plan.model_dump() if feature_plan else {"proposed_features": [], "is_executed": False}


@app.get("/api/model-changes/{change_id}/risks")
def get_model_change_risks_endpoint(change_id: str):
    """10. GET /api/model-changes/{change_id}/risks — Multi-dimensional categorical risk evaluations."""
    from src.services.model_change_service import ModelChangeService
    svc = ModelChangeService()
    req = svc.get_change_request(change_id)
    if not req:
        raise HTTPException(status_code=404, detail=f"Model change request '{change_id}' not found.")
    return [r.model_dump() for r in req.risks]


@app.get("/api/model-changes/{change_id}/impact")
def get_model_change_impact_endpoint(change_id: str):
    """11. GET /api/model-changes/{change_id}/impact — Systemic impact footprint across models and deployments."""
    from src.services.model_change_service import ModelChangeService
    svc = ModelChangeService()
    req = svc.get_change_request(change_id)
    if not req:
        raise HTTPException(status_code=404, detail=f"Model change request '{change_id}' not found.")
    if not req.impact:
        raise HTTPException(status_code=404, detail=f"No impact evaluation for '{change_id}'.")
    return req.impact.model_dump()


@app.get("/api/model-changes/{change_id}/approval")
def get_model_change_approval_endpoint(change_id: str):
    """12. GET /api/model-changes/{change_id}/approval — Current human approval decision record."""
    from src.services.model_change_service import ModelChangeService
    svc = ModelChangeService()
    req = svc.get_change_request(change_id)
    if not req:
        raise HTTPException(status_code=404, detail=f"Model change request '{change_id}' not found.")
    if not req.approval:
        raise HTTPException(status_code=404, detail=f"No approval record for '{change_id}'.")
    return req.approval.model_dump()


@app.post("/api/model-changes/{change_id}/approval")
def post_model_change_approval_endpoint(change_id: str, payload: ApproveChangeRequestPayload):
    """POST /api/model-changes/{change_id}/approval — Records a human governance decision."""
    from src.services.model_change_service import ModelChangeService
    svc = ModelChangeService()
    try:
        req = svc.approve_change_request(
            change_request_id=change_id,
            decision_maker=payload.decision_maker,
            rationale=payload.rationale,
            decision=payload.decision,
        )
        return req.approval.model_dump() if req.approval else {"status": "APPROVED"}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/model-changes/{change_id}/lineage")
def get_model_change_lineage_endpoint(change_id: str):
    """13. GET /api/model-changes/{change_id}/lineage — Traceability lineage linking deployed model to candidate experiments."""
    from src.services.model_change_service import ModelChangeService
    svc = ModelChangeService()
    req = svc.get_change_request(change_id)
    if not req:
        raise HTTPException(status_code=404, detail=f"Model change request '{change_id}' not found.")
    if not req.lineage:
        raise HTTPException(status_code=404, detail=f"No lineage record for '{change_id}'.")
    return req.lineage.model_dump()


@app.get("/api/model-changes/{change_id}/decision-card")
def get_model_change_decision_card_endpoint(change_id: str):
    """14. GET /api/model-changes/{change_id}/decision-card — Canonical governance summary card."""
    from src.services.model_change_service import ModelChangeService
    svc = ModelChangeService()
    card = svc.get_decision_card(change_id)
    if not card:
        req = svc.get_change_request(change_id)
        if not req:
            raise HTTPException(status_code=404, detail=f"Model change request '{change_id}' not found.")
        card = req.decision_card
    if not card:
        raise HTTPException(status_code=404, detail=f"No decision card for '{change_id}'.")
    return card.model_dump()


@app.get("/api/model-changes/{change_id}/snapshot")
def get_model_change_snapshot_endpoint(change_id: str):
    """15. GET /api/model-changes/{change_id}/snapshot — Cryptographically verifiable immutable snapshot."""
    from src.services.model_change_service import ModelChangeService
    svc = ModelChangeService()
    try:
        snap = svc.create_snapshot(change_id)
        return snap.model_dump()
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))


# ===========================================================================
# PHASE 33: CHANGE VALIDATION & RELEASE INTELLIGENCE ENDPOINTS (15 Canonical)
# ===========================================================================

class CreateChangeValidationPayload(BaseModel):
    change_request_id: str
    selection_id: str
    approval_id: str
    actual_release_id: str
    actual_model_version: str
    actual_dataset_version: str
    actual_feature_schema: List[str]
    baseline_type: str = "PREVIOUS_PRODUCTION_VERSION"
    baseline_version: Optional[str] = None
    baseline_metrics: Optional[Dict[str, float]] = None
    post_change_metrics: Optional[Dict[str, float]] = None
    operational_telemetry: Optional[Dict[str, float]] = None
    segment_results: Optional[Dict[str, Dict[str, float]]] = None
    actual_model_hash: Optional[str] = None
    approved_model_hash: Optional[str] = None
    actual_environment: Optional[Dict[str, str]] = None
    objective_type: str = "TARGET_METRIC_IMPROVEMENT"
    objective_description: str = "Improve Macro F1 on production traffic"
    target_metric: str = "macro_f1"
    expected_direction: str = "HIGHER_IS_BETTER"
    required_practical_delta: float = 0.01
    has_conflicting_sources: bool = False
    missing_rate_pct: float = 0.0
    duplicate_rate_pct: float = 0.0
    has_vulnerabilities: bool = False
    rollback_ready: bool = True


class RecordValidationDecisionPayload(BaseModel):
    decision_maker: str
    decision: str  # ACCEPT, ACCEPT_WITH_CONDITIONS, REJECT, DEFER, REQUEST_MORE_EVIDENCE
    reason: str
    acknowledged_findings: Optional[List[str]] = None
    acknowledged_unknowns: Optional[List[str]] = None
    acknowledged_risks: Optional[List[str]] = None


@app.get("/api/change-validations")
def list_change_validations_endpoint(
    status: Optional[str] = Query(None),
    change_request_id: Optional[str] = Query(None),
):
    """1. GET /api/change-validations — Lists Change Validation Records."""
    from src.services.model_validation_service import ModelValidationService
    svc = ModelValidationService()
    items = svc.list_validations(status=status, change_request_id=change_request_id)
    return [i.model_dump() for i in items]


@app.post("/api/change-validations")
def create_change_validation_endpoint(payload: CreateChangeValidationPayload):
    """POST /api/change-validations — Initiates and evaluates a post-change validation record."""
    from src.services.model_validation_service import ModelValidationService
    svc = ModelValidationService()
    try:
        rec = svc.create_validation(
            change_request_id=payload.change_request_id,
            selection_id=payload.selection_id,
            approval_id=payload.approval_id,
            actual_release_id=payload.actual_release_id,
            actual_model_version=payload.actual_model_version,
            actual_dataset_version=payload.actual_dataset_version,
            actual_feature_schema=payload.actual_feature_schema,
            baseline_type=payload.baseline_type,
            baseline_version=payload.baseline_version,
            baseline_metrics=payload.baseline_metrics or {"macro_f1": 0.85},
            post_change_metrics=payload.post_change_metrics or {"macro_f1": 0.88},
            operational_telemetry=payload.operational_telemetry or {"latency_p95_ms": 120.0},
            segment_results=payload.segment_results,
            actual_model_hash=payload.actual_model_hash,
            approved_model_hash=payload.approved_model_hash,
            actual_environment=payload.actual_environment,
            objective_type=payload.objective_type,
            objective_description=payload.objective_description,
            target_metric=payload.target_metric,
            expected_direction=payload.expected_direction,
            required_practical_delta=payload.required_practical_delta,
            has_conflicting_sources=payload.has_conflicting_sources,
            missing_rate_pct=payload.missing_rate_pct,
            duplicate_rate_pct=payload.duplicate_rate_pct,
            has_vulnerabilities=payload.has_vulnerabilities,
            rollback_ready=payload.rollback_ready,
        )
        return rec.model_dump()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/change-validations/{validation_id}")
def get_change_validation_endpoint(validation_id: str):
    """2. GET /api/change-validations/{validation_id} — Retrieves a Change Validation Record."""
    from src.services.model_validation_service import ModelValidationService
    svc = ModelValidationService()
    rec = svc.get_validation(validation_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Change validation record '{validation_id}' not found.")
    return rec.model_dump()


@app.get("/api/change-validations/{validation_id}/release")
def get_validation_release_endpoint(validation_id: str):
    """3. GET /api/change-validations/{validation_id}/release — Retrieves release contract and identity checks."""
    from src.services.model_validation_service import ModelValidationService
    svc = ModelValidationService()
    rec = svc.get_validation(validation_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Change validation record '{validation_id}' not found.")
    return {
        "release_contract": rec.release_contract.model_dump() if rec.release_contract else None,
        "identity_checks": [ic.model_dump() for ic in rec.identity_checks],
    }


@app.get("/api/change-validations/{validation_id}/baseline")
def get_validation_baseline_endpoint(validation_id: str):
    """4. GET /api/change-validations/{validation_id}/baseline — Retrieves baseline configuration."""
    from src.services.model_validation_service import ModelValidationService
    svc = ModelValidationService()
    rec = svc.get_validation(validation_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Change validation record '{validation_id}' not found.")
    return {
        "baseline_type": rec.baseline_type.value,
        "baseline_version": rec.baseline_version,
    }


@app.get("/api/change-validations/{validation_id}/criteria")
def get_validation_criteria_endpoint(validation_id: str):
    """5. GET /api/change-validations/{validation_id}/criteria — Retrieves acceptance criteria evaluations."""
    from src.services.model_validation_service import ModelValidationService
    svc = ModelValidationService()
    rec = svc.get_validation(validation_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Change validation record '{validation_id}' not found.")
    return [c.model_dump() for c in rec.acceptance_criteria]


@app.get("/api/change-validations/{validation_id}/objectives")
def get_validation_objectives_endpoint(validation_id: str):
    """6. GET /api/change-validations/{validation_id}/objectives — Retrieves objective achievement results."""
    from src.services.model_validation_service import ModelValidationService
    svc = ModelValidationService()
    rec = svc.get_validation(validation_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Change validation record '{validation_id}' not found.")
    return [o.model_dump() for o in rec.objective_results]


@app.get("/api/change-validations/{validation_id}/performance")
def get_validation_performance_endpoint(validation_id: str):
    """7. GET /api/change-validations/{validation_id}/performance — Retrieves performance metrics."""
    from src.services.model_validation_service import ModelValidationService
    svc = ModelValidationService()
    rec = svc.get_validation(validation_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Change validation record '{validation_id}' not found.")
    return {
        "objective_results": [o.model_dump() for o in rec.objective_results],
        "evidence_links": [e.model_dump() for e in rec.evidence_links],
    }


@app.get("/api/change-validations/{validation_id}/regressions")
def get_validation_regressions_endpoint(validation_id: str):
    """8. GET /api/change-validations/{validation_id}/regressions — Retrieves regression findings."""
    from src.services.model_validation_service import ModelValidationService
    svc = ModelValidationService()
    rec = svc.get_validation(validation_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Change validation record '{validation_id}' not found.")
    return [r.model_dump() for r in rec.regression_findings]


@app.get("/api/change-validations/{validation_id}/operations")
def get_validation_operations_endpoint(validation_id: str):
    """9. GET /api/change-validations/{validation_id}/operations — Retrieves operational telemetry benchmarks."""
    from src.services.model_validation_service import ModelValidationService
    svc = ModelValidationService()
    rec = svc.get_validation(validation_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Change validation record '{validation_id}' not found.")
    return [op.model_dump() for op in rec.operational_results]


@app.get("/api/change-validations/{validation_id}/data-quality")
def get_validation_data_quality_endpoint(validation_id: str):
    """10. GET /api/change-validations/{validation_id}/data-quality — Retrieves data quality and schema checks."""
    from src.services.model_validation_service import ModelValidationService
    svc = ModelValidationService()
    rec = svc.get_validation(validation_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Change validation record '{validation_id}' not found.")
    return [dq.model_dump() for dq in rec.data_quality_results]


@app.get("/api/change-validations/{validation_id}/security")
def get_validation_security_endpoint(validation_id: str):
    """11. GET /api/change-validations/{validation_id}/security — Retrieves security and compliance checks."""
    from src.services.model_validation_service import ModelValidationService
    svc = ModelValidationService()
    rec = svc.get_validation(validation_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Change validation record '{validation_id}' not found.")
    return [s.model_dump() for s in rec.security_results]


@app.get("/api/change-validations/{validation_id}/evidence")
def get_validation_evidence_endpoint(validation_id: str):
    """12. GET /api/change-validations/{validation_id}/evidence — Retrieves supporting validation evidence."""
    from src.services.model_validation_service import ModelValidationService
    svc = ModelValidationService()
    rec = svc.get_validation(validation_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Change validation record '{validation_id}' not found.")
    return [e.model_dump() for e in rec.evidence_links]


@app.get("/api/change-validations/{validation_id}/lineage")
def get_validation_lineage_endpoint(validation_id: str):
    """13. GET /api/change-validations/{validation_id}/lineage — Retrieves end-to-end continuous improvement lineage."""
    from src.services.model_validation_service import ModelValidationService
    svc = ModelValidationService()
    rec = svc.get_validation(validation_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Change validation record '{validation_id}' not found.")
    return rec.lineage.model_dump() if rec.lineage else {}


@app.get("/api/change-validations/{validation_id}/decision")
def get_validation_decision_endpoint(validation_id: str):
    """14. GET /api/change-validations/{validation_id}/decision — Retrieves human governance decision."""
    from src.services.model_validation_service import ModelValidationService
    svc = ModelValidationService()
    rec = svc.get_validation(validation_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Change validation record '{validation_id}' not found.")
    return rec.human_decision.model_dump() if rec.human_decision else {}


@app.post("/api/change-validations/{validation_id}/decision")
def record_validation_decision_endpoint(validation_id: str, payload: RecordValidationDecisionPayload):
    """POST /api/change-validations/{validation_id}/decision — Records an explicit human governance validation decision."""
    from src.services.model_validation_service import ModelValidationService
    svc = ModelValidationService()
    try:
        rec = svc.record_decision(
            validation_id=validation_id,
            decision_maker=payload.decision_maker,
            decision=payload.decision,
            reason=payload.reason,
            acknowledged_findings=payload.acknowledged_findings,
            acknowledged_unknowns=payload.acknowledged_unknowns,
            acknowledged_risks=payload.acknowledged_risks,
        )
        return rec.model_dump()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/change-validations/{validation_id}/snapshot")
def get_validation_snapshot_endpoint(validation_id: str):
    """15. GET /api/change-validations/{validation_id}/snapshot — Cryptographically verifiable snapshot."""
    from src.services.model_validation_service import ModelValidationService
    svc = ModelValidationService()
    try:
        snap = svc.create_snapshot(validation_id)
        return snap.model_dump()
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))


# ===========================================================================
# PHASE 34: MODEL FLEET & PORTFOLIO INTELLIGENCE REST ENDPOINTS
# ===========================================================================

class CreateFleetPayload(BaseModel):
    fleet_name: str
    description: Optional[str] = None
    fleet_id: Optional[str] = None


class AddFleetModelPayload(BaseModel):
    model_id: str
    model_name: str
    model_version: str = "1.0.0"
    algorithm_id: Optional[str] = None
    artifact_hash: Optional[str] = None
    dataset_id: Optional[str] = None
    feature_schema_id: Optional[str] = None
    environment: str = "PRODUCTION"
    lifecycle_state: str = "REGISTERED"
    criticality_state: str = "UNKNOWN"
    approval_reference: Optional[str] = None
    monitoring_reference: Optional[str] = None
    change_reference: Optional[str] = None
    validation_reference: Optional[str] = None


class AddFleetDependencyPayload(BaseModel):
    source_model_id: str
    target_asset_id: str
    target_asset_name: str
    dependency_type: str = "MODEL_TO_DATASET"
    relationship_status: str = "POSSIBLE"
    evidence_source: Optional[str] = None
    notes: Optional[str] = None


class AddFleetIncidentPayload(BaseModel):
    affected_model_ids: List[str]
    title: str
    description: str
    shared_resource_ids: Optional[List[str]] = None


class AddFleetEvidencePayload(BaseModel):
    target_entity_type: str
    target_entity_id: str
    source_phase: str
    measurement_claim: str
    observed_data: Optional[Dict[str, Any]] = None
    strength: str = "CORROBORATED"


@app.get("/api/model-fleets")
def list_model_fleets_endpoint():
    """1. GET /api/model-fleets — Lists all registered model fleets."""
    from src.services.model_fleet_service import ModelFleetService
    svc = ModelFleetService()
    fleets = svc.list_fleets()
    return [fl.model_dump() for fl in fleets]


@app.post("/api/model-fleets")
def create_model_fleet_endpoint(payload: CreateFleetPayload):
    """Extension: POST /api/model-fleets — Creates a new model fleet."""
    from src.services.model_fleet_service import ModelFleetService
    svc = ModelFleetService()
    try:
        fleet = svc.create_fleet(
            fleet_name=payload.fleet_name,
            description=payload.description,
            fleet_id=payload.fleet_id,
        )
        return fleet.model_dump()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/model-fleets/{fleet_id}")
def get_model_fleet_endpoint(fleet_id: str):
    """2. GET /api/model-fleets/{fleet_id} — Retrieves a single model fleet record."""
    from src.services.model_fleet_service import ModelFleetService
    svc = ModelFleetService()
    fleet = svc.get_fleet(fleet_id)
    if not fleet:
        raise HTTPException(status_code=404, detail=f"Model fleet '{fleet_id}' not found.")
    return fleet.model_dump()


@app.get("/api/model-fleets/{fleet_id}/models")
def get_fleet_models_endpoint(fleet_id: str):
    """3. GET /api/model-fleets/{fleet_id}/models — Retrieves inventory of models in the fleet."""
    from src.services.model_fleet_service import ModelFleetService
    svc = ModelFleetService()
    fleet = svc.get_fleet(fleet_id)
    if not fleet:
        raise HTTPException(status_code=404, detail=f"Model fleet '{fleet_id}' not found.")
    return [m.model_dump() for m in fleet.models]


@app.post("/api/model-fleets/{fleet_id}/models")
def add_fleet_model_endpoint(fleet_id: str, payload: AddFleetModelPayload):
    """Extension: POST /api/model-fleets/{fleet_id}/models — Adds a model asset to the fleet."""
    from src.services.model_fleet_service import ModelFleetService
    from src.ml.model_fleet.fleet_enums import FleetLifecycleState, ModelCriticality
    svc = ModelFleetService()
    try:
        fleet = svc.add_model(
            fleet_id=fleet_id,
            model_id=payload.model_id,
            model_name=payload.model_name,
            model_version=payload.model_version,
            algorithm_id=payload.algorithm_id,
            artifact_hash=payload.artifact_hash,
            dataset_id=payload.dataset_id,
            feature_schema_id=payload.feature_schema_id,
            environment=payload.environment,
            lifecycle_state=FleetLifecycleState(payload.lifecycle_state),
            criticality_state=ModelCriticality(payload.criticality_state),
            approval_reference=payload.approval_reference,
            monitoring_reference=payload.monitoring_reference,
            change_reference=payload.change_reference,
            validation_reference=payload.validation_reference,
        )
        return fleet.model_dump()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/model-fleets/{fleet_id}/owners")
def get_fleet_owners_endpoint(fleet_id: str):
    """4. GET /api/model-fleets/{fleet_id}/owners — Retrieves fleet ownership and accountability matrix."""
    from src.services.model_fleet_service import ModelFleetService
    svc = ModelFleetService()
    fleet = svc.get_fleet(fleet_id)
    if not fleet:
        raise HTTPException(status_code=404, detail=f"Model fleet '{fleet_id}' not found.")
    return [o.model_dump() for o in fleet.owners]


@app.get("/api/model-fleets/{fleet_id}/lifecycle")
def get_fleet_lifecycle_endpoint(fleet_id: str):
    """5. GET /api/model-fleets/{fleet_id}/lifecycle — Retrieves lifecycle state aggregation."""
    from src.services.model_fleet_service import ModelFleetService
    from src.ml.model_fleet.lifecycle_aggregation import LifecycleAggregationEngine
    svc = ModelFleetService()
    fleet = svc.get_fleet(fleet_id)
    if not fleet:
        raise HTTPException(status_code=404, detail=f"Model fleet '{fleet_id}' not found.")
    counts = LifecycleAggregationEngine.aggregate_lifecycle_states(fleet.models)
    return {
        "fleet_id": fleet_id,
        "lifecycle_breakdown": counts,
        "deployed_count": sum(1 for m in fleet.models if m.lifecycle_state.value in ("DEPLOYED", "MONITORING")),
    }


@app.get("/api/model-fleets/{fleet_id}/dependencies")
def get_fleet_dependencies_endpoint(fleet_id: str):
    """6. GET /api/model-fleets/{fleet_id}/dependencies — Retrieves cross-model dependency mappings."""
    from src.services.model_fleet_service import ModelFleetService
    svc = ModelFleetService()
    fleet = svc.get_fleet(fleet_id)
    if not fleet:
        raise HTTPException(status_code=404, detail=f"Model fleet '{fleet_id}' not found.")
    return [d.model_dump() for d in fleet.dependencies]


@app.post("/api/model-fleets/{fleet_id}/dependencies")
def add_fleet_dependency_endpoint(fleet_id: str, payload: AddFleetDependencyPayload):
    """Extension: POST /api/model-fleets/{fleet_id}/dependencies — Adds a dependency to the fleet."""
    from src.services.model_fleet_service import ModelFleetService
    from src.ml.model_fleet.fleet_enums import DependencyType, RelationshipStatus
    svc = ModelFleetService()
    try:
        fleet = svc.add_dependency(
            fleet_id=fleet_id,
            source_model_id=payload.source_model_id,
            target_asset_id=payload.target_asset_id,
            target_asset_name=payload.target_asset_name,
            dependency_type=DependencyType(payload.dependency_type),
            relationship_status=RelationshipStatus(payload.relationship_status),
            evidence_source=payload.evidence_source,
            notes=payload.notes,
        )
        return fleet.model_dump()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/model-fleets/{fleet_id}/shared-resources")
def get_fleet_shared_resources_endpoint(fleet_id: str):
    """7. GET /api/model-fleets/{fleet_id}/shared-resources — Retrieves shared datasets, features, and infrastructure."""
    from src.services.model_fleet_service import ModelFleetService
    svc = ModelFleetService()
    fleet = svc.get_fleet(fleet_id)
    if not fleet:
        raise HTTPException(status_code=404, detail=f"Model fleet '{fleet_id}' not found.")
    return [sr.model_dump() for sr in fleet.shared_resources]


@app.get("/api/model-fleets/{fleet_id}/governance")
def get_fleet_governance_endpoint(fleet_id: str):
    """8. GET /api/model-fleets/{fleet_id}/governance — Retrieves lifecycle coverage matrices and governance gaps."""
    from src.services.model_fleet_service import ModelFleetService
    svc = ModelFleetService()
    fleet = svc.get_fleet(fleet_id)
    if not fleet:
        raise HTTPException(status_code=404, detail=f"Model fleet '{fleet_id}' not found.")
    return [cm.model_dump() for cm in fleet.coverage_matrices]


@app.get("/api/model-fleets/{fleet_id}/health")
def get_fleet_health_endpoint(fleet_id: str):
    """9. GET /api/model-fleets/{fleet_id}/health — Retrieves multidimensional fleet health breakdown."""
    from src.services.model_fleet_service import ModelFleetService
    svc = ModelFleetService()
    fleet = svc.get_fleet(fleet_id)
    if not fleet:
        raise HTTPException(status_code=404, detail=f"Model fleet '{fleet_id}' not found.")
    return fleet.health_dimensions.model_dump() if fleet.health_dimensions else {}


@app.get("/api/model-fleets/{fleet_id}/risks")
def get_fleet_risks_endpoint(fleet_id: str):
    """10. GET /api/model-fleets/{fleet_id}/risks — Retrieves discrete portfolio risk dimensions."""
    from src.services.model_fleet_service import ModelFleetService
    svc = ModelFleetService()
    fleet = svc.get_fleet(fleet_id)
    if not fleet:
        raise HTTPException(status_code=404, detail=f"Model fleet '{fleet_id}' not found.")
    return [r.model_dump() for r in fleet.fleet_risks]


@app.get("/api/model-fleets/{fleet_id}/incidents")
def get_fleet_incidents_endpoint(fleet_id: str):
    """11. GET /api/model-fleets/{fleet_id}/incidents — Retrieves cross-model incidents and correlations."""
    from src.services.model_fleet_service import ModelFleetService
    svc = ModelFleetService()
    fleet = svc.get_fleet(fleet_id)
    if not fleet:
        raise HTTPException(status_code=404, detail=f"Model fleet '{fleet_id}' not found.")
    return [inc.model_dump() for inc in fleet.fleet_incidents]


@app.post("/api/model-fleets/{fleet_id}/incidents")
def record_fleet_incident_endpoint(fleet_id: str, payload: AddFleetIncidentPayload):
    """Extension: POST /api/model-fleets/{fleet_id}/incidents — Records a cross-model incident."""
    from src.services.model_fleet_service import ModelFleetService
    svc = ModelFleetService()
    try:
        fleet = svc.record_incident(
            fleet_id=fleet_id,
            affected_model_ids=payload.affected_model_ids,
            title=payload.title,
            description=payload.description,
            shared_resource_ids=payload.shared_resource_ids,
        )
        return fleet.model_dump()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/model-fleets/{fleet_id}/findings")
def get_fleet_findings_endpoint(fleet_id: str):
    """12. GET /api/model-fleets/{fleet_id}/findings — Retrieves actionable portfolio governance findings."""
    from src.services.model_fleet_service import ModelFleetService
    svc = ModelFleetService()
    fleet = svc.get_fleet(fleet_id)
    if not fleet:
        raise HTTPException(status_code=404, detail=f"Model fleet '{fleet_id}' not found.")
    return [fnd.model_dump() for fnd in fleet.fleet_findings]


@app.get("/api/model-fleets/{fleet_id}/evidence")
def get_fleet_evidence_endpoint(fleet_id: str):
    """13. GET /api/model-fleets/{fleet_id}/evidence — Retrieves supporting fleet evidence links."""
    from src.services.model_fleet_service import ModelFleetService
    svc = ModelFleetService()
    fleet = svc.get_fleet(fleet_id)
    if not fleet:
        raise HTTPException(status_code=404, detail=f"Model fleet '{fleet_id}' not found.")
    return [evi.model_dump() for evi in fleet.evidence_links]


@app.post("/api/model-fleets/{fleet_id}/evidence")
def add_fleet_evidence_endpoint(fleet_id: str, payload: AddFleetEvidencePayload):
    """Extension: POST /api/model-fleets/{fleet_id}/evidence — Adds an evidence link to the fleet."""
    from src.services.model_fleet_service import ModelFleetService
    svc = ModelFleetService()
    try:
        fleet = svc.add_evidence(
            fleet_id=fleet_id,
            target_entity_type=payload.target_entity_type,
            target_entity_id=payload.target_entity_id,
            source_phase=payload.source_phase,
            measurement_claim=payload.measurement_claim,
            observed_data=payload.observed_data,
            strength=payload.strength,
        )
        return fleet.model_dump()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/model-fleets/{fleet_id}/lineage")
def get_fleet_lineage_endpoint(fleet_id: str):
    """14. GET /api/model-fleets/{fleet_id}/lineage — Retrieves end-to-end fleet lineage."""
    from src.services.model_fleet_service import ModelFleetService
    svc = ModelFleetService()
    fleet = svc.get_fleet(fleet_id)
    if not fleet:
        raise HTTPException(status_code=404, detail=f"Model fleet '{fleet_id}' not found.")
    return [lin.model_dump() for lin in fleet.lineage_records]


@app.get("/api/model-fleets/{fleet_id}/snapshot")
def get_fleet_snapshot_endpoint(fleet_id: str):
    """15. GET /api/model-fleets/{fleet_id}/snapshot — Retrieves immutable cryptographic snapshot of the fleet."""
    from src.services.model_fleet_service import ModelFleetService
    svc = ModelFleetService()
    try:
        snap = svc.create_snapshot(fleet_id)
        return snap.model_dump()
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))


# ===========================================================================
# PHASE 35 — AI GOVERNANCE, COMPLIANCE & AUDIT INTELLIGENCE API
# Canonical 15 GET Endpoints + Extensions
# ===========================================================================

class CreateGovernanceRegistryPayload(BaseModel):
    governance_name: str
    description: Optional[str] = None
    scope: str = "MODEL_SPECIFIC"
    model_id: Optional[str] = None
    fleet_id: Optional[str] = None


@app.get("/api/governance")
def list_governance_registries_endpoint():
    """1. GET /api/governance — Lists all AI governance registries."""
    from src.services.governance_service import GovernanceService
    svc = GovernanceService()
    regs = svc.list_governance_registries()
    return [r.model_dump() for r in regs]


@app.post("/api/governance")
def create_governance_registry_endpoint(payload: CreateGovernanceRegistryPayload):
    """Extension: POST /api/governance — Creates a new AI governance registry."""
    from src.services.governance_service import GovernanceService
    from src.ml.governance.governance_enums import RequirementScope
    svc = GovernanceService()
    try:
        scope = RequirementScope(payload.scope)
    except Exception:
        scope = RequirementScope.MODEL_SPECIFIC
    reg = svc.create_governance_registry(
        governance_name=payload.governance_name,
        description=payload.description,
        scope=scope,
        model_id=payload.model_id,
        fleet_id=payload.fleet_id,
    )
    return reg.model_dump()


@app.get("/api/governance/{governance_id}")
def get_governance_registry_endpoint(governance_id: str):
    """2. GET /api/governance/{governance_id} — Retrieves governance registry details."""
    from src.services.governance_service import GovernanceService
    svc = GovernanceService()
    reg = svc.get_governance_registry(governance_id)
    if not reg:
        raise HTTPException(status_code=404, detail=f"Governance registry '{governance_id}' not found.")
    return reg.model_dump()


@app.get("/api/governance/{governance_id}/requirements")
def get_governance_requirements_endpoint(governance_id: str):
    """3. GET /api/governance/{governance_id}/requirements — Retrieves governance requirements."""
    from src.services.governance_service import GovernanceService
    svc = GovernanceService()
    reqs = svc.get_requirements(governance_id)
    if reqs is None:
        raise HTTPException(status_code=404, detail=f"Governance registry '{governance_id}' not found.")
    return [r.model_dump() for r in reqs]


@app.get("/api/governance/{governance_id}/controls")
def get_governance_controls_endpoint(governance_id: str):
    """4. GET /api/governance/{governance_id}/controls — Retrieves governance controls."""
    from src.services.governance_service import GovernanceService
    svc = GovernanceService()
    ctrls = svc.get_controls(governance_id)
    if ctrls is None:
        raise HTTPException(status_code=404, detail=f"Governance registry '{governance_id}' not found.")
    return [c.model_dump() for c in ctrls]


@app.get("/api/governance/{governance_id}/assessments")
def get_governance_assessments_endpoint(governance_id: str):
    """5. GET /api/governance/{governance_id}/assessments — Retrieves requirement assessments."""
    from src.services.governance_service import GovernanceService
    svc = GovernanceService()
    asmts = svc.get_assessments(governance_id)
    if asmts is None:
        raise HTTPException(status_code=404, detail=f"Governance registry '{governance_id}' not found.")
    return [a.model_dump() for a in asmts]


@app.get("/api/governance/{governance_id}/compliance")
def get_governance_compliance_endpoint(governance_id: str):
    """6. GET /api/governance/{governance_id}/compliance — Retrieves compliance obligations."""
    from src.services.governance_service import GovernanceService
    svc = GovernanceService()
    obls = svc.get_compliance_obligations(governance_id)
    if obls is None:
        raise HTTPException(status_code=404, detail=f"Governance registry '{governance_id}' not found.")
    return [o.model_dump() if hasattr(o, "model_dump") else o for o in obls]


@app.get("/api/governance/{governance_id}/evidence")
def get_governance_evidence_endpoint(governance_id: str):
    """7. GET /api/governance/{governance_id}/evidence — Retrieves supporting governance evidence."""
    from src.services.governance_service import GovernanceService
    svc = GovernanceService()
    evis = svc.get_evidence(governance_id)
    if evis is None:
        raise HTTPException(status_code=404, detail=f"Governance registry '{governance_id}' not found.")
    return [e.model_dump() for e in evis]


@app.get("/api/governance/{governance_id}/findings")
def get_governance_findings_endpoint(governance_id: str):
    """8. GET /api/governance/{governance_id}/findings — Retrieves advisory audit findings."""
    from src.services.governance_service import GovernanceService
    svc = GovernanceService()
    fnds = svc.get_findings(governance_id)
    if fnds is None:
        raise HTTPException(status_code=404, detail=f"Governance registry '{governance_id}' not found.")
    return [f.model_dump() for f in fnds]


@app.get("/api/governance/{governance_id}/ownership")
def get_governance_ownership_endpoint(governance_id: str):
    """9. GET /api/governance/{governance_id}/ownership — Retrieves ownership accountability coverage."""
    from src.services.governance_service import GovernanceService
    svc = GovernanceService()
    own = svc.get_ownership_view(governance_id)
    if own is None:
        raise HTTPException(status_code=404, detail=f"Governance registry '{governance_id}' not found.")
    return own


@app.get("/api/governance/{governance_id}/documentation")
def get_governance_documentation_endpoint(governance_id: str):
    """10. GET /api/governance/{governance_id}/documentation — Retrieves documentation coverage."""
    from src.services.governance_service import GovernanceService
    svc = GovernanceService()
    doc = svc.get_documentation_view(governance_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Governance registry '{governance_id}' not found.")
    return doc


@app.get("/api/governance/{governance_id}/reviews")
def get_governance_reviews_endpoint(governance_id: str):
    """11. GET /api/governance/{governance_id}/reviews — Retrieves human governance reviews."""
    from src.services.governance_service import GovernanceService
    svc = GovernanceService()
    revs = svc.get_reviews(governance_id)
    if revs is None:
        raise HTTPException(status_code=404, detail=f"Governance registry '{governance_id}' not found.")
    return [r.model_dump() for r in revs]


@app.get("/api/governance/{governance_id}/conflicts")
def get_governance_conflicts_endpoint(governance_id: str):
    """12. GET /api/governance/{governance_id}/conflicts — Retrieves preserved evidence conflicts."""
    from src.services.governance_service import GovernanceService
    svc = GovernanceService()
    cnfs = svc.get_conflicts(governance_id)
    if cnfs is None:
        raise HTTPException(status_code=404, detail=f"Governance registry '{governance_id}' not found.")
    return [c.model_dump() for c in cnfs]


@app.get("/api/governance/{governance_id}/audit")
def get_governance_audit_endpoint(governance_id: str):
    """13. GET /api/governance/{governance_id}/audit — Retrieves reproducible audit package."""
    from src.services.governance_service import GovernanceService
    svc = GovernanceService()
    pkg = svc.get_audit_view(governance_id)
    if pkg is None:
        raise HTTPException(status_code=404, detail=f"Governance registry '{governance_id}' not found.")
    return pkg.model_dump()


@app.get("/api/governance/{governance_id}/lineage")
def get_governance_lineage_endpoint(governance_id: str):
    """14. GET /api/governance/{governance_id}/lineage — Retrieves audit lineage trace."""
    from src.services.governance_service import GovernanceService
    svc = GovernanceService()
    lin = svc.get_lineage(governance_id)
    if lin is None:
        raise HTTPException(status_code=404, detail=f"Governance registry '{governance_id}' not found.")
    return lin


@app.get("/api/governance/{governance_id}/snapshot")
def get_governance_snapshot_endpoint(governance_id: str):
    """15. GET /api/governance/{governance_id}/snapshot — Retrieves immutable cryptographic governance snapshot."""
    from src.services.governance_service import GovernanceService
    svc = GovernanceService()
    snap = svc.get_snapshot(governance_id)
    if snap is None:
        raise HTTPException(status_code=404, detail=f"Governance registry '{governance_id}' not found.")
    return snap.model_dump()


# -----------------------------------------------------------------------------
# Phase D: Explicit Multi-Format Dataset Registration & Workspace Endpoints
# -----------------------------------------------------------------------------

@app.get("/api/datasets/versions/{version_id}/schema")
def get_dataset_version_schema_endpoint(version_id: str):
    """Retrieves authoritative schema snapshot and column details for a dataset version."""
    v = DatasetVersionRegistry.get_version(version_id)
    if not v:
        raise HTTPException(status_code=404, detail=f"Dataset version '{version_id}' not found.")
    return {
        "version_id": version_id,
        "schema_hash": v.get("schema_hash"),
        "column_count": v.get("column_count"),
        "row_count": v.get("row_count"),
        "schema_summary": v.get("schema_summary", {})
    }


@app.post("/api/datasets/register")
async def register_dataset_explicit_endpoint(
    file: UploadFile = File(...),
    expected_sha256: str = Form(..., description="Expected content SHA-256 fingerprint from assessment"),
    assessment_id: Optional[str] = Form(None),
    dataset_name: Optional[str] = Form(None),
    description: Optional[str] = Form(None),
    tags: Optional[str] = Form(None),
    target_column: Optional[str] = Form(None),
    format: Optional[str] = Form(None),
    sheet_name: Optional[str] = Form(None),
    delimiter: Optional[str] = Form(None),
    json_records_path: Optional[str] = Form(None),
    parent_version_id: Optional[str] = Form(None),
    source_type: Optional[str] = Form("USER_UPLOADED")
):
    """
    Explicitly registers an assessed multi-format dataset into the immutable version registry.
    Authoritatively validates content SHA-256 fingerprint against assessed payload.
    Validates optional target_column against parsed schema without automatic selection.
    Executes transactionally and idempotently.
    """
    from src.services.dataset_workspace_service import DatasetWorkspaceService
    from src.services.ingestion.schemas import IngestionLimits
    
    limits = IngestionLimits()
    chunk_size = 64 * 1024
    byte_chunks = []
    total_read = 0

    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        total_read += len(chunk)
        if total_read > limits.max_file_size_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Upload payload size exceeds limit ({limits.max_file_size_bytes} bytes)."
            )
        byte_chunks.append(chunk)

    file_bytes = b"".join(byte_chunks)
    tag_list = [t.strip() for t in tags.split(",") if t.strip()] if tags else []

    try:
        res = DatasetWorkspaceService.register_dataset_explicitly(
            file_bytes=file_bytes,
            filename=file.filename or "dataset",
            expected_sha256=expected_sha256,
            assessment_id=assessment_id,
            dataset_name=dataset_name,
            description=description,
            tags=tag_list,
            target_column=target_column,
            format_hint=format,
            sheet_name=sheet_name,
            delimiter=delimiter,
            json_records_path=json_records_path,
            parent_version_id=parent_version_id,
            source_type=source_type
        )
        return res
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to register dataset: {str(e)}")


# -----------------------------------------------------------------------------
# Phase C: Shared Multi-Format Ingestion Engine Endpoints
# -----------------------------------------------------------------------------

@app.get("/api/ingest/capabilities")
def get_ingest_capabilities_endpoint():
    """Returns supported formats, parser versions, and system limits for multi-format ingestion."""
    from src.services.ingestion.engine import MultiFormatIngestionEngine
    return MultiFormatIngestionEngine.get_capabilities()


@app.post("/api/ingest/assess")
async def assess_dataset_ingestion_endpoint(
    file: UploadFile = File(...),
    format: Optional[str] = Form(None),
    delimiter: Optional[str] = Form(None),
    encoding: Optional[str] = Form(None),
    has_header: Optional[bool] = Form(None),
    sheet_name: Optional[str] = Form(None),
    json_records_path: Optional[str] = Form(None),
    max_preview_rows: int = Form(10),
    strict_mode: bool = Form(False)
):
    """
    Assesses a dataset file across CSV, TSV, XLSX, Parquet, JSON, and JSONL formats.
    Returns standardized IngestionResult with schema inspection, warnings, and bounded preview.
    Does NOT mutate persistent database or assign target columns.
    """
    from pathlib import Path
    from src.services.ingestion.schemas import (
        IngestionConfig,
        IngestionFormat,
        IngestionLimits,
        IngestionResult,
        IngestionStatus,
        IngestionFinding,
        IngestionErrorCode
    )
    from src.services.ingestion.engine import MultiFormatIngestionEngine
    from src.services.ingestion.parsers.base import BaseFormatParser

    limits = IngestionLimits()
    safe_filename = MultiFormatIngestionEngine.sanitize_filename(file.filename, default_name="uploaded_dataset")

    # Stream read with upload size bounding to prevent uncontrolled RAM buffering
    chunk_size = 64 * 1024
    byte_chunks = []
    total_read = 0

    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        total_read += len(chunk)
        if total_read > limits.max_file_size_bytes:
            # Over the limit: return RESOURCE_LIMIT_EXCEEDED immediately
            err_res = IngestionResult(
                ingestion_id=BaseFormatParser.generate_ingestion_id(),
                filename=safe_filename,
                detected_format=IngestionFormat.UNKNOWN,
                content_sha256="",
                file_size_bytes=total_read,
                status=IngestionStatus.RESOURCE_LIMIT_EXCEEDED,
                errors=[IngestionFinding(
                    severity="ERROR",
                    code=IngestionErrorCode.MAX_FILE_SIZE_EXCEEDED.value,
                    message=f"File upload size exceeds maximum allowed limit ({limits.max_file_size_bytes} bytes).",
                    remediation=f"Dataset must be under {limits.max_file_size_bytes // (1024 * 1024)}MB."
                )]
            )
            return err_res.model_dump(by_alias=True)
        byte_chunks.append(chunk)

    file_bytes = b"".join(byte_chunks)

    fmt_enum = None
    if format:
        try:
            fmt_enum = IngestionFormat(format.upper())
        except ValueError:
            pass

    bounded_preview = max(1, min(max_preview_rows, 100))
    config = IngestionConfig(
        format=fmt_enum,
        delimiter=delimiter,
        encoding=encoding,
        has_header=has_header,
        sheet_name=sheet_name,
        json_records_path=json_records_path,
        max_preview_rows=bounded_preview,
        strict_mode=strict_mode
    )

    engine = MultiFormatIngestionEngine(default_limits=limits)
    result = engine.assess_bytes(file_bytes, filename=safe_filename, config=config, limits=limits)
    return result.model_dump(by_alias=True)


from src.ml.model_risk.risk_routes import router as model_risk_router
app.include_router(model_risk_router)

from src.ml.model_incident.incident_routes import router as model_incident_router
app.include_router(model_incident_router)

from src.ml.model_resilience.resilience_routes import router as model_resilience_router
app.include_router(model_resilience_router)

from src.ml.model_crisis.crisis_routes import model_crisis_router
app.include_router(model_crisis_router)

from src.ml.model_operations.operation_routes import model_operations_router
app.include_router(model_operations_router)


# ==============================================================================
# UNIFIED DATASET-TO-MODEL WORKFLOW (PRIORITY P0)
# ==============================================================================

@app.post("/api/workflow/intake")
async def workflow_intake_endpoint(
    file: Optional[UploadFile] = File(None),
    version_id: Optional[str] = Form(None)
):
    """Loads a dataset for the unified workflow and returns 50-row preview, schema, and hashes."""
    try:
        from src.services.workflow_orchestrator_service import WorkflowOrchestratorService
        file_bytes = None
        filename = None
        if file and file.filename:
            file_bytes = await file.read()
            filename = file.filename

        res = WorkflowOrchestratorService.load_dataset(file_bytes=file_bytes, filename=filename, version_id=version_id)
        del res["df"]
        return res
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Dataset intake failed: {str(e)}")


@app.post("/api/workflow/assess")
async def workflow_assess_endpoint(
    file: Optional[UploadFile] = File(None),
    version_id: Optional[str] = Form(None),
    target_column: Optional[str] = Form(None)
):
    """Assesses dataset quality, 8 dimensions, risk audit, and cleaning recommendations."""
    try:
        from src.services.workflow_orchestrator_service import WorkflowOrchestratorService
        file_bytes = None
        filename = None
        if file and file.filename:
            file_bytes = await file.read()
            filename = file.filename

        load_res = WorkflowOrchestratorService.load_dataset(file_bytes=file_bytes, filename=filename, version_id=version_id)
        df = load_res["df"]
        assessment = WorkflowOrchestratorService.assess_quality(df, target_column=target_column)
        return assessment
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Quality assessment failed: {str(e)}")


@app.post("/api/workflow/target-resolution")
async def workflow_target_resolution_endpoint(
    target_column: str = Form(...),
    confirmed_task_type: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
    version_id: Optional[str] = Form(None)
):
    """Explicitly resolves and validates target column and ML task type without silent guessing."""
    try:
        from src.services.workflow_orchestrator_service import WorkflowOrchestratorService
        file_bytes = None
        filename = None
        if file and file.filename:
            file_bytes = await file.read()
            filename = file.filename

        load_res = WorkflowOrchestratorService.load_dataset(file_bytes=file_bytes, filename=filename, version_id=version_id)
        df = load_res["df"]
        res = WorkflowOrchestratorService.resolve_target_and_task(df, target_column=target_column, confirmed_task_type=confirmed_task_type)
        return res
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Target resolution failed: {str(e)}")


@app.post("/api/workflow/what-if")
async def workflow_what_if_endpoint(
    missing_strategy: str = Form("median"),
    outlier_strategy: str = Form("cap"),
    duplicate_strategy: str = Form("drop"),
    file: Optional[UploadFile] = File(None),
    version_id: Optional[str] = Form(None)
):
    """Simulates impact of cleaning interventions on dataset quality score."""
    try:
        from src.services.workflow_orchestrator_service import WorkflowOrchestratorService
        file_bytes = None
        filename = None
        if file and file.filename:
            file_bytes = await file.read()
            filename = file.filename

        load_res = WorkflowOrchestratorService.load_dataset(file_bytes=file_bytes, filename=filename, version_id=version_id)
        df = load_res["df"]
        res = WorkflowOrchestratorService.simulate_what_if(
            df,
            missing_strategy=missing_strategy,
            outlier_strategy=outlier_strategy,
            duplicate_strategy=duplicate_strategy
        )
        return res
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"What-If simulation failed: {str(e)}")


@app.get("/api/workflow/candidate-algorithms")
def workflow_candidate_algorithms_endpoint(
    task_type: str = Query(..., description="ML task type (classification, regression, etc.)"),
    task_subtype: Optional[str] = Query(None, description="Binary, multiclass, continuous_regression")
):
    """Retrieves compatible algorithm candidates with theoretical suitability notes."""
    try:
        from src.services.workflow_orchestrator_service import WorkflowOrchestratorService
        candidates = WorkflowOrchestratorService.get_candidate_algorithms(task_type=task_type, task_subtype=task_subtype)
        return {"task_type": task_type, "candidates": candidates}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to fetch algorithm candidates: {str(e)}")


@app.post("/api/workflow/execute-experiment")
async def workflow_execute_experiment_endpoint(
    target_column: str = Form(...),
    task_type: str = Form(...),
    version_id: Optional[str] = Form(None),
    candidate_models: Optional[str] = Form(None),
    cv_folds: int = Form(5),
    random_seed: int = Form(42),
    run_robustness: bool = Form(False),
    run_xai: bool = Form(True),
    file: Optional[UploadFile] = File(None)
):
    """Executes empirical multi-model cross-validation with uncertainty reporting and XAI."""
    try:
        from src.services.workflow_orchestrator_service import WorkflowOrchestratorService
        file_bytes = None
        filename = None
        if file and file.filename:
            file_bytes = await file.read()
            filename = file.filename

        load_res = WorkflowOrchestratorService.load_dataset(file_bytes=file_bytes, filename=filename, version_id=version_id)
        df = load_res["df"]
        ref_id = version_id or load_res.get("version_id")

        cands = None
        if candidate_models:
            cands = [m.strip() for m in candidate_models.split(",") if m.strip()]

        benchmark = WorkflowOrchestratorService.execute_experiment(
            df=df,
            reference_version_id=ref_id,
            target_column=target_column,
            task_type=task_type,
            candidate_models=cands,
            cv_folds=cv_folds,
            random_seed=random_seed,
            run_robustness=run_robustness,
            run_xai=run_xai
        )
        return benchmark
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Experiment execution failed: {str(e)}")


@app.post("/api/workflow/commit-lineage")
def workflow_commit_lineage_endpoint(
    benchmark_id: str = Form(...),
    version_id: str = Form(...),
    selected_model: Optional[str] = Form(None),
    notes: Optional[str] = Form(None)
):
    """Records full provenance link from dataset version to benchmark and selected model."""
    try:
        from src.services.workflow_orchestrator_service import WorkflowOrchestratorService
        result = WorkflowOrchestratorService.commit_workflow_lineage(
            benchmark_id=benchmark_id,
            version_id=version_id,
            selected_model=selected_model,
            notes=notes
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to commit workflow lineage: {str(e)}")



