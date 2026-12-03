"""
Workflow Orchestrator Service for DataInsight AI.
Delivers the Unified Dataset-to-Model Workflow (Priority P0), connecting:
1. Dataset intake & 50-row bounded preview
2. Quality & risk assessment (8 dimensions + leakage scan)
3. Explicit target & task resolution (strictly non-silent)
4. Cleaning recommendations & What-If simulation
5. Algorithm suitability & capability matching
6. Empirical cross-validation experiments
7. Model comparison & uncertainty reporting
8. Explainability (SHAP), error analysis & limitations
9. Artifact, benchmark & lineage commitment
"""

import os
import json
from typing import Optional, Dict, List, Any, Union
import pandas as pd
import numpy as np

from src.services.dataset_version_service import DatasetVersionRegistry, DatasetFingerprint
from src.services.dataset_service import DatasetService
from src.services.quality_service import QualityService
from src.services.recommendation_service import RecommendationService
from src.services.what_if_service import WhatIfSimulationService
from src.services.dataset_doctor_service import DatasetDoctorService
from src.services.model_benchmark_service import ModelBenchmarkService, ModelBenchmarkRegistry
from src.services.model_service import ModelService
from src.ml.experiments.task_detector import TaskDetector
from src.ml.leakage.leakage_detector import DataLeakageDetector
from src.ml.benchmarking.model_candidate_registry import ModelCandidateRegistry


class WorkflowOrchestratorService:
    """
    Coordinates end-to-end dataset-to-model workflow stages while strictly preserving
    the distinction between theoretical suitability, empirical measurement,
    model selection, and deployment readiness.
    """

    @classmethod
    def load_dataset(
        cls,
        file_bytes: Optional[bytes] = None,
        filename: Optional[str] = None,
        version_id: Optional[str] = None,
        db_path: Optional[Any] = None
    ) -> Dict[str, Any]:
        """
        Loads dataset from uploaded bytes or existing version ID.
        Returns DataFrame representation along with bounded 50-row preview and fingerprints.
        """
        df: Optional[pd.DataFrame] = None
        source_name = filename or "dataset.csv"
        resolved_version_id = version_id

        if file_bytes:
            try:
                # Use ingestion engine or fallback to CSV
                df = pd.read_csv(pd.io.common.BytesIO(file_bytes))
            except Exception as e:
                raise ValueError(f"Failed to parse uploaded dataset: {str(e)}")
        elif version_id:
            df = DatasetVersionRegistry.get_version_dataframe(version_id, db_path=db_path)
            ver_meta = DatasetVersionRegistry.get_version(version_id, db_path=db_path)
            if ver_meta:
                source_name = ver_meta.get("source_filename") or source_name
        else:
            # Fallback to local default fixture
            default_fixture = os.path.join("data", "synthetic_dataset.csv")
            if os.path.isfile(default_fixture):
                df = pd.read_csv(default_fixture)
                source_name = "synthetic_dataset.csv"
            else:
                raise ValueError("Must provide either 'file_bytes', 'version_id', or have sample data available.")

        # Compute content & schema fingerprints
        content_hash = DatasetFingerprint.compute_content_hash(df)
        schema_hash = DatasetFingerprint.compute_schema_hash(df)

        # Prepare 50-row bounded preview
        preview_limit = min(50, len(df))
        preview_df = df.head(preview_limit).replace({np.nan: None})
        preview_rows = preview_df.to_dict(orient="records")

        # Column profile summary
        columns_info = []
        for col in df.columns:
            series = df[col]
            missing_count = int(series.isna().sum())
            missing_pct = round((missing_count / len(df)) * 100, 2) if len(df) > 0 else 0.0
            is_numeric = bool(pd.api.types.is_numeric_dtype(series))
            unique_count = int(series.nunique())
            columns_info.append({
                "column_name": str(col),
                "dtype": str(series.dtype),
                "is_numeric": is_numeric,
                "missing_count": missing_count,
                "missing_pct": missing_pct,
                "unique_count": unique_count
            })

        return {
            "df": df,
            "filename": source_name,
            "version_id": resolved_version_id,
            "row_count": len(df),
            "column_count": len(df.columns),
            "content_hash": content_hash,
            "schema_hash": schema_hash,
            "columns": columns_info,
            "preview_rows": preview_rows,
            "preview_bounded_at": preview_limit
        }

    @classmethod
    def assess_quality(
        cls,
        df: pd.DataFrame,
        target_column: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Stage 2: Inspects schema quality, dimensions, leakage signals, and recommendations.
        """
        # Save temporary file to leverage existing DatasetService profiling
        with DatasetService.save_temp_upload(df.to_csv(index=False).encode("utf-8")) as temp_path:
            profile = DatasetService.profile_dataset(temp_path, target_column=target_column)

        features_v1 = profile["features"]
        model = ModelService.load_model()
        quality_scores = QualityService.compute_overall_and_clean_score(features_v1, model=model)

        # Leakage scan (safe without target column)
        leakage = DataLeakageDetector.scan_dataset(df, target_col=target_column, policy="warn")

        # Task detection (detects candidates, does NOT auto-assign)
        detected_task = TaskDetector.detect_task(df, target_col=target_column)

        dimension_scores = {
            "completeness": quality_scores.get("completeness", 100.0),
            "consistency": quality_scores.get("consistency", 100.0),
            "balance": quality_scores.get("balance", 100.0),
            "reliability": quality_scores.get("reliability", 100.0),
        }

        # AI Dataset Doctor recommendations
        doc_diag = DatasetDoctorService.diagnose_dataset(
            features_v1,
            profile.get("features_v2", {}),
            column_profiles=profile.get("column_profiles", [])
        )

        overall_score = quality_scores.get("overall_score", 0.0)
        tier = "Average"
        if overall_score >= 85:
            tier = "Excellent"
        elif overall_score >= 70:
            tier = "Good"
        elif overall_score >= 50:
            tier = "Average"
        else:
            tier = "Poor"

        return {
            "quality_score": overall_score,
            "clean_potential_score": quality_scores.get("clean_score", overall_score),
            "tier": tier,
            "dimension_scores": dimension_scores,
            "prioritized_actions": doc_diag.get("prioritized_remediations", []),
            "detected_task": detected_task,
            "leakage_summary": {
                "risk_score": leakage.get("risk_score", 0.0),
                "severity": leakage.get("severity", "LOW"),
                "suspicious_features": leakage.get("suspicious_features", []),
                "duplicate_count": leakage.get("duplicate_count", 0)
            },
            "profile_summary": profile.get("dataset_summary", {})
        }

    @classmethod
    def resolve_target_and_task(
        cls,
        df: pd.DataFrame,
        target_column: str,
        confirmed_task_type: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Stage 3: Explicitly resolves and validates target column and ML task type.
        Non-negotiable rule: Never silently selects a target column.
        """
        if not target_column:
            raise ValueError("Target column must be explicitly specified. Automatic silent selection is prohibited.")
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' does not exist in dataset. Available: {list(df.columns)}")

        target_series = df[target_column]
        missing_count = int(target_series.isna().sum())
        unique_count = int(target_series.nunique())
        is_numeric = bool(pd.api.types.is_numeric_dtype(target_series))

        # Auto-recommendation based on data properties (requires operator confirmation)
        if unique_count == 2:
            recommended_task = "classification"
            task_subtype = "binary"
        elif unique_count <= 20 and not (is_numeric and unique_count > 10):
            recommended_task = "classification"
            task_subtype = "multiclass"
        elif is_numeric:
            recommended_task = "regression"
            task_subtype = "continuous_regression"
        else:
            recommended_task = "classification"
            task_subtype = "multiclass"

        task_type = confirmed_task_type or recommended_task

        # Class distribution if classification
        class_distribution = {}
        if task_type == "classification" and unique_count <= 50:
            val_counts = target_series.value_counts(dropna=False).to_dict()
            class_distribution = {str(k): int(v) for k, v in val_counts.items()}

        return {
            "target_column": target_column,
            "task_type": task_type,
            "task_subtype": task_subtype,
            "recommended_task_type": recommended_task,
            "is_confirmed_by_operator": bool(confirmed_task_type),
            "target_stats": {
                "dtype": str(target_series.dtype),
                "unique_count": unique_count,
                "missing_count": missing_count,
                "is_numeric": is_numeric,
                "class_distribution": class_distribution
            }
        }

    @classmethod
    def simulate_what_if(
        cls,
        df: pd.DataFrame,
        missing_strategy: str = "median",
        outlier_strategy: str = "cap",
        duplicate_strategy: str = "drop"
    ) -> Dict[str, Any]:
        """
        Stage 4: Simulates data cleaning interventions and calculates potential score impact.
        """
        with DatasetService.save_temp_upload(df.to_csv(index=False).encode("utf-8")) as temp_path:
            profile = DatasetService.profile_dataset(temp_path)

        features_v1 = profile["features"]
        features_v2 = profile.get("features_v2", {})

        interventions = {}
        if missing_strategy in ("median", "median_imputation"):
            interventions["missing_values"] = "median_imputation"
        elif missing_strategy == "drop":
            interventions["missing_values"] = "drop_rows"

        if duplicate_strategy in ("drop", "remove_duplicates"):
            interventions["duplicates"] = "remove_duplicates"

        if outlier_strategy in ("cap", "winsorization"):
            interventions["outliers"] = "winsorization"

        simulation = WhatIfSimulationService.run_simulation(
            features_v1=features_v1,
            features_v2=features_v2,
            interventions=interventions
        )

        return simulation

    @classmethod
    def get_candidate_algorithms(cls, task_type: str, task_subtype: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Stage 5: Matches task with Algorithm Registry.
        Explicitly separates theoretical suitability estimates from empirical measurement.
        """
        # Resolve concrete benchmark task key
        resolved_key = "regression"
        if task_type in ("regression", "continuous_regression"):
            resolved_key = "regression"
        elif task_type in ("binary", "classification") and task_subtype == "binary":
            resolved_key = "binary"
        elif task_type in ("multiclass", "classification"):
            resolved_key = "multiclass"
        elif task_type == "multilabel":
            resolved_key = "multilabel"

        supported_models = ModelCandidateRegistry.get_supported_models(resolved_key)
        enriched = []
        for model_name in supported_models:
            meta = ModelCandidateRegistry.get_model_metadata_serializable(resolved_key, model_name) or {}
            enriched.append({
                "model_name": model_name,
                "display_name": model_name,
                "model_family": meta.get("family", "Unknown"),
                "task_type": resolved_key,
                "description": meta.get("description", "Standard ML algorithm candidate."),
                "supports_xai": meta.get("supports_xai", True),
                "suitability_category": "Theoretical Estimate",
                "suitability_note": "Compatible with dataset modality and task type. Actual performance and ranking must be verified via empirical cross-validation.",
                "is_default_selected": True
            })
        return enriched

    @classmethod
    def execute_experiment(
        cls,
        df: pd.DataFrame,
        reference_version_id: Optional[str],
        target_column: str,
        task_type: str,
        candidate_models: Optional[List[str]] = None,
        cv_folds: int = 5,
        random_seed: int = 42,
        run_robustness: bool = False,
        run_xai: bool = True,
        db_path: Optional[Any] = None
    ) -> Dict[str, Any]:
        """
        Stage 6 & 7: Executes empirical multi-model cross-validation with leakage prevention
        and uncertainty reporting.
        """
        if not target_column or target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' is required for benchmark execution.")

        # Ensure reference version ID exists
        ref_id = reference_version_id
        if not ref_id:
            if db_path is not None:
                reg = DatasetVersionRegistry.register_version(
                    df=df,
                    source_filename="workflow_dataset.csv",
                    task_type=task_type,
                    target_column=target_column,
                    db_path=db_path
                )
                ref_id = reg["version_id"]
            else:
                ref_id = "TRANSIENT_WORKFLOW_DATASET"

        persist_benchmark = bool(db_path is not None)

        # Run benchmark
        benchmark = ModelBenchmarkService.run_benchmark(
            df_ref=df,
            reference_version_id=ref_id,
            task_type=task_type,
            target_column=target_column,
            candidate_models=candidate_models,
            cv_folds=cv_folds,
            random_seed=random_seed,
            run_robustness=run_robustness,
            run_xai=run_xai,
            persist=persist_benchmark,
            db_path=db_path
        )

        return benchmark

    @classmethod
    def commit_workflow_lineage(
        cls,
        benchmark_id: str,
        version_id: str,
        selected_model: Optional[str] = None,
        notes: Optional[str] = None,
        db_path: Optional[Any] = None
    ) -> Dict[str, Any]:
        """
        Stage 9: Commits complete lineage linking dataset version to benchmark and selected model.
        """
        link_id = DatasetVersionRegistry.add_lineage_link(
            source_type="dataset_version",
            source_id=version_id,
            relationship="EVALUATED_IN",
            target_type="model_benchmark",
            target_id=benchmark_id,
            db_path=db_path
        )

        lineage = DatasetVersionRegistry.get_lineage(version_id, db_path=db_path)

        return {
            "status": "COMMITTED",
            "link_id": link_id,
            "benchmark_id": benchmark_id,
            "version_id": version_id,
            "selected_model": selected_model,
            "lineage": lineage
        }
