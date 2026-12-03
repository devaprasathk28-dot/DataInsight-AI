import copy
from typing import Optional, Dict, Any, List
import pandas as pd
import numpy as np


from src.services.quality_service import QualityService
from src.services.risk_service import RiskService
from src.services.dataset_doctor_service import DatasetDoctorService
from src.ml.classification.binary_predictor import BinaryReadinessPredictor
from src.ml.classification.multiclass_predictor import MulticlassReadinessPredictor
from src.ml.classification.multilabel_predictor import MultilabelRiskPredictor
from src.ml.classification.generate_multiclass_dataset import MULTICLASS_LABELS

class WhatIfSimulationService:
    """Non-destructive Dataset What-If Simulator for DataInsight AI."""

    DEFAULT_INTERVENTIONS = {
        "missing_values": "none",
        "duplicates": "none",
        "outliers": "none",
        "imbalance": "none",
        "correlation": "none"
    }

    INTERVENTION_TAXONOMY = {
        "missing_values": "DATASET_INTERVENTION",
        "duplicates": "DATASET_INTERVENTION",
        "outliers": "DATASET_INTERVENTION",
        "correlation": "DATASET_INTERVENTION",
        "imbalance": "MODEL_TRAINING_INTERVENTION"
    }

    SCIENTIFIC_DISCLAIMER = (
        "SIMULATED RESULTS DISCLAIMER: What-If simulation outputs estimate simulated readiness "
        "improvements under virtual feature transformations without modifying the raw dataset. "
        "Dataset interventions (imputation, deduplication, winsorization, pruning) physically alter data profiles, "
        "whereas class-imbalance mitigations (class weighting, SMOTE) represent model-training interventions. "
        "Simulated readiness improvements do not guarantee causal or downstream ML performance improvements."
    )

    @classmethod
    def simulate_feature_vectors(cls, features_v1, features_v2, interventions=None):
        """
        Virtually transforms feature vectors X_before -> X_simulated based on selected interventions.
        Does NOT modify the raw CSV dataset or any persistent storage.
        """
        interventions = {**cls.DEFAULT_INTERVENTIONS, **(interventions or {})}
        
        sim_v1 = copy.deepcopy(features_v1)
        sim_v2 = copy.deepcopy(features_v2)

        # 1. Missing Values Treatment Simulation
        m_option = interventions.get("missing_values", "none")
        if m_option in ["median_imputation", "mean_imputation", "mode_imputation"]:
            sim_v1["missing_percentage"] = 0.0
            sim_v1["columns_with_missing"] = 0
            
            sim_v2["missing_percentage"] = 0.0
            sim_v2["columns_with_missing"] = 0
            sim_v2["max_missing_column"] = 0.0
            sim_v2["mean_missing_per_column"] = 0.0
            sim_v2["completely_missing_cols"] = 0
            sim_v2["rows_with_missing_ratio"] = 0.0

        # 2. Duplicates Removal Simulation
        d_option = interventions.get("duplicates", "none")
        if d_option in ["remove_duplicates", "drop_exact_matches"]:
            sim_v1["duplicate_percentage"] = 0.0
            
            sim_v2["duplicate_percentage"] = 0.0
            sim_v2["total_duplicate_rows"] = 0

        # 3. Outliers Treatment Simulation
        o_option = interventions.get("outliers", "none")
        if o_option in ["winsorization", "robust_scaling", "iqr_trimming"]:
            curr_o1 = sim_v1.get("outlier_percentage", 0.0)
            sim_v1["outlier_percentage"] = max(0.0, curr_o1 * 0.1)
            
            curr_o2 = sim_v2.get("outlier_percentage", 0.0)
            sim_v2["outlier_percentage"] = max(0.0, curr_o2 * 0.1)
            sim_v2["columns_with_outliers"] = 0
            sim_v2["max_outlier_column"] = max(0.0, float(sim_v2.get("max_outlier_column", 0.0)) * 0.1)

        # 4. Class Imbalance Mitigation Simulation
        i_option = interventions.get("imbalance", "none")
        if i_option in ["class_weighting", "smote_oversampling", "random_undersampling"]:
            sim_v1["class_imbalance"] = max(0.0, sim_v1.get("class_imbalance", 0.0) * 0.2)
            
            sim_v2["class_imbalance"] = max(0.0, sim_v2.get("class_imbalance", 0.0) * 0.2)
            sim_v2["majority_ratio"] = 0.5
            sim_v2["minority_ratio"] = 0.5
            sim_v2["imbalance_ratio"] = 1.0

        # 5. Correlation Pruning Simulation
        c_option = interventions.get("correlation", "none")
        if c_option in ["prune_redundant_features", "pca_reduction"]:
            sim_v1["redundant_feature_ratio"] = 0.0
            
            sim_v2["redundant_feature_ratio"] = 0.0
            sim_v2["highly_correlated_pairs"] = 0
            sim_v2["max_correlation"] = min(0.60, float(sim_v2.get("max_correlation", 0.60)))
            sim_v2["correlation_density"] = max(0.0, float(sim_v2.get("correlation_density", 0.0)) * 0.2)

        return sim_v1, sim_v2

    @classmethod
    def evaluate_state(cls, features_v1, features_v2):
        """Evaluates ML pipeline predictions and quality metrics for a given feature vector state."""
        # Quality Scores
        quality_res = QualityService.compute_overall_and_clean_score(features_v1)
        
        # Binary Readiness
        bin_predictor = BinaryReadinessPredictor()
        bin_res = bin_predictor.predict_from_features(features_v2)

        # Multiclass Readiness
        multi_predictor = MulticlassReadinessPredictor()
        multi_res = multi_predictor.predict_from_features(features_v2)

        # Multilabel Risk
        mlabel_predictor = MultilabelRiskPredictor()
        mlabel_res = mlabel_predictor.predict_from_features(features_v2)

        # Risk Consensus & Dataset Doctor
        risks_v1 = RiskService.evaluate_risks(features_v1)
        risks_v1_dict = {
            "missing_risk": risks_v1[0] if len(risks_v1) > 0 else {},
            "duplicate_risk": risks_v1[1] if len(risks_v1) > 1 else {},
            "outlier_risk": risks_v1[2] if len(risks_v1) > 2 else {},
            "imbalance_risk": risks_v1[3] if len(risks_v1) > 3 else {},
            "correlation_risk": risks_v1[4] if len(risks_v1) > 4 else {},
            "variance_risk": risks_v1[5] if len(risks_v1) > 5 else {},
        }
        consensus = MultilabelRiskPredictor.compute_risk_consensus(risks_v1_dict, mlabel_res)
        doctor = DatasetDoctorService.diagnose_dataset(features_v1, features_v2, risk_consensus=consensus)

        q_score = quality_res["overall_score"]
        q_cat = "High Quality" if q_score >= 80.0 else ("Moderate Quality" if q_score >= 50.0 else "Low Quality")

        return {
            "quality_score": q_score,
            "quality_category": q_cat,
            "binary_prediction": bin_res["prediction"],
            "binary_probability": bin_res["predicted_probability"],
            "multiclass_prediction": multi_res["prediction"],
            "multiclass_class_id": multi_res["class_id"],
            "detected_risks_count": len(mlabel_res["detected_risks"]),
            "detected_risks": mlabel_res["detected_risks"],
            "health_score": doctor["health_score"],
            "overall_status": doctor["overall_status"]
        }

    @classmethod
    def rank_interventions(cls, features_v1, features_v2):
        """Simulates individual interventions separately and ranks them by estimated health score delta."""
        base_state = cls.evaluate_state(features_v1, features_v2)
        base_score = base_state["quality_score"]

        intervention_tests = [
            {"key": "missing_values", "option": "median_imputation", "name": "Impute Missing Values (Median)"},
            {"key": "duplicates", "option": "remove_duplicates", "name": "Remove Exact Row Duplicates"},
            {"key": "outliers", "option": "winsorization", "name": "Apply Tail Winsorization to Outliers"},
            {"key": "imbalance", "option": "class_weighting", "name": "Apply Class Weighting / SMOTE"},
            {"key": "correlation", "option": "prune_redundant_features", "name": "Prune Pairwise Redundant Features"}
        ]

        ranked = []
        for test in intervention_tests:
            sim_v1, sim_v2 = cls.simulate_feature_vectors(features_v1, features_v2, {test["key"]: test["option"]})
            state = cls.evaluate_state(sim_v1, sim_v2)
            delta = round(state["quality_score"] - base_score, 2)

            ranked.append({
                "intervention_key": test["key"],
                "option": test["option"],
                "name": test["name"],
                "simulated_score": state["quality_score"],
                "score_delta": delta,
                "resulting_readiness": state["binary_prediction"]
            })

        ranked = sorted(ranked, key=lambda x: x["score_delta"], reverse=True)
        for idx, item in enumerate(ranked):
            item["rank"] = idx + 1

        return ranked

    @classmethod
    def generate_scenarios(cls, features_v1, features_v2):
        """Compares Original state vs Scenario A (Impute Missing), Scenario B (Impute + Dups), Scenario C (Full Clean)."""
        scenarios = []

        # Original State
        orig_state = cls.evaluate_state(features_v1, features_v2)
        scenarios.append({
            "scenario": "Original Dataset (Baseline)",
            "quality_score": orig_state["quality_score"],
            "binary_prediction": orig_state["binary_prediction"],
            "multiclass_prediction": orig_state["multiclass_prediction"],
            "detected_risks_count": orig_state["detected_risks_count"],
            "health_status": orig_state["overall_status"]
        })

        # Scenario A: Fix Missing
        sim_v1_a, sim_v2_a = cls.simulate_feature_vectors(features_v1, features_v2, {"missing_values": "median_imputation"})
        state_a = cls.evaluate_state(sim_v1_a, sim_v2_a)
        scenarios.append({
            "scenario": "Scenario A (Fix Missing Values)",
            "quality_score": state_a["quality_score"],
            "binary_prediction": state_a["binary_prediction"],
            "multiclass_prediction": state_a["multiclass_prediction"],
            "detected_risks_count": state_a["detected_risks_count"],
            "health_status": state_a["overall_status"]
        })

        # Scenario B: Fix Missing + Duplicates
        sim_v1_b, sim_v2_b = cls.simulate_feature_vectors(features_v1, features_v2, {
            "missing_values": "median_imputation",
            "duplicates": "remove_duplicates"
        })
        state_b = cls.evaluate_state(sim_v1_b, sim_v2_b)
        scenarios.append({
            "scenario": "Scenario B (Fix Missing + Duplicates)",
            "quality_score": state_b["quality_score"],
            "binary_prediction": state_b["binary_prediction"],
            "multiclass_prediction": state_b["multiclass_prediction"],
            "detected_risks_count": state_b["detected_risks_count"],
            "health_status": state_b["overall_status"]
        })

        # Scenario C: Full Remediation (All 5 Interventions)
        full_interventions = {
            "missing_values": "median_imputation",
            "duplicates": "remove_duplicates",
            "outliers": "winsorization",
            "imbalance": "class_weighting",
            "correlation": "prune_redundant_features"
        }
        sim_v1_c, sim_v2_c = cls.simulate_feature_vectors(features_v1, features_v2, full_interventions)
        state_c = cls.evaluate_state(sim_v1_c, sim_v2_c)
        scenarios.append({
            "scenario": "Scenario C (Full 5-Point Cleanup)",
            "quality_score": state_c["quality_score"],
            "binary_prediction": state_c["binary_prediction"],
            "multiclass_prediction": state_c["multiclass_prediction"],
            "detected_risks_count": state_c["detected_risks_count"],
            "health_status": state_c["overall_status"]
        })

        return scenarios

    @classmethod
    def run_simulation(
        cls,
        features_v1,
        features_v2,
        interventions=None,
        base_dataset_version_id: Optional[str] = None,
        base_dataset_hash: Optional[str] = None
    ):
        """
        Main entry point for What-If Simulation Engine.
        Returns before state, after state, metric deltas, ranked interventions, scenarios, and disclaimers.
        """
        interventions = {**cls.DEFAULT_INTERVENTIONS, **(interventions or {})}

        before_state = cls.evaluate_state(features_v1, features_v2)

        sim_v1, sim_v2 = cls.simulate_feature_vectors(features_v1, features_v2, interventions)
        after_state = cls.evaluate_state(sim_v1, sim_v2)

        quality_delta = round(after_state["quality_score"] - before_state["quality_score"], 2)
        health_delta = round(after_state["health_score"] - before_state["health_score"], 2)
        risk_delta = after_state["detected_risks_count"] - before_state["detected_risks_count"]

        ranked_interventions = cls.rank_interventions(features_v1, features_v2)
        scenarios_matrix = cls.generate_scenarios(features_v1, features_v2)

        # Record lineage link if base dataset version is provided
        scenario_id = f"WI-{int(pd.Timestamp.now().timestamp())}"
        if base_dataset_version_id:
            try:
                from src.services.dataset_version_service import DatasetVersionRegistry
                DatasetVersionRegistry.add_lineage_link(
                    source_type="dataset_version",
                    source_id=base_dataset_version_id,
                    relationship="DERIVED_WHAT_IF",
                    target_type="what_if_scenario",
                    target_id=scenario_id
                )
            except Exception:
                pass

        return {
            "is_simulated": True,
            "scenario_id": scenario_id,
            "base_dataset_version_id": base_dataset_version_id,
            "base_dataset_hash": base_dataset_hash,
            "intervention_taxonomy": cls.INTERVENTION_TAXONOMY,
            "scientific_disclaimer": cls.SCIENTIFIC_DISCLAIMER,
            "selected_interventions": interventions,
            "before_state": before_state,
            "after_state": after_state,
            "deltas": {
                "quality_score_delta": quality_delta,
                "health_score_delta": health_delta,
                "detected_risks_delta": risk_delta,
                "binary_readiness_changed": before_state["binary_prediction"] != after_state["binary_prediction"],
                "multiclass_tier_changed": before_state["multiclass_prediction"] != after_state["multiclass_prediction"]
            },
            "ranked_interventions": ranked_interventions,
            "scenarios_comparison": scenarios_matrix
        }
