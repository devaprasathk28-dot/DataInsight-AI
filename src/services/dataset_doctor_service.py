import math
import numpy as np

class DatasetDoctorService:
    """Intelligent AI Dataset Doctor & Prescription Engine for DataInsight AI."""

    SEVERITY_WEIGHTS = {
        "Critical": 100.0,
        "High": 75.0,
        "Moderate": 50.0,
        "Low": 25.0
    }

    IMPACT_WEIGHTS = {
        "High": 100.0,
        "Moderate": 65.0,
        "Low": 30.0
    }

    @classmethod
    def calculate_priority_score(cls, severity, impact, evidence_strength=80.0, ml_relevance=70.0):
        """
        Calculates a transparent priority ranking score (0-100):
        Score = (Severity * 0.35) + (Impact * 0.30) + (Evidence * 0.20) + (ML Relevance * 0.15)
        """
        s_w = cls.SEVERITY_WEIGHTS.get(severity, 25.0)
        i_w = cls.IMPACT_WEIGHTS.get(impact, 30.0)
        score = (s_w * 0.35) + (i_w * 0.30) + (evidence_strength * 0.20) + (ml_relevance * 0.15)
        return round(float(score), 2)

    @classmethod
    def generate_treatment(cls, category, measured_val, affected_cols=None):
        """Generates feature-type-specific treatment recommendations and mathematical rationales."""
        affected_cols = affected_cols or []

        if category == "MISSING_VALUES":
            return {
                "recommendation": "Apply Type-Aware Imputation Pipeline",
                "methods": [
                    "Numerical: Median Imputation (robust to skewness) or KNN Imputation (n_neighbors=5)",
                    "Categorical: Mode Imputation or Constant Category ('MISSING')",
                    "High Missing Cols (>40%): Evaluate feature drop threshold"
                ],
                "rationale": f"Measured missingness at {measured_val:.2f}%. Median imputation preserves feature distribution shape without outlier distortion."
            }
        elif category == "DUPLICATES":
            return {
                "recommendation": "Execute Deduplication Filter",
                "methods": [
                    "Deduplicate exact matching record rows (df.drop_duplicates())",
                    "For soft duplicates, inspect primary key candidate columns"
                ],
                "rationale": f"Measured duplicate rate at {measured_val:.2f}%. Removing exact row duplicates prevents data leakage and variance inflation."
            }
        elif category == "OUTLIERS":
            return {
                "recommendation": "Apply Robust Scaling & Winsorization",
                "methods": [
                    "Apply RobustScaler (scale by IQR rather than mean/std)",
                    "Apply 1st-99th percentile Winsorization to extreme numerical tails",
                    "For tree models (XGBoost/RF), raw outliers may be preserved safely"
                ],
                "rationale": f"Measured outlier rate at {measured_val:.2f}%. Robust scaling prevents extreme tails from corrupting distance metrics."
            }
        elif category == "CLASS_IMBALANCE":
            return {
                "recommendation": "Apply Imbalance Mitigation Strategy",
                "methods": [
                    "Cost-Sensitive Learning: Pass scale_pos_weight or class_weight='balanced'",
                    "Resampling: SMOTE (Synthetic Minority Over-sampling Technique)",
                    "Evaluation: Optimize PR-AUC and Macro F1 rather than raw Accuracy"
                ],
                "rationale": f"Measured class imbalance at {measured_val:.2f}%. Class weighting forces model loss functions to penalize minority misclassifications."
            }
        elif category == "HIGH_CARDINALITY":
            return {
                "recommendation": "Apply Target Encoding or Frequency Encoding",
                "methods": [
                    "Target Encoding with smoothing (Category Encoders)",
                    "Frequency/Count Encoding for high-cardinality ID features",
                    "Group low-frequency rare categories into 'OTHER'"
                ],
                "rationale": f"{int(measured_val)} high-cardinality categorical column(s) detected. Target encoding prevents sparse high-dimensional matrix explosion."
            }
        elif category == "HIGH_CORRELATION":
            return {
                "recommendation": "Apply Pairwise Multicollinearity Pruning",
                "methods": [
                    "Prune one feature from each pair with correlation |r| > 0.85",
                    "Apply Principal Component Analysis (PCA) for dimensionality reduction",
                    "Calculate Variance Inflation Factors (VIF < 10)"
                ],
                "rationale": f"Redundant feature ratio at {measured_val:.2f}%. Removing highly correlated duplicate signals improves model coefficient stability."
            }
        elif category == "LOW_VARIANCE":
            return {
                "recommendation": "Drop Constant & Near-Zero Variance Features",
                "methods": [
                    "Apply VarianceThreshold(threshold=0.01) to drop zero-variance features",
                    "Inspect constant columns with 100% single unique value"
                ],
                "rationale": f"{int(measured_val)} zero-variance column(s) detected. Constant features carry zero entropy and add computational overhead."
            }
        elif category == "SKEWED_FEATURES":
            return {
                "recommendation": "Apply Power Transformation",
                "methods": [
                    "Apply Log transform log1p(x) or Box-Cox / Yeo-Johnson transformation",
                    "Apply QuantileTransformer for highly non-normal distributions"
                ],
                "rationale": f"Max numerical skewness measured at {measured_val:.2f}. Power transformation normalizes distributions for linear algorithms."
            }
        elif category == "TARGET_QUALITY_RISK":
            return {
                "recommendation": "Audit Target Column Integrity",
                "methods": [
                    "Drop rows with missing target values (never impute target label)",
                    "Verify target column encoding and binary/multiclass class labels"
                ],
                "rationale": f"Target missingness measured at {measured_val:.2f}%. Imputing target labels introduces false ground-truth noise."
            }
        elif category == "SMALL_SAMPLE_SIZE":
            return {
                "recommendation": "Increase Dataset Volume or Apply Cross-Validation",
                "methods": [
                    "Collect additional dataset records (n < 1,000 samples)",
                    "Use Repeated Stratified K-Fold CV to reduce performance estimate variance",
                    "Prefer simpler linear/regularized models over deep trees"
                ],
                "rationale": f"Dataset sample count is small (n = {int(measured_val)}). Small sample sizes increase overfitting risk on complex models."
            }
        else:
            return {
                "recommendation": "Perform General Dataset Inspection",
                "methods": ["Review feature data types and summary statistics"],
                "rationale": "General dataset health maintenance."
            }

    @classmethod
    def diagnose_dataset(cls, features_v1, features_v2, column_profiles=None, risk_consensus=None, xai_payload=None):
        """
        Executes full dataset medical diagnosis across all 10 dataset health categories.
        
        Returns:
          - overall_status: 'HEALTHY', 'NEEDS_ATTENTION', or 'CRITICAL_ACTION_REQUIRED'
          - health_score: 0-100 overall dataset health score
          - diagnoses: List of 10 diagnosis objects
          - action_plan: Prioritized action plan grouped into Priority 1..4
        """
        column_profiles = column_profiles or []
        risk_consensus = risk_consensus or []

        # Find affected column names from column_profiles
        missing_cols = [c["column_name"] for c in column_profiles if c.get("missing_percentage", 0) > 0]
        outlier_cols = [c["column_name"] for c in column_profiles if c.get("outlier_count", 0) > 0]
        constant_cols = [c["column_name"] for c in column_profiles if c.get("is_constant", False)]
        high_card_cols = [c["column_name"] for c in column_profiles if c.get("unique_count", 0) > 100 and c.get("data_type") == "categorical"]

        consensus_map = {item.get("risk_name"): item for item in risk_consensus}

        diagnoses = []

        # 1. Missing Values
        m_pct = float(features_v2.get("missing_percentage", 0.0))
        m_sev = "Critical" if m_pct > 25.0 else ("High" if m_pct > 12.0 else ("Moderate" if m_pct > 5.0 else "Low"))
        m_imp = "High" if m_sev in ["Critical", "High"] else "Low"
        m_p_score = cls.calculate_priority_score(m_sev, m_imp, evidence_strength=min(100.0, m_pct * 3.0))
        m_treat = cls.generate_treatment("MISSING_VALUES", m_pct, missing_cols)
        diagnoses.append({
            "id": "DIAG_MISSING",
            "category": "MISSING_VALUES",
            "title": "Missing Values & Data Incompleteness",
            "severity": m_sev,
            "impact": m_imp,
            "priority_score": m_p_score,
            "measured_value": f"{m_pct:.2f}%",
            "threshold": "< 5.00%",
            "affected_columns": missing_cols[:5],
            "consensus_status": consensus_map.get("MISSING_VALUES", {}).get("consensus", "AGREEMENT"),
            "treatment": m_treat
        })

        # 2. Duplicate Records
        d_pct = float(features_v2.get("duplicate_percentage", 0.0))
        d_sev = "High" if d_pct > 10.0 else ("Moderate" if d_pct > 3.0 else "Low")
        d_imp = "High" if d_sev == "High" else "Low"
        d_p_score = cls.calculate_priority_score(d_sev, d_imp, evidence_strength=min(100.0, d_pct * 5.0))
        d_treat = cls.generate_treatment("DUPLICATES", d_pct)
        diagnoses.append({
            "id": "DIAG_DUP",
            "category": "DUPLICATES",
            "title": "Duplicate Record Redundancy",
            "severity": d_sev,
            "impact": d_imp,
            "priority_score": d_p_score,
            "measured_value": f"{d_pct:.2f}%",
            "threshold": "< 2.00%",
            "affected_columns": ["Entire Row Matches"],
            "consensus_status": consensus_map.get("DUPLICATES", {}).get("consensus", "AGREEMENT"),
            "treatment": d_treat
        })

        # 3. Outliers
        o_pct = float(features_v2.get("outlier_percentage", 0.0))
        o_sev = "High" if o_pct > 15.0 else ("Moderate" if o_pct > 8.0 else "Low")
        o_imp = "Moderate" if o_sev != "Low" else "Low"
        o_p_score = cls.calculate_priority_score(o_sev, o_imp, evidence_strength=min(100.0, o_pct * 4.0))
        o_treat = cls.generate_treatment("OUTLIERS", o_pct, outlier_cols)
        diagnoses.append({
            "id": "DIAG_OUTLIER",
            "category": "OUTLIERS",
            "title": "Numerical Extreme Outlier Distortion",
            "severity": o_sev,
            "impact": o_imp,
            "priority_score": o_p_score,
            "measured_value": f"{o_pct:.2f}%",
            "threshold": "< 5.00%",
            "affected_columns": outlier_cols[:5],
            "consensus_status": consensus_map.get("OUTLIERS", {}).get("consensus", "AGREEMENT"),
            "treatment": o_treat
        })

        # 4. Class Imbalance
        imb_pct = float(features_v2.get("class_imbalance", 0.0))
        imb_sev = "High" if imb_pct > 65.0 else ("Moderate" if imb_pct > 40.0 else "Low")
        imb_imp = "High" if imb_sev == "High" else "Low"
        imb_p_score = cls.calculate_priority_score(imb_sev, imb_imp, evidence_strength=min(100.0, imb_pct))
        imb_treat = cls.generate_treatment("CLASS_IMBALANCE", imb_pct)
        diagnoses.append({
            "id": "DIAG_IMBALANCE",
            "category": "CLASS_IMBALANCE",
            "title": "Target Class Disparity & Imbalance",
            "severity": imb_sev,
            "impact": imb_imp,
            "priority_score": imb_p_score,
            "measured_value": f"{imb_pct:.2f}%",
            "threshold": "< 30.00%",
            "affected_columns": ["Target Column"],
            "consensus_status": consensus_map.get("CLASS_IMBALANCE", {}).get("consensus", "AGREEMENT"),
            "treatment": imb_treat
        })

        # 5. High Cardinality
        hc_cnt = int(features_v2.get("high_cardinality_cols", 0))
        hc_sev = "Moderate" if hc_cnt >= 2 else ("Low" if hc_cnt == 1 else "Low")
        hc_imp = "Moderate" if hc_cnt >= 1 else "Low"
        hc_p_score = cls.calculate_priority_score(hc_sev, hc_imp, evidence_strength=float(hc_cnt * 30.0))
        hc_treat = cls.generate_treatment("HIGH_CARDINALITY", float(hc_cnt), high_card_cols)
        diagnoses.append({
            "id": "DIAG_CARDINALITY",
            "category": "HIGH_CARDINALITY",
            "title": "High Cardinality Categorical Features",
            "severity": hc_sev,
            "impact": hc_imp,
            "priority_score": hc_p_score,
            "measured_value": f"{hc_cnt} column(s)",
            "threshold": "0 columns",
            "affected_columns": high_card_cols[:5],
            "consensus_status": consensus_map.get("HIGH_CARDINALITY", {}).get("consensus", "AGREEMENT"),
            "treatment": hc_treat
        })

        # 6. High Correlation
        rf_ratio = float(features_v2.get("redundant_feature_ratio", 0.0)) * 100.0
        rf_sev = "High" if rf_ratio > 25.0 else ("Moderate" if rf_ratio > 10.0 else "Low")
        rf_imp = "Moderate" if rf_sev != "Low" else "Low"
        rf_p_score = cls.calculate_priority_score(rf_sev, rf_imp, evidence_strength=min(100.0, rf_ratio * 3.0))
        rf_treat = cls.generate_treatment("HIGH_CORRELATION", rf_ratio)
        diagnoses.append({
            "id": "DIAG_CORRELATION",
            "category": "HIGH_CORRELATION",
            "title": "Pairwise Multicollinearity Redundancy",
            "severity": rf_sev,
            "impact": rf_imp,
            "priority_score": rf_p_score,
            "measured_value": f"{rf_ratio:.2f}%",
            "threshold": "< 10.00%",
            "affected_columns": ["Correlated Pair Columns"],
            "consensus_status": consensus_map.get("HIGH_CORRELATION", {}).get("consensus", "AGREEMENT"),
            "treatment": rf_treat
        })

        # 7. Low Variance
        zv_cnt = int(features_v2.get("zero_variance_columns", 0))
        zv_sev = "Critical" if zv_cnt >= 2 else ("High" if zv_cnt == 1 else "Low")
        zv_imp = "High" if zv_cnt >= 1 else "Low"
        zv_p_score = cls.calculate_priority_score(zv_sev, zv_imp, evidence_strength=float(zv_cnt * 50.0))
        zv_treat = cls.generate_treatment("LOW_VARIANCE", float(zv_cnt), constant_cols)
        diagnoses.append({
            "id": "DIAG_VARIANCE",
            "category": "LOW_VARIANCE",
            "title": "Zero Variance Constant Features",
            "severity": zv_sev,
            "impact": zv_imp,
            "priority_score": zv_p_score,
            "measured_value": f"{zv_cnt} column(s)",
            "threshold": "0 columns",
            "affected_columns": constant_cols[:5],
            "consensus_status": consensus_map.get("LOW_VARIANCE", {}).get("consensus", "AGREEMENT"),
            "treatment": zv_treat
        })

        # 8. Skewed Features
        skew_val = float(features_v2.get("max_skewness", 0.0))
        skew_sev = "Moderate" if skew_val > 2.5 else ("Low" if skew_val > 1.5 else "Low")
        skew_imp = "Low"
        skew_p_score = cls.calculate_priority_score(skew_sev, skew_imp, evidence_strength=min(100.0, skew_val * 20.0))
        skew_treat = cls.generate_treatment("SKEWED_FEATURES", skew_val)
        diagnoses.append({
            "id": "DIAG_SKEW",
            "category": "SKEWED_FEATURES",
            "title": "Numerical Feature Distribution Skewness",
            "severity": skew_sev,
            "impact": skew_imp,
            "priority_score": skew_p_score,
            "measured_value": f"{skew_val:.2f}",
            "threshold": "< 1.50",
            "affected_columns": ["Highly Skewed Features"],
            "consensus_status": consensus_map.get("SKEWED_FEATURES", {}).get("consensus", "AGREEMENT"),
            "treatment": skew_treat
        })

        # 9. Target Quality Risk
        tm_pct = float(features_v2.get("target_missing_pct", 0.0))
        tm_sev = "Critical" if tm_pct > 5.0 else ("High" if tm_pct > 0.0 else "Low")
        tm_imp = "High" if tm_pct > 0.0 else "Low"
        tm_p_score = cls.calculate_priority_score(tm_sev, tm_imp, evidence_strength=float(tm_pct * 20.0))
        tm_treat = cls.generate_treatment("TARGET_QUALITY_RISK", tm_pct)
        diagnoses.append({
            "id": "DIAG_TARGET",
            "category": "TARGET_QUALITY_RISK",
            "title": "Target Label Missingness Integrity",
            "severity": tm_sev,
            "impact": tm_imp,
            "priority_score": tm_p_score,
            "measured_value": f"{tm_pct:.2f}%",
            "threshold": "0.00%",
            "affected_columns": ["Target Column"],
            "consensus_status": consensus_map.get("TARGET_QUALITY_RISK", {}).get("consensus", "AGREEMENT"),
            "treatment": tm_treat
        })

        # 10. Small Sample Size
        n_samples = int(features_v2.get("sample_count", 1000))
        n_sev = "High" if n_samples < 500 else ("Moderate" if n_samples < 1000 else "Low")
        n_imp = "High" if n_samples < 500 else "Low"
        n_p_score = cls.calculate_priority_score(n_sev, n_imp, evidence_strength=max(0.0, 100.0 - n_samples / 10.0))
        n_treat = cls.generate_treatment("SMALL_SAMPLE_SIZE", float(n_samples))
        diagnoses.append({
            "id": "DIAG_SAMPLE",
            "category": "SMALL_SAMPLE_SIZE",
            "title": "Dataset Volume & Sample Size",
            "severity": n_sev,
            "impact": n_imp,
            "priority_score": n_p_score,
            "measured_value": f"{n_samples} samples",
            "threshold": ">= 1,000 samples",
            "affected_columns": ["Entire Dataset"],
            "consensus_status": consensus_map.get("SMALL_SAMPLE_SIZE", {}).get("consensus", "AGREEMENT"),
            "treatment": n_treat
        })

        # Sort diagnoses by priority score descending
        diagnoses = sorted(diagnoses, key=lambda x: x["priority_score"], reverse=True)

        # Build Action Plan
        action_plan = []
        for idx, diag in enumerate(diagnoses):
            if diag["severity"] in ["Critical", "High"] or diag["priority_score"] >= 50.0:
                tier = "Priority 1 (Critical Action)" if diag["priority_score"] >= 75.0 else (
                    "Priority 2 (High Action)" if diag["priority_score"] >= 55.0 else "Priority 3 (Moderate Action)"
                )
                action_plan.append({
                    "step": len(action_plan) + 1,
                    "priority_tier": tier,
                    "diagnosis_id": diag["id"],
                    "title": diag["title"],
                    "severity": diag["severity"],
                    "priority_score": diag["priority_score"],
                    "measured_value": diag["measured_value"],
                    "recommendation": diag["treatment"]["recommendation"],
                    "affected_columns": diag["affected_columns"],
                    "consensus": diag["consensus_status"]
                })

        # Calculate Overall Health Score (100 - avg priority score of top risks)
        top_scores = [d["priority_score"] for d in diagnoses[:5]]
        avg_top_score = np.mean(top_scores) if top_scores else 0.0
        health_score = round(max(0.0, 100.0 - avg_top_score), 2)

        if health_score >= 80.0:
            overall_status = "HEALTHY"
        elif health_score >= 55.0:
            overall_status = "NEEDS_ATTENTION"
        else:
            overall_status = "CRITICAL_ACTION_REQUIRED"

        return {
            "overall_status": overall_status,
            "health_score": health_score,
            "diagnoses_count": len(diagnoses),
            "critical_issues_count": sum(1 for d in diagnoses if d["severity"] in ["Critical", "High"]),
            "diagnoses": diagnoses,
            "action_plan": action_plan
        }
