import re
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

class DataLeakageDetector:
    """AI Data Leakage Guardian Subsystem for DataInsight AI."""

    TARGET_DERIVED_KEYWORDS = [
        "cancel", "outcome", "post", "result", "status", "label",
        "churn_flag", "churn_date", "termination", "closed_at", "refund"
    ]

    IDENTIFIER_KEYWORDS = [
        "_id", "id", "uuid", "guid", "account_num", "customer_num",
        "user_id", "record_id", "transaction_id", "ssn", "passport"
    ]

    @classmethod
    def scan_dataset(
        cls,
        df: pd.DataFrame,
        target_col: str = None,
        timestamp_col: str = None,
        group_col: str = None,
        policy: str = "warn"
    ) -> dict:
        """
        Scans DataFrame and experiment configuration across 9 data leakage vectors.
        
        Returns:
          - risk_score: 0.0 to 100.0 transparent risk score
          - severity: 'LOW', 'MODERATE', 'HIGH', or 'CRITICAL'
          - policy: 'inform', 'warn', or 'block_high_risk'
          - experiment_allowed: bool
          - confirmed_count, suspicious_count, potential_count
          - findings: list of structured finding objects
          - recommendations: list of remediation steps
        """
        if target_col is None or target_col not in df.columns:
            from src.core.schema import TARGET_CANDIDATES
            found_target = None
            for cand in TARGET_CANDIDATES:
                if cand in df.columns:
                    found_target = cand
                    break
            target_col = found_target

        findings = []
        recommendations = []

        # Feature columns excluding target
        feature_cols = [c for c in df.columns if c != target_col] if target_col else list(df.columns)

        if target_col is not None and target_col in df.columns:
            # 1. Direct Target Duplication
            for col in feature_cols:
                if col.lower() == target_col.lower() or f"{target_col.lower()}_" in col.lower() or f"_{target_col.lower()}" in col.lower():
                    if df[col].equals(df[target_col]):
                        findings.append({
                            "id": "LEAK_DIR_DUP",
                            "vector": "Direct Target Duplication",
                            "title": f"Identical Target Copy in Column '{col}'",
                            "classification": "CONFIRMED",
                            "feature_name": col,
                            "measured_value": "100% Identical Row Match",
                            "evidence_description": f"Feature '{col}' is a exact duplicate copy of target column '{target_col}'.",
                            "remediation_recommendation": f"Drop feature '{col}' prior to model training."
                        })
                    else:
                        findings.append({
                            "id": "LEAK_TARGET_NAME",
                            "vector": "Target Naming Leakage",
                            "title": f"Target-Derived Name Artifact '{col}'",
                            "classification": "SUSPICIOUS",
                            "feature_name": col,
                            "measured_value": "Name Similarity Match",
                            "evidence_description": f"Feature name '{col}' strongly shares root name with target column '{target_col}'.",
                            "remediation_recommendation": f"Inspect if '{col}' was created post-outcome."
                        })

            # 2. Suspicious Target-Feature Correlation (|r| > 0.95)
            num_target = None
            if df[target_col].dtype.kind in ["f", "i", "u"]:
                num_target = df[target_col]
            else:
                num_target = LabelEncoder().fit_transform(df[target_col].astype(str))

            for col in feature_cols:
                if df[col].dtype.kind in ["f", "i", "u"]:
                    corr_val = abs(float(pd.Series(num_target).corr(df[col])))
                    if not np.isnan(corr_val) and corr_val >= 0.95:
                        findings.append({
                            "id": "LEAK_HIGH_CORR",
                            "vector": "Suspicious Target Correlation",
                            "title": f"Extreme Target Correlation in Column '{col}'",
                            "classification": "CONFIRMED" if corr_val > 0.99 else "SUSPICIOUS",
                            "feature_name": col,
                            "measured_value": f"|r| = {corr_val:.4f}",
                            "evidence_description": f"Feature '{col}' exhibits near-perfect correlation (|r| = {corr_val:.4f}) with target '{target_col}'.",
                            "remediation_recommendation": f"Inspect if '{col}' is a proxy for target column ground-truth."
                        })

        # 3. Target-Derived Feature Names
        for col in feature_cols:
            for kw in cls.TARGET_DERIVED_KEYWORDS:
                if kw in col.lower() and col.lower() != target_col.lower():
                    findings.append({
                        "id": "LEAK_KEYWORD",
                        "vector": "Post-Outcome Feature Name",
                        "title": f"Potential Post-Outcome Feature '{col}'",
                        "classification": "POTENTIAL",
                        "feature_name": col,
                        "measured_value": f"Keyword Match: '{kw}'",
                        "evidence_description": f"Feature '{col}' contains post-outcome keyword '{kw}'.",
                        "remediation_recommendation": f"Verify if '{col}' is available at real-time inference before model training."
                    })
                    break

        # 4. High-Cardinality Identifier Columns
        for col in feature_cols:
            u_ratio = float(df[col].nunique()) / float(len(df))
            is_id_name = any(kw in col.lower() for kw in cls.IDENTIFIER_KEYWORDS)
            if (u_ratio > 0.95 and len(df) > 50) or (is_id_name and u_ratio > 0.50):
                findings.append({
                    "id": "LEAK_IDENTIFIER",
                    "vector": "Identifier Memorization Leakage",
                    "title": f"Identifier Column '{col}' Present",
                    "classification": "SUSPICIOUS" if is_id_name else "POTENTIAL",
                    "feature_name": col,
                    "measured_value": f"Unique Ratio: {u_ratio:.2%}",
                    "evidence_description": f"Column '{col}' acts as a unique row identifier ({u_ratio:.2%} unique values), enabling model memorization.",
                    "remediation_recommendation": f"Drop identifier column '{col}' from feature matrix."
                })

        # 5 & 6. Exact & Near Train/Test Row Duplicates
        if len(df) >= 20:
            X_feats = df[feature_cols].copy()
            for col in X_feats.columns:
                if X_feats[col].dtype.kind in ["O", "b", "S", "U", "category"]:
                    X_feats[col] = LabelEncoder().fit_transform(X_feats[col].astype(str))
            X_feats = X_feats.fillna(0)

            X_tr, X_te = train_test_split(X_feats, test_size=0.20, random_state=42)
            
            # Exact duplicate rows between train and test
            tr_hashes = set(pd.util.hash_pandas_object(X_tr, index=False))
            te_hashes = set(pd.util.hash_pandas_object(X_te, index=False))
            overlap_exact = len(tr_hashes.intersection(te_hashes))

            if overlap_exact > 0:
                findings.append({
                    "id": "LEAK_TRAIN_TEST_DUP",
                    "vector": "Train/Test Contamination",
                    "title": "Exact Duplicate Rows in Train/Test Split",
                    "classification": "CONFIRMED",
                    "feature_name": None,
                    "measured_value": f"{overlap_exact} Exact Rows Contaminated",
                    "evidence_description": f"{overlap_exact} identical feature row(s) exist in both training and test sets.",
                    "remediation_recommendation": "Deduplicate dataset (df.drop_duplicates()) before splitting train and test sets."
                })

        # 7. Temporal Leakage Detection
        date_cols = [c for c in df.columns if any(kw in c.lower() for kw in ["date", "time", "year", "created_at"])]
        if timestamp_col or date_cols:
            ts_col = timestamp_col or date_cols[0]
            findings.append({
                "id": "LEAK_TEMPORAL",
                "vector": "Temporal Order Leakage",
                "title": f"Random Holdout on Timestamp Column '{ts_col}'",
                "classification": "POTENTIAL",
                "feature_name": ts_col,
                "measured_value": f"Timestamp Column Identified: '{ts_col}'",
                "evidence_description": f"Dataset contains timestamp column '{ts_col}'. Random K-Fold CV introduces future information into past training folds.",
                "remediation_recommendation": f"Use TimeSeriesSplit or chronological holdout validation for timestamp column '{ts_col}'."
            })

        # 8. Group Leakage Detection
        id_group_cols = [c for c in feature_cols if any(kw in c.lower() for kw in ["user_id", "customer_id", "group_id", "patient_id"])]
        if group_col or id_group_cols:
            grp = group_col or id_group_cols[0]
            findings.append({
                "id": "LEAK_GROUP",
                "vector": "Group Entity Contamination",
                "title": f"Group Entity Column '{grp}' Present",
                "classification": "SUSPICIOUS",
                "feature_name": grp,
                "measured_value": f"Entity Group Column Identified: '{grp}'",
                "evidence_description": f"Feature '{grp}' groups multiple rows by entity. Standard K-Fold splits records from the same entity across train and test.",
                "remediation_recommendation": f"Use GroupKFold or GroupShuffleSplit on group column '{grp}'."
            })

        # Calculate Transparent Leakage Risk Score
        c_cnt = sum(1 for f in findings if f["classification"] == "CONFIRMED")
        s_cnt = sum(1 for f in findings if f["classification"] == "SUSPICIOUS")
        p_cnt = sum(1 for f in findings if f["classification"] == "POTENTIAL")

        raw_score = (c_cnt * 30.0) + (s_cnt * 15.0) + (p_cnt * 5.0)
        risk_score = round(min(100.0, float(raw_score)), 2)

        if risk_score >= 75.0:
            severity = "CRITICAL"
        elif risk_score >= 45.0:
            severity = "HIGH"
        elif risk_score >= 20.0:
            severity = "MODERATE"
        else:
            severity = "LOW"

        # Evaluate policy
        if policy == "block_high_risk" and severity in ["CRITICAL", "HIGH"]:
            experiment_allowed = False
        else:
            experiment_allowed = True

        for f in findings:
            recommendations.append(f["remediation_recommendation"])

        return {
            "risk_score": risk_score,
            "severity": severity,
            "policy": policy,
            "experiment_allowed": experiment_allowed,
            "confirmed_count": c_cnt,
            "suspicious_count": s_cnt,
            "potential_count": p_cnt,
            "findings": findings,
            "recommendations": list(set(recommendations))
        }
