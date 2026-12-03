class RecommendationService:
    """Generates preprocessing pipelines and model algorithm recommendations."""

    @staticmethod
    def generate_preprocessing_pipeline(features):
        missing = features["missing_percentage"]
        dup = features["duplicate_percentage"]
        outliers = features["outlier_percentage"]

        pipeline_steps = ["Load Raw CSV File"]
        if missing > 0:
            pipeline_steps.append("Impute Missing Values (Median / Mode)")
        if dup > 0:
            pipeline_steps.append("Drop Duplicate Records")
        if outliers > 0:
            pipeline_steps.append("Filter Outliers (IQR Capping)")
        if features["num_categorical_cols"] > 0:
            pipeline_steps.append("Categorical Encoding (Target Encoding / One-Hot)")
        pipeline_steps.append("Standard Scaling (Z-score Scaling)")
        pipeline_steps.append("Train Champion Model (XGBoost)")

        return pipeline_steps

    @staticmethod
    def generate_algorithm_recommendations(features):
        recommended_algorithms = []
        if features["num_categorical_cols"] > 0:
            recommended_algorithms.append({
                "algo": "CatBoost / LightGBM",
                "reason": "Optimal algorithm for mixed tabular features and categorical data."
            })
            recommended_algorithms.append({
                "algo": "Random Forest",
                "reason": "Robust ensemble algorithm that handles mixed data types and non-linear boundaries."
            })
        else:
            recommended_algorithms.append({
                "algo": "Random Forest",
                "reason": "Highly reliable regressor/classifier for tabular data with strong average variance."
            })
            recommended_algorithms.append({
                "algo": "XGBoost",
                "reason": "Extremely fast gradient boosting algorithm. Handles missing values natively."
            })
            
        if features["sample_count"] < 1000:
            recommended_algorithms.append({
                "algo": "Regularized Ridge/Lasso Linear Model",
                "reason": "Prevents overfitting on small datasets with higher dimensionality risk."
            })
        else:
            recommended_algorithms.append({
                "algo": "Support Vector Machines (SVM)",
                "reason": "Performs well on high-dimensional datasets with moderate sample counts."
            })

        return recommended_algorithms
