"""
Phase 25: Algorithm Capability Registry - Curated Offline Seed Records.
Provides deterministic, versioned, evidence-backed capability records for standard algorithms across
linear, tree-based, ensemble, kernel, distance, probabilistic, clustering, anomaly, dimensionality reduction,
neural, and time series families.
"""

from typing import List
from src.ml.algorithm_registry.registry_schema import (
    AlgorithmCapabilityRecord,
    AlgorithmFamily,
    MLParadigm,
    CapabilityState,
    RegistryStatus,
)
from src.ml.algorithm_registry.capability_schema import (
    TaskCapability,
    DataModality,
    FeatureType,
    MissingValueBehavior,
    ScalingRequirement,
    NormalizationRequirement,
    ModalityCapabilities,
    FeatureTypeCapabilities,
    PreprocessingCharacteristics,
    OutputCharacteristics,
    MultiTargetCapabilities,
    ImbalanceCapabilities,
    InterpretabilityCharacteristics,
    ExplainabilityMethodsCompatibility,
    ComputationalCharacteristics,
    DeploymentCharacteristics,
    RobustnessCharacteristics,
)
from src.ml.algorithm_registry.requirement_schema import (
    RequirementCategory,
    AlgorithmRequirement,
    InputRequirements,
    TargetRequirements,
    SampleDimensionalityRequirements,
)
from src.ml.algorithm_registry.constraint_schema import (
    ConstraintSeverity,
    ConstraintCategory,
    AlgorithmConstraint,
    AlgorithmContraindication,
)
from src.ml.algorithm_registry.limitation_schema import AlgorithmLimitation
from src.ml.algorithm_registry.implementation_schema import AlgorithmImplementationRecord
from src.ml.algorithm_registry.evidence_schema import (
    EvidenceStrength,
    SourceType,
    AlgorithmEvidence,
)
from src.ml.algorithm_registry.provenance_schema import (
    AlgorithmProvenance,
    AlgorithmConflict,
)


def get_curated_seed_algorithms() -> List[AlgorithmCapabilityRecord]:
    """Returns the deterministic set of 27 curated seed algorithm records for Phase 25."""
    return [
        # =====================================================================
        # 1. LINEAR MODELS
        # =====================================================================
        # 1.1 Logistic Regression
        AlgorithmCapabilityRecord(
            algorithm_id="ALG-SKLEARN-LOGISTIC-REGRESSION",
            canonical_name="Logistic Regression",
            display_name="Logistic Regression (Linear Classifier)",
            aliases=["LogReg", "LogisticRegression", "Logit"],
            families=[AlgorithmFamily.LINEAR_MODELS, AlgorithmFamily.PROBABILISTIC],
            subfamily="Generalized Linear Model",
            paradigms=[MLParadigm.SUPERVISED],
            supported_tasks=[
                TaskCapability.BINARY_CLASSIFICATION,
                TaskCapability.MULTICLASS_CLASSIFICATION,
            ],
            modality_capabilities=ModalityCapabilities(
                native_modalities=[DataModality.TABULAR, DataModality.VECTOR],
                derived_modalities=[DataModality.TEXT],
                unsupported_modalities=[DataModality.IMAGE, DataModality.AUDIO, DataModality.VIDEO],
                notes="Requires numeric vectors; textual inputs require bag-of-words or embedding vectorization."
            ),
            feature_capabilities=FeatureTypeCapabilities(
                numerical_support=CapabilityState.SUPPORTED,
                categorical_support=CapabilityState.CONDITIONAL,
                categorical_requires_encoding=True,
                sparse_feature_support=CapabilityState.SUPPORTED,
                high_dimensional_support=CapabilityState.SUPPORTED,
            ),
            preprocessing=PreprocessingCharacteristics(
                missing_value_behavior=MissingValueBehavior.REQUIRES_IMPUTATION,
                scaling_requirement=ScalingRequirement.RECOMMENDED,
                normalization_requirement=NormalizationRequirement.RECOMMENDED,
                scaling_notes="Regularization penalty is sensitive to feature scaling."
            ),
            output_characteristics=OutputCharacteristics(
                probability_support=CapabilityState.SUPPORTED,
                decision_function_support=CapabilityState.SUPPORTED,
                calibrated_probability_native=False,
                calibration_required_for_reliable_probability=True,
                calibration_notes="Outputs sigmoid/softmax scores which may require calibration under covariate shift."
            ),
            multi_target_capabilities=MultiTargetCapabilities(
                binary_classification=CapabilityState.SUPPORTED,
                multiclass_classification=CapabilityState.SUPPORTED,
                multiclass_strategy="OVR_OR_MULTINOMIAL"
            ),
            imbalance_capabilities=ImbalanceCapabilities(
                class_weight_support=CapabilityState.SUPPORTED,
                sample_weight_support=CapabilityState.SUPPORTED
            ),
            interpretability=InterpretabilityCharacteristics(
                inherently_interpretable=True,
                coefficient_based_explanation=True,
                feature_importance_type="COEFFICIENTS"
            ),
            explainability_compatibility=ExplainabilityMethodsCompatibility(
                shap_compatibility=CapabilityState.SUPPORTED,
                lime_compatibility=CapabilityState.SUPPORTED,
                linear_explainer=CapabilityState.SUPPORTED,
                tree_explainer=CapabilityState.NOT_SUPPORTED
            ),
            computational=ComputationalCharacteristics(
                training_time_complexity="O(n_samples * n_features)",
                inference_time_complexity="O(n_features)",
                memory_scaling="LINEAR",
                parallelizable=CapabilityState.SUPPORTED,
                cpu_support=CapabilityState.SUPPORTED,
                gpu_support=CapabilityState.UNKNOWN
            ),
            requirements=[
                AlgorithmRequirement(
                    requirement_id="REQ-LR-NUMERICAL",
                    category=RequirementCategory.DATA_TYPE,
                    name="Numerical Features Required",
                    description="Input design matrix X must be finite numerical scalars."
                )
            ],
            constraints=[
                AlgorithmConstraint(
                    constraint_id="CON-LR-LINEAR-BOUNDARY",
                    category=ConstraintCategory.ASSUMPTION,
                    description="Assumes linear log-odds decision boundary.",
                    severity=ConstraintSeverity.IMPORTANT
                )
            ],
            contraindications=[
                AlgorithmContraindication(
                    contraindication_id="CTRA-LR-UNLABELED",
                    condition="UNSUPERVISED_DATA",
                    rationale="Logistic regression strictly requires target labels y."
                )
            ],
            limitations=[
                AlgorithmLimitation(
                    limitation_id="LIM-LR-NONLINEAR",
                    category=ConstraintCategory.ASSUMPTION,
                    description="Cannot capture non-linear feature interactions without explicit feature engineering or polynomial features.",
                    severity=ConstraintSeverity.IMPORTANT
                )
            ],
            implementations=[
                AlgorithmImplementationRecord(
                    implementation_id="IMPL-SKL-LOGISTIC-REGRESSION",
                    algorithm_id="ALG-SKLEARN-LOGISTIC-REGRESSION",
                    provider="scikit-learn",
                    library="sklearn.linear_model",
                    library_version="1.4+",
                    implementation_name="LogisticRegression",
                    documentation_url="https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html",
                    hardware_acceleration=["CPU"]
                )
            ],
            evidence=[
                AlgorithmEvidence(
                    evidence_id="EVI-LR-SKL-DOCS",
                    algorithm_id="ALG-SKLEARN-LOGISTIC-REGRESSION",
                    implementation_id="IMPL-SKL-LOGISTIC-REGRESSION",
                    claim_type="CAPABILITY",
                    claim_key="multiclass_support",
                    observed_value="Supports OvR and Multinomial (cross-entropy) multiclass classification.",
                    normalized_value="SUPPORTED",
                    source_type=SourceType.OFFICIAL_LIBRARY_DOCUMENTATION,
                    source_url="https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression",
                    source_title="Scikit-Learn Linear Models Documentation",
                    evidence_strength=EvidenceStrength.DIRECT
                )
            ],
            provenance=[
                AlgorithmProvenance(
                    provenance_id="PROV-LR-ORIGIN",
                    source="Scikit-Learn Documentation",
                    provider="scikit-learn",
                    implementation="sklearn.linear_model.LogisticRegression",
                    library="scikit-learn",
                    license="BSD-3-Clause",
                    documentation_url="https://scikit-learn.org"
                )
            ],
            registry_status=RegistryStatus.ACTIVE,
            record_version="1.0.0",
            registry_version="1.0.0"
        ),

        # 1.2 Linear Regression
        AlgorithmCapabilityRecord(
            algorithm_id="ALG-SKLEARN-LINEAR-REGRESSION",
            canonical_name="Linear Regression",
            display_name="Ordinary Least Squares (OLS) Linear Regression",
            aliases=["OLS", "LinearRegression", "LeastSquares"],
            families=[AlgorithmFamily.LINEAR_MODELS],
            subfamily="Ordinary Least Squares",
            paradigms=[MLParadigm.SUPERVISED],
            supported_tasks=[
                TaskCapability.REGRESSION,
                TaskCapability.MULTIOUTPUT_REGRESSION,
            ],
            modality_capabilities=ModalityCapabilities(
                native_modalities=[DataModality.TABULAR, DataModality.VECTOR],
                derived_modalities=[DataModality.TEXT],
                unsupported_modalities=[DataModality.IMAGE, DataModality.AUDIO, DataModality.VIDEO],
                notes="Requires numeric continuous/discrete features for linear regression modeling."
            ),
            feature_capabilities=FeatureTypeCapabilities(
                numerical_support=CapabilityState.SUPPORTED,
                categorical_support=CapabilityState.CONDITIONAL,
                categorical_requires_encoding=True,
                sparse_feature_support=CapabilityState.SUPPORTED,
                high_dimensional_support=CapabilityState.CONDITIONAL,
            ),
            preprocessing=PreprocessingCharacteristics(
                missing_value_behavior=MissingValueBehavior.REQUIRES_IMPUTATION,
                scaling_requirement=ScalingRequirement.RECOMMENDED,
                normalization_requirement=NormalizationRequirement.RECOMMENDED,
                scaling_notes="Feature scaling helps numerical stability and coefficient interpretability."
            ),
            output_characteristics=OutputCharacteristics(
                probability_support=CapabilityState.NOT_SUPPORTED,
                decision_function_support=CapabilityState.NOT_SUPPORTED,
                calibrated_probability_native=False
            ),
            multi_target_capabilities=MultiTargetCapabilities(
                regression=CapabilityState.SUPPORTED,
                multioutput_regression=CapabilityState.SUPPORTED
            ),
            imbalance_capabilities=ImbalanceCapabilities(
                sample_weight_support=CapabilityState.SUPPORTED
            ),
            interpretability=InterpretabilityCharacteristics(
                inherently_interpretable=True,
                coefficient_based_explanation=True,
                feature_importance_type="COEFFICIENTS"
            ),
            explainability_compatibility=ExplainabilityMethodsCompatibility(
                shap_compatibility=CapabilityState.SUPPORTED,
                lime_compatibility=CapabilityState.SUPPORTED,
                linear_explainer=CapabilityState.SUPPORTED,
                tree_explainer=CapabilityState.NOT_SUPPORTED
            ),
            computational=ComputationalCharacteristics(
                training_time_complexity="O(n_samples * n_features^2 + n_features^3)",
                inference_time_complexity="O(n_features)",
                memory_scaling="LINEAR",
                parallelizable=CapabilityState.SUPPORTED,
                cpu_support=CapabilityState.SUPPORTED,
                gpu_support=CapabilityState.UNKNOWN
            ),
            requirements=[
                AlgorithmRequirement(
                    requirement_id="REQ-LINREG-NUMERICAL",
                    category=RequirementCategory.DATA_TYPE,
                    name="Continuous Numerical Features",
                    description="Features and target y must be finite real numbers."
                )
            ],
            constraints=[
                AlgorithmConstraint(
                    constraint_id="CON-LINREG-COLLINEARITY",
                    category=ConstraintCategory.ASSUMPTION,
                    description="Prone to ill-conditioning when multicollinearity is present.",
                    severity=ConstraintSeverity.IMPORTANT
                )
            ],
            contraindications=[
                AlgorithmContraindication(
                    contraindication_id="CTRA-LINREG-CATEGORICAL-TARGET",
                    condition="CATEGORICAL_TARGET",
                    rationale="Linear Regression requires continuous numerical targets."
                )
            ],
            limitations=[
                AlgorithmLimitation(
                    limitation_id="LIM-LINREG-OUTLIERS",
                    category=ConstraintCategory.ASSUMPTION,
                    description="Highly sensitive to outlier targets under squared error loss.",
                    severity=ConstraintSeverity.IMPORTANT
                )
            ],
            implementations=[
                AlgorithmImplementationRecord(
                    implementation_id="IMPL-SKL-LINEAR-REGRESSION",
                    algorithm_id="ALG-SKLEARN-LINEAR-REGRESSION",
                    provider="scikit-learn",
                    library="sklearn.linear_model",
                    library_version="1.4+",
                    implementation_name="LinearRegression",
                    documentation_url="https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html"
                )
            ],
            evidence=[
                AlgorithmEvidence(
                    evidence_id="EVI-LINREG-SKL-DOCS",
                    algorithm_id="ALG-SKLEARN-LINEAR-REGRESSION",
                    implementation_id="IMPL-SKL-LINEAR-REGRESSION",
                    claim_type="CAPABILITY",
                    claim_key="multioutput_regression",
                    observed_value="Supports multi-target regression (2D target array Y).",
                    normalized_value="SUPPORTED",
                    source_type=SourceType.OFFICIAL_LIBRARY_DOCUMENTATION,
                    source_url="https://scikit-learn.org/stable/modules/linear_model.html#ordinary-least-squares",
                    source_title="Scikit-Learn OLS Documentation",
                    evidence_strength=EvidenceStrength.DIRECT
                )
            ],
            provenance=[
                AlgorithmProvenance(
                    provenance_id="PROV-LINREG-ORIGIN",
                    source="Scikit-Learn Documentation",
                    provider="scikit-learn",
                    implementation="sklearn.linear_model.LinearRegression",
                    library="scikit-learn",
                    license="BSD-3-Clause",
                    documentation_url="https://scikit-learn.org"
                )
            ],
            registry_status=RegistryStatus.ACTIVE,
            record_version="1.0.0",
            registry_version="1.0.0"
        ),

        # 1.3 Ridge Regression
        AlgorithmCapabilityRecord(
            algorithm_id="ALG-SKLEARN-RIDGE",
            canonical_name="Ridge Regression",
            display_name="Ridge Regression (L2 Regularized)",
            aliases=["Ridge", "TikhonovRegularization"],
            families=[AlgorithmFamily.LINEAR_MODELS],
            subfamily="L2 Regularized Linear Model",
            paradigms=[MLParadigm.SUPERVISED],
            supported_tasks=[
                TaskCapability.REGRESSION,
                TaskCapability.MULTIOUTPUT_REGRESSION,
            ],
            modality_capabilities=ModalityCapabilities(
                native_modalities=[DataModality.TABULAR, DataModality.VECTOR],
                derived_modalities=[DataModality.TEXT],
                unsupported_modalities=[DataModality.IMAGE, DataModality.AUDIO, DataModality.VIDEO]
            ),
            feature_capabilities=FeatureTypeCapabilities(
                numerical_support=CapabilityState.SUPPORTED,
                categorical_support=CapabilityState.CONDITIONAL,
                categorical_requires_encoding=True,
                sparse_feature_support=CapabilityState.SUPPORTED,
                high_dimensional_support=CapabilityState.SUPPORTED
            ),
            preprocessing=PreprocessingCharacteristics(
                missing_value_behavior=MissingValueBehavior.REQUIRES_IMPUTATION,
                scaling_requirement=ScalingRequirement.REQUIRED,
                normalization_requirement=NormalizationRequirement.RECOMMENDED,
                scaling_notes="L2 penalty assumes all features are on the same scale."
            ),
            output_characteristics=OutputCharacteristics(
                probability_support=CapabilityState.NOT_SUPPORTED,
                decision_function_support=CapabilityState.NOT_SUPPORTED,
                calibrated_probability_native=False
            ),
            multi_target_capabilities=MultiTargetCapabilities(
                regression=CapabilityState.SUPPORTED,
                multioutput_regression=CapabilityState.SUPPORTED
            ),
            interpretability=InterpretabilityCharacteristics(
                inherently_interpretable=True,
                coefficient_based_explanation=True,
                feature_importance_type="COEFFICIENTS"
            ),
            explainability_compatibility=ExplainabilityMethodsCompatibility(
                shap_compatibility=CapabilityState.SUPPORTED,
                lime_compatibility=CapabilityState.SUPPORTED,
                linear_explainer=CapabilityState.SUPPORTED
            ),
            computational=ComputationalCharacteristics(
                training_time_complexity="O(n_samples * n_features^2)",
                inference_time_complexity="O(n_features)",
                memory_scaling="LINEAR",
                parallelizable=CapabilityState.SUPPORTED,
                cpu_support=CapabilityState.SUPPORTED,
                gpu_support=CapabilityState.UNKNOWN
            ),
            requirements=[
                AlgorithmRequirement(
                    requirement_id="REQ-RIDGE-NUMERICAL",
                    category=RequirementCategory.DATA_TYPE,
                    name="Continuous Features",
                    description="Requires scaled numerical features."
                )
            ],
            constraints=[
                AlgorithmConstraint(
                    constraint_id="CON-RIDGE-SCALE",
                    category=ConstraintCategory.DATA_REQUIREMENT,
                    description="Features must be standardized or scaled prior to training.",
                    severity=ConstraintSeverity.IMPORTANT
                )
            ],
            contraindications=[
                AlgorithmContraindication(
                    contraindication_id="CTRA-RIDGE-UNSCALED",
                    condition="UNSCALED_MULTIVARIATE_DATA",
                    rationale="Unscaled features with large variances dominate the L2 regularizer."
                )
            ],
            limitations=[
                AlgorithmLimitation(
                    limitation_id="LIM-RIDGE-SPARSITY",
                    category=ConstraintCategory.ASSUMPTION,
                    description="L2 regularization shrinks coefficients toward zero but does not produce sparse zero weights.",
                    severity=ConstraintSeverity.INFORMATIONAL
                )
            ],
            implementations=[
                AlgorithmImplementationRecord(
                    implementation_id="IMPL-SKL-RIDGE",
                    algorithm_id="ALG-SKLEARN-RIDGE",
                    provider="scikit-learn",
                    library="sklearn.linear_model",
                    library_version="1.4+",
                    implementation_name="Ridge",
                    documentation_url="https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html"
                )
            ],
            evidence=[
                AlgorithmEvidence(
                    evidence_id="EVI-RIDGE-SKL-DOCS",
                    algorithm_id="ALG-SKLEARN-RIDGE",
                    implementation_id="IMPL-SKL-RIDGE",
                    claim_type="CAPABILITY",
                    claim_key="l2_regularization",
                    observed_value="Solves a regression model where the loss function is the linear least squares function and regularization is given by the l2-norm.",
                    normalized_value="SUPPORTED",
                    source_type=SourceType.OFFICIAL_LIBRARY_DOCUMENTATION,
                    source_url="https://scikit-learn.org/stable/modules/linear_model.html#ridge-regression",
                    source_title="Scikit-Learn Ridge Documentation",
                    evidence_strength=EvidenceStrength.DIRECT
                )
            ],
            provenance=[
                AlgorithmProvenance(
                    provenance_id="PROV-RIDGE-ORIGIN",
                    source="Scikit-Learn Documentation",
                    provider="scikit-learn",
                    implementation="sklearn.linear_model.Ridge",
                    library="scikit-learn",
                    license="BSD-3-Clause",
                    documentation_url="https://scikit-learn.org"
                )
            ],
            registry_status=RegistryStatus.ACTIVE,
            record_version="1.0.0",
            registry_version="1.0.0"
        ),

        # 1.4 Lasso Regression
        AlgorithmCapabilityRecord(
            algorithm_id="ALG-SKLEARN-LASSO",
            canonical_name="Lasso Regression",
            display_name="Lasso Regression (L1 Regularized)",
            aliases=["Lasso", "L1LinearRegression"],
            families=[AlgorithmFamily.LINEAR_MODELS],
            subfamily="L1 Regularized Linear Model",
            paradigms=[MLParadigm.SUPERVISED],
            supported_tasks=[
                TaskCapability.REGRESSION,
                TaskCapability.DIMENSIONALITY_REDUCTION
            ],
            modality_capabilities=ModalityCapabilities(
                native_modalities=[DataModality.TABULAR, DataModality.VECTOR],
                derived_modalities=[DataModality.TEXT],
                unsupported_modalities=[DataModality.IMAGE, DataModality.AUDIO, DataModality.VIDEO]
            ),
            feature_capabilities=FeatureTypeCapabilities(
                numerical_support=CapabilityState.SUPPORTED,
                categorical_support=CapabilityState.CONDITIONAL,
                categorical_requires_encoding=True,
                sparse_feature_support=CapabilityState.SUPPORTED,
                high_dimensional_support=CapabilityState.SUPPORTED
            ),
            preprocessing=PreprocessingCharacteristics(
                missing_value_behavior=MissingValueBehavior.REQUIRES_IMPUTATION,
                scaling_requirement=ScalingRequirement.REQUIRED,
                normalization_requirement=NormalizationRequirement.RECOMMENDED,
                scaling_notes="L1 regularizer penalizes absolute values of coefficients; scaling is required."
            ),
            output_characteristics=OutputCharacteristics(
                probability_support=CapabilityState.NOT_SUPPORTED,
                decision_function_support=CapabilityState.NOT_SUPPORTED,
                calibrated_probability_native=False
            ),
            multi_target_capabilities=MultiTargetCapabilities(
                regression=CapabilityState.SUPPORTED
            ),
            interpretability=InterpretabilityCharacteristics(
                inherently_interpretable=True,
                coefficient_based_explanation=True,
                feature_importance_type="SPARSE_COEFFICIENTS"
            ),
            explainability_compatibility=ExplainabilityMethodsCompatibility(
                shap_compatibility=CapabilityState.SUPPORTED,
                lime_compatibility=CapabilityState.SUPPORTED,
                linear_explainer=CapabilityState.SUPPORTED
            ),
            computational=ComputationalCharacteristics(
                training_time_complexity="O(n_samples * n_features)",
                inference_time_complexity="O(n_features)",
                memory_scaling="LINEAR",
                parallelizable=CapabilityState.CONDITIONAL,
                cpu_support=CapabilityState.SUPPORTED,
                gpu_support=CapabilityState.UNKNOWN
            ),
            requirements=[
                AlgorithmRequirement(
                    requirement_id="REQ-LASSO-NUMERICAL",
                    category=RequirementCategory.DATA_TYPE,
                    name="Continuous Numerical Features",
                    description="Scaled continuous numeric features."
                )
            ],
            constraints=[
                AlgorithmConstraint(
                    constraint_id="CON-LASSO-CORRELATED-FEATURES",
                    category=ConstraintCategory.ASSUMPTION,
                    description="Arbitrarily selects one feature among highly collinear predictors.",
                    severity=ConstraintSeverity.IMPORTANT
                )
            ],
            contraindications=[
                AlgorithmContraindication(
                    contraindication_id="CTRA-LASSO-CATEGORICAL",
                    condition="RAW_CATEGORICAL",
                    rationale="Lasso cannot consume unencoded string categoricals."
                )
            ],
            limitations=[
                AlgorithmLimitation(
                    limitation_id="LIM-LASSO-COLLINEAR",
                    category=ConstraintCategory.ASSUMPTION,
                    description="When p > n, Lasso selects at most n variables.",
                    severity=ConstraintSeverity.IMPORTANT
                )
            ],
            implementations=[
                AlgorithmImplementationRecord(
                    implementation_id="IMPL-SKL-LASSO",
                    algorithm_id="ALG-SKLEARN-LASSO",
                    provider="scikit-learn",
                    library="sklearn.linear_model",
                    library_version="1.4+",
                    implementation_name="Lasso",
                    documentation_url="https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html"
                )
            ],
            evidence=[
                AlgorithmEvidence(
                    evidence_id="EVI-LASSO-SKL-DOCS",
                    algorithm_id="ALG-SKLEARN-LASSO",
                    implementation_id="IMPL-SKL-LASSO",
                    claim_type="CAPABILITY",
                    claim_key="sparse_coefficients",
                    observed_value="Linear Model trained with L1 prior as regularizer (also known as the Lasso). Produces sparse coefficient vectors.",
                    normalized_value="SUPPORTED",
                    source_type=SourceType.OFFICIAL_LIBRARY_DOCUMENTATION,
                    source_url="https://scikit-learn.org/stable/modules/linear_model.html#lasso",
                    source_title="Scikit-Learn Lasso Documentation",
                    evidence_strength=EvidenceStrength.DIRECT
                )
            ],
            provenance=[
                AlgorithmProvenance(
                    provenance_id="PROV-LASSO-ORIGIN",
                    source="Scikit-Learn Documentation",
                    provider="scikit-learn",
                    implementation="sklearn.linear_model.Lasso",
                    library="scikit-learn",
                    license="BSD-3-Clause",
                    documentation_url="https://scikit-learn.org"
                )
            ],
            registry_status=RegistryStatus.ACTIVE,
            record_version="1.0.0",
            registry_version="1.0.0"
        ),

        # 1.5 Elastic Net
        AlgorithmCapabilityRecord(
            algorithm_id="ALG-SKLEARN-ELASTICNET",
            canonical_name="Elastic Net",
            display_name="Elastic Net (L1 and L2 Regularized Regression)",
            aliases=["ElasticNet", "L1L2LinearRegression"],
            families=[AlgorithmFamily.LINEAR_MODELS],
            subfamily="L1+L2 Regularized Linear Model",
            paradigms=[MLParadigm.SUPERVISED],
            supported_tasks=[
                TaskCapability.REGRESSION,
                TaskCapability.DIMENSIONALITY_REDUCTION
            ],
            modality_capabilities=ModalityCapabilities(
                native_modalities=[DataModality.TABULAR, DataModality.VECTOR],
                derived_modalities=[DataModality.TEXT],
                unsupported_modalities=[DataModality.IMAGE, DataModality.AUDIO, DataModality.VIDEO]
            ),
            feature_capabilities=FeatureTypeCapabilities(
                numerical_support=CapabilityState.SUPPORTED,
                categorical_support=CapabilityState.CONDITIONAL,
                categorical_requires_encoding=True,
                sparse_feature_support=CapabilityState.SUPPORTED,
                high_dimensional_support=CapabilityState.SUPPORTED
            ),
            preprocessing=PreprocessingCharacteristics(
                missing_value_behavior=MissingValueBehavior.REQUIRES_IMPUTATION,
                scaling_requirement=ScalingRequirement.REQUIRED,
                normalization_requirement=NormalizationRequirement.RECOMMENDED,
                scaling_notes="Regularization penalties combine L1 and L2 norms; features must be scaled."
            ),
            output_characteristics=OutputCharacteristics(
                probability_support=CapabilityState.NOT_SUPPORTED,
                decision_function_support=CapabilityState.NOT_SUPPORTED,
                calibrated_probability_native=False
            ),
            multi_target_capabilities=MultiTargetCapabilities(
                regression=CapabilityState.SUPPORTED
            ),
            interpretability=InterpretabilityCharacteristics(
                inherently_interpretable=True,
                coefficient_based_explanation=True,
                feature_importance_type="SPARSE_COEFFICIENTS"
            ),
            explainability_compatibility=ExplainabilityMethodsCompatibility(
                shap_compatibility=CapabilityState.SUPPORTED,
                lime_compatibility=CapabilityState.SUPPORTED,
                linear_explainer=CapabilityState.SUPPORTED
            ),
            computational=ComputationalCharacteristics(
                training_time_complexity="O(n_samples * n_features)",
                inference_time_complexity="O(n_features)",
                memory_scaling="LINEAR",
                parallelizable=CapabilityState.CONDITIONAL,
                cpu_support=CapabilityState.SUPPORTED,
                gpu_support=CapabilityState.UNKNOWN
            ),
            requirements=[
                AlgorithmRequirement(
                    requirement_id="REQ-ENET-NUMERICAL",
                    category=RequirementCategory.DATA_TYPE,
                    name="Continuous Numerical Features",
                    description="Scaled continuous numeric features."
                )
            ],
            constraints=[
                AlgorithmConstraint(
                    constraint_id="CON-ENET-L1RATIO",
                    category=ConstraintCategory.HYPERPARAMETER,
                    description="Requires tuning of l1_ratio and alpha hyperparameters.",
                    severity=ConstraintSeverity.INFORMATIONAL
                )
            ],
            contraindications=[
                AlgorithmContraindication(
                    contraindication_id="CTRA-ENET-UNSCALED",
                    condition="UNSCALED_DATA",
                    rationale="Unscaled features distort the convex penalty blend."
                )
            ],
            limitations=[
                AlgorithmLimitation(
                    limitation_id="LIM-ENET-CONVERGENCE",
                    category=ConstraintCategory.COMPUTATIONAL,
                    description="Coordinate descent may require high max_iter when features are collinear.",
                    severity=ConstraintSeverity.INFORMATIONAL
                )
            ],
            implementations=[
                AlgorithmImplementationRecord(
                    implementation_id="IMPL-SKL-ELASTICNET",
                    algorithm_id="ALG-SKLEARN-ELASTICNET",
                    provider="scikit-learn",
                    library="sklearn.linear_model",
                    library_version="1.4+",
                    implementation_name="ElasticNet",
                    documentation_url="https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.ElasticNet.html"
                )
            ],
            evidence=[
                AlgorithmEvidence(
                    evidence_id="EVI-ENET-SKL-DOCS",
                    algorithm_id="ALG-SKLEARN-ELASTICNET",
                    implementation_id="IMPL-SKL-ELASTICNET",
                    claim_type="CAPABILITY",
                    claim_key="elastic_net_penalty",
                    observed_value="Linear regression with combined L1 and L2 priors as regularizer.",
                    normalized_value="SUPPORTED",
                    source_type=SourceType.OFFICIAL_LIBRARY_DOCUMENTATION,
                    source_url="https://scikit-learn.org/stable/modules/linear_model.html#elastic-net",
                    source_title="Scikit-Learn Elastic-Net Documentation",
                    evidence_strength=EvidenceStrength.DIRECT
                )
            ],
            provenance=[
                AlgorithmProvenance(
                    provenance_id="PROV-ENET-ORIGIN",
                    source="Scikit-Learn Documentation",
                    provider="scikit-learn",
                    implementation="sklearn.linear_model.ElasticNet",
                    library="scikit-learn",
                    license="BSD-3-Clause",
                    documentation_url="https://scikit-learn.org"
                )
            ],
            registry_status=RegistryStatus.ACTIVE,
            record_version="1.0.0",
            registry_version="1.0.0"
        ),

        # =====================================================================
        # 2. TREE-BASED MODELS
        # =====================================================================
        # 2.1 Decision Tree Classifier
        AlgorithmCapabilityRecord(
            algorithm_id="ALG-SKLEARN-DECISION-TREE-CLASSIFIER",
            canonical_name="Decision Tree Classifier",
            display_name="Decision Tree (CART Classifier)",
            aliases=["DecisionTreeClassifier", "CART", "DTClassifier"],
            families=[AlgorithmFamily.TREE_BASED],
            subfamily="CART Classification Tree",
            paradigms=[MLParadigm.SUPERVISED],
            supported_tasks=[
                TaskCapability.BINARY_CLASSIFICATION,
                TaskCapability.MULTICLASS_CLASSIFICATION,
                TaskCapability.MULTIOUTPUT_CLASSIFICATION,
            ],
            modality_capabilities=ModalityCapabilities(
                native_modalities=[DataModality.TABULAR, DataModality.VECTOR],
                unsupported_modalities=[DataModality.IMAGE, DataModality.AUDIO, DataModality.VIDEO]
            ),
            feature_capabilities=FeatureTypeCapabilities(
                numerical_support=CapabilityState.SUPPORTED,
                categorical_support=CapabilityState.CONDITIONAL,
                categorical_requires_encoding=True,
                sparse_feature_support=CapabilityState.SUPPORTED,
                high_dimensional_support=CapabilityState.CONDITIONAL,
                notes="In scikit-learn, string categorical features must be numerically or ordinally encoded."
            ),
            preprocessing=PreprocessingCharacteristics(
                missing_value_behavior=MissingValueBehavior.REQUIRES_IMPUTATION,
                scaling_requirement=ScalingRequirement.NOT_REQUIRED,
                normalization_requirement=NormalizationRequirement.NOT_REQUIRED,
                scaling_notes="Tree split criteria are scale-invariant to monotonic transformations."
            ),
            output_characteristics=OutputCharacteristics(
                probability_support=CapabilityState.SUPPORTED,
                decision_function_support=CapabilityState.NOT_SUPPORTED,
                calibrated_probability_native=False,
                calibration_required_for_reliable_probability=True,
                calibration_notes="Leaf class fractions are discrete and often poorly calibrated."
            ),
            multi_target_capabilities=MultiTargetCapabilities(
                binary_classification=CapabilityState.SUPPORTED,
                multiclass_classification=CapabilityState.SUPPORTED,
                multioutput_classification=CapabilityState.SUPPORTED
            ),
            imbalance_capabilities=ImbalanceCapabilities(
                class_weight_support=CapabilityState.SUPPORTED,
                sample_weight_support=CapabilityState.SUPPORTED
            ),
            interpretability=InterpretabilityCharacteristics(
                inherently_interpretable=True,
                tree_based_explanation=True,
                feature_importance_type="GINI_OR_ENTROPY_IMPORTANCE"
            ),
            explainability_compatibility=ExplainabilityMethodsCompatibility(
                shap_compatibility=CapabilityState.SUPPORTED,
                lime_compatibility=CapabilityState.SUPPORTED,
                tree_explainer=CapabilityState.SUPPORTED,
                linear_explainer=CapabilityState.NOT_SUPPORTED
            ),
            computational=ComputationalCharacteristics(
                training_time_complexity="O(n_samples * n_features * log(n_samples))",
                inference_time_complexity="O(tree_depth)",
                memory_scaling="LINEAR",
                parallelizable=CapabilityState.NOT_SUPPORTED,
                cpu_support=CapabilityState.SUPPORTED,
                gpu_support=CapabilityState.UNKNOWN
            ),
            requirements=[
                AlgorithmRequirement(
                    requirement_id="REQ-DT-NUMERIC",
                    category=RequirementCategory.DATA_TYPE,
                    name="Numeric Matrix Representation",
                    description="Input X must be float/integer design matrix."
                )
            ],
            constraints=[
                AlgorithmConstraint(
                    constraint_id="CON-DT-AXIS-ALIGNED",
                    category=ConstraintCategory.ASSUMPTION,
                    description="Orthogonal axis-aligned splits cannot efficiently capture diagonal boundaries.",
                    severity=ConstraintSeverity.INFORMATIONAL
                )
            ],
            contraindications=[
                AlgorithmContraindication(
                    contraindication_id="CTRA-DT-HIGH-VARIANCE",
                    condition="UNPRUNED_NOISY_DATA",
                    rationale="Deep unpruned trees overfit noisy observations."
                )
            ],
            limitations=[
                AlgorithmLimitation(
                    limitation_id="LIM-DT-INSTABILITY",
                    category=ConstraintCategory.ASSUMPTION,
                    description="High variance: small variations in training data may yield completely different trees.",
                    severity=ConstraintSeverity.IMPORTANT
                )
            ],
            implementations=[
                AlgorithmImplementationRecord(
                    implementation_id="IMPL-SKL-DECISION-TREE-CLASSIFIER",
                    algorithm_id="ALG-SKLEARN-DECISION-TREE-CLASSIFIER",
                    provider="scikit-learn",
                    library="sklearn.tree",
                    library_version="1.4+",
                    implementation_name="DecisionTreeClassifier",
                    documentation_url="https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html"
                )
            ],
            evidence=[
                AlgorithmEvidence(
                    evidence_id="EVI-DT-SKL-DOCS",
                    algorithm_id="ALG-SKLEARN-DECISION-TREE-CLASSIFIER",
                    implementation_id="IMPL-SKL-DECISION-TREE-CLASSIFIER",
                    claim_type="CAPABILITY",
                    claim_key="multiclass_native",
                    observed_value="Decision trees are capable of finding non-linear and multi-output relationships without feature scaling.",
                    normalized_value="SUPPORTED",
                    source_type=SourceType.OFFICIAL_LIBRARY_DOCUMENTATION,
                    source_url="https://scikit-learn.org/stable/modules/tree.html",
                    source_title="Scikit-Learn Decision Trees Guide",
                    evidence_strength=EvidenceStrength.DIRECT
                )
            ],
            provenance=[
                AlgorithmProvenance(
                    provenance_id="PROV-DT-ORIGIN",
                    source="Scikit-Learn Documentation",
                    provider="scikit-learn",
                    implementation="sklearn.tree.DecisionTreeClassifier",
                    library="scikit-learn",
                    license="BSD-3-Clause",
                    documentation_url="https://scikit-learn.org"
                )
            ],
            registry_status=RegistryStatus.ACTIVE,
            record_version="1.0.0",
            registry_version="1.0.0"
        ),

        # 2.2 Decision Tree Regressor
        AlgorithmCapabilityRecord(
            algorithm_id="ALG-SKLEARN-DECISION-TREE-REGRESSOR",
            canonical_name="Decision Tree Regressor",
            display_name="Decision Tree (CART Regressor)",
            aliases=["DecisionTreeRegressor", "CARTRegressor", "DTRegressor"],
            families=[AlgorithmFamily.TREE_BASED],
            subfamily="CART Regression Tree",
            paradigms=[MLParadigm.SUPERVISED],
            supported_tasks=[
                TaskCapability.REGRESSION,
                TaskCapability.MULTIOUTPUT_REGRESSION,
            ],
            modality_capabilities=ModalityCapabilities(
                native_modalities=[DataModality.TABULAR, DataModality.VECTOR],
                unsupported_modalities=[DataModality.IMAGE, DataModality.AUDIO, DataModality.VIDEO]
            ),
            feature_capabilities=FeatureTypeCapabilities(
                numerical_support=CapabilityState.SUPPORTED,
                categorical_support=CapabilityState.CONDITIONAL,
                categorical_requires_encoding=True,
                sparse_feature_support=CapabilityState.SUPPORTED,
                high_dimensional_support=CapabilityState.CONDITIONAL
            ),
            preprocessing=PreprocessingCharacteristics(
                missing_value_behavior=MissingValueBehavior.REQUIRES_IMPUTATION,
                scaling_requirement=ScalingRequirement.NOT_REQUIRED,
                normalization_requirement=NormalizationRequirement.NOT_REQUIRED,
                scaling_notes="Split evaluation using variance/MSE reduction is scale invariant."
            ),
            output_characteristics=OutputCharacteristics(
                probability_support=CapabilityState.NOT_SUPPORTED,
                decision_function_support=CapabilityState.NOT_SUPPORTED,
                calibrated_probability_native=False
            ),
            multi_target_capabilities=MultiTargetCapabilities(
                regression=CapabilityState.SUPPORTED,
                multioutput_regression=CapabilityState.SUPPORTED
            ),
            imbalance_capabilities=ImbalanceCapabilities(
                sample_weight_support=CapabilityState.SUPPORTED
            ),
            interpretability=InterpretabilityCharacteristics(
                inherently_interpretable=True,
                tree_based_explanation=True,
                feature_importance_type="MSE_REDUCTION_IMPORTANCE"
            ),
            explainability_compatibility=ExplainabilityMethodsCompatibility(
                shap_compatibility=CapabilityState.SUPPORTED,
                lime_compatibility=CapabilityState.SUPPORTED,
                tree_explainer=CapabilityState.SUPPORTED
            ),
            computational=ComputationalCharacteristics(
                training_time_complexity="O(n_samples * n_features * log(n_samples))",
                inference_time_complexity="O(tree_depth)",
                memory_scaling="LINEAR",
                parallelizable=CapabilityState.NOT_SUPPORTED,
                cpu_support=CapabilityState.SUPPORTED,
                gpu_support=CapabilityState.UNKNOWN
            ),
            requirements=[
                AlgorithmRequirement(
                    requirement_id="REQ-DTREG-NUMERIC",
                    category=RequirementCategory.DATA_TYPE,
                    name="Continuous Targets",
                    description="Target y must be real-valued numerical target."
                )
            ],
            constraints=[
                AlgorithmConstraint(
                    constraint_id="CON-DTREG-STEP-FUNCTION",
                    category=ConstraintCategory.ASSUMPTION,
                    description="Predicts piecewise constant values, unable to extrapolate outside training range.",
                    severity=ConstraintSeverity.IMPORTANT
                )
            ],
            contraindications=[
                AlgorithmContraindication(
                    contraindication_id="CTRA-DTREG-EXTRAPOLATION",
                    condition="OUT_OF_RANGE_PREDICTION",
                    rationale="Regression trees cannot extrapolate trends beyond the minimum and maximum leaf targets."
                )
            ],
            limitations=[
                AlgorithmLimitation(
                    limitation_id="LIM-DTREG-STEPPED",
                    category=ConstraintCategory.OUTPUT,
                    description="Piecewise constant approximations cannot produce smooth continuous gradients.",
                    severity=ConstraintSeverity.INFORMATIONAL
                )
            ],
            implementations=[
                AlgorithmImplementationRecord(
                    implementation_id="IMPL-SKL-DECISION-TREE-REGRESSOR",
                    algorithm_id="ALG-SKLEARN-DECISION-TREE-REGRESSOR",
                    provider="scikit-learn",
                    library="sklearn.tree",
                    library_version="1.4+",
                    implementation_name="DecisionTreeRegressor",
                    documentation_url="https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html"
                )
            ],
            evidence=[
                AlgorithmEvidence(
                    evidence_id="EVI-DTREG-SKL-DOCS",
                    algorithm_id="ALG-SKLEARN-DECISION-TREE-REGRESSOR",
                    implementation_id="IMPL-SKL-DECISION-TREE-REGRESSOR",
                    claim_type="CAPABILITY",
                    claim_key="regression_piecewise",
                    observed_value="A decision tree regressor. Fits piecewise constant approximation of continuous functions.",
                    normalized_value="SUPPORTED",
                    source_type=SourceType.OFFICIAL_LIBRARY_DOCUMENTATION,
                    source_url="https://scikit-learn.org/stable/modules/tree.html#regression",
                    source_title="Scikit-Learn Tree Regression Guide",
                    evidence_strength=EvidenceStrength.DIRECT
                )
            ],
            provenance=[
                AlgorithmProvenance(
                    provenance_id="PROV-DTREG-ORIGIN",
                    source="Scikit-Learn Documentation",
                    provider="scikit-learn",
                    implementation="sklearn.tree.DecisionTreeRegressor",
                    library="scikit-learn",
                    license="BSD-3-Clause",
                    documentation_url="https://scikit-learn.org"
                )
            ],
            registry_status=RegistryStatus.ACTIVE,
            record_version="1.0.0",
            registry_version="1.0.0"
        ),

        # =====================================================================
        # 3. ENSEMBLE MODELS
        # =====================================================================
        # 3.1 Random Forest Classifier
        AlgorithmCapabilityRecord(
            algorithm_id="ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER",
            canonical_name="Random Forest Classifier",
            display_name="Random Forest (Bagged Trees Classifier)",
            aliases=["RandomForest", "RF", "RandomForestClassifier"],
            families=[AlgorithmFamily.ENSEMBLE, AlgorithmFamily.TREE_BASED],
            subfamily="Bagging Ensembles",
            paradigms=[MLParadigm.SUPERVISED],
            supported_tasks=[
                TaskCapability.BINARY_CLASSIFICATION,
                TaskCapability.MULTICLASS_CLASSIFICATION,
                TaskCapability.MULTIOUTPUT_CLASSIFICATION,
            ],
            modality_capabilities=ModalityCapabilities(
                native_modalities=[DataModality.TABULAR, DataModality.VECTOR],
                unsupported_modalities=[DataModality.IMAGE, DataModality.AUDIO, DataModality.VIDEO],
                notes="Tabular tabular features represented in 2D numeric matrices."
            ),
            feature_capabilities=FeatureTypeCapabilities(
                numerical_support=CapabilityState.SUPPORTED,
                categorical_support=CapabilityState.CONDITIONAL,
                categorical_requires_encoding=True,
                sparse_feature_support=CapabilityState.SUPPORTED,
                high_dimensional_support=CapabilityState.SUPPORTED,
                notes="Subsampling features (max_features) makes RF resilient to moderate high-dimensionality."
            ),
            preprocessing=PreprocessingCharacteristics(
                missing_value_behavior=MissingValueBehavior.REQUIRES_IMPUTATION,
                scaling_requirement=ScalingRequirement.NOT_REQUIRED,
                normalization_requirement=NormalizationRequirement.NOT_REQUIRED,
                scaling_notes="Tree ensembles are invariant to monotonic scale changes."
            ),
            output_characteristics=OutputCharacteristics(
                probability_support=CapabilityState.SUPPORTED,
                decision_function_support=CapabilityState.NOT_SUPPORTED,
                calibrated_probability_native=False,
                calibration_required_for_reliable_probability=True,
                calibration_notes="Ensemble tree averaging tends to push probabilities away from 0 and 1, requiring calibration."
            ),
            multi_target_capabilities=MultiTargetCapabilities(
                binary_classification=CapabilityState.SUPPORTED,
                multiclass_classification=CapabilityState.SUPPORTED,
                multioutput_classification=CapabilityState.SUPPORTED
            ),
            imbalance_capabilities=ImbalanceCapabilities(
                class_weight_support=CapabilityState.SUPPORTED,
                sample_weight_support=CapabilityState.SUPPORTED
            ),
            interpretability=InterpretabilityCharacteristics(
                inherently_interpretable=False,
                feature_importance_support=True,
                tree_based_explanation=True,
                feature_importance_type="MEAN_DECREASE_IN_IMPURITY"
            ),
            explainability_compatibility=ExplainabilityMethodsCompatibility(
                shap_compatibility=CapabilityState.SUPPORTED,
                lime_compatibility=CapabilityState.SUPPORTED,
                tree_explainer=CapabilityState.SUPPORTED,
                linear_explainer=CapabilityState.NOT_SUPPORTED
            ),
            computational=ComputationalCharacteristics(
                training_time_complexity="O(n_estimators * n_samples * n_features * log(n_samples))",
                inference_time_complexity="O(n_estimators * tree_depth)",
                memory_scaling="LINEAR",
                parallelizable=CapabilityState.SUPPORTED,
                cpu_support=CapabilityState.SUPPORTED,
                gpu_support=CapabilityState.UNKNOWN
            ),
            requirements=[
                AlgorithmRequirement(
                    requirement_id="REQ-RF-NUMERICAL",
                    category=RequirementCategory.DATA_TYPE,
                    name="Numeric Matrix Required",
                    description="Features must be converted to finite numerical matrix in scikit-learn."
                )
            ],
            constraints=[
                AlgorithmConstraint(
                    constraint_id="CON-RF-MEMORY",
                    category=ConstraintCategory.RESOURCE,
                    description="Memory footprint grows with n_estimators * max_depth * n_leaves.",
                    severity=ConstraintSeverity.IMPORTANT
                )
            ],
            contraindications=[
                AlgorithmContraindication(
                    contraindication_id="CTRA-RF-UNENCODED-STRINGS",
                    condition="RAW_STRING_CATEGORICAL",
                    rationale="Scikit-learn RandomForestClassifier rejects unencoded string dtypes."
                )
            ],
            limitations=[
                AlgorithmLimitation(
                    limitation_id="LIM-RF-IMPURITY-BIAS",
                    category=ConstraintCategory.INTERPRETABILITY,
                    description="Gini feature importances are biased toward high-cardinality numerical variables.",
                    severity=ConstraintSeverity.IMPORTANT
                )
            ],
            implementations=[
                AlgorithmImplementationRecord(
                    implementation_id="IMPL-SKL-RANDOM-FOREST-CLASSIFIER",
                    algorithm_id="ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER",
                    provider="scikit-learn",
                    library="sklearn.ensemble",
                    library_version="1.4+",
                    implementation_name="RandomForestClassifier",
                    documentation_url="https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html"
                )
            ],
            evidence=[
                AlgorithmEvidence(
                    evidence_id="EVI-RF-BREIMAN-2001",
                    algorithm_id="ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER",
                    implementation_id="IMPL-SKL-RANDOM-FOREST-CLASSIFIER",
                    claim_type="CAPABILITY",
                    claim_key="bagging_and_feature_subsampling",
                    observed_value="Random Forests are a combination of tree predictors such that each tree depends on the values of a random vector sampled independently.",
                    normalized_value="SUPPORTED",
                    source_type=SourceType.PEER_REVIEWED_PAPER,
                    source_url="https://doi.org/10.1023/A:1010933404324",
                    source_title="Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5-32.",
                    evidence_strength=EvidenceStrength.DIRECT
                )
            ],
            provenance=[
                AlgorithmProvenance(
                    provenance_id="PROV-RF-ORIGIN",
                    source="Scikit-Learn Documentation",
                    provider="scikit-learn",
                    implementation="sklearn.ensemble.RandomForestClassifier",
                    library="scikit-learn",
                    license="BSD-3-Clause",
                    documentation_url="https://scikit-learn.org"
                )
            ],
            registry_status=RegistryStatus.ACTIVE,
            record_version="1.0.0",
            registry_version="1.0.0"
        ),

        # 3.2 Random Forest Regressor
        AlgorithmCapabilityRecord(
            algorithm_id="ALG-SKLEARN-RANDOM-FOREST-REGRESSOR",
            canonical_name="Random Forest Regressor",
            display_name="Random Forest (Bagged Trees Regressor)",
            aliases=["RandomForestRegressor", "RFRegressor"],
            families=[AlgorithmFamily.ENSEMBLE, AlgorithmFamily.TREE_BASED],
            subfamily="Bagging Ensembles",
            paradigms=[MLParadigm.SUPERVISED],
            supported_tasks=[
                TaskCapability.REGRESSION,
                TaskCapability.MULTIOUTPUT_REGRESSION,
            ],
            modality_capabilities=ModalityCapabilities(
                native_modalities=[DataModality.TABULAR, DataModality.VECTOR],
                unsupported_modalities=[DataModality.IMAGE, DataModality.AUDIO, DataModality.VIDEO]
            ),
            feature_capabilities=FeatureTypeCapabilities(
                numerical_support=CapabilityState.SUPPORTED,
                categorical_support=CapabilityState.CONDITIONAL,
                categorical_requires_encoding=True,
                sparse_feature_support=CapabilityState.SUPPORTED,
                high_dimensional_support=CapabilityState.SUPPORTED
            ),
            preprocessing=PreprocessingCharacteristics(
                missing_value_behavior=MissingValueBehavior.REQUIRES_IMPUTATION,
                scaling_requirement=ScalingRequirement.NOT_REQUIRED,
                normalization_requirement=NormalizationRequirement.NOT_REQUIRED
            ),
            output_characteristics=OutputCharacteristics(
                probability_support=CapabilityState.NOT_SUPPORTED,
                decision_function_support=CapabilityState.NOT_SUPPORTED,
                calibrated_probability_native=False
            ),
            multi_target_capabilities=MultiTargetCapabilities(
                regression=CapabilityState.SUPPORTED,
                multioutput_regression=CapabilityState.SUPPORTED
            ),
            imbalance_capabilities=ImbalanceCapabilities(
                sample_weight_support=CapabilityState.SUPPORTED
            ),
            interpretability=InterpretabilityCharacteristics(
                inherently_interpretable=False,
                feature_importance_support=True,
                tree_based_explanation=True,
                feature_importance_type="MSE_REDUCTION_IMPORTANCE"
            ),
            explainability_compatibility=ExplainabilityMethodsCompatibility(
                shap_compatibility=CapabilityState.SUPPORTED,
                lime_compatibility=CapabilityState.SUPPORTED,
                tree_explainer=CapabilityState.SUPPORTED
            ),
            computational=ComputationalCharacteristics(
                training_time_complexity="O(n_estimators * n_samples * n_features * log(n_samples))",
                inference_time_complexity="O(n_estimators * tree_depth)",
                memory_scaling="LINEAR",
                parallelizable=CapabilityState.SUPPORTED,
                cpu_support=CapabilityState.SUPPORTED,
                gpu_support=CapabilityState.UNKNOWN
            ),
            requirements=[
                AlgorithmRequirement(
                    requirement_id="REQ-RFREG-NUMERIC",
                    category=RequirementCategory.DATA_TYPE,
                    name="Continuous Numerical Target",
                    description="Target y must be real-valued numerical vector."
                )
            ],
            constraints=[
                AlgorithmConstraint(
                    constraint_id="CON-RFREG-EXTRAPOLATION",
                    category=ConstraintCategory.ASSUMPTION,
                    description="Averages individual regression tree leaves; cannot predict values outside bounding range of training targets.",
                    severity=ConstraintSeverity.IMPORTANT
                )
            ],
            contraindications=[
                AlgorithmContraindication(
                    contraindication_id="CTRA-RFREG-EXTRAPOLATE",
                    condition="OUT_OF_BOUNDS_TREND",
                    rationale="Random forest regressor cannot extrapolate linear trends beyond training bounds."
                )
            ],
            limitations=[
                AlgorithmLimitation(
                    limitation_id="LIM-RFREG-EXTRAPOLATION",
                    category=ConstraintCategory.OUTPUT,
                    description="Cannot extrapolate trends in trending time-series data without explicit detrending.",
                    severity=ConstraintSeverity.IMPORTANT
                )
            ],
            implementations=[
                AlgorithmImplementationRecord(
                    implementation_id="IMPL-SKL-RANDOM-FOREST-REGRESSOR",
                    algorithm_id="ALG-SKLEARN-RANDOM-FOREST-REGRESSOR",
                    provider="scikit-learn",
                    library="sklearn.ensemble",
                    library_version="1.4+",
                    implementation_name="RandomForestRegressor",
                    documentation_url="https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html"
                )
            ],
            evidence=[
                AlgorithmEvidence(
                    evidence_id="EVI-RFREG-SKL-DOCS",
                    algorithm_id="ALG-SKLEARN-RANDOM-FOREST-REGRESSOR",
                    implementation_id="IMPL-SKL-RANDOM-FOREST-REGRESSOR",
                    claim_type="CAPABILITY",
                    claim_key="ensemble_regression",
                    observed_value="A random forest regressor fits a number of classifying decision trees on various sub-samples and uses averaging.",
                    normalized_value="SUPPORTED",
                    source_type=SourceType.OFFICIAL_LIBRARY_DOCUMENTATION,
                    source_url="https://scikit-learn.org/stable/modules/ensemble.html#forests-of-randomized-trees",
                    source_title="Scikit-Learn Random Forests Guide",
                    evidence_strength=EvidenceStrength.DIRECT
                )
            ],
            provenance=[
                AlgorithmProvenance(
                    provenance_id="PROV-RFREG-ORIGIN",
                    source="Scikit-Learn Documentation",
                    provider="scikit-learn",
                    implementation="sklearn.ensemble.RandomForestRegressor",
                    library="scikit-learn",
                    license="BSD-3-Clause",
                    documentation_url="https://scikit-learn.org"
                )
            ],
            registry_status=RegistryStatus.ACTIVE,
            record_version="1.0.0",
            registry_version="1.0.0"
        ),

        # 3.3 Gradient Boosting Classifier
        AlgorithmCapabilityRecord(
            algorithm_id="ALG-SKLEARN-GRADIENT-BOOSTING",
            canonical_name="Gradient Boosting Classifier",
            display_name="Gradient Tree Boosting (GBDT Classifier)",
            aliases=["GBDT", "GradientBoostingClassifier", "GBM"],
            families=[AlgorithmFamily.ENSEMBLE, AlgorithmFamily.TREE_BASED],
            subfamily="Boosting Ensembles",
            paradigms=[MLParadigm.SUPERVISED],
            supported_tasks=[
                TaskCapability.BINARY_CLASSIFICATION,
                TaskCapability.MULTICLASS_CLASSIFICATION,
            ],
            modality_capabilities=ModalityCapabilities(
                native_modalities=[DataModality.TABULAR, DataModality.VECTOR],
                unsupported_modalities=[DataModality.IMAGE, DataModality.AUDIO, DataModality.VIDEO]
            ),
            feature_capabilities=FeatureTypeCapabilities(
                numerical_support=CapabilityState.SUPPORTED,
                categorical_support=CapabilityState.CONDITIONAL,
                categorical_requires_encoding=True,
                sparse_feature_support=CapabilityState.SUPPORTED,
                high_dimensional_support=CapabilityState.SUPPORTED
            ),
            preprocessing=PreprocessingCharacteristics(
                missing_value_behavior=MissingValueBehavior.REQUIRES_IMPUTATION,
                scaling_requirement=ScalingRequirement.NOT_REQUIRED,
                normalization_requirement=NormalizationRequirement.NOT_REQUIRED
            ),
            output_characteristics=OutputCharacteristics(
                probability_support=CapabilityState.SUPPORTED,
                decision_function_support=CapabilityState.SUPPORTED,
                calibrated_probability_native=False,
                calibration_required_for_reliable_probability=True
            ),
            multi_target_capabilities=MultiTargetCapabilities(
                binary_classification=CapabilityState.SUPPORTED,
                multiclass_classification=CapabilityState.SUPPORTED
            ),
            imbalance_capabilities=ImbalanceCapabilities(
                sample_weight_support=CapabilityState.SUPPORTED
            ),
            interpretability=InterpretabilityCharacteristics(
                inherently_interpretable=False,
                feature_importance_support=True,
                tree_based_explanation=True
            ),
            explainability_compatibility=ExplainabilityMethodsCompatibility(
                shap_compatibility=CapabilityState.SUPPORTED,
                lime_compatibility=CapabilityState.SUPPORTED,
                tree_explainer=CapabilityState.SUPPORTED
            ),
            computational=ComputationalCharacteristics(
                training_time_complexity="O(n_estimators * n_samples * n_features * tree_depth)",
                inference_time_complexity="O(n_estimators * tree_depth)",
                memory_scaling="LINEAR",
                parallelizable=CapabilityState.CONDITIONAL,
                cpu_support=CapabilityState.SUPPORTED,
                gpu_support=CapabilityState.UNKNOWN
            ),
            requirements=[
                AlgorithmRequirement(
                    requirement_id="REQ-GBDT-NUMERIC",
                    category=RequirementCategory.DATA_TYPE,
                    name="Numeric Matrix Required",
                    description="Input features must be numerical matrices."
                )
            ],
            constraints=[
                AlgorithmConstraint(
                    constraint_id="CON-GBDT-SEQUENTIAL",
                    category=ConstraintCategory.COMPUTATIONAL,
                    description="Boosting stages are trained sequentially, limiting tree-level parallelism.",
                    severity=ConstraintSeverity.INFORMATIONAL
                )
            ],
            contraindications=[
                AlgorithmContraindication(
                    contraindication_id="CTRA-GBDT-UNENCODED",
                    condition="UNENCODED_CATEGORICAL",
                    rationale="Traditional GradientBoostingClassifier requires explicit numeric encoding."
                )
            ],
            limitations=[
                AlgorithmLimitation(
                    limitation_id="LIM-GBDT-OVERFITTING",
                    category=ConstraintCategory.COMPUTATIONAL,
                    description="Prone to overfitting on noisy data if learning_rate is too high or n_estimators unconstrained.",
                    severity=ConstraintSeverity.IMPORTANT
                )
            ],
            implementations=[
                AlgorithmImplementationRecord(
                    implementation_id="IMPL-SKL-GRADIENT-BOOSTING",
                    algorithm_id="ALG-SKLEARN-GRADIENT-BOOSTING",
                    provider="scikit-learn",
                    library="sklearn.ensemble",
                    library_version="1.4+",
                    implementation_name="GradientBoostingClassifier",
                    documentation_url="https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingClassifier.html"
                )
            ],
            evidence=[
                AlgorithmEvidence(
                    evidence_id="EVI-GBDT-FRIEDMAN",
                    algorithm_id="ALG-SKLEARN-GRADIENT-BOOSTING",
                    implementation_id="IMPL-SKL-GRADIENT-BOOSTING",
                    claim_type="CAPABILITY",
                    claim_key="gradient_descent_in_function_space",
                    observed_value="Gradient Tree Boosting builds additive models in forward stage-wise fashion to optimize arbitrary differentiable loss functions.",
                    normalized_value="SUPPORTED",
                    source_type=SourceType.PEER_REVIEWED_PAPER,
                    source_url="https://doi.org/10.1214/aos/1013203451",
                    source_title="Friedman, J. H. (2001). Greedy Function Approximation: A Gradient Boosting Machine.",
                    evidence_strength=EvidenceStrength.DIRECT
                )
            ],
            provenance=[
                AlgorithmProvenance(
                    provenance_id="PROV-GBDT-ORIGIN",
                    source="Scikit-Learn Documentation",
                    provider="scikit-learn",
                    implementation="sklearn.ensemble.GradientBoostingClassifier",
                    library="scikit-learn",
                    license="BSD-3-Clause",
                    documentation_url="https://scikit-learn.org"
                )
            ],
            registry_status=RegistryStatus.ACTIVE,
            record_version="1.0.0",
            registry_version="1.0.0"
        ),

        # 3.4 Extra Trees Classifier
        AlgorithmCapabilityRecord(
            algorithm_id="ALG-SKLEARN-EXTRA-TREES",
            canonical_name="Extra Trees Classifier",
            display_name="Extremely Randomized Trees (ExtraTrees Classifier)",
            aliases=["ExtraTrees", "ExtraTreesClassifier", "ET"],
            families=[AlgorithmFamily.ENSEMBLE, AlgorithmFamily.TREE_BASED],
            subfamily="Randomized Ensembles",
            paradigms=[MLParadigm.SUPERVISED],
            supported_tasks=[
                TaskCapability.BINARY_CLASSIFICATION,
                TaskCapability.MULTICLASS_CLASSIFICATION,
                TaskCapability.MULTIOUTPUT_CLASSIFICATION,
            ],
            modality_capabilities=ModalityCapabilities(
                native_modalities=[DataModality.TABULAR, DataModality.VECTOR],
                unsupported_modalities=[DataModality.IMAGE, DataModality.AUDIO, DataModality.VIDEO]
            ),
            feature_capabilities=FeatureTypeCapabilities(
                numerical_support=CapabilityState.SUPPORTED,
                categorical_support=CapabilityState.CONDITIONAL,
                categorical_requires_encoding=True,
                sparse_feature_support=CapabilityState.SUPPORTED,
                high_dimensional_support=CapabilityState.SUPPORTED
            ),
            preprocessing=PreprocessingCharacteristics(
                missing_value_behavior=MissingValueBehavior.REQUIRES_IMPUTATION,
                scaling_requirement=ScalingRequirement.NOT_REQUIRED,
                normalization_requirement=NormalizationRequirement.NOT_REQUIRED
            ),
            output_characteristics=OutputCharacteristics(
                probability_support=CapabilityState.SUPPORTED,
                decision_function_support=CapabilityState.NOT_SUPPORTED,
                calibrated_probability_native=False
            ),
            multi_target_capabilities=MultiTargetCapabilities(
                binary_classification=CapabilityState.SUPPORTED,
                multiclass_classification=CapabilityState.SUPPORTED,
                multioutput_classification=CapabilityState.SUPPORTED
            ),
            imbalance_capabilities=ImbalanceCapabilities(
                class_weight_support=CapabilityState.SUPPORTED,
                sample_weight_support=CapabilityState.SUPPORTED
            ),
            interpretability=InterpretabilityCharacteristics(
                inherently_interpretable=False,
                feature_importance_support=True,
                tree_based_explanation=True
            ),
            explainability_compatibility=ExplainabilityMethodsCompatibility(
                shap_compatibility=CapabilityState.SUPPORTED,
                lime_compatibility=CapabilityState.SUPPORTED,
                tree_explainer=CapabilityState.SUPPORTED
            ),
            computational=ComputationalCharacteristics(
                training_time_complexity="O(n_estimators * n_samples * n_features)",
                inference_time_complexity="O(n_estimators * tree_depth)",
                memory_scaling="LINEAR",
                parallelizable=CapabilityState.SUPPORTED,
                cpu_support=CapabilityState.SUPPORTED,
                gpu_support=CapabilityState.UNKNOWN
            ),
            requirements=[
                AlgorithmRequirement(
                    requirement_id="REQ-ET-NUMERICAL",
                    category=RequirementCategory.DATA_TYPE,
                    name="Numeric Matrix Representation",
                    description="Input X must be float/integer design matrix."
                )
            ],
            constraints=[
                AlgorithmConstraint(
                    constraint_id="CON-ET-RANDOM-SPLITS",
                    category=ConstraintCategory.ASSUMPTION,
                    description="Draws split thresholds randomly for each feature, reducing variance at cost of slight bias.",
                    severity=ConstraintSeverity.INFORMATIONAL
                )
            ],
            contraindications=[
                AlgorithmContraindication(
                    contraindication_id="CTRA-ET-STRING",
                    condition="RAW_STRINGS",
                    rationale="Requires numeric encoding of categorical variables."
                )
            ],
            limitations=[
                AlgorithmLimitation(
                    limitation_id="LIM-ET-MEMORY",
                    category=ConstraintCategory.COMPUTATIONAL,
                    description="Ensemble size can demand substantial RAM when building deep unpruned trees.",
                    severity=ConstraintSeverity.INFORMATIONAL
                )
            ],
            implementations=[
                AlgorithmImplementationRecord(
                    implementation_id="IMPL-SKL-EXTRA-TREES",
                    algorithm_id="ALG-SKLEARN-EXTRA-TREES",
                    provider="scikit-learn",
                    library="sklearn.ensemble",
                    library_version="1.4+",
                    implementation_name="ExtraTreesClassifier",
                    documentation_url="https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.ExtraTreesClassifier.html"
                )
            ],
            evidence=[
                AlgorithmEvidence(
                    evidence_id="EVI-ET-GEURTS",
                    algorithm_id="ALG-SKLEARN-EXTRA-TREES",
                    implementation_id="IMPL-SKL-EXTRA-TREES",
                    claim_type="CAPABILITY",
                    claim_key="extreme_randomization",
                    observed_value="Extremely randomized trees randomize both attribute and cut-point choice while splitting a tree node.",
                    normalized_value="SUPPORTED",
                    source_type=SourceType.PEER_REVIEWED_PAPER,
                    source_url="https://doi.org/10.1007/s10994-006-6226-1",
                    source_title="Geurts, P., Ernst, D., & Wehenkel, L. (2006). Extremely randomized trees. Machine Learning, 63(1), 3-42.",
                    evidence_strength=EvidenceStrength.DIRECT
                )
            ],
            provenance=[
                AlgorithmProvenance(
                    provenance_id="PROV-ET-ORIGIN",
                    source="Scikit-Learn Documentation",
                    provider="scikit-learn",
                    implementation="sklearn.ensemble.ExtraTreesClassifier",
                    library="scikit-learn",
                    license="BSD-3-Clause",
                    documentation_url="https://scikit-learn.org"
                )
            ],
            registry_status=RegistryStatus.ACTIVE,
            record_version="1.0.0",
            registry_version="1.0.0"
        ),

        # 3.5 HistGradientBoosting Classifier
        AlgorithmCapabilityRecord(
            algorithm_id="ALG-SKLEARN-HIST-GRADIENT-BOOSTING",
            canonical_name="Histogram Gradient Boosting Classifier",
            display_name="Histogram-based Gradient Boosting (HistGBDT)",
            aliases=["HistGradientBoostingClassifier", "HistGBDT", "LightGBM-like"],
            families=[AlgorithmFamily.ENSEMBLE, AlgorithmFamily.TREE_BASED],
            subfamily="Histogram Boosting Ensembles",
            paradigms=[MLParadigm.SUPERVISED],
            supported_tasks=[
                TaskCapability.BINARY_CLASSIFICATION,
                TaskCapability.MULTICLASS_CLASSIFICATION,
            ],
            modality_capabilities=ModalityCapabilities(
                native_modalities=[DataModality.TABULAR, DataModality.VECTOR],
                unsupported_modalities=[DataModality.IMAGE, DataModality.AUDIO, DataModality.VIDEO]
            ),
            feature_capabilities=FeatureTypeCapabilities(
                numerical_support=CapabilityState.SUPPORTED,
                categorical_support=CapabilityState.SUPPORTED,
                categorical_requires_encoding=False,
                sparse_feature_support=CapabilityState.SUPPORTED,
                high_dimensional_support=CapabilityState.SUPPORTED,
                notes="Native categorical support via categorical_features parameter."
            ),
            preprocessing=PreprocessingCharacteristics(
                missing_value_behavior=MissingValueBehavior.NATIVE_SUPPORT,
                scaling_requirement=ScalingRequirement.NOT_REQUIRED,
                normalization_requirement=NormalizationRequirement.NOT_REQUIRED,
                missing_value_notes="Bins NaNs natively into a designated missing bin."
            ),
            output_characteristics=OutputCharacteristics(
                probability_support=CapabilityState.SUPPORTED,
                decision_function_support=CapabilityState.SUPPORTED,
                calibrated_probability_native=False
            ),
            multi_target_capabilities=MultiTargetCapabilities(
                binary_classification=CapabilityState.SUPPORTED,
                multiclass_classification=CapabilityState.SUPPORTED
            ),
            imbalance_capabilities=ImbalanceCapabilities(
                class_weight_support=CapabilityState.SUPPORTED,
                sample_weight_support=CapabilityState.SUPPORTED
            ),
            interpretability=InterpretabilityCharacteristics(
                inherently_interpretable=False,
                feature_importance_support=True,
                tree_based_explanation=True
            ),
            explainability_compatibility=ExplainabilityMethodsCompatibility(
                shap_compatibility=CapabilityState.SUPPORTED,
                lime_compatibility=CapabilityState.SUPPORTED,
                tree_explainer=CapabilityState.SUPPORTED
            ),
            computational=ComputationalCharacteristics(
                training_time_complexity="O(n_estimators * n_bins * n_features)",
                inference_time_complexity="O(n_estimators * tree_depth)",
                memory_scaling="LINEAR",
                parallelizable=CapabilityState.SUPPORTED,
                cpu_support=CapabilityState.SUPPORTED,
                gpu_support=CapabilityState.UNKNOWN
            ),
            requirements=[
                AlgorithmRequirement(
                    requirement_id="REQ-HIST-TABULAR",
                    category=RequirementCategory.DATA_TYPE,
                    name="Tabular Features",
                    description="Supports integer/float columns with native NaN and categorical handling."
                )
            ],
            constraints=[
                AlgorithmConstraint(
                    constraint_id="CON-HIST-BINNING",
                    category=ConstraintCategory.ASSUMPTION,
                    description="Discretizes continuous features into max_bins (default 255) bins.",
                    severity=ConstraintSeverity.INFORMATIONAL
                )
            ],
            contraindications=[
                AlgorithmContraindication(
                    contraindication_id="CTRA-HIST-MULTI-OUTPUT",
                    condition="MULTIOUTPUT_CLASSIFICATION",
                    rationale="HistGradientBoosting does not natively support 2D multilabel targets."
                )
            ],
            limitations=[
                AlgorithmLimitation(
                    limitation_id="LIM-HIST-BINNING-PRECISION",
                    category=ConstraintCategory.ASSUMPTION,
                    description="Binning discretizes subtle continuous threshold differences within bins.",
                    severity=ConstraintSeverity.INFORMATIONAL
                )
            ],
            implementations=[
                AlgorithmImplementationRecord(
                    implementation_id="IMPL-SKL-HIST-GRADIENT-BOOSTING",
                    algorithm_id="ALG-SKLEARN-HIST-GRADIENT-BOOSTING",
                    provider="scikit-learn",
                    library="sklearn.ensemble",
                    library_version="1.4+",
                    implementation_name="HistGradientBoostingClassifier",
                    documentation_url="https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html"
                )
            ],
            evidence=[
                AlgorithmEvidence(
                    evidence_id="EVI-HIST-SKL-DOCS",
                    algorithm_id="ALG-SKLEARN-HIST-GRADIENT-BOOSTING",
                    implementation_id="IMPL-SKL-HIST-GRADIENT-BOOSTING",
                    claim_type="CAPABILITY",
                    claim_key="native_nan_and_categorical",
                    observed_value="HistGradientBoostingClassifier natively supports missing values (NaN) and categorical features without one-hot encoding.",
                    normalized_value="SUPPORTED",
                    source_type=SourceType.OFFICIAL_LIBRARY_DOCUMENTATION,
                    source_url="https://scikit-learn.org/stable/modules/ensemble.html#histogram-based-gradient-boosting",
                    source_title="Scikit-Learn HistGBDT Guide",
                    evidence_strength=EvidenceStrength.DIRECT
                )
            ],
            provenance=[
                AlgorithmProvenance(
                    provenance_id="PROV-HIST-ORIGIN",
                    source="Scikit-Learn Documentation",
                    provider="scikit-learn",
                    implementation="sklearn.ensemble.HistGradientBoostingClassifier",
                    library="scikit-learn",
                    license="BSD-3-Clause",
                    documentation_url="https://scikit-learn.org"
                )
            ],
            registry_status=RegistryStatus.ACTIVE,
            record_version="1.0.0",
            registry_version="1.0.0"
        ),

        # =====================================================================
        # 4. KERNEL METHODS
        # =====================================================================
        # 4.1 Support Vector Classifier (SVC)
        AlgorithmCapabilityRecord(
            algorithm_id="ALG-SKLEARN-SVC",
            canonical_name="Support Vector Classifier",
            display_name="Support Vector Classifier (C-SVC)",
            aliases=["SVC", "SVMClassifier", "SupportVectorMachine"],
            families=[AlgorithmFamily.KERNEL_METHODS, AlgorithmFamily.LINEAR_MODELS],
            subfamily="Support Vector Machines",
            paradigms=[MLParadigm.SUPERVISED],
            supported_tasks=[
                TaskCapability.BINARY_CLASSIFICATION,
                TaskCapability.MULTICLASS_CLASSIFICATION,
            ],
            modality_capabilities=ModalityCapabilities(
                native_modalities=[DataModality.TABULAR, DataModality.VECTOR],
                unsupported_modalities=[DataModality.IMAGE, DataModality.AUDIO, DataModality.VIDEO]
            ),
            feature_capabilities=FeatureTypeCapabilities(
                numerical_support=CapabilityState.SUPPORTED,
                categorical_support=CapabilityState.CONDITIONAL,
                categorical_requires_encoding=True,
                sparse_feature_support=CapabilityState.SUPPORTED,
                high_dimensional_support=CapabilityState.SUPPORTED
            ),
            preprocessing=PreprocessingCharacteristics(
                missing_value_behavior=MissingValueBehavior.REQUIRES_IMPUTATION,
                scaling_requirement=ScalingRequirement.REQUIRED,
                normalization_requirement=NormalizationRequirement.RECOMMENDED,
                scaling_notes="Distance calculations in kernel trick (e.g. RBF) are sensitive to feature scales."
            ),
            output_characteristics=OutputCharacteristics(
                probability_support=CapabilityState.CONDITIONAL,
                decision_function_support=CapabilityState.SUPPORTED,
                calibrated_probability_native=False,
                calibration_required_for_reliable_probability=True,
                calibration_notes="Probability estimates use Platt scaling via 5-fold cross-validation internally (probability=True)."
            ),
            multi_target_capabilities=MultiTargetCapabilities(
                binary_classification=CapabilityState.SUPPORTED,
                multiclass_classification=CapabilityState.SUPPORTED,
                multiclass_strategy="OVO"
            ),
            imbalance_capabilities=ImbalanceCapabilities(
                class_weight_support=CapabilityState.SUPPORTED,
                sample_weight_support=CapabilityState.SUPPORTED
            ),
            interpretability=InterpretabilityCharacteristics(
                inherently_interpretable=False,
                coefficient_based_explanation=True,
                feature_importance_type="COEFFICIENTS_LINEAR_KERNEL_ONLY"
            ),
            explainability_compatibility=ExplainabilityMethodsCompatibility(
                shap_compatibility=CapabilityState.SUPPORTED,
                lime_compatibility=CapabilityState.SUPPORTED,
                kernel_explainer=CapabilityState.SUPPORTED
            ),
            computational=ComputationalCharacteristics(
                training_time_complexity="O(n_samples^2 * n_features) to O(n_samples^3)",
                inference_time_complexity="O(n_support_vectors * n_features)",
                memory_scaling="QUADRATIC",
                parallelizable=CapabilityState.NOT_SUPPORTED,
                cpu_support=CapabilityState.SUPPORTED,
                gpu_support=CapabilityState.UNKNOWN
            ),
            requirements=[
                AlgorithmRequirement(
                    requirement_id="REQ-SVC-NUMERIC-SCALED",
                    category=RequirementCategory.DATA_TYPE,
                    name="Standardized Numeric Matrix",
                    description="Inputs must be standard-scaled continuous variables."
                )
            ],
            constraints=[
                AlgorithmConstraint(
                    constraint_id="CON-SVC-SAMPLE-SIZE",
                    category=ConstraintCategory.SCALABILITY,
                    description="Training time scales quadratically or cubically with sample count n_samples.",
                    severity=ConstraintSeverity.IMPORTANT
                )
            ],
            contraindications=[
                AlgorithmContraindication(
                    contraindication_id="CTRA-SVC-LARGE-DATASET",
                    condition="EXTREMELY_LARGE_SAMPLE_SIZE",
                    rationale="Standard libsvm SVC training does not scale efficiently beyond ~100k samples."
                )
            ],
            limitations=[
                AlgorithmLimitation(
                    limitation_id="LIM-SVC-COMPLEXITY",
                    category=ConstraintCategory.SCALABILITY,
                    description="High computational complexity on large sample datasets.",
                    severity=ConstraintSeverity.IMPORTANT
                )
            ],
            implementations=[
                AlgorithmImplementationRecord(
                    implementation_id="IMPL-SKL-SVC",
                    algorithm_id="ALG-SKLEARN-SVC",
                    provider="scikit-learn",
                    library="sklearn.svm",
                    library_version="1.4+",
                    implementation_name="SVC",
                    documentation_url="https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html"
                )
            ],
            evidence=[
                AlgorithmEvidence(
                    evidence_id="EVI-SVC-VAPNIK",
                    algorithm_id="ALG-SKLEARN-SVC",
                    implementation_id="IMPL-SKL-SVC",
                    claim_type="CAPABILITY",
                    claim_key="margin_maximization",
                    observed_value="Support vector machines construct a hyperplane or set of hyperplanes in a high- or infinite-dimensional space.",
                    normalized_value="SUPPORTED",
                    source_type=SourceType.PEER_REVIEWED_PAPER,
                    source_url="https://doi.org/10.1007/BF00994018",
                    source_title="Cortes, C., & Vapnik, V. (1995). Support-vector networks. Machine Learning, 20(3), 273-297.",
                    evidence_strength=EvidenceStrength.DIRECT
                )
            ],
            provenance=[
                AlgorithmProvenance(
                    provenance_id="PROV-SVC-ORIGIN",
                    source="Scikit-Learn Documentation",
                    provider="scikit-learn",
                    implementation="sklearn.svm.SVC",
                    library="scikit-learn",
                    license="BSD-3-Clause",
                    documentation_url="https://scikit-learn.org"
                )
            ],
            registry_status=RegistryStatus.ACTIVE,
            record_version="1.0.0",
            registry_version="1.0.0"
        ),

        # 4.2 Support Vector Regressor (SVR)
        AlgorithmCapabilityRecord(
            algorithm_id="ALG-SKLEARN-SVR",
            canonical_name="Support Vector Regressor",
            display_name="Support Vector Regression (Epsilon-SVR)",
            aliases=["SVR", "SVMRegressor"],
            families=[AlgorithmFamily.KERNEL_METHODS, AlgorithmFamily.LINEAR_MODELS],
            subfamily="Support Vector Machines",
            paradigms=[MLParadigm.SUPERVISED],
            supported_tasks=[
                TaskCapability.REGRESSION,
            ],
            modality_capabilities=ModalityCapabilities(
                native_modalities=[DataModality.TABULAR, DataModality.VECTOR],
                unsupported_modalities=[DataModality.IMAGE, DataModality.AUDIO, DataModality.VIDEO]
            ),
            feature_capabilities=FeatureTypeCapabilities(
                numerical_support=CapabilityState.SUPPORTED,
                categorical_support=CapabilityState.CONDITIONAL,
                categorical_requires_encoding=True,
                sparse_feature_support=CapabilityState.SUPPORTED,
                high_dimensional_support=CapabilityState.SUPPORTED
            ),
            preprocessing=PreprocessingCharacteristics(
                missing_value_behavior=MissingValueBehavior.REQUIRES_IMPUTATION,
                scaling_requirement=ScalingRequirement.REQUIRED,
                normalization_requirement=NormalizationRequirement.RECOMMENDED,
                scaling_notes="Epsilon tube and kernel distances require features to be scaled."
            ),
            output_characteristics=OutputCharacteristics(
                probability_support=CapabilityState.NOT_SUPPORTED,
                decision_function_support=CapabilityState.NOT_SUPPORTED,
                calibrated_probability_native=False
            ),
            multi_target_capabilities=MultiTargetCapabilities(
                regression=CapabilityState.SUPPORTED
            ),
            imbalance_capabilities=ImbalanceCapabilities(
                sample_weight_support=CapabilityState.SUPPORTED
            ),
            interpretability=InterpretabilityCharacteristics(
                inherently_interpretable=False,
                coefficient_based_explanation=True
            ),
            explainability_compatibility=ExplainabilityMethodsCompatibility(
                shap_compatibility=CapabilityState.SUPPORTED,
                lime_compatibility=CapabilityState.SUPPORTED,
                kernel_explainer=CapabilityState.SUPPORTED
            ),
            computational=ComputationalCharacteristics(
                training_time_complexity="O(n_samples^2 * n_features) to O(n_samples^3)",
                inference_time_complexity="O(n_support_vectors * n_features)",
                memory_scaling="QUADRATIC",
                parallelizable=CapabilityState.NOT_SUPPORTED,
                cpu_support=CapabilityState.SUPPORTED,
                gpu_support=CapabilityState.UNKNOWN
            ),
            requirements=[
                AlgorithmRequirement(
                    requirement_id="REQ-SVR-NUMERICAL",
                    category=RequirementCategory.DATA_TYPE,
                    name="Scaled Numerical Matrix",
                    description="Scaled continuous numeric features and target."
                )
            ],
            constraints=[
                AlgorithmConstraint(
                    constraint_id="CON-SVR-QUADRATIC",
                    category=ConstraintCategory.SCALABILITY,
                    description="Training scales quadratically with number of samples.",
                    severity=ConstraintSeverity.IMPORTANT
                )
            ],
            contraindications=[
                AlgorithmContraindication(
                    contraindication_id="CTRA-SVR-UNSCALED",
                    condition="UNSCALED_DATA",
                    rationale="Unscaled features distort the epsilon-insensitive tube."
                )
            ],
            limitations=[
                AlgorithmLimitation(
                    limitation_id="LIM-SVR-TUNING",
                    category=ConstraintCategory.COMPUTATIONAL,
                    description="Sensitive to hyperparameter choice of C, epsilon, and gamma.",
                    severity=ConstraintSeverity.INFORMATIONAL
                )
            ],
            implementations=[
                AlgorithmImplementationRecord(
                    implementation_id="IMPL-SKL-SVR",
                    algorithm_id="ALG-SKLEARN-SVR",
                    provider="scikit-learn",
                    library="sklearn.svm",
                    library_version="1.4+",
                    implementation_name="SVR",
                    documentation_url="https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html"
                )
            ],
            evidence=[
                AlgorithmEvidence(
                    evidence_id="EVI-SVR-SKL-DOCS",
                    algorithm_id="ALG-SKLEARN-SVR",
                    implementation_id="IMPL-SKL-SVR",
                    claim_type="CAPABILITY",
                    claim_key="epsilon_insensitive_loss",
                    observed_value="Epsilon-Support Vector Regression. The free parameters in the model are C and epsilon.",
                    normalized_value="SUPPORTED",
                    source_type=SourceType.OFFICIAL_LIBRARY_DOCUMENTATION,
                    source_url="https://scikit-learn.org/stable/modules/svm.html#regression",
                    source_title="Scikit-Learn SVR Guide",
                    evidence_strength=EvidenceStrength.DIRECT
                )
            ],
            provenance=[
                AlgorithmProvenance(
                    provenance_id="PROV-SVR-ORIGIN",
                    source="Scikit-Learn Documentation",
                    provider="scikit-learn",
                    implementation="sklearn.svm.SVR",
                    library="scikit-learn",
                    license="BSD-3-Clause",
                    documentation_url="https://scikit-learn.org"
                )
            ],
            registry_status=RegistryStatus.ACTIVE,
            record_version="1.0.0",
            registry_version="1.0.0"
        ),

        # =====================================================================
        # 5. DISTANCE-BASED METHODS
        # =====================================================================
        # 5.1 K-Nearest Neighbors Classifier
        AlgorithmCapabilityRecord(
            algorithm_id="ALG-SKLEARN-KNN",
            canonical_name="K-Nearest Neighbors Classifier",
            display_name="K-Nearest Neighbors (k-NN Classifier)",
            aliases=["KNN", "KNeighborsClassifier", "kNN", "ALG-SKLEARN-KNN-CLASSIFIER"],
            families=[AlgorithmFamily.DISTANCE_BASED, AlgorithmFamily.NEAREST_NEIGHBOR],
            subfamily="Instance-Based Learning",
            paradigms=[MLParadigm.SUPERVISED],
            supported_tasks=[
                TaskCapability.BINARY_CLASSIFICATION,
                TaskCapability.MULTICLASS_CLASSIFICATION,
                TaskCapability.MULTILABEL_CLASSIFICATION,
            ],
            modality_capabilities=ModalityCapabilities(
                native_modalities=[DataModality.TABULAR, DataModality.VECTOR],
                unsupported_modalities=[DataModality.IMAGE, DataModality.AUDIO, DataModality.VIDEO]
            ),
            feature_capabilities=FeatureTypeCapabilities(
                numerical_support=CapabilityState.SUPPORTED,
                categorical_support=CapabilityState.CONDITIONAL,
                categorical_requires_encoding=True,
                sparse_feature_support=CapabilityState.SUPPORTED,
                high_dimensional_support=CapabilityState.NOT_SUPPORTED,
                notes="Susceptible to the curse of dimensionality where Euclidean distances become uniform."
            ),
            preprocessing=PreprocessingCharacteristics(
                missing_value_behavior=MissingValueBehavior.REQUIRES_IMPUTATION,
                scaling_requirement=ScalingRequirement.REQUIRED,
                normalization_requirement=NormalizationRequirement.RECOMMENDED,
                scaling_notes="Euclidean/Minkowski metrics are dominated by features with large numeric scales."
            ),
            output_characteristics=OutputCharacteristics(
                probability_support=CapabilityState.SUPPORTED,
                decision_function_support=CapabilityState.NOT_SUPPORTED,
                calibrated_probability_native=False,
                calibration_notes="Neighborhood class proportions produce coarse step probabilities."
            ),
            multi_target_capabilities=MultiTargetCapabilities(
                binary_classification=CapabilityState.SUPPORTED,
                multiclass_classification=CapabilityState.SUPPORTED,
                multilabel_classification=CapabilityState.SUPPORTED
            ),
            imbalance_capabilities=ImbalanceCapabilities(
                sample_weight_support=CapabilityState.NOT_SUPPORTED
            ),
            interpretability=InterpretabilityCharacteristics(
                inherently_interpretable=True,
                local_explanation_support=True,
                feature_importance_type="NONE_INSTANCE_BASED"
            ),
            explainability_compatibility=ExplainabilityMethodsCompatibility(
                shap_compatibility=CapabilityState.SUPPORTED,
                lime_compatibility=CapabilityState.SUPPORTED,
                kernel_explainer=CapabilityState.SUPPORTED
            ),
            computational=ComputationalCharacteristics(
                training_time_complexity="O(1) (Lazy Learning)",
                inference_time_complexity="O(n_samples * n_features)",
                memory_scaling="LINEAR",
                parallelizable=CapabilityState.SUPPORTED,
                cpu_support=CapabilityState.SUPPORTED,
                gpu_support=CapabilityState.UNKNOWN
            ),
            requirements=[
                AlgorithmRequirement(
                    requirement_id="REQ-KNN-SCALED",
                    category=RequirementCategory.DATA_TYPE,
                    name="Standardized Numeric Features",
                    description="Numeric features standardized to zero mean and unit variance."
                )
            ],
            constraints=[
                AlgorithmConstraint(
                    constraint_id="CON-KNN-INFERENCE-LATENCY",
                    category=ConstraintCategory.COMPUTATIONAL,
                    description="Query evaluation requires distance calculation against stored training instances.",
                    severity=ConstraintSeverity.IMPORTANT
                )
            ],
            contraindications=[
                AlgorithmContraindication(
                    contraindication_id="CTRA-KNN-HIGH-DIM",
                    condition="HIGH_DIMENSIONAL_SPARSE",
                    rationale="Curse of dimensionality degrades nearest neighbor distance discrimination."
                )
            ],
            limitations=[
                AlgorithmLimitation(
                    limitation_id="LIM-KNN-INFERENCE-COST",
                    category=ConstraintCategory.COMPUTATIONAL,
                    description="High inference cost and memory requirements on large sample sizes.",
                    severity=ConstraintSeverity.IMPORTANT
                )
            ],
            implementations=[
                AlgorithmImplementationRecord(
                    implementation_id="IMPL-SKL-KNN",
                    algorithm_id="ALG-SKLEARN-KNN",
                    provider="scikit-learn",
                    library="sklearn.neighbors",
                    library_version="1.4+",
                    implementation_name="KNeighborsClassifier",
                    documentation_url="https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html"
                )
            ],
            evidence=[
                AlgorithmEvidence(
                    evidence_id="EVI-KNN-COVER-HART",
                    algorithm_id="ALG-SKLEARN-KNN",
                    implementation_id="IMPL-SKL-KNN",
                    claim_type="CAPABILITY",
                    claim_key="nonparametric_classification",
                    observed_value="Nearest neighbor pattern classification provides asymptotic error bound at most twice Bayes probability of error.",
                    normalized_value="SUPPORTED",
                    source_type=SourceType.PEER_REVIEWED_PAPER,
                    source_url="https://doi.org/10.1109/TIT.1967.1053964",
                    source_title="Cover, T., & Hart, P. (1967). Nearest neighbor pattern classification. IEEE TIT, 13(1), 21-27.",
                    evidence_strength=EvidenceStrength.DIRECT
                )
            ],
            provenance=[
                AlgorithmProvenance(
                    provenance_id="PROV-KNN-ORIGIN",
                    source="Scikit-Learn Documentation",
                    provider="scikit-learn",
                    implementation="sklearn.neighbors.KNeighborsClassifier",
                    library="scikit-learn",
                    license="BSD-3-Clause",
                    documentation_url="https://scikit-learn.org"
                )
            ],
            registry_status=RegistryStatus.ACTIVE,
            record_version="1.0.0",
            registry_version="1.0.0"
        ),

        # =====================================================================
        # 6. NAIVE BAYES
        # =====================================================================
        # 6.1 Gaussian Naive Bayes
        AlgorithmCapabilityRecord(
            algorithm_id="ALG-SKLEARN-GAUSSIAN-NB",
            canonical_name="Gaussian Naive Bayes",
            display_name="Gaussian Naive Bayes (Continuous Gaussian Likelihood)",
            aliases=["GaussianNB", "GNB"],
            families=[AlgorithmFamily.NAIVE_BAYES, AlgorithmFamily.PROBABILISTIC],
            subfamily="Bayesian Classifiers",
            paradigms=[MLParadigm.SUPERVISED],
            supported_tasks=[
                TaskCapability.BINARY_CLASSIFICATION,
                TaskCapability.MULTICLASS_CLASSIFICATION,
            ],
            modality_capabilities=ModalityCapabilities(
                native_modalities=[DataModality.TABULAR, DataModality.VECTOR],
                unsupported_modalities=[DataModality.IMAGE, DataModality.AUDIO, DataModality.VIDEO]
            ),
            feature_capabilities=FeatureTypeCapabilities(
                numerical_support=CapabilityState.SUPPORTED,
                categorical_support=CapabilityState.NOT_SUPPORTED,
                categorical_requires_encoding=True,
                sparse_feature_support=CapabilityState.NOT_SUPPORTED,
                high_dimensional_support=CapabilityState.SUPPORTED,
                notes="Assumes continuous Gaussian-distributed feature likelihoods."
            ),
            preprocessing=PreprocessingCharacteristics(
                missing_value_behavior=MissingValueBehavior.REQUIRES_IMPUTATION,
                scaling_requirement=ScalingRequirement.NOT_REQUIRED,
                normalization_requirement=NormalizationRequirement.RECOMMENDED,
                scaling_notes="Mean and variance are estimated per feature; benefits from Gaussian normality."
            ),
            output_characteristics=OutputCharacteristics(
                probability_support=CapabilityState.SUPPORTED,
                decision_function_support=CapabilityState.NOT_SUPPORTED,
                calibrated_probability_native=False,
                calibration_required_for_reliable_probability=True,
                calibration_notes="Independence assumption pushes predicted posterior probabilities toward 0 and 1."
            ),
            multi_target_capabilities=MultiTargetCapabilities(
                binary_classification=CapabilityState.SUPPORTED,
                multiclass_classification=CapabilityState.SUPPORTED
            ),
            imbalance_capabilities=ImbalanceCapabilities(
                sample_weight_support=CapabilityState.SUPPORTED
            ),
            interpretability=InterpretabilityCharacteristics(
                inherently_interpretable=True,
                feature_importance_type="FEATURE_MEANS_AND_VARIANCES"
            ),
            explainability_compatibility=ExplainabilityMethodsCompatibility(
                shap_compatibility=CapabilityState.SUPPORTED,
                lime_compatibility=CapabilityState.SUPPORTED
            ),
            computational=ComputationalCharacteristics(
                training_time_complexity="O(n_samples * n_features)",
                inference_time_complexity="O(n_classes * n_features)",
                memory_scaling="LINEAR",
                parallelizable=CapabilityState.SUPPORTED,
                cpu_support=CapabilityState.SUPPORTED,
                gpu_support=CapabilityState.UNKNOWN,
                incremental_training=CapabilityState.SUPPORTED
            ),
            requirements=[
                AlgorithmRequirement(
                    requirement_id="REQ-GNB-NUMERIC",
                    category=RequirementCategory.DATA_TYPE,
                    name="Continuous Numerical Matrix",
                    description="Features must be continuous real values."
                )
            ],
            constraints=[
                AlgorithmConstraint(
                    constraint_id="CON-GNB-INDEPENDENCE",
                    category=ConstraintCategory.ASSUMPTION,
                    description="Assumes conditional independence between every pair of features given the class label.",
                    severity=ConstraintSeverity.IMPORTANT
                )
            ],
            contraindications=[
                AlgorithmContraindication(
                    contraindication_id="CTRA-GNB-CORRELATED",
                    condition="HIGHLY_CORRELATED_FEATURES",
                    rationale="Strong feature covariance violates the naive conditional independence assumption."
                )
            ],
            limitations=[
                AlgorithmLimitation(
                    limitation_id="LIM-GNB-CALIBRATION",
                    category=ConstraintCategory.OUTPUT,
                    description="Probabilities are poorly calibrated due to feature independence assumption.",
                    severity=ConstraintSeverity.IMPORTANT
                )
            ],
            implementations=[
                AlgorithmImplementationRecord(
                    implementation_id="IMPL-SKL-GAUSSIAN-NB",
                    algorithm_id="ALG-SKLEARN-GAUSSIAN-NB",
                    provider="scikit-learn",
                    library="sklearn.naive_bayes",
                    library_version="1.4+",
                    implementation_name="GaussianNB",
                    documentation_url="https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.GaussianNB.html"
                )
            ],
            evidence=[
                AlgorithmEvidence(
                    evidence_id="EVI-GNB-SKL-DOCS",
                    algorithm_id="ALG-SKLEARN-GAUSSIAN-NB",
                    implementation_id="IMPL-SKL-GAUSSIAN-NB",
                    claim_type="CAPABILITY",
                    claim_key="gaussian_likelihood",
                    observed_value="Gaussian Naive Bayes implements classification assuming feature likelihood is Gaussian distributed.",
                    normalized_value="SUPPORTED",
                    source_type=SourceType.OFFICIAL_LIBRARY_DOCUMENTATION,
                    source_url="https://scikit-learn.org/stable/modules/naive_bayes.html#gaussian-naive-bayes",
                    source_title="Scikit-Learn Gaussian Naive Bayes Documentation",
                    evidence_strength=EvidenceStrength.DIRECT
                )
            ],
            provenance=[
                AlgorithmProvenance(
                    provenance_id="PROV-GNB-ORIGIN",
                    source="Scikit-Learn Documentation",
                    provider="scikit-learn",
                    implementation="sklearn.naive_bayes.GaussianNB",
                    library="scikit-learn",
                    license="BSD-3-Clause",
                    documentation_url="https://scikit-learn.org"
                )
            ],
            registry_status=RegistryStatus.ACTIVE,
            record_version="1.0.0",
            registry_version="1.0.0"
        ),

        # 6.2 Multinomial Naive Bayes
        AlgorithmCapabilityRecord(
            algorithm_id="ALG-SKLEARN-MULTINOMIAL-NB",
            canonical_name="Multinomial Naive Bayes",
            display_name="Multinomial Naive Bayes (Count Data Classifier)",
            aliases=["MultinomialNB", "MNB"],
            families=[AlgorithmFamily.NAIVE_BAYES, AlgorithmFamily.PROBABILISTIC],
            subfamily="Bayesian Classifiers",
            paradigms=[MLParadigm.SUPERVISED],
            supported_tasks=[
                TaskCapability.BINARY_CLASSIFICATION,
                TaskCapability.MULTICLASS_CLASSIFICATION,
            ],
            modality_capabilities=ModalityCapabilities(
                native_modalities=[DataModality.TABULAR, DataModality.VECTOR],
                derived_modalities=[DataModality.TEXT],
                unsupported_modalities=[DataModality.IMAGE, DataModality.AUDIO, DataModality.VIDEO],
                notes="Specifically suited for discrete feature count occurrences (e.g. text word counts)."
            ),
            feature_capabilities=FeatureTypeCapabilities(
                numerical_support=CapabilityState.SUPPORTED,
                categorical_support=CapabilityState.NOT_SUPPORTED,
                sparse_feature_support=CapabilityState.SUPPORTED,
                high_dimensional_support=CapabilityState.SUPPORTED
            ),
            preprocessing=PreprocessingCharacteristics(
                missing_value_behavior=MissingValueBehavior.REQUIRES_IMPUTATION,
                scaling_requirement=ScalingRequirement.NOT_REQUIRED,
                normalization_requirement=NormalizationRequirement.NOT_REQUIRED,
                scaling_notes="Requires non-negative counts or frequencies (e.g. TF-IDF or count vectors)."
            ),
            output_characteristics=OutputCharacteristics(
                probability_support=CapabilityState.SUPPORTED,
                decision_function_support=CapabilityState.NOT_SUPPORTED,
                calibrated_probability_native=False
            ),
            multi_target_capabilities=MultiTargetCapabilities(
                binary_classification=CapabilityState.SUPPORTED,
                multiclass_classification=CapabilityState.SUPPORTED
            ),
            imbalance_capabilities=ImbalanceCapabilities(
                sample_weight_support=CapabilityState.SUPPORTED
            ),
            interpretability=InterpretabilityCharacteristics(
                inherently_interpretable=True,
                feature_importance_type="LOG_FEATURE_PROBABILITIES"
            ),
            explainability_compatibility=ExplainabilityMethodsCompatibility(
                shap_compatibility=CapabilityState.SUPPORTED,
                lime_compatibility=CapabilityState.SUPPORTED
            ),
            computational=ComputationalCharacteristics(
                training_time_complexity="O(n_samples * n_features)",
                inference_time_complexity="O(n_classes * n_features)",
                memory_scaling="LINEAR",
                parallelizable=CapabilityState.SUPPORTED,
                cpu_support=CapabilityState.SUPPORTED,
                gpu_support=CapabilityState.UNKNOWN,
                incremental_training=CapabilityState.SUPPORTED
            ),
            requirements=[
                AlgorithmRequirement(
                    requirement_id="REQ-MNB-NONNEGATIVE",
                    category=RequirementCategory.DATA_TYPE,
                    name="Non-negative Counts/Frequencies",
                    description="Input X must contain non-negative numbers (counts, tf-idf)."
                )
            ],
            constraints=[
                AlgorithmConstraint(
                    constraint_id="CON-MNB-NONNEGATIVE",
                    category=ConstraintCategory.DATA_REQUIREMENT,
                    description="Input values cannot be negative.",
                    severity=ConstraintSeverity.CRITICAL
                )
            ],
            contraindications=[
                AlgorithmContraindication(
                    contraindication_id="CTRA-MNB-NEGATIVE",
                    condition="NEGATIVE_FEATURE_VALUES",
                    rationale="Multinomial likelihood assumes non-negative count/frequency distributions."
                )
            ],
            limitations=[
                AlgorithmLimitation(
                    limitation_id="LIM-MNB-ASSUMPTION",
                    category=ConstraintCategory.ASSUMPTION,
                    description="Assumes multinomial distribution over discrete token events.",
                    severity=ConstraintSeverity.INFORMATIONAL
                )
            ],
            implementations=[
                AlgorithmImplementationRecord(
                    implementation_id="IMPL-SKL-MULTINOMIAL-NB",
                    algorithm_id="ALG-SKLEARN-MULTINOMIAL-NB",
                    provider="scikit-learn",
                    library="sklearn.naive_bayes",
                    library_version="1.4+",
                    implementation_name="MultinomialNB",
                    documentation_url="https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.MultinomialNB.html"
                )
            ],
            evidence=[
                AlgorithmEvidence(
                    evidence_id="EVI-MNB-SKL-DOCS",
                    algorithm_id="ALG-SKLEARN-MULTINOMIAL-NB",
                    implementation_id="IMPL-SKL-MULTINOMIAL-NB",
                    claim_type="CAPABILITY",
                    claim_key="multinomial_counts",
                    observed_value="MultinomialNB implements the naive Bayes algorithm for multinomially distributed data, often used in text classification.",
                    normalized_value="SUPPORTED",
                    source_type=SourceType.OFFICIAL_LIBRARY_DOCUMENTATION,
                    source_url="https://scikit-learn.org/stable/modules/naive_bayes.html#multinomial-naive-bayes",
                    source_title="Scikit-Learn MultinomialNB Guide",
                    evidence_strength=EvidenceStrength.DIRECT
                )
            ],
            provenance=[
                AlgorithmProvenance(
                    provenance_id="PROV-MNB-ORIGIN",
                    source="Scikit-Learn Documentation",
                    provider="scikit-learn",
                    implementation="sklearn.naive_bayes.MultinomialNB",
                    library="scikit-learn",
                    license="BSD-3-Clause",
                    documentation_url="https://scikit-learn.org"
                )
            ],
            registry_status=RegistryStatus.ACTIVE,
            record_version="1.0.0",
            registry_version="1.0.0"
        ),

        # =====================================================================
        # 7. CLUSTERING
        # =====================================================================
        # 7.1 K-Means
        AlgorithmCapabilityRecord(
            algorithm_id="ALG-SKLEARN-KMEANS",
            canonical_name="K-Means Clustering",
            display_name="K-Means (Lloyd / Elkan Clustering)",
            aliases=["KMeans", "k-Means", "LloydClustering"],
            families=[AlgorithmFamily.CLUSTERING, AlgorithmFamily.DISTANCE_BASED],
            subfamily="Centroid-Based Clustering",
            paradigms=[MLParadigm.UNSUPERVISED],
            supported_tasks=[
                TaskCapability.CLUSTERING,
                TaskCapability.DIMENSIONALITY_REDUCTION,
                TaskCapability.REPRESENTATION_LEARNING,
            ],
            modality_capabilities=ModalityCapabilities(
                native_modalities=[DataModality.TABULAR, DataModality.VECTOR],
                unsupported_modalities=[DataModality.IMAGE, DataModality.AUDIO, DataModality.VIDEO]
            ),
            feature_capabilities=FeatureTypeCapabilities(
                numerical_support=CapabilityState.SUPPORTED,
                categorical_support=CapabilityState.NOT_SUPPORTED,
                categorical_requires_encoding=True,
                sparse_feature_support=CapabilityState.SUPPORTED,
                high_dimensional_support=CapabilityState.CONDITIONAL,
                notes="Computes mean centers; discrete categoricals require continuous one-hot or embedding representations."
            ),
            preprocessing=PreprocessingCharacteristics(
                missing_value_behavior=MissingValueBehavior.REQUIRES_IMPUTATION,
                scaling_requirement=ScalingRequirement.REQUIRED,
                normalization_requirement=NormalizationRequirement.RECOMMENDED,
                scaling_notes="Euclidean distance minimization assumes isotropic scaled variance."
            ),
            output_characteristics=OutputCharacteristics(
                probability_support=CapabilityState.NOT_SUPPORTED,
                decision_function_support=CapabilityState.NOT_SUPPORTED,
                calibrated_probability_native=False
            ),
            multi_target_capabilities=MultiTargetCapabilities(),
            imbalance_capabilities=ImbalanceCapabilities(
                sample_weight_support=CapabilityState.SUPPORTED
            ),
            interpretability=InterpretabilityCharacteristics(
                inherently_interpretable=True,
                feature_importance_type="CLUSTER_CENTROIDS"
            ),
            explainability_compatibility=ExplainabilityMethodsCompatibility(
                shap_compatibility=CapabilityState.CONDITIONAL,
                lime_compatibility=CapabilityState.CONDITIONAL
            ),
            computational=ComputationalCharacteristics(
                training_time_complexity="O(n_iterations * n_clusters * n_samples * n_features)",
                inference_time_complexity="O(n_clusters * n_features)",
                memory_scaling="LINEAR",
                parallelizable=CapabilityState.SUPPORTED,
                cpu_support=CapabilityState.SUPPORTED,
                gpu_support=CapabilityState.UNKNOWN
            ),
            requirements=[
                AlgorithmRequirement(
                    requirement_id="REQ-KM-K-SPECIFIED",
                    category=RequirementCategory.HYPERPARAMETER,
                    name="Pre-specified Cluster Count k",
                    description="User or search must supply integer n_clusters."
                )
            ],
            constraints=[
                AlgorithmConstraint(
                    constraint_id="CON-KM-SPHERICAL",
                    category=ConstraintCategory.ASSUMPTION,
                    description="Assumes spherical, convex cluster geometries of similar variance.",
                    severity=ConstraintSeverity.IMPORTANT
                )
            ],
            contraindications=[
                AlgorithmContraindication(
                    contraindication_id="CTRA-KM-NONCONVEX",
                    condition="NON_CONVEX_MANIFOLDS",
                    rationale="K-Means cannot segment arbitrary non-convex or concentric cluster shapes."
                )
            ],
            limitations=[
                AlgorithmLimitation(
                    limitation_id="LIM-KM-LOCAL-MINIMA",
                    category=ConstraintCategory.COMPUTATIONAL,
                    description="Sensitive to initial centroid seeding (mitigated by k-means++).",
                    severity=ConstraintSeverity.INFORMATIONAL
                )
            ],
            implementations=[
                AlgorithmImplementationRecord(
                    implementation_id="IMPL-SKL-KMEANS",
                    algorithm_id="ALG-SKLEARN-KMEANS",
                    provider="scikit-learn",
                    library="sklearn.cluster",
                    library_version="1.4+",
                    implementation_name="KMeans",
                    documentation_url="https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html"
                )
            ],
            evidence=[
                AlgorithmEvidence(
                    evidence_id="EVI-KM-LLOYD",
                    algorithm_id="ALG-SKLEARN-KMEANS",
                    implementation_id="IMPL-SKL-KMEANS",
                    claim_type="CAPABILITY",
                    claim_key="lloyd_algorithm",
                    observed_value="K-Means clusters data by separating samples in n groups of equal variance, minimizing inertia.",
                    normalized_value="SUPPORTED",
                    source_type=SourceType.PEER_REVIEWED_PAPER,
                    source_url="https://doi.org/10.1109/TIT.1982.1056489",
                    source_title="Lloyd, S. (1982). Least squares quantization in PCM. IEEE TIT, 28(2), 129-137.",
                    evidence_strength=EvidenceStrength.DIRECT
                )
            ],
            provenance=[
                AlgorithmProvenance(
                    provenance_id="PROV-KM-ORIGIN",
                    source="Scikit-Learn Documentation",
                    provider="scikit-learn",
                    implementation="sklearn.cluster.KMeans",
                    library="scikit-learn",
                    license="BSD-3-Clause",
                    documentation_url="https://scikit-learn.org"
                )
            ],
            registry_status=RegistryStatus.ACTIVE,
            record_version="1.0.0",
            registry_version="1.0.0"
        ),

        # 7.2 DBSCAN
        AlgorithmCapabilityRecord(
            algorithm_id="ALG-SKLEARN-DBSCAN",
            canonical_name="DBSCAN",
            display_name="Density-Based Spatial Clustering of Applications with Noise",
            aliases=["DBSCAN", "DensityClustering"],
            families=[AlgorithmFamily.CLUSTERING],
            subfamily="Density-Based Clustering",
            paradigms=[MLParadigm.UNSUPERVISED],
            supported_tasks=[
                TaskCapability.CLUSTERING,
                TaskCapability.ANOMALY_DETECTION
            ],
            modality_capabilities=ModalityCapabilities(
                native_modalities=[DataModality.TABULAR, DataModality.VECTOR, DataModality.SPATIAL],
                unsupported_modalities=[DataModality.IMAGE, DataModality.AUDIO, DataModality.VIDEO]
            ),
            feature_capabilities=FeatureTypeCapabilities(
                numerical_support=CapabilityState.SUPPORTED,
                categorical_support=CapabilityState.NOT_SUPPORTED,
                sparse_feature_support=CapabilityState.SUPPORTED,
                high_dimensional_support=CapabilityState.NOT_SUPPORTED
            ),
            preprocessing=PreprocessingCharacteristics(
                missing_value_behavior=MissingValueBehavior.REQUIRES_IMPUTATION,
                scaling_requirement=ScalingRequirement.REQUIRED,
                normalization_requirement=NormalizationRequirement.RECOMMENDED,
                scaling_notes="Epsilon neighborhood radius assumes scaled spatial metrics."
            ),
            output_characteristics=OutputCharacteristics(
                probability_support=CapabilityState.NOT_SUPPORTED,
                decision_function_support=CapabilityState.NOT_SUPPORTED,
                calibrated_probability_native=False
            ),
            multi_target_capabilities=MultiTargetCapabilities(),
            imbalance_capabilities=ImbalanceCapabilities(
                sample_weight_support=CapabilityState.SUPPORTED
            ),
            interpretability=InterpretabilityCharacteristics(
                inherently_interpretable=True,
                feature_importance_type="CORE_BORDER_NOISE_POINTS"
            ),
            explainability_compatibility=ExplainabilityMethodsCompatibility(),
            computational=ComputationalCharacteristics(
                training_time_complexity="O(n_samples * log(n_samples)) to O(n_samples^2)",
                inference_time_complexity="O(n_samples) (Transductive/Non-predictive)",
                memory_scaling="LINEAR",
                parallelizable=CapabilityState.SUPPORTED,
                cpu_support=CapabilityState.SUPPORTED,
                gpu_support=CapabilityState.UNKNOWN
            ),
            requirements=[
                AlgorithmRequirement(
                    requirement_id="REQ-DBSCAN-PARAMS",
                    category=RequirementCategory.HYPERPARAMETER,
                    name="Eps and Min_samples",
                    description="Requires neighborhood radius eps and core threshold min_samples."
                )
            ],
            constraints=[
                AlgorithmConstraint(
                    constraint_id="CON-DBSCAN-CONSTANT-DENSITY",
                    category=ConstraintCategory.ASSUMPTION,
                    description="Assumes homogeneous cluster density throughout feature space.",
                    severity=ConstraintSeverity.IMPORTANT
                )
            ],
            contraindications=[
                AlgorithmContraindication(
                    contraindication_id="CTRA-DBSCAN-VARYING-DENSITY",
                    condition="MULTISCALE_VARYING_DENSITY",
                    rationale="Single global eps cannot capture clusters with varying densities."
                )
            ],
            limitations=[
                AlgorithmLimitation(
                    limitation_id="LIM-DBSCAN-NONPREDICTIVE",
                    category=ConstraintCategory.DEPLOYMENT,
                    description="Transductive algorithm: does not support predict() on new unseen points in standard sklearn.",
                    severity=ConstraintSeverity.IMPORTANT
                )
            ],
            implementations=[
                AlgorithmImplementationRecord(
                    implementation_id="IMPL-SKL-DBSCAN",
                    algorithm_id="ALG-SKLEARN-DBSCAN",
                    provider="scikit-learn",
                    library="sklearn.cluster",
                    library_version="1.4+",
                    implementation_name="DBSCAN",
                    documentation_url="https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html"
                )
            ],
            evidence=[
                AlgorithmEvidence(
                    evidence_id="EVI-DBSCAN-ESTER",
                    algorithm_id="ALG-SKLEARN-DBSCAN",
                    implementation_id="IMPL-SKL-DBSCAN",
                    claim_type="CAPABILITY",
                    claim_key="density_based_clustering",
                    observed_value="DBSCAN finds core samples of high density and expands clusters from them. Good for arbitrary cluster geometries and noise detection.",
                    normalized_value="SUPPORTED",
                    source_type=SourceType.PEER_REVIEWED_PAPER,
                    source_url="https://dl.acm.org/doi/10.5555/3001460.3001507",
                    source_title="Ester, M. et al. (1996). A density-based algorithm for discovering clusters in large spatial databases with noise. KDD.",
                    evidence_strength=EvidenceStrength.DIRECT
                )
            ],
            provenance=[
                AlgorithmProvenance(
                    provenance_id="PROV-DBSCAN-ORIGIN",
                    source="Scikit-Learn Documentation",
                    provider="scikit-learn",
                    implementation="sklearn.cluster.DBSCAN",
                    library="scikit-learn",
                    license="BSD-3-Clause",
                    documentation_url="https://scikit-learn.org"
                )
            ],
            registry_status=RegistryStatus.ACTIVE,
            record_version="1.0.0",
            registry_version="1.0.0"
        ),

        # 7.3 Agglomerative Clustering
        AlgorithmCapabilityRecord(
            algorithm_id="ALG-SKLEARN-AGGLOMERATIVE",
            canonical_name="Agglomerative Clustering",
            display_name="Hierarchical Agglomerative Clustering",
            aliases=["AgglomerativeClustering", "HAC", "HierarchicalClustering"],
            families=[AlgorithmFamily.CLUSTERING],
            subfamily="Hierarchical Clustering",
            paradigms=[MLParadigm.UNSUPERVISED],
            supported_tasks=[
                TaskCapability.CLUSTERING,
            ],
            modality_capabilities=ModalityCapabilities(
                native_modalities=[DataModality.TABULAR, DataModality.VECTOR],
                unsupported_modalities=[DataModality.IMAGE, DataModality.AUDIO, DataModality.VIDEO]
            ),
            feature_capabilities=FeatureTypeCapabilities(
                numerical_support=CapabilityState.SUPPORTED,
                categorical_support=CapabilityState.NOT_SUPPORTED,
                sparse_feature_support=CapabilityState.CONDITIONAL,
                high_dimensional_support=CapabilityState.CONDITIONAL
            ),
            preprocessing=PreprocessingCharacteristics(
                missing_value_behavior=MissingValueBehavior.REQUIRES_IMPUTATION,
                scaling_requirement=ScalingRequirement.REQUIRED,
                normalization_requirement=NormalizationRequirement.RECOMMENDED
            ),
            output_characteristics=OutputCharacteristics(
                probability_support=CapabilityState.NOT_SUPPORTED,
                decision_function_support=CapabilityState.NOT_SUPPORTED,
                calibrated_probability_native=False
            ),
            multi_target_capabilities=MultiTargetCapabilities(),
            computational=ComputationalCharacteristics(
                training_time_complexity="O(n_samples^2 * log(n_samples)) to O(n_samples^3)",
                inference_time_complexity="O(n_samples) (Transductive)",
                memory_scaling="QUADRATIC",
                parallelizable=CapabilityState.CONDITIONAL,
                cpu_support=CapabilityState.SUPPORTED,
                gpu_support=CapabilityState.UNKNOWN
            ),
            requirements=[
                AlgorithmRequirement(
                    requirement_id="REQ-HAC-NUMERIC",
                    category=RequirementCategory.DATA_TYPE,
                    name="Continuous Numerical Matrix",
                    description="Requires scaled numerical features or precomputed distance matrix."
                )
            ],
            constraints=[
                AlgorithmConstraint(
                    constraint_id="CON-HAC-MEMORY",
                    category=ConstraintCategory.SCALABILITY,
                    description="Distance matrix storage scales quadratically O(N^2) with sample count.",
                    severity=ConstraintSeverity.IMPORTANT
                )
            ],
            contraindications=[
                AlgorithmContraindication(
                    contraindication_id="CTRA-HAC-LARGE-SCALE",
                    condition="MASSIVE_DATASET",
                    rationale="Quadratic memory complexity causes out-of-memory errors on large sample sets without connectivity graphs."
                )
            ],
            limitations=[
                AlgorithmLimitation(
                    limitation_id="LIM-HAC-IRREVERSIBLE",
                    category=ConstraintCategory.COMPUTATIONAL,
                    description="Bottom-up greedy merging decisions cannot be undone at subsequent stages.",
                    severity=ConstraintSeverity.INFORMATIONAL
                )
            ],
            implementations=[
                AlgorithmImplementationRecord(
                    implementation_id="IMPL-SKL-AGGLOMERATIVE",
                    algorithm_id="ALG-SKLEARN-AGGLOMERATIVE",
                    provider="scikit-learn",
                    library="sklearn.cluster",
                    library_version="1.4+",
                    implementation_name="AgglomerativeClustering",
                    documentation_url="https://scikit-learn.org/stable/modules/generated/sklearn.cluster.AgglomerativeClustering.html"
                )
            ],
            evidence=[
                AlgorithmEvidence(
                    evidence_id="EVI-HAC-SKL-DOCS",
                    algorithm_id="ALG-SKLEARN-AGGLOMERATIVE",
                    implementation_id="IMPL-SKL-AGGLOMERATIVE",
                    claim_type="CAPABILITY",
                    claim_key="hierarchical_clustering",
                    observed_value="Recursively merges pair of clusters that minimally increases linkage distance (Ward, complete, average, single).",
                    normalized_value="SUPPORTED",
                    source_type=SourceType.OFFICIAL_LIBRARY_DOCUMENTATION,
                    source_url="https://scikit-learn.org/stable/modules/clustering.html#hierarchical-clustering",
                    source_title="Scikit-Learn Hierarchical Clustering Guide",
                    evidence_strength=EvidenceStrength.DIRECT
                )
            ],
            provenance=[
                AlgorithmProvenance(
                    provenance_id="PROV-HAC-ORIGIN",
                    source="Scikit-Learn Documentation",
                    provider="scikit-learn",
                    implementation="sklearn.cluster.AgglomerativeClustering",
                    library="scikit-learn",
                    license="BSD-3-Clause",
                    documentation_url="https://scikit-learn.org"
                )
            ],
            registry_status=RegistryStatus.ACTIVE,
            record_version="1.0.0",
            registry_version="1.0.0"
        ),

        # =====================================================================
        # 8. DIMENSIONALITY REDUCTION
        # =====================================================================
        # 8.1 PCA
        AlgorithmCapabilityRecord(
            algorithm_id="ALG-SKLEARN-PCA",
            canonical_name="Principal Component Analysis",
            display_name="Principal Component Analysis (Linear PCA)",
            aliases=["PCA", "PrincipalComponents"],
            families=[AlgorithmFamily.DIMENSIONALITY_REDUCTION, AlgorithmFamily.LINEAR_MODELS],
            subfamily="Linear Decomposition",
            paradigms=[MLParadigm.UNSUPERVISED],
            supported_tasks=[
                TaskCapability.DIMENSIONALITY_REDUCTION,
                TaskCapability.REPRESENTATION_LEARNING,
            ],
            modality_capabilities=ModalityCapabilities(
                native_modalities=[DataModality.TABULAR, DataModality.VECTOR],
                unsupported_modalities=[DataModality.IMAGE, DataModality.AUDIO, DataModality.VIDEO]
            ),
            feature_capabilities=FeatureTypeCapabilities(
                numerical_support=CapabilityState.SUPPORTED,
                categorical_support=CapabilityState.NOT_SUPPORTED,
                sparse_feature_support=CapabilityState.NOT_SUPPORTED,
                high_dimensional_support=CapabilityState.SUPPORTED,
                notes="Requires dense centered float matrix (use TruncatedSVD for sparse)."
            ),
            preprocessing=PreprocessingCharacteristics(
                missing_value_behavior=MissingValueBehavior.REQUIRES_IMPUTATION,
                scaling_requirement=ScalingRequirement.REQUIRED,
                normalization_requirement=NormalizationRequirement.RECOMMENDED,
                scaling_notes="Features with large variances dominate the principal eigencomponents."
            ),
            output_characteristics=OutputCharacteristics(
                probability_support=CapabilityState.NOT_SUPPORTED,
                decision_function_support=CapabilityState.NOT_SUPPORTED,
                calibrated_probability_native=False
            ),
            multi_target_capabilities=MultiTargetCapabilities(),
            interpretability=InterpretabilityCharacteristics(
                inherently_interpretable=True,
                feature_importance_type="EXPLAINED_VARIANCE_RATIO"
            ),
            explainability_compatibility=ExplainabilityMethodsCompatibility(),
            computational=ComputationalCharacteristics(
                training_time_complexity="O(n_samples * n_features^2 + n_features^3)",
                inference_time_complexity="O(n_components * n_features)",
                memory_scaling="LINEAR",
                parallelizable=CapabilityState.SUPPORTED,
                cpu_support=CapabilityState.SUPPORTED,
                gpu_support=CapabilityState.UNKNOWN
            ),
            requirements=[
                AlgorithmRequirement(
                    requirement_id="REQ-PCA-DENSE",
                    category=RequirementCategory.DATA_TYPE,
                    name="Dense Scaled Continuous Matrix",
                    description="Input X must be dense numerical matrix with zero-mean centering."
                )
            ],
            constraints=[
                AlgorithmConstraint(
                    constraint_id="CON-PCA-LINEARITY",
                    category=ConstraintCategory.ASSUMPTION,
                    description="Captures linear correlations only; non-linear manifolds require non-linear projections.",
                    severity=ConstraintSeverity.INFORMATIONAL
                )
            ],
            contraindications=[
                AlgorithmContraindication(
                    contraindication_id="CTRA-PCA-SPARSE",
                    condition="SPARSE_MATRIX_INPUT",
                    rationale="Standard PCA requires mean-centering, which destroys matrix sparsity."
                )
            ],
            limitations=[
                AlgorithmLimitation(
                    limitation_id="LIM-PCA-ORTHOGONALITY",
                    category=ConstraintCategory.ASSUMPTION,
                    description="Forces orthogonal components which may not match natural generative factors.",
                    severity=ConstraintSeverity.INFORMATIONAL
                )
            ],
            implementations=[
                AlgorithmImplementationRecord(
                    implementation_id="IMPL-SKL-PCA",
                    algorithm_id="ALG-SKLEARN-PCA",
                    provider="scikit-learn",
                    library="sklearn.decomposition",
                    library_version="1.4+",
                    implementation_name="PCA",
                    documentation_url="https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html"
                )
            ],
            evidence=[
                AlgorithmEvidence(
                    evidence_id="EVI-PCA-PEARSON",
                    algorithm_id="ALG-SKLEARN-PCA",
                    implementation_id="IMPL-SKL-PCA",
                    claim_type="CAPABILITY",
                    claim_key="orthogonal_variance_maximization",
                    observed_value="Linear dimensionality reduction using Singular Value Decomposition of the data to project it to a lower dimensional space.",
                    normalized_value="SUPPORTED",
                    source_type=SourceType.PEER_REVIEWED_PAPER,
                    source_url="https://doi.org/10.1080/14786440109462720",
                    source_title="Pearson, K. (1901). On lines and planes of closest fit. Philosophical Magazine, 2(11), 559-572.",
                    evidence_strength=EvidenceStrength.DIRECT
                )
            ],
            provenance=[
                AlgorithmProvenance(
                    provenance_id="PROV-PCA-ORIGIN",
                    source="Scikit-Learn Documentation",
                    provider="scikit-learn",
                    implementation="sklearn.decomposition.PCA",
                    library="scikit-learn",
                    license="BSD-3-Clause",
                    documentation_url="https://scikit-learn.org"
                )
            ],
            registry_status=RegistryStatus.ACTIVE,
            record_version="1.0.0",
            registry_version="1.0.0"
        ),

        # 8.2 Truncated SVD
        AlgorithmCapabilityRecord(
            algorithm_id="ALG-SKLEARN-TRUNCATED-SVD",
            canonical_name="Truncated SVD",
            display_name="Truncated Singular Value Decomposition (LSA)",
            aliases=["TruncatedSVD", "LSA", "LatentSemanticAnalysis"],
            families=[AlgorithmFamily.DIMENSIONALITY_REDUCTION, AlgorithmFamily.LINEAR_MODELS],
            subfamily="Linear Decomposition",
            paradigms=[MLParadigm.UNSUPERVISED],
            supported_tasks=[
                TaskCapability.DIMENSIONALITY_REDUCTION,
                TaskCapability.REPRESENTATION_LEARNING,
            ],
            modality_capabilities=ModalityCapabilities(
                native_modalities=[DataModality.TABULAR, DataModality.VECTOR],
                derived_modalities=[DataModality.TEXT],
                unsupported_modalities=[DataModality.IMAGE, DataModality.AUDIO, DataModality.VIDEO],
                notes="Works directly on scipy.sparse matrices without centering."
            ),
            feature_capabilities=FeatureTypeCapabilities(
                numerical_support=CapabilityState.SUPPORTED,
                categorical_support=CapabilityState.NOT_SUPPORTED,
                sparse_feature_support=CapabilityState.SUPPORTED,
                high_dimensional_support=CapabilityState.SUPPORTED
            ),
            preprocessing=PreprocessingCharacteristics(
                missing_value_behavior=MissingValueBehavior.REQUIRES_IMPUTATION,
                scaling_requirement=ScalingRequirement.RECOMMENDED,
                normalization_requirement=NormalizationRequirement.RECOMMENDED
            ),
            output_characteristics=OutputCharacteristics(
                probability_support=CapabilityState.NOT_SUPPORTED,
                decision_function_support=CapabilityState.NOT_SUPPORTED,
                calibrated_probability_native=False
            ),
            multi_target_capabilities=MultiTargetCapabilities(),
            interpretability=InterpretabilityCharacteristics(
                inherently_interpretable=True,
                feature_importance_type="EXPLAINED_VARIANCE_RATIO"
            ),
            explainability_compatibility=ExplainabilityMethodsCompatibility(),
            computational=ComputationalCharacteristics(
                training_time_complexity="O(n_samples * n_features * n_components)",
                inference_time_complexity="O(n_components * n_features)",
                memory_scaling="LINEAR",
                parallelizable=CapabilityState.SUPPORTED,
                cpu_support=CapabilityState.SUPPORTED,
                gpu_support=CapabilityState.UNKNOWN
            ),
            requirements=[
                AlgorithmRequirement(
                    requirement_id="REQ-TSVD-SPARSE",
                    category=RequirementCategory.DATA_TYPE,
                    name="Sparse / Dense Numeric Matrix",
                    description="Supports CSR or CSC sparse matrices."
                )
            ],
            constraints=[
                AlgorithmConstraint(
                    constraint_id="CON-TSVD-NOCENTERING",
                    category=ConstraintCategory.ASSUMPTION,
                    description="Does not subtract column means, so components differ slightly from exact PCA.",
                    severity=ConstraintSeverity.INFORMATIONAL
                )
            ],
            contraindications=[],
            limitations=[
                AlgorithmLimitation(
                    limitation_id="LIM-TSVD-SIGN-AMBIGUITY",
                    category=ConstraintCategory.OUTPUT,
                    description="SVD components have arbitrary sign orientation.",
                    severity=ConstraintSeverity.INFORMATIONAL
                )
            ],
            implementations=[
                AlgorithmImplementationRecord(
                    implementation_id="IMPL-SKL-TRUNCATED-SVD",
                    algorithm_id="ALG-SKLEARN-TRUNCATED-SVD",
                    provider="scikit-learn",
                    library="sklearn.decomposition",
                    library_version="1.4+",
                    implementation_name="TruncatedSVD",
                    documentation_url="https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html"
                )
            ],
            evidence=[
                AlgorithmEvidence(
                    evidence_id="EVI-TSVD-SKL-DOCS",
                    algorithm_id="ALG-SKLEARN-TRUNCATED-SVD",
                    implementation_id="IMPL-SKL-TRUNCATED-SVD",
                    claim_type="CAPABILITY",
                    claim_key="sparse_svd",
                    observed_value="Dimensionality reduction using truncated SVD (aka LSA). Operates directly on scipy.sparse matrices.",
                    normalized_value="SUPPORTED",
                    source_type=SourceType.OFFICIAL_LIBRARY_DOCUMENTATION,
                    source_url="https://scikit-learn.org/stable/modules/decomposition.html#truncatedsvd",
                    source_title="Scikit-Learn TruncatedSVD Guide",
                    evidence_strength=EvidenceStrength.DIRECT
                )
            ],
            provenance=[
                AlgorithmProvenance(
                    provenance_id="PROV-TSVD-ORIGIN",
                    source="Scikit-Learn Documentation",
                    provider="scikit-learn",
                    implementation="sklearn.decomposition.TruncatedSVD",
                    library="scikit-learn",
                    license="BSD-3-Clause",
                    documentation_url="https://scikit-learn.org"
                )
            ],
            registry_status=RegistryStatus.ACTIVE,
            record_version="1.0.0",
            registry_version="1.0.0"
        ),

        # =====================================================================
        # 9. ANOMALY DETECTION
        # =====================================================================
        # 9.1 Isolation Forest
        AlgorithmCapabilityRecord(
            algorithm_id="ALG-SKLEARN-ISOLATION-FOREST",
            canonical_name="Isolation Forest",
            display_name="Isolation Forest (Tree Anomaly Detector)",
            aliases=["iForest", "IsolationForest"],
            families=[AlgorithmFamily.ANOMALY_DETECTION, AlgorithmFamily.TREE_BASED, AlgorithmFamily.ENSEMBLE],
            subfamily="Isolation Ensembles",
            paradigms=[MLParadigm.UNSUPERVISED],
            supported_tasks=[
                TaskCapability.ANOMALY_DETECTION,
            ],
            modality_capabilities=ModalityCapabilities(
                native_modalities=[DataModality.TABULAR, DataModality.VECTOR],
                unsupported_modalities=[DataModality.IMAGE, DataModality.AUDIO, DataModality.VIDEO]
            ),
            feature_capabilities=FeatureTypeCapabilities(
                numerical_support=CapabilityState.SUPPORTED,
                categorical_support=CapabilityState.CONDITIONAL,
                categorical_requires_encoding=True,
                sparse_feature_support=CapabilityState.SUPPORTED,
                high_dimensional_support=CapabilityState.SUPPORTED
            ),
            preprocessing=PreprocessingCharacteristics(
                missing_value_behavior=MissingValueBehavior.REQUIRES_IMPUTATION,
                scaling_requirement=ScalingRequirement.NOT_REQUIRED,
                normalization_requirement=NormalizationRequirement.NOT_REQUIRED,
                scaling_notes="Isolation depth across random splits is invariant to monotonic feature scaling."
            ),
            output_characteristics=OutputCharacteristics(
                probability_support=CapabilityState.NOT_SUPPORTED,
                decision_function_support=CapabilityState.SUPPORTED,
                calibrated_probability_native=False
            ),
            multi_target_capabilities=MultiTargetCapabilities(),
            imbalance_capabilities=ImbalanceCapabilities(
                sample_weight_support=CapabilityState.SUPPORTED
            ),
            interpretability=InterpretabilityCharacteristics(
                inherently_interpretable=False,
                feature_importance_support=False
            ),
            explainability_compatibility=ExplainabilityMethodsCompatibility(
                shap_compatibility=CapabilityState.SUPPORTED,
                lime_compatibility=CapabilityState.SUPPORTED,
                tree_explainer=CapabilityState.SUPPORTED
            ),
            computational=ComputationalCharacteristics(
                training_time_complexity="O(n_estimators * n_subsamples * log(n_subsamples))",
                inference_time_complexity="O(n_estimators * tree_depth)",
                memory_scaling="LINEAR",
                parallelizable=CapabilityState.SUPPORTED,
                cpu_support=CapabilityState.SUPPORTED,
                gpu_support=CapabilityState.UNKNOWN
            ),
            requirements=[
                AlgorithmRequirement(
                    requirement_id="REQ-IF-NUMERIC",
                    category=RequirementCategory.DATA_TYPE,
                    name="Numeric Matrix Representation",
                    description="Design matrix of float/int feature columns."
                )
            ],
            constraints=[
                AlgorithmConstraint(
                    constraint_id="CON-IF-CONTAMINATION",
                    category=ConstraintCategory.HYPERPARAMETER,
                    description="Contamination parameter specifies expected anomaly proportion for binary thresholding.",
                    severity=ConstraintSeverity.INFORMATIONAL
                )
            ],
            contraindications=[],
            limitations=[
                AlgorithmLimitation(
                    limitation_id="LIM-IF-AXIS-SPLIT",
                    category=ConstraintCategory.ASSUMPTION,
                    description="Axis-aligned random cuts can produce artifacts in complex multi-modal density regions (extended iForest addresses this).",
                    severity=ConstraintSeverity.INFORMATIONAL
                )
            ],
            implementations=[
                AlgorithmImplementationRecord(
                    implementation_id="IMPL-SKL-ISOLATION-FOREST",
                    algorithm_id="ALG-SKLEARN-ISOLATION-FOREST",
                    provider="scikit-learn",
                    library="sklearn.ensemble",
                    library_version="1.4+",
                    implementation_name="IsolationForest",
                    documentation_url="https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html"
                )
            ],
            evidence=[
                AlgorithmEvidence(
                    evidence_id="EVI-IF-LIU-2008",
                    algorithm_id="ALG-SKLEARN-ISOLATION-FOREST",
                    implementation_id="IMPL-SKL-ISOLATION-FOREST",
                    claim_type="CAPABILITY",
                    claim_key="path_length_isolation",
                    observed_value="Isolation Forest isolates anomalies instead of profiling normal data points, yielding sub-sampling linear time complexity.",
                    normalized_value="SUPPORTED",
                    source_type=SourceType.PEER_REVIEWED_PAPER,
                    source_url="https://doi.org/10.1109/ICDM.2008.17",
                    source_title="Liu, F. T., Ting, K. M., & Zhou, Z. H. (2008). Isolation Forest. ICDM.",
                    evidence_strength=EvidenceStrength.DIRECT
                )
            ],
            provenance=[
                AlgorithmProvenance(
                    provenance_id="PROV-IF-ORIGIN",
                    source="Scikit-Learn Documentation",
                    provider="scikit-learn",
                    implementation="sklearn.ensemble.IsolationForest",
                    library="scikit-learn",
                    license="BSD-3-Clause",
                    documentation_url="https://scikit-learn.org"
                )
            ],
            registry_status=RegistryStatus.ACTIVE,
            record_version="1.0.0",
            registry_version="1.0.0"
        ),

        # 9.2 Local Outlier Factor (LOF)
        AlgorithmCapabilityRecord(
            algorithm_id="ALG-SKLEARN-LOF",
            canonical_name="Local Outlier Factor",
            display_name="Local Outlier Factor (Density-based Anomaly Detector)",
            aliases=["LOF", "LocalOutlierFactor"],
            families=[AlgorithmFamily.ANOMALY_DETECTION, AlgorithmFamily.NEAREST_NEIGHBOR],
            subfamily="Neighborhood Density Anomaly",
            paradigms=[MLParadigm.UNSUPERVISED],
            supported_tasks=[
                TaskCapability.ANOMALY_DETECTION,
            ],
            modality_capabilities=ModalityCapabilities(
                native_modalities=[DataModality.TABULAR, DataModality.VECTOR],
                unsupported_modalities=[DataModality.IMAGE, DataModality.AUDIO, DataModality.VIDEO]
            ),
            feature_capabilities=FeatureTypeCapabilities(
                numerical_support=CapabilityState.SUPPORTED,
                categorical_support=CapabilityState.NOT_SUPPORTED,
                sparse_feature_support=CapabilityState.SUPPORTED,
                high_dimensional_support=CapabilityState.NOT_SUPPORTED
            ),
            preprocessing=PreprocessingCharacteristics(
                missing_value_behavior=MissingValueBehavior.REQUIRES_IMPUTATION,
                scaling_requirement=ScalingRequirement.REQUIRED,
                normalization_requirement=NormalizationRequirement.RECOMMENDED
            ),
            output_characteristics=OutputCharacteristics(
                probability_support=CapabilityState.NOT_SUPPORTED,
                decision_function_support=CapabilityState.SUPPORTED,
                calibrated_probability_native=False
            ),
            multi_target_capabilities=MultiTargetCapabilities(),
            interpretability=InterpretabilityCharacteristics(
                inherently_interpretable=True,
                feature_importance_type="NEGATIVE_OUTLIER_FACTOR"
            ),
            explainability_compatibility=ExplainabilityMethodsCompatibility(),
            computational=ComputationalCharacteristics(
                training_time_complexity="O(n_samples^2 * n_features)",
                inference_time_complexity="O(n_samples * n_features) (novelty=True)",
                memory_scaling="LINEAR",
                parallelizable=CapabilityState.SUPPORTED,
                cpu_support=CapabilityState.SUPPORTED,
                gpu_support=CapabilityState.UNKNOWN
            ),
            requirements=[
                AlgorithmRequirement(
                    requirement_id="REQ-LOF-SCALED",
                    category=RequirementCategory.DATA_TYPE,
                    name="Standardized Numeric Matrix",
                    description="Scaled numeric features for neighborhood distance evaluation."
                )
            ],
            constraints=[
                AlgorithmConstraint(
                    constraint_id="CON-LOF-NEIGHBORS",
                    category=ConstraintCategory.HYPERPARAMETER,
                    description="n_neighbors determines local density context.",
                    severity=ConstraintSeverity.INFORMATIONAL
                )
            ],
            contraindications=[
                AlgorithmContraindication(
                    contraindication_id="CTRA-LOF-MASSIVE-DATASET",
                    condition="LARGE_SCALE_STREAMING",
                    rationale="k-NN distance calculations require substantial memory and compute on large instances."
                )
            ],
            limitations=[
                AlgorithmLimitation(
                    limitation_id="LIM-LOF-HIGH-DIM",
                    category=ConstraintCategory.ASSUMPTION,
                    description="Curse of dimensionality degrades local density estimation in high dimensions.",
                    severity=ConstraintSeverity.IMPORTANT
                )
            ],
            implementations=[
                AlgorithmImplementationRecord(
                    implementation_id="IMPL-SKL-LOF",
                    algorithm_id="ALG-SKLEARN-LOF",
                    provider="scikit-learn",
                    library="sklearn.neighbors",
                    library_version="1.4+",
                    implementation_name="LocalOutlierFactor",
                    documentation_url="https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.LocalOutlierFactor.html"
                )
            ],
            evidence=[
                AlgorithmEvidence(
                    evidence_id="EVI-LOF-BREUNIG",
                    algorithm_id="ALG-SKLEARN-LOF",
                    implementation_id="IMPL-SKL-LOF",
                    claim_type="CAPABILITY",
                    claim_key="local_density_anomaly",
                    observed_value="LOF computes local density deviation of a given data point with respect to its neighbors.",
                    normalized_value="SUPPORTED",
                    source_type=SourceType.PEER_REVIEWED_PAPER,
                    source_url="https://doi.org/10.1145/342009.335388",
                    source_title="Breunig, M. M. et al. (2000). LOF: identifying density-based local outliers. ACM SIGMOD.",
                    evidence_strength=EvidenceStrength.DIRECT
                )
            ],
            provenance=[
                AlgorithmProvenance(
                    provenance_id="PROV-LOF-ORIGIN",
                    source="Scikit-Learn Documentation",
                    provider="scikit-learn",
                    implementation="sklearn.neighbors.LocalOutlierFactor",
                    library="scikit-learn",
                    license="BSD-3-Clause",
                    documentation_url="https://scikit-learn.org"
                )
            ],
            registry_status=RegistryStatus.ACTIVE,
            record_version="1.0.0",
            registry_version="1.0.0"
        ),

        # =====================================================================
        # 10. NEURAL NETWORKS
        # =====================================================================
        # 10.1 MLP Classifier
        AlgorithmCapabilityRecord(
            algorithm_id="ALG-SKLEARN-MLP-CLASSIFIER",
            canonical_name="Multi-layer Perceptron Classifier",
            display_name="Multi-layer Perceptron (Feedforward Neural Classifier)",
            aliases=["MLP", "MLPClassifier", "NeuralNetClassifier", "FeedforwardNN"],
            families=[AlgorithmFamily.NEURAL_NETWORK],
            subfamily="Feedforward Neural Networks",
            paradigms=[MLParadigm.SUPERVISED],
            supported_tasks=[
                TaskCapability.BINARY_CLASSIFICATION,
                TaskCapability.MULTICLASS_CLASSIFICATION,
                TaskCapability.MULTILABEL_CLASSIFICATION,
            ],
            modality_capabilities=ModalityCapabilities(
                native_modalities=[DataModality.TABULAR, DataModality.VECTOR],
                derived_modalities=[DataModality.TEXT, DataModality.IMAGE],
                unsupported_modalities=[DataModality.AUDIO, DataModality.VIDEO],
                notes="Dense feedforward architecture takes 1D feature vectors (or flattened image vectors)."
            ),
            feature_capabilities=FeatureTypeCapabilities(
                numerical_support=CapabilityState.SUPPORTED,
                categorical_support=CapabilityState.CONDITIONAL,
                categorical_requires_encoding=True,
                sparse_feature_support=CapabilityState.SUPPORTED,
                high_dimensional_support=CapabilityState.SUPPORTED
            ),
            preprocessing=PreprocessingCharacteristics(
                missing_value_behavior=MissingValueBehavior.REQUIRES_IMPUTATION,
                scaling_requirement=ScalingRequirement.REQUIRED,
                normalization_requirement=NormalizationRequirement.REQUIRED,
                scaling_notes="Gradient descent weight updates are unstable when features are unscaled."
            ),
            output_characteristics=OutputCharacteristics(
                probability_support=CapabilityState.SUPPORTED,
                decision_function_support=CapabilityState.NOT_SUPPORTED,
                calibrated_probability_native=False,
                calibration_required_for_reliable_probability=True,
                calibration_notes="Softmax activations output confidence scores that can be overconfident."
            ),
            multi_target_capabilities=MultiTargetCapabilities(
                binary_classification=CapabilityState.SUPPORTED,
                multiclass_classification=CapabilityState.SUPPORTED,
                multilabel_classification=CapabilityState.SUPPORTED
            ),
            imbalance_capabilities=ImbalanceCapabilities(
                sample_weight_support=CapabilityState.NOT_SUPPORTED
            ),
            interpretability=InterpretabilityCharacteristics(
                inherently_interpretable=False,
                feature_importance_support=False
            ),
            explainability_compatibility=ExplainabilityMethodsCompatibility(
                shap_compatibility=CapabilityState.SUPPORTED,
                lime_compatibility=CapabilityState.SUPPORTED,
                deep_explainer=CapabilityState.SUPPORTED
            ),
            computational=ComputationalCharacteristics(
                training_time_complexity="O(n_epochs * n_samples * sum(layer_i * layer_i+1))",
                inference_time_complexity="O(sum(layer_i * layer_i+1))",
                memory_scaling="LINEAR",
                parallelizable=CapabilityState.SUPPORTED,
                cpu_support=CapabilityState.SUPPORTED,
                gpu_support=CapabilityState.UNKNOWN,
                incremental_training=CapabilityState.SUPPORTED,
                online_learning=CapabilityState.SUPPORTED,
                batch_training=CapabilityState.SUPPORTED
            ),
            requirements=[
                AlgorithmRequirement(
                    requirement_id="REQ-MLP-SCALED-INPUTS",
                    category=RequirementCategory.DATA_TYPE,
                    name="Standard Scaled Input Matrix",
                    description="Input features must be standardized to mean 0, variance 1."
                )
            ],
            constraints=[
                AlgorithmConstraint(
                    constraint_id="CON-MLP-NONCONVEX",
                    category=ConstraintCategory.ASSUMPTION,
                    description="Non-convex loss surface susceptible to local minima and sensitive to random weight initialization.",
                    severity=ConstraintSeverity.IMPORTANT
                )
            ],
            contraindications=[
                AlgorithmContraindication(
                    contraindication_id="CTRA-MLP-UNSCALED",
                    condition="UNSCALED_CONTINUOUS_FEATURES",
                    rationale="Gradient descent fails or diverges when inputs have vastly different scales."
                )
            ],
            limitations=[
                AlgorithmLimitation(
                    limitation_id="LIM-MLP-BLACKBOX",
                    category=ConstraintCategory.INTERPRETABILITY,
                    description="Opaque multi-layer internal representations lack direct closed-form feature interpretations.",
                    severity=ConstraintSeverity.IMPORTANT
                )
            ],
            implementations=[
                AlgorithmImplementationRecord(
                    implementation_id="IMPL-SKL-MLP-CLASSIFIER",
                    algorithm_id="ALG-SKLEARN-MLP-CLASSIFIER",
                    provider="scikit-learn",
                    library="sklearn.neural_network",
                    library_version="1.4+",
                    implementation_name="MLPClassifier",
                    documentation_url="https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html",
                    hardware_acceleration=["CPU"]
                )
            ],
            evidence=[
                AlgorithmEvidence(
                    evidence_id="EVI-MLP-RUMELHART",
                    algorithm_id="ALG-SKLEARN-MLP-CLASSIFIER",
                    implementation_id="IMPL-SKL-MLP-CLASSIFIER",
                    claim_type="CAPABILITY",
                    claim_key="backpropagation_training",
                    observed_value="Multi-layer Perceptron trains iteratively using backpropagation of error gradients with SGD or Adam.",
                    normalized_value="SUPPORTED",
                    source_type=SourceType.PEER_REVIEWED_PAPER,
                    source_url="https://doi.org/10.1038/323533a0",
                    source_title="Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. Nature, 323, 533-536.",
                    evidence_strength=EvidenceStrength.DIRECT
                )
            ],
            provenance=[
                AlgorithmProvenance(
                    provenance_id="PROV-MLP-ORIGIN",
                    source="Scikit-Learn Documentation",
                    provider="scikit-learn",
                    implementation="sklearn.neural_network.MLPClassifier",
                    library="scikit-learn",
                    license="BSD-3-Clause",
                    documentation_url="https://scikit-learn.org"
                )
            ],
            registry_status=RegistryStatus.ACTIVE,
            record_version="1.0.0",
            registry_version="1.0.0"
        ),

        # 10.2 MLP Regressor
        AlgorithmCapabilityRecord(
            algorithm_id="ALG-SKLEARN-MLP-REGRESSOR",
            canonical_name="Multi-layer Perceptron Regressor",
            display_name="Multi-layer Perceptron (Feedforward Neural Regressor)",
            aliases=["MLPRegressor", "NeuralNetRegressor"],
            families=[AlgorithmFamily.NEURAL_NETWORK],
            subfamily="Feedforward Neural Networks",
            paradigms=[MLParadigm.SUPERVISED],
            supported_tasks=[
                TaskCapability.REGRESSION,
                TaskCapability.MULTIOUTPUT_REGRESSION,
            ],
            modality_capabilities=ModalityCapabilities(
                native_modalities=[DataModality.TABULAR, DataModality.VECTOR],
                unsupported_modalities=[DataModality.AUDIO, DataModality.VIDEO]
            ),
            feature_capabilities=FeatureTypeCapabilities(
                numerical_support=CapabilityState.SUPPORTED,
                categorical_support=CapabilityState.CONDITIONAL,
                categorical_requires_encoding=True,
                sparse_feature_support=CapabilityState.SUPPORTED,
                high_dimensional_support=CapabilityState.SUPPORTED
            ),
            preprocessing=PreprocessingCharacteristics(
                missing_value_behavior=MissingValueBehavior.REQUIRES_IMPUTATION,
                scaling_requirement=ScalingRequirement.REQUIRED,
                normalization_requirement=NormalizationRequirement.REQUIRED,
                scaling_notes="Both input features and continuous target benefit from normalization."
            ),
            output_characteristics=OutputCharacteristics(
                probability_support=CapabilityState.NOT_SUPPORTED,
                decision_function_support=CapabilityState.NOT_SUPPORTED,
                calibrated_probability_native=False
            ),
            multi_target_capabilities=MultiTargetCapabilities(
                regression=CapabilityState.SUPPORTED,
                multioutput_regression=CapabilityState.SUPPORTED
            ),
            imbalance_capabilities=ImbalanceCapabilities(
                sample_weight_support=CapabilityState.NOT_SUPPORTED
            ),
            interpretability=InterpretabilityCharacteristics(
                inherently_interpretable=False,
                feature_importance_support=False
            ),
            explainability_compatibility=ExplainabilityMethodsCompatibility(
                shap_compatibility=CapabilityState.SUPPORTED,
                lime_compatibility=CapabilityState.SUPPORTED,
                deep_explainer=CapabilityState.SUPPORTED
            ),
            computational=ComputationalCharacteristics(
                training_time_complexity="O(n_epochs * n_samples * sum(layer_i * layer_i+1))",
                inference_time_complexity="O(sum(layer_i * layer_i+1))",
                memory_scaling="LINEAR",
                parallelizable=CapabilityState.SUPPORTED,
                cpu_support=CapabilityState.SUPPORTED,
                gpu_support=CapabilityState.UNKNOWN,
                incremental_training=CapabilityState.SUPPORTED,
                online_learning=CapabilityState.SUPPORTED,
                batch_training=CapabilityState.SUPPORTED
            ),
            requirements=[
                AlgorithmRequirement(
                    requirement_id="REQ-MLPREG-SCALED",
                    category=RequirementCategory.DATA_TYPE,
                    name="Scaled Inputs and Target",
                    description="Features and target y must be finite continuous numbers scaled appropriately."
                )
            ],
            constraints=[
                AlgorithmConstraint(
                    constraint_id="CON-MLPREG-NONCONVEX",
                    category=ConstraintCategory.ASSUMPTION,
                    description="Optimizes squared error loss using iterative backprop gradient descent.",
                    severity=ConstraintSeverity.IMPORTANT
                )
            ],
            contraindications=[
                AlgorithmContraindication(
                    contraindication_id="CTRA-MLPREG-UNSCALED",
                    condition="UNSCALED_DATA",
                    rationale="Unscaled inputs cause backpropagation gradient vanishing/explosion."
                )
            ],
            limitations=[
                AlgorithmLimitation(
                    limitation_id="LIM-MLPREG-SENSITIVITY",
                    category=ConstraintCategory.COMPUTATIONAL,
                    description="High sensitivity to learning rate and hidden layer architecture choice.",
                    severity=ConstraintSeverity.INFORMATIONAL
                )
            ],
            implementations=[
                AlgorithmImplementationRecord(
                    implementation_id="IMPL-SKL-MLP-REGRESSOR",
                    algorithm_id="ALG-SKLEARN-MLP-REGRESSOR",
                    provider="scikit-learn",
                    library="sklearn.neural_network",
                    library_version="1.4+",
                    implementation_name="MLPRegressor",
                    documentation_url="https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPRegressor.html",
                    hardware_acceleration=["CPU"]
                )
            ],
            evidence=[
                AlgorithmEvidence(
                    evidence_id="EVI-MLPREG-SKL-DOCS",
                    algorithm_id="ALG-SKLEARN-MLP-REGRESSOR",
                    implementation_id="IMPL-SKL-MLP-REGRESSOR",
                    claim_type="CAPABILITY",
                    claim_key="neural_regression",
                    observed_value="Multi-layer Perceptron regressor optimizes squared error using LBFGS or stochastic gradient descent.",
                    normalized_value="SUPPORTED",
                    source_type=SourceType.OFFICIAL_LIBRARY_DOCUMENTATION,
                    source_url="https://scikit-learn.org/stable/modules/neural_networks_supervised.html#regression",
                    source_title="Scikit-Learn Neural Networks Regression Guide",
                    evidence_strength=EvidenceStrength.DIRECT
                )
            ],
            provenance=[
                AlgorithmProvenance(
                    provenance_id="PROV-MLPREG-ORIGIN",
                    source="Scikit-Learn Documentation",
                    provider="scikit-learn",
                    implementation="sklearn.neural_network.MLPRegressor",
                    library="scikit-learn",
                    license="BSD-3-Clause",
                    documentation_url="https://scikit-learn.org"
                )
            ],
            registry_status=RegistryStatus.ACTIVE,
            record_version="1.0.0",
            registry_version="1.0.0"
        ),

        # =====================================================================
        # 11. TIME SERIES / SEQUENCE MODELS
        # =====================================================================
        # 11.1 ARIMA
        AlgorithmCapabilityRecord(
            algorithm_id="ALG-STATS-ARIMA",
            canonical_name="ARIMA",
            display_name="AutoRegressive Integrated Moving Average (ARIMA)",
            aliases=["ARIMA", "SARIMA", "BoxJenkins"],
            families=[AlgorithmFamily.TIME_SERIES, AlgorithmFamily.LINEAR_MODELS],
            subfamily="Classical Time Series",
            paradigms=[MLParadigm.SUPERVISED],
            supported_tasks=[
                TaskCapability.FORECASTING,
            ],
            modality_capabilities=ModalityCapabilities(
                native_modalities=[DataModality.TIME_SERIES, DataModality.SEQUENCE],
                unsupported_modalities=[DataModality.IMAGE, DataModality.AUDIO, DataModality.VIDEO],
                notes="Requires strictly ordered temporal sequences indexed by timestamps or contiguous steps."
            ),
            feature_capabilities=FeatureTypeCapabilities(
                numerical_support=CapabilityState.SUPPORTED,
                categorical_support=CapabilityState.NOT_SUPPORTED,
                temporal_native_support=CapabilityState.SUPPORTED,
                notes="Natively models autocorrelated temporal lag dependencies and differencing."
            ),
            preprocessing=PreprocessingCharacteristics(
                missing_value_behavior=MissingValueBehavior.REQUIRES_IMPUTATION,
                scaling_requirement=ScalingRequirement.NOT_REQUIRED,
                normalization_requirement=NormalizationRequirement.RECOMMENDED,
                scaling_notes="Differencing order d addresses non-stationarity in mean."
            ),
            output_characteristics=OutputCharacteristics(
                probability_support=CapabilityState.NOT_SUPPORTED,
                decision_function_support=CapabilityState.NOT_SUPPORTED,
                calibrated_probability_native=False,
                uncertainty_estimation_native=True,
                uncertainty_estimation_notes="Provides analytical Gaussian confidence/prediction intervals."
            ),
            multi_target_capabilities=MultiTargetCapabilities(),
            interpretability=InterpretabilityCharacteristics(
                inherently_interpretable=True,
                coefficient_based_explanation=True,
                feature_importance_type="AR_MA_LAG_COEFFICIENTS"
            ),
            explainability_compatibility=ExplainabilityMethodsCompatibility(),
            computational=ComputationalCharacteristics(
                training_time_complexity="O(n_lags^3 + n_timesteps)",
                inference_time_complexity="O(n_lags)",
                memory_scaling="LINEAR",
                parallelizable=CapabilityState.NOT_SUPPORTED,
                cpu_support=CapabilityState.SUPPORTED,
                gpu_support=CapabilityState.NOT_SUPPORTED
            ),
            requirements=[
                AlgorithmRequirement(
                    requirement_id="REQ-ARIMA-TIME-ORDERED",
                    category=RequirementCategory.TEMPORAL,
                    name="Equally Spaced Temporal Sequence",
                    description="Observations must be chronologically ordered with consistent frequency."
                )
            ],
            constraints=[
                AlgorithmConstraint(
                    constraint_id="CON-ARIMA-STATIONARITY",
                    category=ConstraintCategory.ASSUMPTION,
                    description="Requires stationarity after differencing d times.",
                    severity=ConstraintSeverity.IMPORTANT
                )
            ],
            contraindications=[
                AlgorithmContraindication(
                    contraindication_id="CTRA-ARIMA-SHUFFLED",
                    condition="UNORDERED_SAMPLES",
                    rationale="ARIMA strictly depends on sequential lag order and cannot operate on shuffled datasets."
                )
            ],
            limitations=[
                AlgorithmLimitation(
                    limitation_id="LIM-ARIMA-UNIVARIATE",
                    category=ConstraintCategory.ASSUMPTION,
                    description="Standard ARIMA models univariate temporal targets (use ARIMAX for exogenous regressors).",
                    severity=ConstraintSeverity.INFORMATIONAL
                )
            ],
            implementations=[
                AlgorithmImplementationRecord(
                    implementation_id="IMPL-STATSMODELS-ARIMA",
                    algorithm_id="ALG-STATS-ARIMA",
                    provider="statsmodels",
                    library="statsmodels.tsa.arima.model",
                    library_version="0.14+",
                    implementation_name="ARIMA",
                    documentation_url="https://www.statsmodels.org/stable/generated/statsmodels.tsa.arima.model.ARIMA.html",
                    hardware_acceleration=["CPU"]
                )
            ],
            evidence=[
                AlgorithmEvidence(
                    evidence_id="EVI-ARIMA-BOX-JENKINS",
                    algorithm_id="ALG-STATS-ARIMA",
                    implementation_id="IMPL-STATSMODELS-ARIMA",
                    claim_type="CAPABILITY",
                    claim_key="autoregressive_integrated_moving_average",
                    observed_value="Box-Jenkins methodology for time series modeling combines autoregression and moving average with differencing.",
                    normalized_value="SUPPORTED",
                    source_type=SourceType.OFFICIAL_PAPER,
                    source_url="https://doi.org/10.1002/9781118619193",
                    source_title="Box, G. E., Jenkins, G. M., & Reinsel, G. C. (1970). Time series analysis: forecasting and control.",
                    evidence_strength=EvidenceStrength.DIRECT
                )
            ],
            provenance=[
                AlgorithmProvenance(
                    provenance_id="PROV-ARIMA-ORIGIN",
                    source="Statsmodels Documentation",
                    provider="statsmodels",
                    implementation="statsmodels.tsa.arima.model.ARIMA",
                    library="statsmodels",
                    license="BSD-3-Clause",
                    documentation_url="https://www.statsmodels.org"
                )
            ],
            registry_status=RegistryStatus.ACTIVE,
            record_version="1.0.0",
            registry_version="1.0.0"
        )
    ]
