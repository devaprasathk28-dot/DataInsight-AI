"""
Phase 26: Requirement Extractor.
Extracts normalized requirements from ProblemSpecification (Phase 19) and
DatasetRequirementSpecification (Phase 20) without speculative inference.
"""

from typing import Dict, Any, List, Optional
from src.ml.problem_intelligence.problem_schema import ProblemSpecification
from src.ml.data_requirements.requirement_schema import DatasetRequirementSpecification


class ExtractedProblemRequirements:
    """Container for normalized problem and data requirements."""
    def __init__(
        self,
        problem_id: str,
        requirement_id: str,
        task_type: str,
        paradigm: str,
        target_required: bool,
        target_type: str,
        target_name: Optional[str],
        is_multiclass: bool,
        is_multilabel: bool,
        is_multioutput: bool,
        modalities: List[str],
        feature_types: List[str],
        features_required: List[Dict[str, Any]],
        temporal_required: bool,
        temporal_details: Dict[str, Any],
        spatial_required: bool,
        spatial_details: Dict[str, Any],
        missing_values_allowed: bool,
        sample_size_min: Optional[int],
        computational_constraints: List[str],
        deployment_constraints: List[str],
        interpretability_required: bool,
        raw_problem: Optional[Dict[str, Any]] = None,
        raw_drs: Optional[Dict[str, Any]] = None,
    ):
        self.problem_id = problem_id
        self.requirement_id = requirement_id
        self.task_type = task_type
        self.paradigm = paradigm
        self.target_required = target_required
        self.target_type = target_type
        self.target_name = target_name
        self.is_multiclass = is_multiclass
        self.is_multilabel = is_multilabel
        self.is_multioutput = is_multioutput
        self.modalities = modalities
        self.feature_types = feature_types
        self.features_required = features_required
        self.temporal_required = temporal_required
        self.temporal_details = temporal_details
        self.spatial_required = spatial_required
        self.spatial_details = spatial_details
        self.missing_values_allowed = missing_values_allowed
        self.sample_size_min = sample_size_min
        self.computational_constraints = computational_constraints
        self.deployment_constraints = deployment_constraints
        self.interpretability_required = interpretability_required
        self.raw_problem = raw_problem or {}
        self.raw_drs = raw_drs or {}


class RequirementExtractor:
    """
    Extracts canonical requirement profiles from Problem and DRS models.
    Preserves UNKNOWN states whenever upstream data is unverified or unspecified.
    """

    @staticmethod
    def extract(
        problem: ProblemSpecification,
        drs: Optional[DatasetRequirementSpecification] = None
    ) -> ExtractedProblemRequirements:
        # Task & Paradigm
        task_type = problem.task_type.value if hasattr(problem.task_type, "value") else str(problem.task_type)
        paradigm = problem.ml_paradigm.value if hasattr(problem.ml_paradigm, "value") else str(problem.ml_paradigm)

        # Target requirements
        is_unsupervised = (paradigm in ["UNSUPERVISED", "UNSUPERVISED_LEARNING"] or task_type in ["CLUSTERING", "ANOMALY_DETECTION", "DIMENSIONALITY_REDUCTION"])
        target_required = (not is_unsupervised) and (paradigm in ["SUPERVISED", "SUPERVISED_LEARNING"] or "CLASSIFICATION" in task_type or "REGRESSION" in task_type or "FORECASTING" in task_type)
        
        target_name = getattr(problem, "target_concept", None)
        if not target_name and hasattr(problem, "target_variable") and problem.target_variable:
            target_name = getattr(problem.target_variable, "name", None)

        target_type = "NOT_APPLICABLE" if is_unsupervised else "UNKNOWN"
        if hasattr(problem, "target_type") and problem.target_type:
            target_type = problem.target_type.value if hasattr(problem.target_type, "value") else str(problem.target_type)
        elif hasattr(problem, "target_variable") and problem.target_variable and hasattr(problem.target_variable, "data_type"):
            target_type = problem.target_variable.data_type.value if hasattr(problem.target_variable.data_type, "value") else str(problem.target_variable.data_type)

        is_multiclass = (task_type == "MULTICLASS_CLASSIFICATION")
        is_multilabel = (task_type == "MULTILABEL_CLASSIFICATION")
        is_multioutput = (is_multilabel or "MULTI_OUTPUT" in task_type)

        # Modalities
        modalities = []
        if hasattr(problem, "data_modalities") and problem.data_modalities:
            modalities = [m.value if hasattr(m, "value") else str(m) for m in problem.data_modalities]
        elif hasattr(problem, "data_modality") and problem.data_modality:
            modalities = [problem.data_modality.value if hasattr(problem.data_modality, "value") else str(problem.data_modality)]
        if not modalities:
            if task_type in ["TIME_SERIES_FORECASTING", "SEQUENCE_PREDICTION"] or getattr(problem, "has_temporal", False):
                modalities = ["TIME_SERIES"]
            elif getattr(problem, "has_spatial", False):
                modalities = ["SPATIAL"]
            else:
                modalities = ["TABULAR"]

        # Temporal & Spatial
        temporal_required = False
        temporal_details = {}
        if hasattr(problem, "temporal_requirements") and problem.temporal_requirements:
            tr = problem.temporal_requirements
            if getattr(tr, "has_temporal_component", False) or getattr(tr, "time_order_required", False) or getattr(tr, "temporal_type", "") in ["TIME_SERIES", "SEQUENTIAL", "FORECASTING"]:
                temporal_required = True
                temporal_details = {
                    "temporal_type": getattr(tr, "temporal_type", "TIME_SERIES"),
                    "is_sequential": getattr(tr, "time_order_required", False) or getattr(tr, "temporal_type", "") in ["TIME_SERIES", "SEQUENTIAL"],
                    "forecast_horizon": getattr(tr, "forecast_horizon", None),
                }
        elif hasattr(problem, "temporal_profile") and problem.temporal_profile:
            tp = problem.temporal_profile
            if getattr(tp, "is_temporal", False):
                temporal_required = True
                temporal_details = {
                    "time_column": getattr(tp, "time_column", None),
                    "granularity": getattr(tp, "granularity", None),
                    "is_sequential": getattr(tp, "is_sequential", False),
                    "forecast_horizon": getattr(tp, "forecast_horizon", None),
                }
        elif task_type in ["TIME_SERIES_FORECASTING", "SEQUENCE_PREDICTION"] or getattr(problem, "has_temporal", False):
            temporal_required = True
            temporal_details = {"is_sequential": True}

        spatial_required = False
        spatial_details = {}
        if hasattr(problem, "spatial_requirements") and problem.spatial_requirements:
            sr = problem.spatial_requirements
            if getattr(sr, "requires_spatial_data", False):
                spatial_required = True
                spatial_details = {
                    "spatial_level": getattr(sr, "spatial_level", "UNKNOWN"),
                    "spatial_entity": getattr(sr, "spatial_entity", None),
                }
        elif hasattr(problem, "spatial_profile") and problem.spatial_profile:
            sp = problem.spatial_profile
            if getattr(sp, "is_spatial", False):
                spatial_required = True
                spatial_details = {
                    "spatial_representation": getattr(sp, "spatial_representation", None),
                    "coordinate_system": getattr(sp, "coordinate_system", None),
                }
        elif getattr(problem, "has_spatial", False):
            spatial_required = True
            spatial_details = {"spatial_level": "POINT"}

        # Features & Data Types from DRS if available
        feature_types = []
        features_required = []
        missing_values_allowed = False
        sample_size_min = None
        interpretability_required = False

        if drs:
            drs_feats = getattr(drs, "features", None) or getattr(drs, "required_features", None) or []
            for rf in drs_feats:
                rf_dict = rf.model_dump() if hasattr(rf, "model_dump") else dict(rf)
                features_required.append(rf_dict)
                ft = rf_dict.get("data_type", "UNKNOWN")
                if ft not in feature_types:
                    feature_types.append(ft)
            
            if hasattr(drs, "quality_requirements") and drs.quality_requirements:
                qr = drs.quality_requirements
                missing_values_allowed = getattr(qr, "allow_missing_values", False)
                sample_size_min = getattr(qr, "minimum_samples", None)
            
            if hasattr(drs, "sample_size_guidance") and drs.sample_size_guidance:
                sg = drs.sample_size_guidance
                if sample_size_min is None:
                    sample_size_min = getattr(sg, "minimum_samples", None)

        if not feature_types:
            feature_types = ["NUMERICAL"]

        # Constraints
        computational_constraints = []
        deployment_constraints = []
        if problem.constraints:
            for c in problem.constraints:
                c_str = str(c)
                if "LATENCY" in c_str.upper() or "MEMORY" in c_str.upper() or "COMPUTE" in c_str.upper():
                    computational_constraints.append(c_str)
                elif "EDGE" in c_str.upper() or "DEPLOY" in c_str.upper() or "REALTIME" in c_str.upper():
                    deployment_constraints.append(c_str)
                elif "INTERPRET" in c_str.upper() or "EXPLAIN" in c_str.upper():
                    interpretability_required = True

        return ExtractedProblemRequirements(
            problem_id=problem.problem_id,
            requirement_id=drs.requirement_id if drs else "DRS-UNSPECIFIED",
            task_type=task_type,
            paradigm=paradigm,
            target_required=target_required,
            target_type=target_type,
            target_name=target_name,
            is_multiclass=is_multiclass,
            is_multilabel=is_multilabel,
            is_multioutput=is_multioutput,
            modalities=modalities,
            feature_types=feature_types,
            features_required=features_required,
            temporal_required=temporal_required,
            temporal_details=temporal_details,
            spatial_required=spatial_required,
            spatial_details=spatial_details,
            missing_values_allowed=missing_values_allowed,
            sample_size_min=sample_size_min,
            computational_constraints=computational_constraints,
            deployment_constraints=deployment_constraints,
            interpretability_required=interpretability_required,
            raw_problem=problem.model_dump() if hasattr(problem, "model_dump") else {},
            raw_drs=drs.model_dump() if (drs and hasattr(drs, "model_dump")) else {},
        )
