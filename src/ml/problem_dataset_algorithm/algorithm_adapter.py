"""
Phase 26: Algorithm Capability Adapter.
Extracts verified capability dimensions, constraints, limitations, implementations,
and evidence from AlgorithmCapabilityRecord (Phase 25).
"""

from typing import Dict, Any, List, Optional
from src.ml.algorithm_registry.registry_schema import AlgorithmCapabilityRecord
from src.ml.algorithm_registry.base_enums import CapabilityState, AlgorithmFamily, MLParadigm


class ExtractedAlgorithmCapabilities:
    """Consolidated algorithm capability container."""
    def __init__(
        self,
        algorithm_id: str,
        canonical_name: str,
        families: List[str],
        paradigms: List[str],
        supported_tasks: List[str],
        native_modalities: List[str],
        supported_feature_types: List[str],
        target_requirements: Dict[str, Any],
        missing_value_behavior: str,
        scaling_required: str,
        normalization_required: str,
        multiclass_support: str,
        multilabel_support: str,
        multioutput_support: str,
        temporal_support: str,
        spatial_support: str,
        probability_support: str,
        inherently_interpretable: bool,
        global_explainability_methods: List[str],
        local_explainability_methods: List[str],
        computational_characteristics: Dict[str, Any],
        deployment_characteristics: Dict[str, Any],
        constraints: List[Dict[str, Any]],
        contraindications: List[Dict[str, Any]],
        limitations: List[Dict[str, Any]],
        implementations: Dict[str, Dict[str, Any]],
        evidence_ids: List[str],
        provenance_ids: List[str],
        raw_algorithm: Optional[Dict[str, Any]] = None,
        categorical_requires_encoding: bool = False,
        categorical_support: str = "SUPPORTED",
        numerical_support: str = "SUPPORTED",
    ):
        self.algorithm_id = algorithm_id
        self.canonical_name = canonical_name
        self.families = families
        self.paradigms = paradigms
        self.supported_tasks = supported_tasks
        self.native_modalities = native_modalities
        self.supported_feature_types = supported_feature_types
        self.target_requirements = target_requirements
        self.missing_value_behavior = missing_value_behavior
        self.scaling_required = scaling_required
        self.normalization_required = normalization_required
        self.multiclass_support = multiclass_support
        self.multilabel_support = multilabel_support
        self.multioutput_support = multioutput_support
        self.temporal_support = temporal_support
        self.spatial_support = spatial_support
        self.probability_support = probability_support
        self.inherently_interpretable = inherently_interpretable
        self.global_explainability_methods = global_explainability_methods
        self.local_explainability_methods = local_explainability_methods
        self.computational_characteristics = computational_characteristics
        self.deployment_characteristics = deployment_characteristics
        self.constraints = constraints
        self.contraindications = contraindications
        self.limitations = limitations
        self.implementations = implementations
        self.evidence_ids = evidence_ids
        self.provenance_ids = provenance_ids
        self.raw_algorithm = raw_algorithm or {}
        self.categorical_requires_encoding = categorical_requires_encoding
        self.categorical_support = categorical_support
        self.numerical_support = numerical_support


class AlgorithmAdapter:
    """
    Extracts structured capability facts from an AlgorithmCapabilityRecord.
    """

    @staticmethod
    def extract_capabilities(
        algorithm: AlgorithmCapabilityRecord,
        implementation_id: Optional[str] = None
    ) -> ExtractedAlgorithmCapabilities:
        # Families & Paradigms
        families = [f.value if hasattr(f, "value") else str(f) for f in algorithm.families]
        paradigms = [p.value if hasattr(p, "value") else str(p) for p in algorithm.paradigms]
        supported_tasks = [t.value if hasattr(t, "value") else str(t) for t in algorithm.supported_tasks]

        # Modalities & Feature types
        native_modalities = []
        if algorithm.modality_capabilities:
            native_modalities = [
                m.value if hasattr(m, "value") else str(m)
                for m in algorithm.modality_capabilities.native_modalities
            ]
        if not native_modalities:
            native_modalities = ["TABULAR"]

        supported_feature_types = []
        categorical_requires_encoding = False
        categorical_support = "SUPPORTED"
        numerical_support = "SUPPORTED"
        fc = getattr(algorithm, "feature_capabilities", None) or getattr(algorithm, "feature_type_capabilities", None)
        if fc:
            categorical_requires_encoding = bool(getattr(fc, "categorical_requires_encoding", False))
            cat_supp = getattr(fc, "categorical_support", None)
            if cat_supp is not None:
                categorical_support = cat_supp.value if hasattr(cat_supp, "value") else str(cat_supp)
            num_supp = getattr(fc, "numerical_support", None)
            if num_supp is not None:
                numerical_support = num_supp.value if hasattr(num_supp, "value") else str(num_supp)

            if hasattr(fc, "supported_types"):
                supported_feature_types = [ft.value if hasattr(ft, "value") else str(ft) for ft in fc.supported_types]
            else:
                if numerical_support in (CapabilityState.SUPPORTED, "SUPPORTED"):
                    supported_feature_types.append("NUMERICAL")
                if categorical_support in (CapabilityState.SUPPORTED, "SUPPORTED") and not categorical_requires_encoding:
                    supported_feature_types.append("CATEGORICAL")
                if getattr(fc, "text_support", "") in (CapabilityState.SUPPORTED, "SUPPORTED") and not getattr(fc, "text_requires_vectorization", False):
                    supported_feature_types.append("TEXT")
                if getattr(fc, "boolean_support", "") in (CapabilityState.SUPPORTED, "SUPPORTED"):
                    supported_feature_types.append("BOOLEAN")
                if getattr(fc, "ordinal_support", "") in (CapabilityState.SUPPORTED, "SUPPORTED"):
                    supported_feature_types.append("ORDINAL")
                if getattr(fc, "datetime_support", "") in (CapabilityState.SUPPORTED, "SUPPORTED") and not getattr(fc, "datetime_requires_feature_engineering", False):
                    supported_feature_types.append("DATETIME")
                if getattr(fc, "embedding_support", "") in (CapabilityState.SUPPORTED, "SUPPORTED"):
                    supported_feature_types.append("EMBEDDING")

        # Preprocessing & Target
        missing_value_behavior = "NOT_SUPPORTED"
        scaling_required = "NOT_REQUIRED"
        normalization_required = "NOT_REQUIRED"
        if algorithm.preprocessing:
            missing_value_behavior = (
                algorithm.preprocessing.missing_value_behavior.value
                if hasattr(algorithm.preprocessing.missing_value_behavior, "value")
                else str(algorithm.preprocessing.missing_value_behavior)
            )
            scaling_required = (
                algorithm.preprocessing.scaling_requirement.value
                if hasattr(algorithm.preprocessing.scaling_requirement, "value")
                else str(algorithm.preprocessing.scaling_requirement)
            )
            normalization_required = (
                algorithm.preprocessing.normalization_requirement.value
                if hasattr(algorithm.preprocessing.normalization_requirement, "value")
                else str(algorithm.preprocessing.normalization_requirement)
            )

        target_requirements = {}
        if algorithm.target_requirements:
            target_requirements = algorithm.target_requirements.model_dump()

        # Multi-target / Multiclass / Multilabel
        multiclass_support = "SUPPORTED"
        multilabel_support = "NOT_SUPPORTED"
        multioutput_support = "NOT_SUPPORTED"
        mt = getattr(algorithm, "multi_target_capabilities", None) or getattr(algorithm, "multi_target", None)
        if mt:
            mc = getattr(mt, "multiclass_classification", None) or getattr(mt, "multiclass_support", None)
            if mc is not None:
                multiclass_support = mc.value if hasattr(mc, "value") else str(mc)
            ml = getattr(mt, "multilabel_classification", None) or getattr(mt, "multilabel_support", None)
            if ml is not None:
                multilabel_support = ml.value if hasattr(ml, "value") else str(ml)
            mo = getattr(mt, "multioutput_regression", None) or getattr(mt, "multioutput_regression_support", None) or getattr(mt, "multioutput_support", None)
            if mo is not None:
                multioutput_support = mo.value if hasattr(mo, "value") else str(mo)

        # Output & Probability
        probability_support = "NOT_SUPPORTED"
        if algorithm.output_characteristics:
            probability_support = (
                algorithm.output_characteristics.probability_support.value
                if hasattr(algorithm.output_characteristics.probability_support, "value")
                else str(algorithm.output_characteristics.probability_support)
            )

        # Temporal / Spatial
        temporal_support = "NOT_SUPPORTED"
        spatial_support = "NOT_SUPPORTED"
        if "TIME_SERIES" in native_modalities or "SEQUENCE" in native_modalities:
            temporal_support = "SUPPORTED"
        if "SPATIAL" in native_modalities or "GRAPH" in native_modalities:
            spatial_support = "SUPPORTED"

        # Interpretability & Explainability
        inherently_interpretable = False
        global_explainability = []
        local_explainability = []
        if algorithm.interpretability:
            inherently_interpretable = algorithm.interpretability.inherently_interpretable
        expl = getattr(algorithm, "explainability_compatibility", None) or getattr(algorithm, "explainability", None)
        if expl:
            global_explainability = list(getattr(expl, "compatible_global_methods", []))
            local_explainability = list(getattr(expl, "compatible_local_methods", []))
            shap_comp = getattr(expl, "shap_compatibility", None)
            if shap_comp in (CapabilityState.SUPPORTED, "SUPPORTED", CapabilityState.CONDITIONAL, "CONDITIONAL") and "SHAP" not in local_explainability:
                local_explainability.append("SHAP")

        # Computational & Deployment
        comp_chars = algorithm.computational.model_dump() if algorithm.computational else {}
        dep_chars = algorithm.deployment.model_dump() if algorithm.deployment else {}

        # Constraints, Contraindications, Limitations
        constraints = [c.model_dump() for c in algorithm.constraints] if algorithm.constraints else []
        contraindications = [c.model_dump() for c in algorithm.contraindications] if algorithm.contraindications else []
        limitations = [l.model_dump() for l in algorithm.limitations] if algorithm.limitations else []

        # Implementations
        implementations = {}
        if algorithm.implementations:
            for impl in algorithm.implementations:
                impl_dict = impl.model_dump()
                implementations[impl.implementation_id] = impl_dict

        # Evidence & Provenance
        evidence_ids = []
        if algorithm.evidence:
            for ev in algorithm.evidence:
                eid = getattr(ev, "evidence_id", None) or (ev.get("evidence_id") if isinstance(ev, dict) else None)
                if eid and eid not in evidence_ids:
                    evidence_ids.append(eid)

        provenance_ids = []
        if getattr(algorithm, "provenance", None):
            provs = algorithm.provenance if isinstance(algorithm.provenance, list) else [algorithm.provenance]
            for p in provs:
                pid = getattr(p, "provenance_id", None) or (p.get("provenance_id") if isinstance(p, dict) else None)
                if pid and pid not in provenance_ids:
                    provenance_ids.append(pid)

        return ExtractedAlgorithmCapabilities(
            algorithm_id=algorithm.algorithm_id,
            canonical_name=algorithm.canonical_name,
            families=families,
            paradigms=paradigms,
            supported_tasks=supported_tasks,
            native_modalities=native_modalities,
            supported_feature_types=supported_feature_types,
            target_requirements=target_requirements,
            missing_value_behavior=missing_value_behavior,
            scaling_required=scaling_required,
            normalization_required=normalization_required,
            multiclass_support=multiclass_support,
            multilabel_support=multilabel_support,
            multioutput_support=multioutput_support,
            temporal_support=temporal_support,
            spatial_support=spatial_support,
            probability_support=probability_support,
            inherently_interpretable=inherently_interpretable,
            global_explainability_methods=global_explainability,
            local_explainability_methods=local_explainability,
            computational_characteristics=comp_chars,
            deployment_characteristics=dep_chars,
            constraints=constraints,
            contraindications=contraindications,
            limitations=limitations,
            implementations=implementations,
            evidence_ids=evidence_ids,
            provenance_ids=provenance_ids,
            raw_algorithm=algorithm.model_dump() if hasattr(algorithm, "model_dump") else {},
            categorical_requires_encoding=categorical_requires_encoding,
            categorical_support=categorical_support,
            numerical_support=numerical_support,
        )
