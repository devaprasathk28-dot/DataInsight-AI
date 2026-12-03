"""
Phase 20: Requirement Formulator & Orchestrator.
Coordinates the transformation of ProblemSpecification into canonical
DatasetRequirementSpecification (DRS v1.0).
Provides non-destructive iterative refinement capabilities.
"""

from datetime import datetime, timezone
from typing import Optional, Dict, Any, List
import re

from src.ml.data_requirements.requirement_schema import (
    DatasetRequirementSpecification, RequirementReadiness,
    AcquisitionConstraints, DiscoveryConstraints, RefinementAuditStep
)
from src.ml.data_requirements.task_requirement_extractor import TaskRequirementExtractor
from src.ml.data_requirements.entity_requirement_extractor import EntityRequirementExtractor
from src.ml.data_requirements.feature_requirement_extractor import FeatureRequirementExtractor
from src.ml.data_requirements.target_requirement_extractor import TargetRequirementExtractor
from src.ml.data_requirements.label_requirement_extractor import LabelRequirementExtractor
from src.ml.data_requirements.temporal_requirement_mapper import TemporalRequirementMapper
from src.ml.data_requirements.spatial_requirement_extractor import SpatialRequirementExtractor
from src.ml.data_requirements.modality_requirement_mapper import ModalityRequirementMapper
from src.ml.data_requirements.granularity_analyzer import GranularityAnalyzer
from src.ml.data_requirements.sample_size_analyzer import SampleSizeAnalyzer
from src.ml.data_requirements.quality_requirement_analyzer import QualityRequirementAnalyzer
from src.ml.data_requirements.freshness_analyzer import FreshnessAnalyzer
from src.ml.data_requirements.provenance_analyzer import GovernanceAnalyzer
from src.ml.data_requirements.compatibility_analyzer import CompatibilityAnalyzer
from src.ml.data_requirements.conflict_detector import ConflictDetector
from src.ml.data_requirements.readiness_analyzer import ReadinessAnalyzer


class RequirementFormulator:
    """Master orchestrator formulating DatasetRequirementSpecifications from ProblemSpecifications."""

    @classmethod
    def formulate(cls, spec_obj: Any, requirement_id: Optional[str] = None) -> DatasetRequirementSpecification:
        req_id = requirement_id or f"DRS-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
        now_iso = datetime.now(timezone.utc).isoformat()
        prob_id = getattr(spec_obj, "problem_id", "UNKNOWN_PROBLEM")

        # 1. Extract Task and Paradigm
        ml_paradigm = getattr(spec_obj, "ml_paradigm", "UNKNOWN")
        task_type = getattr(spec_obj, "task_type", "UNKNOWN")
        task_family = TaskRequirementExtractor.extract_task_family(ml_paradigm, task_type)

        # 2. Extract Entities & Features
        entities = EntityRequirementExtractor.extract_entities(spec_obj)
        features = FeatureRequirementExtractor.extract_features(spec_obj)

        # 3. Extract Targets & RL
        target_req, rl_req = TargetRequirementExtractor.extract_target_requirements(spec_obj)

        # 4. Extract Labels
        label_req = LabelRequirementExtractor.extract_label_requirements(spec_obj)

        # 5. Extract Temporal & Spatial
        temporal_req = TemporalRequirementMapper.map_temporal_requirements(spec_obj)
        spatial_req = SpatialRequirementExtractor.extract_spatial_requirements(spec_obj)

        # 6. Extract Modality & Granularity
        modality_req = ModalityRequirementMapper.map_modality(spec_obj)
        granularity_req = GranularityAnalyzer.analyze_granularity(spec_obj)

        # 7. Extract Sample Size Guidance (with safety caveats)
        sample_guidance = SampleSizeAnalyzer.analyze_sample_size(spec_obj)

        # 8. Extract Quality & Freshness
        quality_req = QualityRequirementAnalyzer.analyze_quality_requirements(spec_obj)
        freshness_req = FreshnessAnalyzer.analyze_freshness(spec_obj)

        # 9. Extract Governance & Compatibility
        provenance_req, license_req = GovernanceAnalyzer.analyze_provenance_and_license(spec_obj)
        compat_req = CompatibilityAnalyzer.analyze_compatibility(spec_obj)

        # 10. Constraints & Discovery Specifications
        acq_constraints = AcquisitionConstraints(
            public_only=False,
            private_data_allowed=True,
            synthetic_data_allowed=True,
            download_allowed=True,
            api_access_allowed=True
        )

        disc_constraints = DiscoveryConstraints(
            source_types_allowed=["OPEN_DATA", "PROPRIETARY", "SYNTHETIC"],
            source_types_preferred=["OPEN_DATA"],
            modality_constraints=[modality_req.primary_modality],
            domain_constraints=[getattr(spec_obj, "domain", "General / Unknown")],
            task_constraints=[task_type],
            license_constraints=["OPEN_OR_RESEARCH", "COMMERCIAL_PERMITTED"],
            temporal_constraints={"has_temporal": temporal_req.has_temporal_component, "horizon": temporal_req.prediction_horizon},
            spatial_constraints={"requires_spatial": spatial_req.spatial_component, "level": spatial_req.spatial_level},
            size_constraints={"min_samples": sample_guidance.minimum_samples},
            quality_constraints={"max_missingness": quality_req.missingness_tolerance}
        )

        # 11. Categorize Required / Useful / Optional / Unknown Items
        required_items = []
        useful_items = []
        optional_items = []
        unknown_items = []

        if entities:
            required_items.append(f"Entity: {entities[0].entity_name} identifier")
        if target_req.target_required == "REQUIRED" and target_req.target_name:
            required_items.append(f"Target: {target_req.target_name}")
        elif target_req.target_required == "REQUIRED" and not target_req.target_name:
            unknown_items.append("Target label specification")

        for f in features:
            if f.requiredness == "REQUIRED":
                required_items.append(f"Feature: {f.concept}")
            else:
                useful_items.append(f"Feature: {f.concept}")

        if temporal_req.has_temporal_component:
            required_items.append("Timestamp or temporal ordering field")

        # 12. Run Conflict Detection
        preliminary_dict = {
            "modality_requirements": modality_req.model_dump(),
            "freshness_requirements": freshness_req.model_dump(),
            "target_requirements": target_req.model_dump(),
            "features": [f.model_dump() for f in features]
        }
        conflicts = ConflictDetector.detect_conflicts(spec_obj, preliminary_dict)

        # 13. Analyze Readiness & Unknowns
        readiness, unknowns, overall_conf = ReadinessAnalyzer.analyze_readiness(
            spec_obj=spec_obj,
            features=features,
            target_req=target_req,
            temporal_req=temporal_req,
            conflicts=conflicts
        )

        # Carry forward clarification questions
        clarification_questions = []
        raw_questions = getattr(spec_obj, "clarification_questions", []) or []
        for q in raw_questions:
            if hasattr(q, "model_dump"):
                clarification_questions.append(q.model_dump())
            elif isinstance(q, dict):
                clarification_questions.append(q)

        # Construct concise summary & acquisition objective
        summary = (
            f"Dataset requirements for {getattr(spec_obj, 'domain', 'General')} task '{task_type}' "
            f"under {ml_paradigm}. Modality: {modality_req.primary_modality}."
        )
        acq_obj = (
            f"Acquire or synthesize {modality_req.primary_modality.lower()} dataset representing entity "
            f"'{entities[0].entity_name if entities else 'observation'}' with target '{target_req.target_name or 'N/A'}'."
        )

        return DatasetRequirementSpecification(
            requirement_id=req_id,
            problem_id=prob_id,
            source_problem_schema_version=getattr(spec_obj, "schema_version", "1.0"),
            created_at=now_iso,
            updated_at=now_iso,
            requirement_summary=summary,
            data_acquisition_objective=acq_obj,
            requirement_readiness=readiness,
            overall_confidence=overall_conf,
            ml_paradigm=ml_paradigm,
            task_type=task_type,
            task_family=task_family,
            domain=getattr(spec_obj, "domain", "General / Unknown"),
            subdomain=getattr(spec_obj, "subdomain", None),
            entities=entities,
            features=features,
            target_requirements=target_req,
            rl_requirements=rl_req,
            label_requirements=label_req,
            temporal_requirements=temporal_req,
            spatial_requirements=spatial_req,
            modality_requirements=modality_req,
            granularity_requirements=granularity_req,
            sample_size_guidance=sample_guidance,
            quality_requirements=quality_req,
            freshness_requirements=freshness_req,
            provenance_requirements=provenance_req,
            license_requirements=license_req,
            compatibility_requirements=compat_req,
            acquisition_constraints=acq_constraints,
            discovery_constraints=disc_constraints,
            required_data_items=required_items,
            useful_data_items=useful_items,
            optional_data_items=optional_items,
            unknown_data_items=unknown_items,
            identified_unknowns=unknowns,
            conflicts=conflicts,
            clarification_questions=clarification_questions
        )

    @classmethod
    def refine(cls, drs: DatasetRequirementSpecification, refinement_input: str) -> DatasetRequirementSpecification:
        """Non-destructively updates DRS fields affected by user clarification input."""
        now_iso = datetime.now(timezone.utc).isoformat()
        text_lower = (refinement_input or "").lower()
        affected_fields: List[str] = []
        prev_vals: Dict[str, Any] = {}
        new_vals: Dict[str, Any] = {}

        # 1. Refine Temporal Horizon / Window
        horizon_match = re.search(r"within\s+(\d+\s+(?:days?|months?|weeks?|years?|hours?))", text_lower)
        if horizon_match:
            new_horizon = f"within {horizon_match.group(1)}"
            affected_fields.append("temporal_requirements.prediction_horizon")
            prev_vals["temporal_requirements.prediction_horizon"] = drs.temporal_requirements.prediction_horizon
            new_vals["temporal_requirements.prediction_horizon"] = new_horizon
            drs.temporal_requirements.prediction_horizon = new_horizon
            drs.temporal_requirements.has_temporal_component = True

        window_match = re.search(r"(?:previous|last|past)\s+(\d+\s+(?:days?|months?|weeks?|years?))", text_lower)
        if window_match:
            new_window = f"previous {window_match.group(1)}"
            affected_fields.append("temporal_requirements.historical_window")
            prev_vals["temporal_requirements.historical_window"] = drs.temporal_requirements.historical_window
            new_vals["temporal_requirements.historical_window"] = new_window
            drs.temporal_requirements.historical_window = new_window
            drs.temporal_requirements.has_temporal_component = True

        # 2. Refine Label Availability
        if "fully labeled" in text_lower or "labeled dataset" in text_lower:
            affected_fields.append("label_requirements.label_availability")
            prev_vals["label_requirements.label_availability"] = drs.label_requirements.label_availability
            new_vals["label_requirements.label_availability"] = "LABELED_AVAILABLE"
            drs.label_requirements.label_availability = "LABELED_AVAILABLE"
            drs.label_requirements.annotation_required = False
        elif "unlabeled" in text_lower:
            affected_fields.append("label_requirements.label_availability")
            prev_vals["label_requirements.label_availability"] = drs.label_requirements.label_availability
            new_vals["label_requirements.label_availability"] = "UNLABELED"
            drs.label_requirements.label_availability = "UNLABELED"
            drs.label_requirements.annotation_required = True

        # 3. Refine Licensing / Commercial
        if "commercial" in text_lower:
            affected_fields.append("license_requirements.commercial_use_allowed")
            prev_vals["license_requirements.commercial_use_allowed"] = drs.license_requirements.commercial_use_allowed
            new_vals["license_requirements.commercial_use_allowed"] = True
            drs.license_requirements.commercial_use_allowed = True

        # Audit step
        audit_step = RefinementAuditStep(
            timestamp=now_iso,
            refinement_input=refinement_input,
            affected_fields=affected_fields or ["general_notes"],
            previous_values=prev_vals,
            new_values=new_vals,
            reasoning=f"User refinement applied at {now_iso}"
        )
        drs.refinement_history.append(audit_step)
        drs.updated_at = now_iso

        # If unknowns were resolved, recheck readiness
        if "within" in text_lower or "fully labeled" in text_lower:
            drs.identified_unknowns = [u for u in drs.identified_unknowns if "unspecified" not in u.lower()]
            if not drs.conflicts:
                drs.requirement_readiness = RequirementReadiness.COMPLETE.value if not drs.identified_unknowns else RequirementReadiness.PARTIALLY_SPECIFIED.value

        return drs
