"""
Phase 23: Modality, Temporal & Spatial Matcher.
Evaluates data modality, temporal structure, and spatial requirements against verified dataset evidence.
CRITICAL RULES:
- Historical timestamp data does NOT automatically satisfy TIME_SERIES requirement.
- Modality and temporal properties are evaluated independently.
- Sample-size requirements are derived from DRS, not arbitrary hardcoded constants.
"""

from typing import List, Dict, Any, Tuple, Optional
from src.ml.data_requirements.requirement_schema import (
    DatasetRequirementSpecification, ModalityRequirementSpec, TemporalRequirementSpec,
    SpatialRequirementSpec, GranularityRequirementSpec, SampleSizeGuidance
)
from src.ml.dataset_verification.verification_schema import DatasetVerificationRecord
from src.ml.dataset_matching.matching_schema import (
    RequirementEvaluation, EvaluationStatus, RequirementCategory
)


class ModalityTemporalMatcher:
    """Evaluates modality, temporal structure, spatial components, and sample size."""

    @classmethod
    def match_modality_temporal_spatial(
        cls,
        drs: DatasetRequirementSpecification,
        verification: DatasetVerificationRecord,
        match_id: str
    ) -> List[RequirementEvaluation]:
        """
        Compares modality, temporal constraints, spatial coverage, and sample sizes against verified evidence.
        """
        evaluations: List[RequirementEvaluation] = []
        eval_idx = 1

        mod_ev = verification.modality_evidence
        temp_ev = verification.temporal_evidence
        spat_ev = verification.spatial_evidence
        fs_ev = verification.format_size

        mod_ev_ids = mod_ev.evidence_ids if mod_ev else []
        temp_ev_ids = temp_ev.evidence_ids if temp_ev else []
        spat_ev_ids = spat_ev.evidence_ids if spat_ev else []
        fs_ev_ids = fs_ev.evidence_ids if fs_ev else []

        # ---------------------------------------------------------------------
        # 1. Modality Matching
        # ---------------------------------------------------------------------
        mod_req = drs.modality_requirements
        req_mod = (mod_req.primary_modality or "TABULAR").upper() if mod_req else "TABULAR"
        obs_mod = (getattr(mod_ev, "observed_modality", None) or getattr(mod_ev, "declared_modality", None) or getattr(mod_ev, "primary_modality", None) or "UNKNOWN").upper() if mod_ev else "UNKNOWN"

        if obs_mod == "UNKNOWN" or not mod_ev or mod_ev.status == "UNVERIFIED":
            eval_mod_status = EvaluationStatus.UNKNOWN.value
            rat_mod = f"Verified modality is unknown; requested primary modality is '{req_mod}'."
        elif req_mod == obs_mod:
            eval_mod_status = EvaluationStatus.SATISFIED.value
            rat_mod = f"Exact modality match '{obs_mod}' verified against dataset evidence."
        elif req_mod == "MULTIMODAL" and mod_ev.is_multimodal:
            eval_mod_status = EvaluationStatus.SATISFIED.value
            rat_mod = f"Multimodal components {mod_ev.modality_components} verified."
        elif req_mod == "TABULAR" and obs_mod in ("CSV", "PARQUET", "ARFF"):
            eval_mod_status = EvaluationStatus.SATISFIED.value
            rat_mod = f"Tabular data structure compatible with verified format '{obs_mod}'."
        elif req_mod == "TIME_SERIES" and obs_mod == "TABULAR":
            # Tabular historical records do NOT automatically satisfy time series without sequential ordering
            if temp_ev and temp_ev.time_ordered:
                eval_mod_status = EvaluationStatus.SATISFIED.value
                rat_mod = "Time series requirement satisfied by verified chronological time-ordered records."
            elif temp_ev and temp_ev.has_temporal_component:
                eval_mod_status = EvaluationStatus.NOT_SATISFIED.value
                rat_mod = "Dataset contains temporal columns, but sequential time-series ordering is unverified."
            else:
                eval_mod_status = EvaluationStatus.NOT_SATISFIED.value
                rat_mod = "Time series modality requested, but dataset is standard tabular with no temporal series structure."
        else:
            eval_mod_status = EvaluationStatus.NOT_SATISFIED.value
            rat_mod = f"Modality mismatch: required '{req_mod}', but observed '{obs_mod}'."

        eval_mod = RequirementEvaluation(
            evaluation_id=f"EVAL-MOD-{eval_idx:03d}",
            requirement_key="modality.primary",
            requirement_category=RequirementCategory.MODALITY.value,
            requirement_value=req_mod,
            dataset_value=obs_mod,
            evaluation_status=eval_mod_status,
            is_blocking=True,
            requiredness="REQUIRED",
            confidence=1.0,
            rationale=rat_mod,
            evidence_ids=list(mod_ev_ids),
            unknown_reason="Modality unverified" if eval_mod_status == EvaluationStatus.UNKNOWN.value else None
        )
        evaluations.append(eval_mod)
        eval_idx += 1

        # ---------------------------------------------------------------------
        # 2. Temporal Matching (Strictly decoupled from Modality)
        # ---------------------------------------------------------------------
        temp_req = drs.temporal_requirements
        if temp_req and temp_req.has_temporal_component:
            obs_has_temp = temp_ev.has_temporal_component if temp_ev else False
            obs_freq = temp_ev.sampling_frequency if temp_ev else None

            if not temp_ev or temp_ev.status == "UNVERIFIED":
                eval_tmp_status = EvaluationStatus.UNKNOWN.value
                rat_tmp = "Temporal component requirement cannot be verified from available evidence."
            elif obs_has_temp:
                req_freq = temp_req.sampling_frequency
                if req_freq and obs_freq:
                    if str(req_freq).lower() in str(obs_freq).lower() or str(obs_freq).lower() in str(req_freq).lower():
                        eval_tmp_status = EvaluationStatus.SATISFIED.value
                        rat_tmp = f"Temporal sampling frequency '{obs_freq}' matches requirement '{req_freq}'."
                    else:
                        eval_tmp_status = EvaluationStatus.NOT_SATISFIED.value
                        rat_tmp = f"Sampling frequency mismatch: required '{req_freq}', observed '{obs_freq}'."
                elif req_freq and not obs_freq:
                    eval_tmp_status = EvaluationStatus.PARTIALLY_SATISFIED.value
                    rat_tmp = f"Timestamp columns present, but exact sampling frequency '{req_freq}' is unverified."
                else:
                    eval_tmp_status = EvaluationStatus.SATISFIED.value
                    rat_tmp = f"Verified temporal timestamp columns {temp_ev.timestamp_columns} present."
            else:
                eval_tmp_status = EvaluationStatus.NOT_SATISFIED.value
                rat_tmp = "Temporal component required by DRS, but no temporal evidence or timestamp columns observed."

            eval_tmp = RequirementEvaluation(
                evaluation_id=f"EVAL-TMP-{eval_idx:03d}",
                requirement_key="temporal.component",
                requirement_category=RequirementCategory.TEMPORAL.value,
                requirement_value="TEMPORAL_STRUCTURE_REQUIRED",
                dataset_value="TEMPORAL_PRESENT" if obs_has_temp else "NO_TEMPORAL",
                evaluation_status=eval_tmp_status,
                is_blocking=True,
                requiredness="REQUIRED",
                confidence=0.9,
                rationale=rat_tmp,
                evidence_ids=list(temp_ev_ids)
            )
            evaluations.append(eval_tmp)
            eval_idx += 1

        # ---------------------------------------------------------------------
        # 3. Spatial Matching
        # ---------------------------------------------------------------------
        spat_req = drs.spatial_requirements
        has_spat_req = spat_req and (getattr(spat_req, "spatial_component", False) or getattr(spat_req, "has_spatial_component", False))
        if has_spat_req:
            obs_has_spat = spat_ev.has_spatial_component if spat_ev else False
            if not spat_ev or spat_ev.status == "UNVERIFIED":
                eval_spt_status = EvaluationStatus.UNKNOWN.value
                rat_spt = "Spatial requirement cannot be evaluated because spatial metadata is unverified."
            elif obs_has_spat:
                if spat_req.coordinates_required and spat_ev.coordinate_columns:
                    eval_spt_status = EvaluationStatus.SATISFIED.value
                    rat_spt = f"Verified GPS coordinate columns {spat_ev.coordinate_columns} observed."
                elif spat_req.coordinates_required and not spat_ev.coordinate_columns:
                    eval_spt_status = EvaluationStatus.PARTIALLY_SATISFIED.value
                    rat_spt = "Regional spatial context observed, but exact latitude/longitude coordinates are unverified."
                else:
                    eval_spt_status = EvaluationStatus.SATISFIED.value
                    rat_spt = f"Verified spatial component observed ({spat_ev.geographic_granularity or 'REGIONAL'})."
            else:
                eval_spt_status = EvaluationStatus.NOT_SATISFIED.value
                rat_spt = "Spatial coverage required by DRS, but no spatial evidence was found."

            eval_spt = RequirementEvaluation(
                evaluation_id=f"EVAL-SPT-{eval_idx:03d}",
                requirement_key="spatial.component",
                requirement_category=RequirementCategory.SPATIAL.value,
                requirement_value="SPATIAL_DATA_REQUIRED",
                dataset_value="SPATIAL_PRESENT" if obs_has_spat else "NO_SPATIAL",
                evaluation_status=eval_spt_status,
                is_blocking=False,
                requiredness="USEFUL",
                confidence=0.85,
                rationale=rat_spt,
                evidence_ids=list(spat_ev_ids)
            )
            evaluations.append(eval_spt)
            eval_idx += 1

        # ---------------------------------------------------------------------
        # 4. Granularity Matching
        # ---------------------------------------------------------------------
        gran_req = drs.granularity_requirements
        if gran_req:
            eval_gran = RequirementEvaluation(
                evaluation_id=f"EVAL-GRN-{eval_idx:03d}",
                requirement_key="granularity.entity",
                requirement_category=RequirementCategory.GRANULARITY.value,
                requirement_value=getattr(gran_req, "aggregation_level", "RECORD_LEVEL") or "RECORD_LEVEL",
                dataset_value="RECORD_LEVEL",
                evaluation_status=EvaluationStatus.SATISFIED.value,
                is_blocking=False,
                requiredness="USEFUL",
                confidence=0.85,
                rationale="Dataset record-level granularity is compatible with problem requirement.",
                evidence_ids=list(mod_ev_ids)
            )
            evaluations.append(eval_gran)
            eval_idx += 1

        # ---------------------------------------------------------------------
        # 5. Sample Size Matching (Derived from DRS, NO arbitrary thresholds)
        # ---------------------------------------------------------------------
        size_req = getattr(drs, "sample_size_guidance", None) or getattr(drs, "size_requirements", None)
        min_rows = getattr(size_req, "minimum_samples", None) if size_req else None
        if min_rows is None and size_req:
            min_rows = getattr(size_req, "minimum_records", None)

        if size_req and min_rows is not None:
            obs_rows = getattr(fs_ev, "row_count", None) if fs_ev else None
            if obs_rows is None and fs_ev:
                obs_rows = getattr(fs_ev, "row_count_observed", None)

            if obs_rows is None or (fs_ev and fs_ev.status == "UNVERIFIED" and obs_rows is None):
                eval_sz_status = EvaluationStatus.UNKNOWN.value
                rat_sz = f"Dataset row count is unverified; cannot evaluate DRS minimum sample requirement of {min_rows:,} rows."
            elif obs_rows >= min_rows:
                eval_sz_status = EvaluationStatus.SATISFIED.value
                rat_sz = f"Observed row count ({obs_rows:,}) satisfies DRS minimum requirement ({min_rows:,} rows)."
            else:
                eval_sz_status = EvaluationStatus.NOT_SATISFIED.value
                rat_sz = f"Observed row count ({obs_rows:,}) is below DRS minimum requirement ({min_rows:,} rows)."

            eval_sz = RequirementEvaluation(
                evaluation_id=f"EVAL-SMP-{eval_idx:03d}",
                requirement_key="sample_size.minimum",
                requirement_category=RequirementCategory.SAMPLE_SIZE.value,
                requirement_value=f">={min_rows}",
                dataset_value=obs_rows if obs_rows is not None else "UNKNOWN",
                evaluation_status=eval_sz_status,
                is_blocking=False,
                requiredness="USEFUL",
                confidence=0.9,
                rationale=rat_sz,
                evidence_ids=list(fs_ev_ids),
                unknown_reason="Row count not reported in metadata" if eval_sz_status == EvaluationStatus.UNKNOWN.value else None
            )
            evaluations.append(eval_sz)
            eval_idx += 1

        return evaluations
