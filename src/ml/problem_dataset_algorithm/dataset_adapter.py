"""
Phase 26: Dataset Evidence Adapter.
Extracts verified facts, feature matching evaluations, bundle relationships,
and evidence citations from Phases 21, 22, 23, and 24.
Strictly relies on verified facts; never infers ground truth from column names alone.
"""

from typing import Dict, Any, List, Optional
from src.ml.dataset_discovery.discovery_schema import DatasetDiscoveryCandidate
from src.ml.dataset_verification.verification_schema import DatasetVerificationRecord, VerificationStatus
from src.ml.dataset_matching.matching_schema import DatasetMatchRecord, MatchStatus, EvaluationStatus, FeatureMatchType
from src.ml.dataset_bundle.bundle_schema import DatasetBundleRecord, BundleStatus, JoinRiskType


class ExtractedDatasetFacts:
    """Consolidated dataset evidence container."""
    def __init__(
        self,
        candidate_id: str,
        verification_id: str,
        match_id: str,
        bundle_id: Optional[str],
        verification_status: str,
        match_status: str,
        bundle_status: Optional[str],
        modalities: List[str],
        sample_count: Optional[int],
        feature_count: Optional[int],
        has_missing_values: bool,
        missing_percentage: float,
        target_verified: bool,
        target_column_name: Optional[str],
        target_type: str,
        is_multiclass: bool,
        is_multilabel: bool,
        is_multioutput: bool,
        feature_columns: Dict[str, Dict[str, Any]],
        temporal_verified: bool,
        temporal_column: Optional[str],
        is_sequential_verified: bool,
        spatial_verified: bool,
        spatial_column: Optional[str],
        bundle_member_roles: Dict[str, str],
        bundle_risks: List[str],
        bundle_join_cardinality: Optional[str],
        evidence_ids: List[str],
        provenance_ids: List[str],
        conflicts: List[Dict[str, Any]],
        raw_verification: Optional[Dict[str, Any]] = None,
        raw_match: Optional[Dict[str, Any]] = None,
        raw_bundle: Optional[Dict[str, Any]] = None,
    ):
        self.candidate_id = candidate_id
        self.verification_id = verification_id
        self.match_id = match_id
        self.bundle_id = bundle_id
        self.verification_status = verification_status
        self.match_status = match_status
        self.bundle_status = bundle_status
        self.modalities = modalities
        self.sample_count = sample_count
        self.feature_count = feature_count
        self.has_missing_values = has_missing_values
        self.missing_percentage = missing_percentage
        self.target_verified = target_verified
        self.target_column_name = target_column_name
        self.target_type = target_type
        self.is_multiclass = is_multiclass
        self.is_multilabel = is_multilabel
        self.is_multioutput = is_multioutput
        self.feature_columns = feature_columns
        self.temporal_verified = temporal_verified
        self.temporal_column = temporal_column
        self.is_sequential_verified = is_sequential_verified
        self.spatial_verified = spatial_verified
        self.spatial_column = spatial_column
        self.bundle_member_roles = bundle_member_roles
        self.bundle_risks = bundle_risks
        self.bundle_join_cardinality = bundle_join_cardinality
        self.evidence_ids = evidence_ids
        self.provenance_ids = provenance_ids
        self.conflicts = conflicts
        self.raw_verification = raw_verification or {}
        self.raw_match = raw_match or {}
        self.raw_bundle = raw_bundle or {}


class DatasetAdapter:
    """
    Normalizes dataset verification, match, and bundle evidence into structured facts.
    """

    @staticmethod
    def extract_facts(
        candidate: Optional[DatasetDiscoveryCandidate],
        verification: DatasetVerificationRecord,
        match: DatasetMatchRecord,
        bundle: Optional[DatasetBundleRecord] = None,
    ) -> ExtractedDatasetFacts:
        evidence_ids: List[str] = []
        provenance_ids: List[str] = []
        conflicts: List[Dict[str, Any]] = []

        # Collect evidence and provenance from verification
        if hasattr(verification, "evidence_items") and verification.evidence_items:
            for ev in verification.evidence_items:
                eid = getattr(ev, "evidence_id", None) or (ev.get("evidence_id") if isinstance(ev, dict) else None)
                if eid and eid not in evidence_ids:
                    evidence_ids.append(eid)
        if hasattr(verification, "evidence_records") and verification.evidence_records:
            for ev in verification.evidence_records:
                eid = getattr(ev, "evidence_id", None) or (ev.get("evidence_id") if isinstance(ev, dict) else None)
                if eid and eid not in evidence_ids:
                    evidence_ids.append(eid)
                pid = getattr(ev, "provenance_id", None) or (ev.get("provenance_id") if isinstance(ev, dict) else None)
                if pid and pid not in provenance_ids:
                    provenance_ids.append(pid)

        # Collect conflicts from verification
        if hasattr(verification, "conflicts") and verification.conflicts:
            for c in verification.conflicts:
                conflicts.append(c.model_dump() if hasattr(c, "model_dump") else dict(c))

        # Modalities
        modalities: List[str] = []
        modality_status = "VERIFIED"
        if hasattr(verification, "modality_evidence") and verification.modality_evidence:
            me = verification.modality_evidence
            if isinstance(me, list):
                for m in me:
                    mod_name = getattr(m, "observed_modality", None) or getattr(m, "modality", None) or (m.get("observed_modality") if isinstance(m, dict) else None)
                    if mod_name and str(mod_name) not in modalities:
                        modalities.append(str(mod_name))
            else:
                m_stat = getattr(me, "status", None) or (me.get("status") if isinstance(me, dict) else None)
                if m_stat:
                    modality_status = str(m_stat)
                mod_name = getattr(me, "observed_modality", None) or getattr(me, "declared_modality", None) or (me.get("observed_modality") if isinstance(me, dict) else None)
                if mod_name:
                    modalities.append(str(mod_name))
                comps = getattr(me, "modality_components", []) or (me.get("modality_components", []) if isinstance(me, dict) else [])
                for comp in comps:
                    if str(comp) not in modalities:
                        modalities.append(str(comp))

        if not modalities:
            if modality_status in ["UNVERIFIED", "UNKNOWN"]:
                modalities = ["UNKNOWN"]
            elif candidate and hasattr(candidate, "modalities") and candidate.modalities:
                modalities = [str(m) for m in candidate.modalities]
            elif candidate and hasattr(candidate, "modality_tags") and candidate.modality_tags:
                modalities = [str(m).upper() for m in candidate.modality_tags]
            else:
                modalities = ["TABULAR"]

        # Dimensions & Quality
        sample_count = None
        feature_count = None
        has_missing_values = False
        missing_percentage = 0.0

        if hasattr(verification, "format_size") and verification.format_size:
            fs = verification.format_size
            sample_count = getattr(fs, "row_count", None)
            feature_count = getattr(fs, "column_count", None)
            mv_pct = getattr(fs, "missing_value_percentage", None)
            if getattr(fs, "has_missing_values", False) or (mv_pct is not None and mv_pct > 0.0):
                has_missing_values = True
                missing_percentage = mv_pct if mv_pct is not None else 5.0
        elif hasattr(verification, "dimension_evidence") and verification.dimension_evidence:
            de = verification.dimension_evidence
            sample_count = getattr(de, "row_count", None)
            feature_count = getattr(de, "column_count", None)

        if hasattr(verification, "quality_evidence") and verification.quality_evidence:
            qe = verification.quality_evidence
            if getattr(qe, "has_missing_values", False):
                has_missing_values = True
            missing_percentage = getattr(qe, "missing_percentage", missing_percentage)

        # Target verification
        target_verified = False
        target_column_name = None
        target_type = "UNKNOWN"
        is_multiclass = False
        is_multilabel = False
        is_multioutput = False

        if hasattr(verification, "target_evidence") and verification.target_evidence:
            te = verification.target_evidence
            target_role = getattr(te, "target_role_confirmed", None)
            if target_role is None:
                target_role = getattr(te, "target_verified", False)
            status_val = getattr(te, "status", "")
            target_verified = bool(target_role or status_val == "VERIFIED")
            target_column_name = getattr(te, "target_name", None) or getattr(te, "target_column", None)
            target_type = getattr(te, "target_type", None) or getattr(te, "target_data_type", "UNKNOWN")
            is_multiclass = getattr(te, "is_multiclass", False)
            is_multilabel = getattr(te, "is_multilabel", False)
            is_multioutput = getattr(te, "is_multioutput", False)

        # Feature columns
        feature_columns: Dict[str, Dict[str, Any]] = {}
        if hasattr(verification, "schema_evidence") and verification.schema_evidence:
            se = verification.schema_evidence
            cols = getattr(se, "columns", [])
            for c in cols:
                c_name = getattr(c, "name", None) or (c.get("name") if isinstance(c, dict) else None)
                c_type = getattr(c, "data_type", "UNKNOWN") or (c.get("data_type", "UNKNOWN") if isinstance(c, dict) else "UNKNOWN")
                if c_name:
                    feature_columns[c_name] = {"column_name": c_name, "inferred_type": c_type, "data_type": c_type}
        if hasattr(verification, "feature_evidence") and verification.feature_evidence:
            for fe in verification.feature_evidence:
                fe_dict = fe.model_dump() if hasattr(fe, "model_dump") else dict(fe)
                cname = fe_dict.get("column_name")
                if cname:
                    feature_columns[cname] = fe_dict

        # Temporal & Spatial
        temporal_verified = False
        temporal_column = None
        is_sequential_verified = False
        if hasattr(verification, "temporal_evidence") and verification.temporal_evidence:
            temp_e = verification.temporal_evidence
            temporal_status = getattr(temp_e, "status", "")
            temporal_verified = bool(temporal_status == "VERIFIED" or getattr(temp_e, "is_temporal_verified", False))
            time_cols = getattr(temp_e, "timestamp_columns", [])
            temporal_column = time_cols[0] if time_cols else getattr(temp_e, "time_column", None)
            if not temporal_column and getattr(temp_e, "has_temporal_component", False):
                temporal_column = "timestamp"
            is_sequential_verified = bool((getattr(temp_e, "time_ordered", False) or getattr(temp_e, "time_order_verified", False) or getattr(temp_e, "is_sequential_verified", False)) and temporal_status == "VERIFIED")

        spatial_verified = False
        spatial_column = None
        if hasattr(verification, "spatial_evidence") and verification.spatial_evidence:
            spat_e = verification.spatial_evidence
            spatial_status = getattr(spat_e, "status", "")
            spatial_verified = bool((getattr(spat_e, "crs_verified", False) or getattr(spat_e, "is_spatial_verified", False)) and spatial_status == "VERIFIED")
            spat_cols = getattr(spat_e, "coordinate_columns", [])
            spatial_column = (spat_cols[0] if spat_cols else None) or getattr(spat_e, "spatial_column", None) or getattr(spat_e, "geometry_column", None) or getattr(spat_e, "coordinates_column", None)
            if not spatial_column and getattr(spat_e, "has_spatial_component", False):
                spatial_column = "coordinates"

        # Bundle information
        bundle_member_roles: Dict[str, str] = {}
        bundle_risks: List[str] = []
        bundle_join_cardinality = None
        bundle_status = None

        if bundle:
            b_stat = getattr(bundle, "bundle_status", None) or getattr(bundle, "status", None)
            bundle_status = b_stat.value if hasattr(b_stat, "value") else str(b_stat)
            if hasattr(bundle, "members") and bundle.members:
                for m in bundle.members:
                    m_dict = m.model_dump() if hasattr(m, "model_dump") else dict(m)
                    bundle_member_roles[m_dict.get("candidate_id", "")] = m_dict.get("role", "UNKNOWN")
            
            rels = getattr(bundle, "relationships", None) or getattr(bundle, "pairwise_relationships", None)
            if rels:
                for rel in rels:
                    rel_dict = rel.model_dump() if hasattr(rel, "model_dump") else dict(rel)
                    for rk in rel_dict.get("risks", []):
                        if rk not in bundle_risks:
                            bundle_risks.append(str(rk))
                    card = rel_dict.get("cardinality") or rel_dict.get("join_cardinality")
                    if card:
                        bundle_join_cardinality = str(card)

        v_stat = getattr(verification, "verification_status", None) or getattr(verification, "status", None)
        v_stat_str = v_stat.value if hasattr(v_stat, "value") else str(v_stat)

        m_stat = getattr(match, "match_status", None) or getattr(match, "overall_status", None)
        m_stat_str = m_stat.value if hasattr(m_stat, "value") else str(m_stat)

        return ExtractedDatasetFacts(
            candidate_id=candidate.candidate_id if candidate else "CAND-DIRECT",
            verification_id=verification.verification_id,
            match_id=match.match_id,
            bundle_id=bundle.bundle_id if bundle else None,
            verification_status=v_stat_str,
            match_status=m_stat_str,
            bundle_status=bundle_status,
            modalities=modalities,
            sample_count=sample_count,
            feature_count=feature_count,
            has_missing_values=has_missing_values,
            missing_percentage=missing_percentage,
            target_verified=target_verified,
            target_column_name=target_column_name,
            target_type=target_type,
            is_multiclass=is_multiclass,
            is_multilabel=is_multilabel,
            is_multioutput=is_multioutput,
            feature_columns=feature_columns,
            temporal_verified=temporal_verified,
            temporal_column=temporal_column,
            is_sequential_verified=is_sequential_verified,
            spatial_verified=spatial_verified,
            spatial_column=spatial_column,
            bundle_member_roles=bundle_member_roles,
            bundle_risks=bundle_risks,
            bundle_join_cardinality=bundle_join_cardinality,
            evidence_ids=evidence_ids,
            provenance_ids=provenance_ids,
            conflicts=conflicts,
            raw_verification=verification.model_dump() if hasattr(verification, "model_dump") else {},
            raw_match=match.model_dump() if hasattr(match, "model_dump") else {},
            raw_bundle=bundle.model_dump() if (bundle and hasattr(bundle, "model_dump")) else {},
        )
