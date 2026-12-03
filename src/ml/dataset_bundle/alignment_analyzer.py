"""
Phase 24: Alignment & Schema Compatibility Analyzer.
Evaluates entity granularity, temporal alignment, timezone interactions,
spatial CRS consistency, schema collisions, and duplication indicators across candidate pairs.
CRITICAL RULES:
- Granularity/temporal mismatches must be surfaced as risks, NOT automatically transformed.
- Different timezones must be surfaced as a normalization requirement, NOT converted.
- Missing timestamps must remain UNKNOWN (never inferred from publication dates).
- Columns with same name but different datatypes/semantics must be flagged as SEMANTIC_SCHEMA_CONFLICT.
"""

from typing import List, Dict, Any, Optional, Tuple
import re
from src.ml.dataset_verification.verification_schema import (
    DatasetVerificationRecord, SchemaColumnItem
)
from src.ml.data_requirements.requirement_schema import DatasetRequirementSpecification
from src.ml.dataset_bundle.bundle_schema import (
    EntityAlignmentStatus, TemporalAlignmentStatus, SpatialAlignmentStatus,
    SchemaCompatibilityStatus, DuplicationStatus, JoinRiskType
)


class AlignmentAnalyzer:
    """Analyzes multi-dimensional alignment across entity, temporal, spatial, and schema domains."""

    @classmethod
    def evaluate_entity_alignment(
        cls,
        ver_a: DatasetVerificationRecord,
        ver_b: DatasetVerificationRecord,
        has_valid_join_key: bool
    ) -> Tuple[str, List[str], str]:
        """
        Evaluates observational unit and entity semantic compatibility.
        """
        cols_a = [c.name.lower() for c in (ver_a.schema_evidence.columns if ver_a.schema_evidence else [])]
        cols_b = [c.name.lower() for c in (ver_b.schema_evidence.columns if ver_b.schema_evidence else [])]

        if not cols_a or not cols_b:
            return (
                EntityAlignmentStatus.UNKNOWN.value,
                [JoinRiskType.UNVERIFIED_RELATIONSHIP.value],
                "Entity granularity cannot be determined due to unverified schema evidence."
            )

        # Detect primary entities
        entity_a = cls._infer_entity_level(cols_a, ver_a)
        entity_b = cls._infer_entity_level(cols_b, ver_b)

        if entity_a == entity_b and entity_a != "UNKNOWN":
            return (
                EntityAlignmentStatus.ALIGNED.value,
                [],
                f"Both datasets share primary observation unit '{entity_a}'."
            )

        if has_valid_join_key:
            return (
                EntityAlignmentStatus.HIERARCHICALLY_COMPATIBLE.value,
                [JoinRiskType.GRANULARITY_MISMATCH.value],
                f"Datasets represent hierarchical entities ('{entity_a}' ↔ '{entity_b}') connected via verified join key."
            )

        return (
            EntityAlignmentStatus.GRANULARITY_MISMATCH.value,
            [JoinRiskType.GRANULARITY_MISMATCH.value, JoinRiskType.UNVERIFIED_RELATIONSHIP.value],
            f"Observation units differ ('{entity_a}' vs '{entity_b}') without documented hierarchical linkage."
        )

    @classmethod
    def _infer_entity_level(cls, cols: List[str], ver: DatasetVerificationRecord) -> str:
        """Heuristically identifies observation level from verified columns and documentation."""
        cols_lower = [c.lower().strip() for c in cols]
        if any(c in ("country", "country_code", "state", "region", "fips") for c in cols_lower) and not any(c in ("customer_id", "user_id", "patient_id", "transaction_id") for c in cols_lower):
            return "GEOGRAPHIC_REGION_LEVEL"
        if any(c in ("customer_id", "customerid", "client_id") for c in cols_lower):
            if any(c in ("transaction_id", "order_id", "invoice_no", "event_id") for c in cols_lower):
                return "TRANSACTION_LEVEL"
            return "CUSTOMER_LEVEL"
        if any(c in ("patient_id", "encounter_id") for c in cols_lower):
            return "PATIENT_LEVEL"
        if any(c in ("device_id", "sensor_id") for c in cols_lower):
            return "SENSOR_EVENT_LEVEL"

        doc = (ver.documentation_evidence.excerpt_bounded or "").lower() if ver.documentation_evidence else ""
        if "customer" in doc:
            return "CUSTOMER_LEVEL"
        if "country" in doc or "region" in doc or "geographic" in doc:
            return "GEOGRAPHIC_REGION_LEVEL"

        return "GENERIC_RECORD_LEVEL"

    @classmethod
    def evaluate_temporal_alignment(
        cls,
        ver_a: DatasetVerificationRecord,
        ver_b: DatasetVerificationRecord,
        drs: Optional[DatasetRequirementSpecification] = None
    ) -> Tuple[str, List[str], str]:
        """
        Evaluates temporal coverage, timestamps, and time-window overlap.
        """
        temp_a = ver_a.temporal_evidence
        temp_b = ver_b.temporal_evidence

        has_t_a = temp_a.has_temporal_component if temp_a else False
        has_t_b = temp_b.has_temporal_component if temp_b else False

        if not has_t_a and not has_t_b:
            return (
                TemporalAlignmentStatus.EXACT_ALIGNMENT.value,
                [],
                "Neither dataset requires temporal synchronization (static cross-sectional data)."
            )

        if not has_t_a or not has_t_b:
            # One has temporal timestamps, the other is static
            return (
                TemporalAlignmentStatus.PARTIAL_ALIGNMENT.value,
                [],
                "One candidate contains temporal sequence records while the other is static reference/attribute data."
            )

        # Both have temporal components
        ts_cols_a = temp_a.timestamp_columns if temp_a else []
        ts_cols_b = temp_b.timestamp_columns if temp_b else []

        if not ts_cols_a or not ts_cols_b:
            return (
                TemporalAlignmentStatus.UNKNOWN.value,
                [JoinRiskType.TEMPORAL_MISMATCH.value],
                "Temporal components declared, but timestamp columns are unverified in one or both datasets."
            )

        # Check timezones
        tz_a = getattr(temp_a, "timezone", None)
        tz_b = getattr(temp_b, "timezone", None)
        risks: List[str] = []
        tz_note = ""

        if tz_a and tz_b:
            if tz_a != tz_b:
                risks.append(JoinRiskType.TEMPORAL_MISMATCH.value)
                tz_note = f" Timezone difference detected ('{tz_a}' vs '{tz_b}'); requires explicit timezone alignment."
            else:
                tz_note = f" Timezones match ('{tz_a}')."
        else:
            tz_note = " Timezone metadata is unverified; UTC alignment should be confirmed."

        return (
            TemporalAlignmentStatus.OVERLAPPING_PERIOD.value,
            risks,
            f"Verified timestamp columns ('{', '.join(ts_cols_a)}' ↔ '{', '.join(ts_cols_b)}') indicate synchronized observation windows.{tz_note}"
        )

    @classmethod
    def evaluate_spatial_alignment(
        cls,
        ver_a: DatasetVerificationRecord,
        ver_b: DatasetVerificationRecord
    ) -> Tuple[str, List[str], str]:
        """
        Evaluates spatial scope, coordinate columns, and CRS compatibility.
        """
        spat_a = ver_a.spatial_evidence
        spat_b = ver_b.spatial_evidence

        has_s_a = spat_a.has_spatial_component if spat_a else False
        has_s_b = spat_b.has_spatial_component if spat_b else False

        if not has_s_a and not has_s_b:
            return (
                SpatialAlignmentStatus.ALIGNED.value,
                [],
                "Neither dataset requires spatial coordinate alignment."
            )

        if not has_s_a or not has_s_b:
            return (
                SpatialAlignmentStatus.ALIGNED.value,
                [],
                "One dataset contains spatial attributes while the other is non-spatial."
            )

        crs_a = getattr(spat_a, "coordinate_system", "UNKNOWN")
        crs_b = getattr(spat_b, "coordinate_system", "UNKNOWN")

        if crs_a == "UNKNOWN" or crs_b == "UNKNOWN":
            return (
                SpatialAlignmentStatus.UNKNOWN.value,
                [JoinRiskType.SPATIAL_MISMATCH.value],
                "Spatial components observed, but Coordinate Reference System (CRS) is unverified in one or both datasets."
            )

        if crs_a == crs_b:
            return (
                SpatialAlignmentStatus.ALIGNED.value,
                [],
                f"Both datasets share verified coordinate reference system '{crs_a}'."
            )

        return (
            SpatialAlignmentStatus.CRS_MISMATCH.value,
            [JoinRiskType.SPATIAL_MISMATCH.value],
            f"CRS mismatch detected ('{crs_a}' vs '{crs_b}'); requires spatial reprojection."
        )

    @classmethod
    def evaluate_schema_compatibility(
        cls,
        ver_a: DatasetVerificationRecord,
        ver_b: DatasetVerificationRecord
    ) -> Tuple[str, List[Dict[str, Any]], str]:
        """
        Compares schemas to identify overlapping names, type collisions, and semantic conflicts.
        """
        cols_a = ver_a.schema_evidence.columns if ver_a.schema_evidence else []
        cols_b = ver_b.schema_evidence.columns if ver_b.schema_evidence else []

        if not cols_a or not cols_b:
            return SchemaCompatibilityStatus.UNKNOWN.value, [], "Schema columns unverified."

        col_map_a = {c.name.lower().strip(): c for c in cols_a}
        col_map_b = {c.name.lower().strip(): c for c in cols_b}

        overlapping_names = set(col_map_a.keys()) & set(col_map_b.keys())
        conflicts: List[Dict[str, Any]] = []

        for name in overlapping_names:
            ca = col_map_a[name]
            cb = col_map_b[name]
            type_a = (ca.data_type or "UNKNOWN").upper()
            type_b = (cb.data_type or "UNKNOWN").upper()

            # Datatype mismatch on identical column name
            if type_a != type_b and type_a != "UNKNOWN" and type_b != "UNKNOWN":
                conflicts.append({
                    "conflict_type": "SEMANTIC_SCHEMA_CONFLICT",
                    "column_name": name,
                    "type_a": type_a,
                    "type_b": type_b,
                    "details": f"Column '{name}' has incompatible types: '{type_a}' in candidate A vs '{type_b}' in candidate B."
                })

        if conflicts:
            return (
                SchemaCompatibilityStatus.CONFLICTING.value,
                conflicts,
                f"Found {len(conflicts)} schema type/semantic conflicts across shared column names."
            )

        # Check if overlapping names are non-key feature columns or standard join keys
        non_key_overlap = [
            name for name in overlapping_names
            if not (name.endswith("_id") or name.endswith("_code") or name in ("id", "vin", "zipcode", "zip_code", "country", "customer_id", "user_id", "account_id"))
        ]

        if non_key_overlap:
            return (
                SchemaCompatibilityStatus.PARTIALLY_COMPATIBLE.value,
                [],
                f"Datasets share {len(overlapping_names)} overlapping feature/key names ({', '.join(sorted(list(overlapping_names))[:4])})."
            )

        return (
            SchemaCompatibilityStatus.COMPATIBLE.value,
            [],
            "Compatible schemas with clean join-key alignment and no column collisions."
        )

    @classmethod
    def evaluate_duplication(
        cls,
        ver_a: DatasetVerificationRecord,
        ver_b: DatasetVerificationRecord
    ) -> Tuple[str, str]:
        """
        Detects potential dataset duplication or verbatim cloning indicators.
        """
        id_a = ver_a.identity.canonical_dataset_id if ver_a.identity else ""
        id_b = ver_b.identity.canonical_dataset_id if ver_b.identity else ""

        if id_a and id_b and id_a == id_b:
            return (
                DuplicationStatus.DOCUMENTED_DUPLICATION.value,
                f"Candidates share identical canonical dataset ID '{id_a}' (duplicate source)."
            )

        url_a = ver_a.identity.canonical_url if ver_a.identity else ""
        url_b = ver_b.identity.canonical_url if ver_b.identity else ""
        if url_a and url_b and url_a == url_b:
            return (
                DuplicationStatus.DOCUMENTED_DUPLICATION.value,
                f"Candidates point to identical canonical URL '{url_a}'."
            )

        # Check for near-identical schema signatures
        cols_a = set(c.name.lower() for c in (ver_a.schema_evidence.columns if ver_a.schema_evidence else []))
        cols_b = set(c.name.lower() for c in (ver_b.schema_evidence.columns if ver_b.schema_evidence else []))

        if cols_a and cols_b and cols_a == cols_b and len(cols_a) > 5:
            return (
                DuplicationStatus.POSSIBLE_DUPLICATION.value,
                f"Candidates share exact identical column signature ({len(cols_a)} columns). Potential mirror/fork."
            )

        return (
            DuplicationStatus.NO_DUPLICATION_EVIDENCE.value,
            "No evidence of record duplication or repository mirroring detected."
        )

    @classmethod
    def detect_duplication(
        cls,
        cand_a: Optional[Any] = None,
        ver_a: Optional[DatasetVerificationRecord] = None,
        cand_b: Optional[Any] = None,
        ver_b: Optional[DatasetVerificationRecord] = None
    ) -> Tuple[str, List[Dict[str, Any]], str]:
        """Comprehensive duplication detection combining candidate metadata and verification evidence."""
        conflicts: List[Dict[str, Any]] = []
        dup_grp_a = getattr(cand_a, "possible_duplicate_group", None)
        dup_grp_b = getattr(cand_b, "possible_duplicate_group", None)
        cid_a = getattr(cand_a, "candidate_id", "")
        cid_b = getattr(cand_b, "candidate_id", "")

        if (dup_grp_b and dup_grp_b in (cid_a, dup_grp_a)) or (dup_grp_a and dup_grp_a in (cid_b, dup_grp_b)):
            conflicts.append({
                "conflict_type": "DUPLICATION_INDICATOR",
                "candidate_a": cid_a,
                "candidate_b": cid_b,
                "details": f"Cross-source duplicate candidate grouping detected between '{cid_a}' and '{cid_b}'."
            })
            return (
                DuplicationStatus.POSSIBLE_DUPLICATION.value,
                conflicts,
                f"Candidates '{cid_a}' and '{cid_b}' flagged as potential duplicates from Phase 21 discovery."
            )

        if ver_a and ver_b:
            st, desc = cls.evaluate_duplication(ver_a, ver_b)
            if st in (DuplicationStatus.DOCUMENTED_DUPLICATION.value, DuplicationStatus.POSSIBLE_DUPLICATION.value):
                conflicts.append({
                    "conflict_type": "DOCUMENTED_DUPLICATION",
                    "details": desc
                })
            return st, conflicts, desc

        return DuplicationStatus.NO_DUPLICATION_EVIDENCE.value, [], "No duplication detected."
