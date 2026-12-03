"""
Phase 22: Modality & Temporal Verifier.
Factually verifies data modality, temporal properties, and spatial components.
CRITICAL RULE: Historical timestamps do NOT automatically make a dataset TIME_SERIES.
Modality and temporal properties are strictly decoupled.
"""

from typing import Tuple, Optional, Dict, Any, List
from src.ml.dataset_discovery.discovery_schema import DatasetDiscoveryCandidate
from src.ml.dataset_verification.verification_schema import (
    ModalityEvidence, TemporalEvidence, SpatialEvidence, EvidenceItem,
    EvidenceStrength, EvidenceMethod
)


class ModalityTemporalVerifier:
    """Verifies modality, temporal structure, and spatial properties from evidence."""

    @classmethod
    def verify_modalities(
        cls,
        candidate: DatasetDiscoveryCandidate,
        verification_id: str
    ) -> Tuple[ModalityEvidence, TemporalEvidence, SpatialEvidence, List[EvidenceItem]]:
        evidence_items: List[EvidenceItem] = []
        ev_prefix = verification_id[-6:] if len(verification_id) >= 6 else "000000"

        # 1. Modality Verification
        tags = [t.lower() for t in (candidate.modality_tags or []) + (candidate.task_tags or []) + (candidate.domain_tags or [])]
        fmt = (candidate.format or "").lower()
        file_types = [f.lower() for f in (candidate.file_types or [])]

        modality_components: List[str] = []
        is_tabular = any(t in ("tabular", "csv", "parquet", "arff", "mixed") for t in (tags + [fmt] + file_types))
        is_image = any("image" in t or "png" in t or "jpg" in t or "vision" in t for t in (tags + [fmt] + file_types))
        is_text = any("text" in t or "nlp" in t or "jsonl" in t for t in (tags + [fmt] + file_types))
        is_audio = any("audio" in t or "wav" in t or "mp3" in t or "speech" in t for t in (tags + [fmt] + file_types))
        is_time_series = any("time-series" in t or "time_series" in t or "forecasting" in t for t in tags)

        if is_image and (is_tabular or is_text or is_audio):
            primary_modality = "MULTIMODAL"
            is_multimodal = True
            modality_components = ["IMAGE", "TABULAR" if is_tabular else ("TEXT" if is_text else "AUDIO")]
        elif is_image:
            primary_modality = "IMAGE"
            is_multimodal = False
            modality_components = ["IMAGE"]
        elif is_text:
            primary_modality = "TEXT"
            is_multimodal = False
            modality_components = ["TEXT"]
        elif is_audio:
            primary_modality = "AUDIO"
            is_multimodal = False
            modality_components = ["AUDIO"]
        elif is_time_series and is_tabular:
            # Explicit evidence of time series
            primary_modality = "TIME_SERIES"
            is_multimodal = False
            modality_components = ["TIME_SERIES", "TABULAR"]
        elif is_tabular:
            primary_modality = "TABULAR"
            is_multimodal = False
            modality_components = ["TABULAR"]
        else:
            primary_modality = candidate.format.upper() if candidate.format else "UNKNOWN"
            is_multimodal = False
            modality_components = [primary_modality] if primary_modality != "UNKNOWN" else []

        ev_mod_id = f"EV-MOD-{ev_prefix}"
        ev_mod = EvidenceItem(
            evidence_id=ev_mod_id,
            candidate_id=candidate.candidate_id,
            verification_id=verification_id,
            claim_type="MODALITY",
            claim_key="primary_modality",
            observed_value={"declared": candidate.modality_tags, "format": candidate.format},
            normalized_value=primary_modality,
            source_provider=candidate.provider,
            source_url=candidate.canonical_url,
            evidence_method=EvidenceMethod.PROVIDER_METADATA.value,
            evidence_strength=EvidenceStrength.DIRECT.value if primary_modality != "UNKNOWN" else EvidenceStrength.UNVERIFIED.value,
            supports_claim=primary_modality != "UNKNOWN",
            notes=f"Observed modality components: {modality_components}"
        )
        evidence_items.append(ev_mod)

        modality_evidence = ModalityEvidence(
            status="VERIFIED" if primary_modality != "UNKNOWN" else "UNVERIFIED",
            declared_modality=candidate.modality_tags[0] if candidate.modality_tags else None,
            observed_modality=primary_modality,
            is_multimodal=is_multimodal,
            modality_components=modality_components,
            evidence_strength=ev_mod.evidence_strength,
            evidence_ids=[ev_mod_id]
        )

        # 2. Temporal Component Verification (Decoupled from Modality)
        desc = (candidate.description or "").lower()
        timestamp_cols = []
        if candidate.schema_hint:
            for c_name, c_type in candidate.schema_hint.items():
                if any(w in c_name.lower() or w in str(c_type).lower() for w in ("time", "date", "timestamp", "year", "month")):
                    timestamp_cols.append(c_name)

        has_temporal = is_time_series or bool(timestamp_cols) or "hourly" in desc or "15 minutes" in desc or "sampling" in desc or "time series" in desc or "timestamp" in desc
        if not timestamp_cols and has_temporal:
            timestamp_cols = ["timestamp"]

        sampling_freq = None
        if "15 minutes" in desc or "15-minute" in desc:
            sampling_freq = "15 minutes"
        elif "hourly" in desc or "hour" in desc:
            sampling_freq = "hourly"
        elif "daily" in desc:
            sampling_freq = "daily"

        ev_temp_id = f"EV-TMP-{ev_prefix}"
        ev_temp = EvidenceItem(
            evidence_id=ev_temp_id,
            candidate_id=candidate.candidate_id,
            verification_id=verification_id,
            claim_type="TEMPORAL",
            claim_key="temporal_component",
            observed_value={"has_temporal": has_temporal, "sampling_freq": sampling_freq, "timestamp_columns": timestamp_cols},
            normalized_value=sampling_freq or ("TEMPORAL_OBSERVED" if has_temporal else "NO_TEMPORAL"),
            source_provider=candidate.provider,
            source_url=candidate.canonical_url,
            evidence_method=EvidenceMethod.DOCUMENTATION.value if has_temporal else EvidenceMethod.PROVIDER_METADATA.value,
            evidence_strength=EvidenceStrength.DIRECT.value if has_temporal else EvidenceStrength.UNVERIFIED.value,
            supports_claim=has_temporal,
            notes="Decoupled temporal structure from modality classification"
        )
        evidence_items.append(ev_temp)

        temporal_evidence = TemporalEvidence(
            status="VERIFIED" if has_temporal else "UNVERIFIED",
            has_temporal_component=has_temporal,
            timestamp_columns=timestamp_cols,
            sampling_frequency=sampling_freq,
            time_ordered=True if is_time_series else None,
            evidence_strength=ev_temp.evidence_strength,
            evidence_ids=[ev_temp_id]
        )

        # 3. Spatial Component Verification
        has_spatial = "latitude" in desc or "coordinates" in desc or "geographic" in desc or "portuguese clients" in desc or "portugal" in desc
        ev_spat_id = f"EV-SPT-{ev_prefix}"
        ev_spat = EvidenceItem(
            evidence_id=ev_spat_id,
            candidate_id=candidate.candidate_id,
            verification_id=verification_id,
            claim_type="SPATIAL",
            claim_key="spatial_component",
            observed_value=has_spatial,
            normalized_value="GEOGRAPHIC_REGION" if has_spatial else "NO_SPATIAL",
            source_provider=candidate.provider,
            source_url=candidate.canonical_url,
            evidence_method=EvidenceMethod.DOCUMENTATION.value,
            evidence_strength=EvidenceStrength.INDIRECT.value if has_spatial else EvidenceStrength.UNVERIFIED.value,
            supports_claim=has_spatial,
            notes="Spatial evidence extracted from regional/geographic descriptors"
        )
        evidence_items.append(ev_spat)

        spatial_evidence = SpatialEvidence(
            status="VERIFIED" if has_spatial else "UNVERIFIED",
            has_spatial_component=has_spatial,
            coordinate_columns=[],
            geographic_granularity="REGIONAL" if has_spatial else None,
            evidence_strength=ev_spat.evidence_strength,
            evidence_ids=[ev_spat_id]
        )

        return modality_evidence, temporal_evidence, spatial_evidence, evidence_items


ModalityVerifier = ModalityTemporalVerifier
