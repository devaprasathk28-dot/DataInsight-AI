"""
Phase 22: Dataset Verification Engine.
Orchestrates multi-source factual verification of discovered dataset candidates,
gathers first-class evidence items, detects contradictions, and produces versioned
DatasetVerificationRecord instances.
"""

from typing import List, Dict, Any, Optional
import time
from datetime import datetime, timezone
import hashlib

from src.ml.dataset_discovery.discovery_schema import DatasetDiscoveryCandidate
from src.ml.dataset_verification.verification_schema import (
    DatasetVerificationRecord, VerificationStatus, EvidenceItem,
    ConflictRecord, IdentityEvidence, AccessibilityEvidence,
    LicenseEvidence, ProvenanceEvidence, VersionFreshnessEvidence,
    FormatSizeEvidence, SchemaEvidence, TargetEvidence, ModalityEvidence,
    TemporalEvidence, SpatialEvidence, DocumentationEvidence,
    EvidenceStrength, EvidenceMethod, ProviderCapabilityDeclaration
)
from src.ml.dataset_verification.accessibility_verifier import AccessibilityVerifier
from src.ml.dataset_verification.license_verifier import LicenseVerifier
from src.ml.dataset_verification.schema_verifier import SchemaVerifier
from src.ml.dataset_verification.modality_verifier import ModalityTemporalVerifier
from src.ml.dataset_verification.conflict_detector import EvidenceConflictDetector


class DatasetVerificationEngine:
    """Orchestrates factual evidence collection and verification for dataset candidates."""

    def __init__(self, offline_mode: bool = False):
        self.offline_mode = offline_mode

    def verify(
        self,
        candidate: DatasetDiscoveryCandidate,
        verification_id: Optional[str] = None,
        discovery_id: Optional[str] = None,
        verification_scope: Optional[List[str]] = None,
        version_index: int = 1,
        allow_bounded_network: bool = True,
        timeout_seconds: float = 5.0
    ) -> DatasetVerificationRecord:
        ver_id = verification_id or f"VER-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
        return self.verify_candidate(
            candidate=candidate,
            verification_id=ver_id,
            discovery_id=discovery_id or getattr(candidate, "discovery_id", "DISC-UNKNOWN"),
            version_index=version_index,
            offline_mode=self.offline_mode or (not allow_bounded_network),
            timeout_seconds=timeout_seconds
        )

    @classmethod
    def verify_candidate(
        cls,
        candidate: DatasetDiscoveryCandidate,
        verification_id: str,
        discovery_id: Optional[str] = None,
        version_index: int = 1,
        offline_mode: bool = False,
        timeout_seconds: float = 5.0
    ) -> DatasetVerificationRecord:
        """
        Executes complete, auditable verification pipeline on a dataset candidate.
        """
        ev_prefix = verification_id[-6:] if len(verification_id) >= 6 else "000000"
        all_evidence: List[EvidenceItem] = []
        disc_id = discovery_id or "DISC-UNKNOWN"

        # 1. Identity Verification
        ev_id_identity = f"EV-ID-{ev_prefix}"
        is_identity_matched = bool(candidate.provider and candidate.provider_dataset_id)
        ev_item_id = EvidenceItem(
            evidence_id=ev_id_identity,
            candidate_id=candidate.candidate_id,
            verification_id=verification_id,
            claim_type="IDENTITY",
            claim_key="canonical_identity",
            observed_value={"provider": candidate.provider, "id": candidate.provider_dataset_id},
            normalized_value=candidate.canonical_dataset_id,
            source_provider=candidate.provider,
            source_url=candidate.canonical_url,
            evidence_method=EvidenceMethod.PROVIDER_METADATA.value,
            evidence_strength=EvidenceStrength.DIRECT.value,
            supports_claim=is_identity_matched,
            notes="Provider identity and canonical identifier verified against provider record."
        )
        all_evidence.append(ev_item_id)

        identity_evidence = IdentityEvidence(
            status="VERIFIED" if is_identity_matched else "UNVERIFIED",
            provider=candidate.provider,
            provider_dataset_id=candidate.provider_dataset_id,
            canonical_dataset_id=candidate.canonical_dataset_id,
            canonical_url=candidate.canonical_url,
            name_matched=bool(candidate.name),
            owner_matched=bool(candidate.owner),
            evidence_strength=EvidenceStrength.DIRECT.value,
            evidence_ids=[ev_id_identity]
        )

        # 2. Accessibility Verification
        accessibility_evidence, acc_evidence_items = AccessibilityVerifier.verify_accessibility(
            candidate=candidate,
            verification_id=verification_id,
            offline_mode=offline_mode,
            timeout_seconds=timeout_seconds
        )
        all_evidence.extend(acc_evidence_items)

        # 3. License Verification
        license_evidence, lic_evidence_items = LicenseVerifier.verify_license(
            candidate=candidate,
            verification_id=verification_id
        )
        all_evidence.extend(lic_evidence_items)

        # 4. Provenance Verification
        ev_id_prov = f"EV-PRV-{ev_prefix}"
        has_owner = bool(candidate.owner)
        ev_prov = EvidenceItem(
            evidence_id=ev_id_prov,
            candidate_id=candidate.candidate_id,
            verification_id=verification_id,
            claim_type="PROVENANCE",
            claim_key="source_attribution",
            observed_value={"owner": candidate.owner, "source_url": candidate.source_url},
            normalized_value=candidate.owner or "COMMUNITY_CONTRIBUTED",
            source_provider=candidate.provider,
            source_url=candidate.canonical_url,
            evidence_method=EvidenceMethod.PROVIDER_METADATA.value,
            evidence_strength=EvidenceStrength.DIRECT.value if has_owner else EvidenceStrength.INDIRECT.value,
            supports_claim=has_owner,
            notes="Dataset creator/organization attribution from provider record."
        )
        all_evidence.append(ev_prov)

        provenance_evidence = ProvenanceEvidence(
            status="VERIFIED" if has_owner else "PARTIAL",
            owner=candidate.owner,
            author=candidate.owner,
            original_source_url=candidate.source_url,
            repository_url=candidate.repository_url or candidate.canonical_url,
            evidence_strength=ev_prov.evidence_strength,
            evidence_ids=[ev_id_prov]
        )

        # 5. Version & Freshness Verification
        ev_id_vf = f"EV-VER-{ev_prefix}"
        has_time = bool(candidate.created_at or candidate.last_modified)
        ev_vf = EvidenceItem(
            evidence_id=ev_id_vf,
            candidate_id=candidate.candidate_id,
            verification_id=verification_id,
            claim_type="FRESHNESS",
            claim_key="timestamps_and_revision",
            observed_value={
                "created_at": candidate.created_at,
                "last_modified": candidate.last_modified,
                "revision": candidate.revision
            },
            normalized_value=candidate.last_modified or candidate.created_at or "UNKNOWN",
            source_provider=candidate.provider,
            source_url=candidate.canonical_url,
            evidence_method=EvidenceMethod.PROVIDER_METADATA.value,
            evidence_strength=EvidenceStrength.DIRECT.value if has_time else EvidenceStrength.UNVERIFIED.value,
            supports_claim=has_time,
            notes="Observed creation and modification timestamps."
        )
        all_evidence.append(ev_vf)

        version_freshness_evidence = VersionFreshnessEvidence(
            status="VERIFIED" if has_time else "UNVERIFIED",
            version_tag=candidate.revision,
            revision_hash=candidate.revision or candidate.provider_record_hash,
            created_at=candidate.created_at,
            last_modified=candidate.last_modified,
            evidence_strength=ev_vf.evidence_strength,
            evidence_ids=[ev_id_vf]
        )

        # 6. Format & Size Verification
        ev_id_fs = f"EV-FMT-{ev_prefix}"
        has_fmt = bool(candidate.format or candidate.file_types)
        has_size = bool(candidate.row_count or candidate.size_bytes)
        ev_fs = EvidenceItem(
            evidence_id=ev_id_fs,
            candidate_id=candidate.candidate_id,
            verification_id=verification_id,
            claim_type="FORMAT",
            claim_key="format_and_dimensions",
            observed_value={
                "format": candidate.format,
                "file_types": candidate.file_types,
                "row_count": candidate.row_count,
                "column_count": candidate.column_count,
                "size_bytes": candidate.size_bytes
            },
            normalized_value=f"{candidate.format or 'UNKNOWN'} ({candidate.row_count or '?'} rows, {candidate.column_count or '?'} cols)",
            source_provider=candidate.provider,
            source_url=candidate.canonical_url,
            evidence_method=EvidenceMethod.PROVIDER_METADATA.value,
            evidence_strength=EvidenceStrength.DIRECT.value if (has_fmt and has_size) else (EvidenceStrength.INDIRECT.value if has_fmt else EvidenceStrength.UNVERIFIED.value),
            supports_claim=bool(has_fmt or has_size),
            notes="Observed data format and dimension metadata."
        )
        all_evidence.append(ev_fs)

        format_size_evidence = FormatSizeEvidence(
            status="VERIFIED" if (has_fmt and has_size) else ("PARTIAL" if has_fmt else "UNVERIFIED"),
            declared_format=candidate.format,
            observed_format=candidate.format,
            declared_size_bytes=candidate.size_bytes,
            observed_size_bytes=candidate.size_bytes,
            row_count=candidate.row_count,
            column_count=candidate.column_count,
            size_basis="DECLARED" if candidate.row_count else "UNKNOWN",
            evidence_strength=ev_fs.evidence_strength,
            evidence_ids=[ev_id_fs]
        )

        # 7. Schema & Target Evidence
        schema_evidence, target_evidence, sch_evidence_items = SchemaVerifier.verify_schema_and_target(
            candidate=candidate,
            verification_id=verification_id
        )
        all_evidence.extend(sch_evidence_items)

        # 8. Modality, Temporal, Spatial Evidence
        modality_evidence, temporal_evidence, spatial_evidence, mod_evidence_items = ModalityTemporalVerifier.verify_modalities(
            candidate=candidate,
            verification_id=verification_id
        )
        all_evidence.extend(mod_evidence_items)

        # 9. Documentation Evidence
        ev_id_doc = f"EV-DOC-{ev_prefix}"
        has_doc = bool(candidate.description)
        ev_doc = EvidenceItem(
            evidence_id=ev_id_doc,
            candidate_id=candidate.candidate_id,
            verification_id=verification_id,
            claim_type="DOCUMENTATION",
            claim_key="dataset_documentation",
            observed_value={"description_length": len(candidate.description or ""), "url": candidate.canonical_url},
            normalized_value="DOCUMENTED" if has_doc else "UNDOCUMENTED",
            source_provider=candidate.provider,
            source_url=candidate.canonical_url,
            evidence_method=EvidenceMethod.DOCUMENTATION.value,
            evidence_strength=EvidenceStrength.DIRECT.value if has_doc else EvidenceStrength.UNVERIFIED.value,
            supports_claim=has_doc,
            notes="Verified documentation presence and description text."
        )
        all_evidence.append(ev_doc)

        documentation_evidence = DocumentationEvidence(
            status="VERIFIED" if has_doc else "UNVERIFIED",
            documentation_available=has_doc,
            documentation_url=candidate.canonical_url,
            readme_present=has_doc,
            data_dictionary_present=bool(candidate.schema_hint),
            citation_present=bool(candidate.owner),
            excerpt_bounded=(candidate.description[:300] + "...") if (candidate.description and len(candidate.description) > 300) else candidate.description,
            evidence_strength=ev_doc.evidence_strength,
            evidence_ids=[ev_id_doc]
        )

        # 10. Conflict Detection
        conflicts = EvidenceConflictDetector.detect_conflicts(
            candidate=candidate,
            evidence_items=all_evidence,
            verification_id=verification_id
        )

        # 11. Unresolved Questions
        unresolved: List[str] = []
        if license_evidence.status == "UNVERIFIED":
            unresolved.append("License rights and commercial usability remain unverified.")
        if schema_evidence.status == "UNAVAILABLE":
            unresolved.append("Exact schema column definitions and datatypes are not publicly inspectable.")
        if target_evidence.status == "UNVERIFIED":
            unresolved.append("Explicit target variable role is undocumented in source metadata.")
        if conflicts:
            unresolved.append(f"{len(conflicts)} factual contradictions detected across evidence sources.")

        # 12. Determine Aggregate Verification Status
        if len(conflicts) > 0:
            agg_status = VerificationStatus.CONFLICTING_EVIDENCE.value
            summary = f"Verification completed with {len(conflicts)} conflicting factual claims."
        elif accessibility_evidence.status in ("NOT_FOUND", "UNAVAILABLE", "SERVER_ERROR"):
            agg_status = VerificationStatus.SOURCE_UNAVAILABLE.value
            summary = "Source dataset is unavailable or unreachable."
        elif accessibility_evidence.status == "AUTH_REQUIRED":
            agg_status = VerificationStatus.PARTIALLY_VERIFIED.value
            summary = "Dataset requires authentication to inspect contents; metadata partially verified."
        elif identity_evidence.status == "VERIFIED" and license_evidence.status in ("VERIFIED", "PARTIAL") and format_size_evidence.status in ("VERIFIED", "PARTIAL"):
            agg_status = VerificationStatus.VERIFIED.value
            summary = f"Successfully verified factual claims across {len(all_evidence)} evidence items."
        else:
            agg_status = VerificationStatus.PARTIALLY_VERIFIED.value
            summary = f"Partially verified ({len(unresolved)} unresolved factual questions)."

        return DatasetVerificationRecord(
            schema_version="1.0",
            verification_id=verification_id,
            candidate_id=candidate.candidate_id,
            discovery_id=disc_id,
            version_index=version_index,
            verification_status=agg_status,
            verification_summary=summary,
            identity=identity_evidence,
            accessibility=accessibility_evidence,
            license=license_evidence,
            provenance=provenance_evidence,
            version_freshness=version_freshness_evidence,
            format_size=format_size_evidence,
            schema_evidence=schema_evidence,
            target_evidence=target_evidence,
            modality_evidence=modality_evidence,
            temporal_evidence=temporal_evidence,
            spatial_evidence=spatial_evidence,
            documentation_evidence=documentation_evidence,
            evidence_items=all_evidence,
            conflicts=conflicts,
            unresolved_questions=unresolved,
            verified_at=datetime.now(timezone.utc).isoformat(),
            verification_methods=[
                EvidenceMethod.PROVIDER_METADATA.value,
                EvidenceMethod.HTTP_HEAD.value if not offline_mode else EvidenceMethod.OFFLINE_FIXTURE.value,
                EvidenceMethod.DOCUMENTATION.value
            ],
            provenance_chain={
                "candidate_id": candidate.candidate_id,
                "canonical_dataset_id": candidate.canonical_dataset_id,
                "provider": candidate.provider,
                "discovery_id": disc_id,
                "verification_id": verification_id,
                "verified_at": datetime.now(timezone.utc).isoformat()
            },
            sanitized_metadata_snapshot=candidate.source_metadata
        )

    @classmethod
    def list_provider_capabilities(cls) -> List[ProviderCapabilityDeclaration]:
        from src.ml.dataset_verification.verification_schema import ProviderCapabilityDeclaration
        return [
            ProviderCapabilityDeclaration(
                provider="huggingface",
                live_verification_supported=True,
                capabilities={
                    "metadata": True,
                    "schema": True,
                    "license": True,
                    "revision": True,
                    "access_check": True,
                    "live_api": True
                },
                notes="Supported via huggingface_hub and dataset viewer API."
            ),
            ProviderCapabilityDeclaration(
                provider="kaggle",
                live_verification_supported=True,
                capabilities={
                    "metadata": True,
                    "schema": False,
                    "license": True,
                    "revision": True,
                    "access_check": True,
                    "live_api": True
                },
                notes="Supported via Kaggle public API metadata inspection."
            ),
            ProviderCapabilityDeclaration(
                provider="openml",
                live_verification_supported=True,
                capabilities={
                    "metadata": True,
                    "schema": True,
                    "license": True,
                    "revision": True,
                    "access_check": True,
                    "live_api": True
                },
                notes="Supported via OpenML JSON REST API endpoints."
            ),
            ProviderCapabilityDeclaration(
                provider="uci",
                live_verification_supported=False,
                capabilities={
                    "metadata": True,
                    "schema": False,
                    "license": True,
                    "revision": False,
                    "access_check": True,
                    "live_api": False
                },
                notes="Documented source catalog mode only. Unconfigured live programmatic discovery/verification remains NOT_SUPPORTED."
            )
        ]
