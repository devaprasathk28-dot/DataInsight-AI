"""
Phase 22: License Verifier.
Factually verifies dataset license claims from provider metadata and source declarations.
CRITICAL RULE: Public access does NOT equal open or commercial-use license permission.
"""

from typing import Tuple, Optional, Dict, Any, List
from src.ml.dataset_discovery.discovery_schema import DatasetDiscoveryCandidate
from src.ml.dataset_verification.verification_schema import (
    LicenseEvidence, EvidenceItem, EvidenceStrength, EvidenceMethod
)


class LicenseVerifier:
    """Verifies and normalizes dataset licenses with explicit evidence provenance."""

    KNOWN_OPEN_LICENSES = {
        "mit": {"spdx": "MIT", "commercial": True, "open": True},
        "apache-2.0": {"spdx": "Apache-2.0", "commercial": True, "open": True},
        "apache 2.0": {"spdx": "Apache-2.0", "commercial": True, "open": True},
        "bsd-3-clause": {"spdx": "BSD-3-Clause", "commercial": True, "open": True},
        "cc-by-4.0": {"spdx": "CC-BY-4.0", "commercial": True, "open": True},
        "cc by 4.0": {"spdx": "CC-BY-4.0", "commercial": True, "open": True},
        "cc-by-sa-4.0": {"spdx": "CC-BY-SA-4.0", "commercial": True, "open": True},
        "creative commons attribution 4.0 international": {"spdx": "CC-BY-4.0", "commercial": True, "open": True},
        "cc0-1.0": {"spdx": "CC0-1.0", "commercial": True, "open": True},
        "cc0": {"spdx": "CC0-1.0", "commercial": True, "open": True},
        "public domain": {"spdx": "CC0-1.0", "commercial": True, "open": True},
        "gpl-3.0": {"spdx": "GPL-3.0", "commercial": False, "open": True},
        "gpl-2.0": {"spdx": "GPL-2.0", "commercial": False, "open": True},
        "cc-by-nc-4.0": {"spdx": "CC-BY-NC-4.0", "commercial": False, "open": True},
        "cc-by-nc-sa-4.0": {"spdx": "CC-BY-NC-SA-4.0", "commercial": False, "open": True}
    }

    @classmethod
    def verify_license(
        cls,
        candidate: DatasetDiscoveryCandidate,
        verification_id: str
    ) -> Tuple[LicenseEvidence, List[EvidenceItem]]:
        """
        Verifies license claim based strictly on available provider and source metadata.
        Does NOT guess or fabricate license rights.
        """
        evidence_items: List[EvidenceItem] = []
        raw_lic = candidate.license
        ev_id = f"EV-LIC-{verification_id[-6:] if len(verification_id) >= 6 else '000000'}"

        if not raw_lic or str(raw_lic).strip().lower() in ("unknown", "none", "null", ""):
            # Unverified / Unknown license
            ev_item = EvidenceItem(
                evidence_id=ev_id,
                candidate_id=candidate.candidate_id,
                verification_id=verification_id,
                claim_type="LICENSE",
                claim_key="license_declaration",
                observed_value=None,
                normalized_value="UNKNOWN",
                source_provider=candidate.provider,
                source_url=candidate.canonical_url,
                evidence_method=EvidenceMethod.PROVIDER_METADATA.value,
                evidence_strength=EvidenceStrength.UNVERIFIED.value,
                supports_claim=False,
                notes="No license metadata provided by source."
            )
            evidence_items.append(ev_item)

            evidence = LicenseEvidence(
                status="UNVERIFIED",
                raw_license_text=None,
                normalized_license="UNKNOWN",
                commercial_use_allowed=None,  # Unknown
                is_public_domain_or_open=None,
                evidence_strength=EvidenceStrength.UNVERIFIED.value,
                evidence_ids=[ev_id]
            )
            return evidence, evidence_items

        norm_key = str(raw_lic).strip().lower()
        known = cls.KNOWN_OPEN_LICENSES.get(norm_key)

        if known:
            spdx = known["spdx"]
            commercial = known["commercial"]
            is_open = known["open"]
            strength = EvidenceStrength.DIRECT.value
        else:
            spdx = str(raw_lic).strip()
            commercial = None  # Do not guess unknown licenses
            is_open = None
            strength = EvidenceStrength.INDIRECT.value

        ev_item = EvidenceItem(
            evidence_id=ev_id,
            candidate_id=candidate.candidate_id,
            verification_id=verification_id,
            claim_type="LICENSE",
            claim_key="license_declaration",
            observed_value=raw_lic,
            normalized_value=spdx,
            source_provider=candidate.provider,
            source_url=candidate.canonical_url,
            evidence_method=EvidenceMethod.PROVIDER_METADATA.value,
            evidence_strength=strength,
            supports_claim=True,
            notes=f"Declared license '{raw_lic}' normalized to '{spdx}'"
        )
        evidence_items.append(ev_item)

        evidence = LicenseEvidence(
            status="VERIFIED" if known else "PARTIAL",
            raw_license_text=str(raw_lic),
            normalized_license=spdx,
            license_url=candidate.license_url,
            commercial_use_allowed=commercial,
            is_public_domain_or_open=is_open,
            evidence_strength=strength,
            evidence_ids=[ev_id]
        )
        return evidence, evidence_items
