"""
Phase 24: Governance & License Interaction Analyzer.
Evaluates collective license interactions, commercial usage rights, access constraints,
and provenance preservation across all bundle members.
CRITICAL RULES:
- Public URL + unknown license MUST NOT become license compatible.
- Any non-commercial license in a commercial-use bundle MUST trigger a license conflict / blocking issue.
- Do NOT make speculative legal claims; reflect explicit SPDX and verification metadata.
"""

from typing import List, Dict, Any, Optional, Tuple
from src.ml.dataset_verification.verification_schema import DatasetVerificationRecord
from src.ml.data_requirements.requirement_schema import DatasetRequirementSpecification
from src.ml.dataset_bundle.bundle_schema import (
    GovernanceCompatibilityStatus, BundleMember
)


class GovernanceCompatibilityAnalyzer:
    """Evaluates multi-dataset license interactions and accessibility constraints."""

    PERMISSIVE_LICENSES = {
        "MIT", "APACHE-2.0", "BSD-2-CLAUSE", "BSD-3-CLAUSE", "CC0-1.0",
        "CC-BY-4.0", "CC-BY-3.0", "UNLICENSE", "ISC"
    }

    COPYLEFT_LICENSES = {
        "GPL-2.0", "GPL-3.0", "AGPL-3.0", "LGPL-2.1", "LGPL-3.0", "MPL-2.0",
        "CC-BY-SA-4.0", "CC-BY-SA-3.0"
    }

    NON_COMMERCIAL_LICENSES = {
        "CC-BY-NC-4.0", "CC-BY-NC-3.0", "CC-BY-NC-SA-4.0", "CC-BY-NC-ND-4.0"
    }

    @classmethod
    def evaluate_bundle_governance(
        cls,
        verifications: List[DatasetVerificationRecord],
        drs: Optional[DatasetRequirementSpecification] = None
    ) -> Tuple[str, List[str], List[Dict[str, Any]], str]:
        """
        Evaluates collective governance, license interactions, and access requirements.
        """
        commercial_required = False
        if drs and drs.license_requirements:
            commercial_required = drs.license_requirements.commercial_use_allowed is True

        auth_allowed = True
        if drs and drs.acquisition_constraints:
            auth_allowed = drs.acquisition_constraints.authentication_allowed is not False

        blocking_issues: List[str] = []
        conflicts: List[Dict[str, Any]] = []
        conditions: List[str] = []

        licenses_observed: List[str] = []
        has_unknown_license = False
        has_non_commercial = False
        has_copyleft = False

        for ver in verifications:
            lic = ver.license
            cand_id = ver.candidate_id
            norm_lic = (getattr(lic, "normalized_license", None) or "").upper() if lic else ""
            raw_lic = (getattr(lic, "raw_license_text", None) or "").upper() if lic else ""
            comm_permitted = getattr(lic, "commercial_use_allowed", getattr(lic, "commercial_use_permitted", None)) if lic else None

            if not lic or getattr(lic, "status", "UNVERIFIED") in ("UNVERIFIED", "UNKNOWN") or not norm_lic:
                has_unknown_license = True
                licenses_observed.append(f"{cand_id}: UNVERIFIED")
                continue

            licenses_observed.append(f"{cand_id}: {norm_lic}")

            if norm_lic in cls.NON_COMMERCIAL_LICENSES or comm_permitted is False:
                has_non_commercial = True
                conflicts.append({
                    "conflict_type": "LICENSE_COMMERCIAL_RESTRICTION",
                    "candidate_id": cand_id,
                    "license": norm_lic,
                    "details": "Non-commercial dataset cannot be bundled for commercial ML applications."
                })
                if commercial_required:
                    blocking_issues.append(
                        f"Candidate '{cand_id}' has non-commercial license '{norm_lic}', "
                        f"conflicting with commercial use requirement."
                    )

            if norm_lic in cls.COPYLEFT_LICENSES:
                has_copyleft = True
                conflicts.append({
                    "conflict_type": "COPYLEFT_RECIPROCAL_RESTRICTION",
                    "candidate_id": cand_id,
                    "license": norm_lic,
                    "details": f"Copyleft license '{norm_lic}' requires reciprocal sharing if derivative models/bundles are redistributed."
                })

            # Check Accessibility
            access = ver.accessibility
            access_st = getattr(access, "status", getattr(access, "access_status", "UNKNOWN")) if access else "UNKNOWN"
            is_auth = getattr(access, "authentication_required", False) or (access_st == "AUTH_REQUIRED")
            if is_auth and not auth_allowed:
                blocking_issues.append(f"Candidate '{cand_id}' requires authentication credentials, forbidden by acquisition constraints.")
            elif is_auth:
                conditions.append(f"Candidate '{cand_id}' requires provider account authentication credentials prior to bundle ingestion.")

        # Determine governance status
        if blocking_issues:
            status = GovernanceCompatibilityStatus.LICENSE_CONFLICT.value
            summary = f"License conflicts detected: {'; '.join(blocking_issues)}"
        elif has_unknown_license:
            status = GovernanceCompatibilityStatus.LICENSE_UNKNOWN.value
            summary = f"One or more bundle members have unverified licenses ({', '.join(licenses_observed)})."
        elif has_copyleft or has_non_commercial:
            status = GovernanceCompatibilityStatus.LICENSE_RESTRICTION.value
            summary = f"Bundle contains restricted licenses ({', '.join(licenses_observed)})."
        else:
            status = GovernanceCompatibilityStatus.LICENSE_COMPATIBLE.value
            summary = f"All bundle members have verified permissive/compatible open licenses ({', '.join(licenses_observed)})."

        return status, blocking_issues, conflicts, summary
