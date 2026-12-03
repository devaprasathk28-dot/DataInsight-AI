"""
Phase 22: Accessibility Verifier.
Performs bounded, non-destructive accessibility verification of candidate dataset URLs and APIs.
Strictly avoids downloading massive raw dataset payloads.
"""

from typing import Tuple, Optional, Dict, Any
import urllib.request
import urllib.error
import time

from src.ml.dataset_discovery.discovery_schema import DatasetDiscoveryCandidate
from src.ml.dataset_verification.verification_schema import (
    AccessibilityEvidence, AccessVerificationState, EvidenceItem, EvidenceStrength, EvidenceMethod
)


class AccessibilityVerifier:
    """Verifies reachability and access type of a dataset candidate."""

    @classmethod
    def verify_accessibility(
        cls,
        candidate: DatasetDiscoveryCandidate,
        verification_id: str,
        offline_mode: bool = False,
        timeout_seconds: float = 5.0
    ) -> Tuple[AccessibilityEvidence, list[EvidenceItem]]:
        """
        Executes bounded reachability verification for a dataset candidate.
        Uses HTTP HEAD or provider metadata checks.
        """
        evidence_items: list[EvidenceItem] = []
        ev_id = f"EV-ACC-{verification_id[-6:] if len(verification_id) >= 6 else '000000'}"

        url = candidate.canonical_url or candidate.source_url

        if offline_mode:
            # Deterministic offline verification
            is_auth = (candidate.access_type == "AUTH_REQUIRED" or getattr(candidate, "gated", False))
            is_unavail = (candidate.access_type in ("UNAVAILABLE", "NOT_FOUND"))
            if is_auth:
                access_state = AccessVerificationState.AUTH_REQUIRED.value
            elif is_unavail:
                access_state = AccessVerificationState.UNAVAILABLE.value
            else:
                access_state = AccessVerificationState.PUBLIC.value

            ev_item = EvidenceItem(
                evidence_id=ev_id,
                candidate_id=candidate.candidate_id,
                verification_id=verification_id,
                claim_type="ACCESSIBILITY",
                claim_key="access_status",
                observed_value=access_state,
                normalized_value=access_state,
                source_provider=candidate.provider,
                source_url=url,
                evidence_method=EvidenceMethod.OFFLINE_FIXTURE.value,
                evidence_strength=EvidenceStrength.DIRECT.value,
                supports_claim=True,
                notes="Verified via deterministic offline benchmark catalog."
            )
            evidence_items.append(ev_item)

            evidence = AccessibilityEvidence(
                status=access_state,
                canonical_url_reachable=not is_unavail,
                http_status_code=200 if not is_unavail else 404,
                final_url=url,
                access_type=candidate.access_type or "PUBLIC",
                authentication_required=is_auth,
                download_link_available=bool(candidate.canonical_url and not is_unavail),
                evidence_strength=EvidenceStrength.DIRECT.value,
                evidence_ids=[ev_id]
            )
            return evidence, evidence_items

        if not url:
            evidence = AccessibilityEvidence(
                status=AccessVerificationState.UNAVAILABLE.value,
                canonical_url_reachable=False,
                failure_reason="No canonical or source URL provided in candidate record.",
                evidence_strength=EvidenceStrength.DIRECT.value
            )
            return evidence, evidence_items

        # Live Bounded Verification
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "DataInsightAI-Verification/1.0"}
            )
            # Use HEAD request if possible
            req.get_method = lambda: "HEAD"

            with urllib.request.urlopen(req, timeout=timeout_seconds) as response:
                status_code = response.status
                final_url = response.geturl()
                is_reachable = (status_code == 200)

                ev_item = EvidenceItem(
                    evidence_id=ev_id,
                    candidate_id=candidate.candidate_id,
                    verification_id=verification_id,
                    claim_type="ACCESSIBILITY",
                    claim_key="http_reachability",
                    observed_value=status_code,
                    normalized_value=AccessVerificationState.PUBLIC.value if is_reachable else AccessVerificationState.UNKNOWN.value,
                    source_provider=candidate.provider,
                    source_url=url,
                    evidence_method=EvidenceMethod.HTTP_HEAD.value,
                    evidence_strength=EvidenceStrength.DIRECT.value,
                    supports_claim=is_reachable,
                    notes=f"HTTP HEAD returned {status_code}"
                )
                evidence_items.append(ev_item)

                evidence = AccessibilityEvidence(
                    status=AccessVerificationState.PUBLIC.value if is_reachable else AccessVerificationState.UNKNOWN.value,
                    canonical_url_reachable=is_reachable,
                    http_status_code=status_code,
                    final_url=final_url,
                    access_type="PUBLIC",
                    authentication_required=False,
                    download_link_available=True,
                    evidence_strength=EvidenceStrength.DIRECT.value,
                    evidence_ids=[ev_id]
                )
                return evidence, evidence_items

        except urllib.error.HTTPError as he:
            status_code = he.code
            if status_code in (401, 403):
                state = AccessVerificationState.AUTH_REQUIRED.value
                auth_req = True
            elif status_code == 404:
                state = AccessVerificationState.NOT_FOUND.value
                auth_req = False
            elif status_code == 429:
                state = AccessVerificationState.RATE_LIMITED.value
                auth_req = False
            else:
                state = AccessVerificationState.SERVER_ERROR.value
                auth_req = False

            ev_item = EvidenceItem(
                evidence_id=ev_id,
                candidate_id=candidate.candidate_id,
                verification_id=verification_id,
                claim_type="ACCESSIBILITY",
                claim_key="http_reachability",
                observed_value=status_code,
                normalized_value=state,
                source_provider=candidate.provider,
                source_url=url,
                evidence_method=EvidenceMethod.HTTP_HEAD.value,
                evidence_strength=EvidenceStrength.DIRECT.value,
                supports_claim=(state == AccessVerificationState.PUBLIC.value),
                notes=f"HTTP Error {status_code}"
            )
            evidence_items.append(ev_item)

            evidence = AccessibilityEvidence(
                status=state,
                canonical_url_reachable=False,
                http_status_code=status_code,
                final_url=url,
                access_type="AUTH_REQUIRED" if auth_req else "RESTRICTED",
                authentication_required=auth_req,
                download_link_available=False,
                failure_reason=f"HTTP {status_code} received.",
                evidence_strength=EvidenceStrength.DIRECT.value,
                evidence_ids=[ev_id]
            )
            return evidence, evidence_items

        except Exception as exc:
            ev_item = EvidenceItem(
                evidence_id=ev_id,
                candidate_id=candidate.candidate_id,
                verification_id=verification_id,
                claim_type="ACCESSIBILITY",
                claim_key="http_reachability",
                observed_value=str(exc),
                normalized_value=AccessVerificationState.UNAVAILABLE.value,
                source_provider=candidate.provider,
                source_url=url,
                evidence_method=EvidenceMethod.HTTP_HEAD.value,
                evidence_strength=EvidenceStrength.DIRECT.value,
                supports_claim=False,
                notes=str(exc)
            )
            evidence_items.append(ev_item)

            evidence = AccessibilityEvidence(
                status=AccessVerificationState.UNAVAILABLE.value,
                canonical_url_reachable=False,
                failure_reason=str(exc),
                evidence_strength=EvidenceStrength.DIRECT.value,
                evidence_ids=[ev_id]
            )
            return evidence, evidence_items
