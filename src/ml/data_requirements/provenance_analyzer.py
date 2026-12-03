"""
Phase 20: Provenance & License Requirement Analyzer.
Extracts lineage, collection transparency, and license criteria without certifying specific datasets.
"""

from typing import Any, Tuple
from src.ml.data_requirements.requirement_schema import (
    ProvenanceRequirement, LicenseRequirement, RequirementPriority
)


class GovernanceAnalyzer:
    """Analyzes provenance, lineage, and licensing requirements."""

    @classmethod
    def analyze_provenance_and_license(cls, spec_obj: Any) -> Tuple[ProvenanceRequirement, LicenseRequirement]:
        constraints = getattr(spec_obj, "constraints", []) or []
        domain = getattr(spec_obj, "domain", "General / Unknown")
        risk_ctx = (getattr(spec_obj, "risk_context", "LOW") or "LOW").upper()

        is_regulated = domain in ["Healthcare", "Finance", "Cybersecurity", "Government"] or risk_ctx == "HIGH"

        provenance = ProvenanceRequirement(
            provenance_required=RequirementPriority.REQUIRED.value if is_regulated else RequirementPriority.PREFERRED.value,
            source_transparency="DOCUMENTED_METHODOLOGY_AND_SOURCE",
            collection_method="ETHICAL_OBSERVATIONAL_OR_SYSTEM_LOGS",
            versioning_required=True,
            reproducibility_required=True,
            documentation_required=True,
            citation_required=False,
            lineage_required=is_regulated
        )

        commercial_use = None
        prompt_text = (getattr(spec_obj, "original_user_prompt", "") + " " + getattr(spec_obj, "objective", "")).lower()
        if "commercial" in prompt_text or "production" in prompt_text:
            commercial_use = True
        elif "research" in prompt_text:
            commercial_use = False

        for c in constraints:
            desc = getattr(c, "description", "").lower()
            if "commercial" in desc:
                commercial_use = True
            elif "research" in desc:
                commercial_use = False

        license_req = LicenseRequirement(
            license_required=RequirementPriority.REQUIRED.value if is_regulated else RequirementPriority.PREFERRED.value,
            commercial_use_allowed=commercial_use,
            research_use_allowed=True,
            redistribution_allowed=None,
            access_restrictions="PUBLIC_OR_COMMERCIAL_PERMITTED" if commercial_use else "OPEN_OR_RESEARCH",
            unknown_license_policy="REJECT_UNVERIFIED_LICENSES_FOR_PRODUCTION"
        )

        return provenance, license_req
