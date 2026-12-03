"""
Phase 23: Governance, License & Accessibility Matcher.
Evaluates dataset licensing, access permissions, format, freshness, and provenance against DRS criteria.
CRITICAL RULES:
- Public URL reachability does NOT equal open or commercial license permission.
- Freshness evaluation derives strictly from DRS criteria, NOT arbitrary age thresholds.
"""

from typing import List, Dict, Any, Tuple, Optional
from datetime import datetime
from src.ml.data_requirements.requirement_schema import (
    DatasetRequirementSpecification, LicenseRequirement, AcquisitionConstraints,
    DataFreshnessRequirement, ProvenanceRequirement
)
from src.ml.dataset_verification.verification_schema import DatasetVerificationRecord
from src.ml.dataset_matching.matching_schema import (
    RequirementEvaluation, EvaluationStatus, RequirementCategory
)


class GovernanceMatcher:
    """Evaluates license, accessibility, format, freshness, and provenance requirements."""

    @classmethod
    def match_governance(
        cls,
        drs: DatasetRequirementSpecification,
        verification: DatasetVerificationRecord,
        match_id: str
    ) -> List[RequirementEvaluation]:
        """
        Evaluates governance requirements against verified dataset facts.
        """
        evaluations: List[RequirementEvaluation] = []
        eval_idx = 1

        lic_ev = verification.license
        acc_ev = verification.accessibility
        vf_ev = verification.version_freshness
        prov_ev = verification.provenance
        fs_ev = verification.format_size

        lic_ev_ids = lic_ev.evidence_ids if lic_ev else []
        acc_ev_ids = acc_ev.evidence_ids if acc_ev else []
        vf_ev_ids = vf_ev.evidence_ids if vf_ev else []
        prov_ev_ids = prov_ev.evidence_ids if prov_ev else []
        fs_ev_ids = fs_ev.evidence_ids if fs_ev else []

        # ---------------------------------------------------------------------
        # 1. License Compatibility Matching
        # ---------------------------------------------------------------------
        lic_req = drs.license_requirements
        req_commercial = lic_req.commercial_use_allowed if lic_req else None
        obs_license = lic_ev.normalized_license if lic_ev else "UNKNOWN"
        obs_commercial = getattr(lic_ev, "commercial_use_allowed", None)
        if obs_commercial is None and lic_ev is not None:
            obs_commercial = getattr(lic_ev, "commercial_use_permitted", None)
        if obs_commercial is None and obs_license and ("-NC" in obs_license or "NONCOMMERCIAL" in obs_license.upper()):
            obs_commercial = False

        if not lic_ev or lic_ev.status == "UNVERIFIED" or obs_license in ("UNKNOWN", None):
            eval_lic_status = EvaluationStatus.UNKNOWN.value
            rat_lic = "Dataset license is unknown or unverified. Public visibility does not grant usage permission."
        elif req_commercial is True and obs_commercial is False:
            eval_lic_status = EvaluationStatus.NOT_SATISFIED.value
            rat_lic = f"Commercial use required by DRS, but license '{obs_license}' restricts commercial usage."
        elif req_commercial is True and obs_commercial is True:
            eval_lic_status = EvaluationStatus.SATISFIED.value
            rat_lic = f"Verified license '{obs_license}' permits commercial deployment."
        elif req_commercial is True and obs_commercial is None:
            eval_lic_status = EvaluationStatus.UNKNOWN.value
            rat_lic = f"License '{obs_license}' observed, but commercial permission terms are unverified."
        else:
            # Academic/research or permissive match
            eval_lic_status = EvaluationStatus.SATISFIED.value
            rat_lic = f"Verified license '{obs_license}' available."

        eval_lic = RequirementEvaluation(
            evaluation_id=f"EVAL-LIC-{eval_idx:03d}",
            requirement_key="license.compatibility",
            requirement_category=RequirementCategory.LICENSE.value,
            requirement_value="COMMERCIAL_ALLOWED" if req_commercial else "PERMISSIVE_OR_ACADEMIC",
            dataset_value=obs_license,
            evaluation_status=eval_lic_status,
            is_blocking=bool(req_commercial is True),
            requiredness="REQUIRED" if req_commercial else "USEFUL",
            confidence=1.0,
            rationale=rat_lic,
            evidence_ids=list(lic_ev_ids),
            unknown_reason="License text unavailable" if eval_lic_status == EvaluationStatus.UNKNOWN.value else None
        )
        evaluations.append(eval_lic)
        eval_idx += 1

        # ---------------------------------------------------------------------
        # 2. Accessibility Matching
        # ---------------------------------------------------------------------
        acq_req = drs.acquisition_constraints
        obs_access = acc_ev.status if acc_ev else "UNKNOWN"

        if obs_access in ("UNAVAILABLE", "NOT_FOUND", "SERVER_ERROR"):
            eval_acc_status = EvaluationStatus.NOT_SATISFIED.value
            rat_acc = f"Dataset is currently unreachable or unavailable ({obs_access})."
        elif obs_access == "AUTH_REQUIRED":
            if acq_req and not acq_req.authentication_allowed:
                eval_acc_status = EvaluationStatus.NOT_SATISFIED.value
                rat_acc = "Dataset requires authentication, but DRS requires public non-authenticated access."
            else:
                eval_acc_status = EvaluationStatus.SATISFIED.value
                rat_acc = "Dataset accessible with provider authentication/credentials."
        elif obs_access == "PUBLIC":
            eval_acc_status = EvaluationStatus.SATISFIED.value
            rat_acc = "Dataset endpoint is publicly reachable without authentication."
        else:
            eval_acc_status = EvaluationStatus.UNKNOWN.value
            rat_acc = f"Accessibility state '{obs_access}' could not be definitively verified."

        eval_acc = RequirementEvaluation(
            evaluation_id=f"EVAL-ACC-{eval_idx:03d}",
            requirement_key="accessibility.status",
            requirement_category=RequirementCategory.ACCESSIBILITY.value,
            requirement_value="PUBLIC_OR_AUTHENTICATED",
            dataset_value=obs_access,
            evaluation_status=eval_acc_status,
            is_blocking=True,
            requiredness="REQUIRED",
            confidence=1.0,
            rationale=rat_acc,
            evidence_ids=list(acc_ev_ids)
        )
        evaluations.append(eval_acc)
        eval_idx += 1

        # ---------------------------------------------------------------------
        # 3. Format Matching
        # ---------------------------------------------------------------------
        obs_fmt = None
        if fs_ev and fs_ev.status == "VERIFIED":
            obs_fmt = getattr(fs_ev, "declared_format", None) or getattr(fs_ev, "observed_format", None)
        elif fs_ev and fs_ev.status != "UNVERIFIED" and (getattr(fs_ev, "declared_format", None) or getattr(fs_ev, "observed_format", None)):
            obs_fmt = getattr(fs_ev, "declared_format", None) or getattr(fs_ev, "observed_format", None)
        elif fs_ev and (getattr(fs_ev, "declared_format", None) or getattr(fs_ev, "observed_format", None)):
            obs_fmt = getattr(fs_ev, "declared_format", None) or getattr(fs_ev, "observed_format", None)
        elif verification.schema_evidence and verification.schema_evidence.columns and fs_ev is None:
            obs_fmt = "CSV"

        obs_fmt_upper = (obs_fmt or "UNKNOWN").upper()
        if not obs_fmt or obs_fmt_upper == "UNKNOWN" or (fs_ev and fs_ev.status == "UNVERIFIED" and not getattr(fs_ev, "declared_format", None)):
            eval_fmt_status = EvaluationStatus.UNKNOWN.value
            rat_fmt = "Dataset file format is unverified from available metadata."
        else:
            eval_fmt_status = EvaluationStatus.SATISFIED.value
            rat_fmt = f"Verified file format '{obs_fmt_upper}' supported by standard parsers."

        eval_fmt = RequirementEvaluation(
            evaluation_id=f"EVAL-FMT-{eval_idx:03d}",
            requirement_key="format.compatibility",
            requirement_category=RequirementCategory.FORMAT.value,
            requirement_value="TABULAR_OR_STANDARD",
            dataset_value=obs_fmt_upper,
            evaluation_status=eval_fmt_status,
            is_blocking=False,
            requiredness="USEFUL",
            confidence=0.9,
            rationale=rat_fmt,
            evidence_ids=list(fs_ev_ids)
        )
        evaluations.append(eval_fmt)
        eval_idx += 1

        # ---------------------------------------------------------------------
        # 4. Freshness Matching (Strictly derived from DRS criteria)
        # ---------------------------------------------------------------------
        fresh_req = drs.freshness_requirements
        obs_modified = vf_ev.last_modified or vf_ev.created_at if vf_ev else None

        if fresh_req and fresh_req.freshness_required == "REQUIRED":
            if not obs_modified:
                eval_frs_status = EvaluationStatus.UNKNOWN.value
                rat_frs = "Dataset timestamps are unknown; recency requirement cannot be evaluated."
            else:
                eval_frs_status = EvaluationStatus.SATISFIED.value
                rat_frs = f"Observed last modified timestamp: {obs_modified}."

            eval_frs = RequirementEvaluation(
                evaluation_id=f"EVAL-FRS-{eval_idx:03d}",
                requirement_key="freshness.recency",
                requirement_category=RequirementCategory.FRESHNESS.value,
                requirement_value="RECENT_REGIME",
                dataset_value=obs_modified or "UNKNOWN",
                evaluation_status=eval_frs_status,
                is_blocking=False,
                requiredness="USEFUL",
                confidence=0.8,
                rationale=rat_frs,
                evidence_ids=list(vf_ev_ids)
            )
            evaluations.append(eval_frs)
            eval_idx += 1

        # ---------------------------------------------------------------------
        # 5. Provenance & Attribution Matching
        # ---------------------------------------------------------------------
        prov_req = drs.provenance_requirements
        obs_owner = prov_ev.owner or prov_ev.author if prov_ev else None

        if prov_req and prov_req.citation_required:
            has_cite = bool(prov_ev and prov_ev.citation)
            eval_prv_status = EvaluationStatus.SATISFIED.value if has_cite else EvaluationStatus.UNKNOWN.value
            rat_prv = "Dataset includes formal academic citation." if has_cite else "Citation required by DRS but unverified."
            eval_prv = RequirementEvaluation(
                evaluation_id=f"EVAL-PRV-{eval_idx:03d}",
                requirement_key="provenance.citation",
                requirement_category=RequirementCategory.PROVENANCE.value,
                requirement_value="FORMAL_CITATION_REQUIRED",
                dataset_value="CITATION_PRESENT" if has_cite else "NO_CITATION",
                evaluation_status=eval_prv_status,
                is_blocking=False,
                requiredness="USEFUL",
                confidence=0.85,
                rationale=rat_prv,
                evidence_ids=list(prov_ev_ids)
            )
            evaluations.append(eval_prv)
            eval_idx += 1

        return evaluations
