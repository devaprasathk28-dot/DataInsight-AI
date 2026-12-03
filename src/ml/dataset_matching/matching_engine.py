"""
Phase 23: Problem–Dataset Matching Intelligence Engine.
Orchestrates fine-grained requirement evaluation, computes transparent coverage metrics,
determines deterministic compatibility status, and generates auditable match records.
CRITICAL RULES:
- NO ranking or "best dataset" recommendations.
- Every match decision traces to a Phase 20 requirement and Phase 22 evidence.
- Batch matching evaluates each candidate independently.
"""

from typing import List, Dict, Any, Optional
from datetime import datetime, timezone
from src.ml.problem_intelligence.problem_schema import ProblemSpecification
from src.ml.data_requirements.requirement_schema import DatasetRequirementSpecification
from src.ml.dataset_discovery.discovery_schema import DatasetDiscoveryCandidate
from src.ml.dataset_verification.verification_schema import DatasetVerificationRecord
from src.ml.dataset_matching.matching_schema import (
    DatasetMatchRecord, RequirementEvaluation, FeatureEvaluationItem,
    CoverageMetrics, MatchStatus, EvaluationStatus
)
from src.ml.dataset_matching.feature_matcher import FeatureMatcher
from src.ml.dataset_matching.target_matcher import TargetMatcher
from src.ml.dataset_matching.modality_temporal_matcher import ModalityTemporalMatcher
from src.ml.dataset_matching.governance_matcher import GovernanceMatcher


class DatasetMatchingEngine:
    """Production-grade Problem–Dataset Matching Intelligence Engine."""

    def __init__(self, offline_mode: bool = False):
        self.offline_mode = offline_mode

    def match(
        self,
        problem: ProblemSpecification,
        drs: Optional[DatasetRequirementSpecification] = None,
        candidate: Optional[DatasetDiscoveryCandidate] = None,
        verification: Optional[DatasetVerificationRecord] = None,
        match_id: Optional[str] = None,
        version_index: int = 1,
        requirement: Optional[DatasetRequirementSpecification] = None
    ) -> DatasetMatchRecord:
        """
        Evaluates compatibility between a Problem DRS and a verified dataset candidate.
        """
        drs_eff = drs or requirement
        if not drs_eff:
            raise ValueError("Dataset requirement specification (drs/requirement) is required.")
        if not candidate:
            raise ValueError("Dataset candidate is required.")
        if not verification:
            raise ValueError("Dataset verification record is required.")

        m_id = match_id or f"MAT-{verification.verification_id[-6:] if len(verification.verification_id) >= 6 else '000000'}"

        all_evaluations: List[RequirementEvaluation] = []
        all_feature_items: List[FeatureEvaluationItem] = []

        # 1. Feature Matching
        features = getattr(drs_eff, "features", None) or getattr(drs_eff, "feature_requirements", [])
        if features:
            feat_items, feat_evals = FeatureMatcher.match_features(
                feature_requirements=features,
                verification=verification,
                match_id=m_id
            )
            all_feature_items.extend(feat_items)
            all_evaluations.extend(feat_evals)

        # 2. Target & Paradigm Matching
        target_evals = TargetMatcher.match_target_and_paradigm(
            drs=drs_eff,
            verification=verification,
            match_id=m_id
        )
        all_evaluations.extend(target_evals)

        # 3. Modality, Temporal, Spatial & Sample Size Matching
        mod_evals = ModalityTemporalMatcher.match_modality_temporal_spatial(
            drs=drs_eff,
            verification=verification,
            match_id=m_id
        )
        all_evaluations.extend(mod_evals)

        # 4. Governance, License, Accessibility & Freshness Matching
        gov_evals = GovernanceMatcher.match_governance(
            drs=drs_eff,
            verification=verification,
            match_id=m_id
        )
        all_evaluations.extend(gov_evals)

        # ---------------------------------------------------------------------
        # ---------------------------------------------------------------------
        # 5. Compute Transparent Coverage Metrics & Partitioning
        # ---------------------------------------------------------------------
        total_reqs = len(all_evaluations)
        satisfied = [e for e in all_evaluations if e.evaluation_status in (EvaluationStatus.SATISFIED, EvaluationStatus.SATISFIED.value)]
        partial = [e for e in all_evaluations if e.evaluation_status in (EvaluationStatus.PARTIALLY_SATISFIED, EvaluationStatus.PARTIALLY_SATISFIED.value)]
        failed = [e for e in all_evaluations if e.evaluation_status in (EvaluationStatus.NOT_SATISFIED, EvaluationStatus.NOT_SATISFIED.value)]
        unknown = [e for e in all_evaluations if e.evaluation_status in (EvaluationStatus.UNKNOWN, EvaluationStatus.UNKNOWN.value)]
        conflicting = [e for e in all_evaluations if e.evaluation_status in (EvaluationStatus.CONFLICTING, EvaluationStatus.CONFLICTING.value)]
        na = [e for e in all_evaluations if e.evaluation_status in (EvaluationStatus.NOT_APPLICABLE, EvaluationStatus.NOT_APPLICABLE.value)]

        hard_constraints = [e for e in all_evaluations if e.is_blocking]
        soft_reqs = [e for e in all_evaluations if not e.is_blocking and e.evaluation_status not in (EvaluationStatus.NOT_APPLICABLE, EvaluationStatus.NOT_APPLICABLE.value)]
        unknown_reqs = [e for e in all_evaluations if e.evaluation_status in (EvaluationStatus.UNKNOWN, EvaluationStatus.UNKNOWN.value)]

        blocking_failures = [e for e in hard_constraints if e.evaluation_status in (EvaluationStatus.NOT_SATISFIED, EvaluationStatus.NOT_SATISFIED.value)]
        blocking_unknowns = [e for e in hard_constraints if e.evaluation_status in (EvaluationStatus.UNKNOWN, EvaluationStatus.UNKNOWN.value)]

        evaluated_count = total_reqs - len(na)
        coverage_pct = round((len(satisfied) / max(1, evaluated_count)) * 100.0, 1) if evaluated_count > 0 else 0.0
        evidence_coverage_pct = round(((len(satisfied) + len(partial)) / max(1, evaluated_count)) * 100.0, 1) if evaluated_count > 0 else 0.0

        coverage_summary = CoverageMetrics(
            total_requirements=total_reqs,
            evaluated_count=evaluated_count,
            satisfied_count=len(satisfied),
            partially_satisfied_count=len(partial),
            not_satisfied_count=len(failed),
            unknown_count=len(unknown),
            conflicting_count=len(conflicting),
            not_applicable_count=len(na),
            blocking_failures_count=len(blocking_failures),
            coverage_percentage=coverage_pct,
            evidence_coverage_percentage=evidence_coverage_pct
        )

        # ---------------------------------------------------------------------
        # 6. Deterministic Match Status Resolution
        # ---------------------------------------------------------------------
        blocking_issues: List[str] = [f"Blocking requirement '{e.requirement_key}' failed: {e.rationale}" for e in blocking_failures]
        missing_info: List[str] = [f"Requirement '{e.requirement_key}' is unverified: {e.rationale}" for e in unknown]
        conditional_reqs: List[str] = []

        if verification.accessibility and getattr(verification.accessibility, "access_status", getattr(verification.accessibility, "status", None)) == "AUTH_REQUIRED":
            conditional_reqs.append("Dataset requires user authentication/credentials with provider before download.")

        if blocking_failures:
            overall_status = MatchStatus.INCOMPATIBLE.value
        elif len(blocking_unknowns) >= 1 or len(unknown) >= 3 or (len(unknown) > 0 and len(satisfied) == 0):
            overall_status = MatchStatus.INSUFFICIENT_EVIDENCE.value
        elif conditional_reqs:
            overall_status = MatchStatus.CONDITIONAL.value
        elif len(partial) > 0 or len(unknown) > 0:
            overall_status = MatchStatus.PARTIALLY_COMPATIBLE.value
        else:
            overall_status = MatchStatus.COMPATIBLE.value

        # ---------------------------------------------------------------------
        # 7. Structured Match Explanation Generation
        # ---------------------------------------------------------------------
        explanation_lines = [
            f"MATCH STATUS: {overall_status}",
            f"REQUIREMENTS SUMMARY: {len(satisfied)} satisfied, {len(partial)} partial, {len(failed)} failed, {len(unknown)} unknown.",
            f"EVIDENCE COVERAGE: {coverage_pct}% of evaluated requirements supported by direct verification evidence."
        ]

        if satisfied:
            explanation_lines.append("\nSATISFIED REQUIREMENTS:")
            for s in satisfied[:6]:
                explanation_lines.append(f"- [{s.requirement_category}] {s.requirement_key}: {s.rationale}")

        if partial:
            explanation_lines.append("\nPARTIALLY SATISFIED:")
            for p in partial:
                explanation_lines.append(f"- [{p.requirement_category}] {p.requirement_key}: {p.rationale}")

        if blocking_failures:
            explanation_lines.append("\nBLOCKING INCOMPATIBILITIES:")
            for b in blocking_failures:
                explanation_lines.append(f"- [{b.requirement_category}] {b.requirement_key}: {b.rationale}")

        if unknown:
            explanation_lines.append("\nMISSING / UNVERIFIED REQUIREMENTS:")
            for u in unknown[:4]:
                explanation_lines.append(f"- [{u.requirement_category}] {u.requirement_key}: {u.rationale}")

        explanation_text = "\n".join(explanation_lines)

        # ---------------------------------------------------------------------
        # 8. Assemble Canonical Match Record
        # ---------------------------------------------------------------------
        return DatasetMatchRecord(
            schema_version="1.0",
            match_id=m_id,
            problem_id=problem.problem_id,
            requirement_id=drs_eff.requirement_id,
            candidate_id=candidate.candidate_id,
            verification_id=verification.verification_id,
            version_index=version_index,
            match_status=overall_status,
            requirement_evaluations=all_evaluations,
            feature_evaluations=all_feature_items,
            coverage_summary=coverage_summary,
            hard_constraints=hard_constraints,
            soft_requirements=soft_reqs,
            unknown_requirements=unknown_reqs,
            blocking_issues=blocking_issues,
            missing_information=missing_info,
            conditional_requirements=conditional_reqs,
            conflicts_affecting_match=list(verification.conflicts) if verification.conflicts else [],
            evidence_summary={
                "candidate_name": candidate.name,
                "provider": candidate.provider,
                "canonical_url": candidate.canonical_url,
                "verified_at": verification.verified_at,
                "total_evidence_items": len(verification.evidence_items)
            },
            explanation=explanation_text,
            generated_at=datetime.now(timezone.utc).isoformat(),
            provenance_chain={
                "problem_id": problem.problem_id,
                "requirement_id": drs_eff.requirement_id,
                "candidate_id": candidate.candidate_id,
                "verification_id": verification.verification_id,
                "match_id": m_id,
                "version_index": version_index,
                "generated_at": datetime.now(timezone.utc).isoformat()
            }
        )

    # Alias for service compatibility
    evaluate_match = match

