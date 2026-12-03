"""
Phase 24: Dataset Bundle & Compatibility Intelligence Engine.
Orchestrates multi-dataset composition analysis, pairwise relationship graph construction,
join key verification, multi-dimensional alignment, collective requirement coverage,
deterministic bundle status resolution, and non-executing compatibility plan formulation.
CRITICAL RULES:
- NO ranking, scoring, or "best bundle" recommendations.
- Complementary coverage DOES NOT equal compatibility without verified join/entity linkage.
- Purely metadata and evidence driven; NEVER executes joins or transforms data.
- Bounded bundle size: 2 to 10 candidates.
"""

from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timezone
import uuid

from src.ml.problem_intelligence.problem_schema import ProblemSpecification
from src.ml.data_requirements.requirement_schema import DatasetRequirementSpecification
from src.ml.dataset_discovery.discovery_schema import DatasetDiscoveryCandidate
from src.ml.dataset_verification.verification_schema import DatasetVerificationRecord
from src.ml.dataset_matching.matching_schema import DatasetMatchRecord, EvaluationStatus
from src.ml.dataset_bundle.bundle_schema import (
    DatasetBundleRecord, BundleMember, BundleMemberRole, DatasetRelationship,
    RelationshipType, JoinKeyMatchType, JoinCardinality, JoinRiskType,
    BundleRequirementEvaluation, BundleCoverageMetrics, BundleCompatibilityPlan,
    BundleStatus, BundleEvaluationStatus, EntityAlignmentStatus,
    TemporalAlignmentStatus, SpatialAlignmentStatus, SchemaCompatibilityStatus,
    GovernanceCompatibilityStatus, DuplicationStatus
)
from src.ml.dataset_bundle.join_key_analyzer import JoinKeyAnalyzer
from src.ml.dataset_bundle.alignment_analyzer import AlignmentAnalyzer
from src.ml.dataset_bundle.governance_compatibility_analyzer import GovernanceCompatibilityAnalyzer


class DatasetBundleEngine:
    """Production engine for Dataset Bundle & Compatibility Intelligence."""

    MIN_MEMBERS = 2
    MAX_MEMBERS = 10

    def __init__(self, offline_mode: bool = False, min_members: int = 2, max_members: int = 10):
        self.offline_mode = offline_mode
        self.min_members = min_members
        self.max_members = max_members

    def evaluate_bundle(
        self,
        problem: ProblemSpecification,
        drs: DatasetRequirementSpecification,
        candidates: Any,
        verifications: Any,
        matches: Optional[Any] = None,
        bundle_id: Optional[str] = None,
        version_index: int = 1,
        candidate_ids: Optional[List[str]] = None
    ) -> DatasetBundleRecord:
        """
        Evaluates whether 2 or more verified datasets can form a coherent, safe bundle.
        """
        # Normalize dict vs list inputs
        if isinstance(candidates, dict):
            if candidate_ids:
                missing_cands = [cid for cid in candidate_ids if cid not in candidates]
                if missing_cands:
                    raise ValueError(f"Candidate '{missing_cands[0]}' not found in candidate registry.")
                candidates_list = [candidates[cid] for cid in candidate_ids]
            else:
                candidates_list = list(candidates.values())
        else:
            candidates_list = list(candidates) if candidates else []

        if isinstance(verifications, dict):
            if candidate_ids:
                missing_vers = [cid for cid in candidate_ids if cid not in verifications]
                if missing_vers:
                    raise ValueError(f"Verification for candidate '{missing_vers[0]}' not found in verification registry.")
                verifications_list = [verifications[cid] for cid in candidate_ids]
            else:
                verifications_list = list(verifications.values())
        else:
            verifications_list = list(verifications) if verifications else []

        if isinstance(matches, dict):
            if candidate_ids:
                matches_list = [matches[cid] for cid in candidate_ids if cid in matches]
            else:
                matches_list = list(matches.values())
        elif matches:
            matches_list = list(matches)
        else:
            matches_list = []

        # 1. Validation of member count constraints
        if len(candidates_list) < self.min_members:
            raise ValueError(f"A dataset bundle requires at least {self.min_members} candidates, got {len(candidates_list)}.")
        if len(candidates_list) > self.max_members:
            raise ValueError(f"A dataset bundle exceeds maximum allowed size of {self.max_members} candidates, got {len(candidates_list)}.")

        if len(verifications_list) != len(candidates_list):
            raise ValueError(f"Mismatched candidate count ({len(candidates_list)}) and verification count ({len(verifications_list)}).")

        b_id = bundle_id or f"BND-{uuid.uuid4().hex[:8].upper()}"

        cand_map = {c.candidate_id: c for c in candidates_list}
        ver_map = {v.candidate_id: v for v in verifications_list}
        match_map = {m.candidate_id: m for m in matches_list}

        # ---------------------------------------------------------------------
        # 2. Member Assembly & Role Identification
        # ---------------------------------------------------------------------
        members: List[BundleMember] = []
        for cand in candidates_list:
            cid = cand.candidate_id
            ver = ver_map.get(cid)
            mat = match_map.get(cid)

            role = BundleMemberRole.UNKNOWN.value
            ev_refs: List[str] = []

            if mat and ver:
                has_target = any(
                    e.requirement_category == "TARGET" and e.evaluation_status in ("SATISFIED", EvaluationStatus.SATISFIED.value)
                    for e in mat.requirement_evaluations
                )
                feat_count = sum(
                    1 for e in mat.requirement_evaluations
                    if e.requirement_category == "FEATURES" and e.evaluation_status in ("SATISFIED", EvaluationStatus.SATISFIED.value)
                )

                if has_target:
                    role = BundleMemberRole.PRIMARY.value if feat_count > 0 else BundleMemberRole.LABEL_SOURCE.value
                elif feat_count > 0:
                    role = BundleMemberRole.FEATURE_SOURCE.value
                elif ver.identity and "lookup" in (cand.name or "").lower():
                    role = BundleMemberRole.LOOKUP_SOURCE.value
                else:
                    role = BundleMemberRole.SUPPLEMENTARY.value

                ev_refs.extend([e.evidence_id for e in ver.evidence_items[:5]])

            members.append(BundleMember(
                member_id=f"MEM-{cid[-6:] if len(cid)>=6 else cid}",
                candidate_id=cid,
                verification_id=ver.verification_id if ver else "UNKNOWN",
                match_id=mat.match_id if mat else "UNKNOWN",
                dataset_name=cand.name or cand.candidate_id,
                role=role,
                provider=cand.provider,
                canonical_url=cand.canonical_url,
                evidence_references=ev_refs
            ))

        # ---------------------------------------------------------------------
        # 3. Pairwise Relationship Graph Construction
        # ---------------------------------------------------------------------
        relationships: List[DatasetRelationship] = []
        all_risks: List[str] = []
        all_conflicts: List[Dict[str, Any]] = []
        unresolved_questions: List[str] = []
        all_join_keys: List[Dict[str, Any]] = []

        for i in range(len(candidates_list)):
            for j in range(i + 1, len(candidates_list)):
                c_a = candidates_list[i]
                c_b = candidates_list[j]
                v_a = ver_map[c_a.candidate_id]
                v_b = ver_map[c_b.candidate_id]
                rel_id = f"REL-{c_a.candidate_id[-4:]}-{c_b.candidate_id[-4:]}"

                # a. Join Key Analysis
                join_keys = JoinKeyAnalyzer.analyze_pairwise_keys(v_a, v_b)
                has_strong_key = any(
                    k.match_type in (JoinKeyMatchType.EXACT_KEY_MATCH.value, JoinKeyMatchType.DOCUMENTED_RELATIONSHIP.value, JoinKeyMatchType.SEMANTIC_KEY_MATCH.value)
                    and k.datatypes_compatible
                    for k in join_keys
                )

                # b. Alignment dimensions
                entity_align, entity_risks, entity_note = AlignmentAnalyzer.evaluate_entity_alignment(v_a, v_b, has_strong_key)
                temp_align, temp_risks, temp_note = AlignmentAnalyzer.evaluate_temporal_alignment(v_a, v_b, drs)
                spat_align, spat_risks, spat_note = AlignmentAnalyzer.evaluate_spatial_alignment(v_a, v_b)
                schema_comp, schema_conflicts, schema_note = AlignmentAnalyzer.evaluate_schema_compatibility(v_a, v_b)
                dup_status, dup_note = AlignmentAnalyzer.evaluate_duplication(v_a, v_b)

                # c. Determine relationship types
                rel_types: List[str] = []
                if has_strong_key:
                    rel_types.append(RelationshipType.JOINABLE.value)
                if dup_status in (DuplicationStatus.POSSIBLE_DUPLICATION.value, DuplicationStatus.DOCUMENTED_DUPLICATION.value):
                    rel_types.append(RelationshipType.DUPLICATIVE.value)
                if schema_comp == SchemaCompatibilityStatus.PARTIALLY_COMPATIBLE.value:
                    rel_types.append(RelationshipType.OVERLAPPING.value)
                if entity_align in (EntityAlignmentStatus.ALIGNED.value, EntityAlignmentStatus.HIERARCHICALLY_COMPATIBLE.value):
                    rel_types.append(RelationshipType.COMPLEMENTARY.value)
                if temp_align in (TemporalAlignmentStatus.EXACT_ALIGNMENT.value, TemporalAlignmentStatus.OVERLAPPING_PERIOD.value):
                    rel_types.append(RelationshipType.TEMPORALLY_ADJACENT.value)
                if spat_align in (SpatialAlignmentStatus.ALIGNED.value, SpatialAlignmentStatus.OVERLAPPING_REGION.value):
                    rel_types.append(RelationshipType.SPATIALLY_ALIGNED.value)
                if not rel_types:
                    rel_types.append(RelationshipType.UNKNOWN.value)

                # Collect pairwise risks & conflicts
                rel_risks: List[str] = []
                for jk in join_keys:
                    rel_risks.extend(jk.risks)
                rel_risks.extend(entity_risks)
                rel_risks.extend(temp_risks)
                rel_risks.extend(spat_risks)
                rel_risks = list(set(rel_risks))
                all_risks.extend(rel_risks)

                if schema_conflicts:
                    all_conflicts.extend(schema_conflicts)

                if not has_strong_key and entity_align == EntityAlignmentStatus.GRANULARITY_MISMATCH.value:
                    unresolved_questions.append(
                        f"Pair ({c_a.name} ↔ {c_b.name}) lacks a verified join key across disparate entity granularities."
                    )

                rel_explanation = f"Relationship: {', '.join(rel_types)}. {entity_note} {temp_note} {spat_note} {schema_note}"

                # Collect evidence IDs
                rel_ev_ids = []
                for jk in join_keys:
                    rel_ev_ids.extend(jk.evidence_ids)
                for v in (v_a, v_b):
                    if v.evidence_items:
                        rel_ev_ids.extend([e.evidence_id for e in v.evidence_items[:3]])
                if not rel_ev_ids:
                    rel_ev_ids = [f"EV-{v_a.verification_id}", f"EV-{v_b.verification_id}"]

                relationships.append(DatasetRelationship(
                    relationship_id=rel_id,
                    source_candidate_id=c_a.candidate_id,
                    target_candidate_id=c_b.candidate_id,
                    relationship_types=rel_types,
                    join_keys=join_keys,
                    entity_alignment=entity_align,
                    temporal_alignment=temp_align,
                    spatial_alignment=spat_align,
                    relationship_status="EVALUATED",
                    risks=rel_risks,
                    conflicts=schema_conflicts,
                    evidence_ids=list(set(rel_ev_ids)),
                    explanation=rel_explanation
                ))

        # ---------------------------------------------------------------------
        # 4. Governance & Collective License Analysis
        # ---------------------------------------------------------------------
        gov_status, gov_blocking, gov_conflicts, gov_summary = GovernanceCompatibilityAnalyzer.evaluate_bundle_governance(
            verifications=verifications_list, drs=drs
        )
        all_conflicts.extend(gov_conflicts)

        # ---------------------------------------------------------------------
        # 5. Collective Requirement Coverage Evaluation
        # ---------------------------------------------------------------------
        # Evaluate how the bundle collectively satisfies Phase 20 requirements
        req_evaluations: List[BundleRequirementEvaluation] = []
        eval_idx = 1

        # Check Target Requirement
        target_req = getattr(drs, "target_requirements", None)
        target_name = getattr(target_req, "target_name", "") if target_req else ""
        target_satisfied_members = []
        for m in matches_list:
            if any(e.requirement_category == "TARGET" and e.evaluation_status in ("SATISFIED", EvaluationStatus.SATISFIED.value) for e in getattr(m, "requirement_evaluations", [])):
                target_satisfied_members.append(m.candidate_id)

        if target_satisfied_members:
            target_status = BundleEvaluationStatus.SATISFIED.value
            target_rat = f"Target satisfied by member(s): {', '.join(target_satisfied_members)}."
        elif any(v.schema_evidence is None or not v.schema_evidence.columns for v in verifications_list):
            target_status = BundleEvaluationStatus.UNKNOWN.value
            target_rat = "Target variable presence cannot be verified due to missing or unverified member schema evidence."
        else:
            target_status = BundleEvaluationStatus.NOT_SATISFIED.value
            target_rat = "Target variable is not covered by any candidate member in the bundle."

        req_evaluations.append(BundleRequirementEvaluation(
            evaluation_id=f"BREQ-TGT-{eval_idx:03d}",
            requirement_key="target.variable",
            requirement_category="TARGET",
            requirement_value=target_name,
            evaluation_status=target_status,
            is_blocking=True,
            satisfied_by_members=target_satisfied_members,
            rationale=target_rat
        ))
        eval_idx += 1

        # Check Feature Requirements
        features = getattr(drs, "features", []) or getattr(drs, "feature_requirements", [])
        for freq in features:
            fname = getattr(freq, "feature_name", "") or getattr(freq, "concept", "")
            feat_satisfied_members = []
            feat_partial_members = []
            for m in matches_list:
                for fe in getattr(m, "feature_evaluations", []):
                    if fe.requirement_concept.lower() == fname.lower():
                        if fe.match_type in ("EXACT_MATCH", "SEMANTIC_MATCH"):
                            feat_satisfied_members.append(m.candidate_id)
                        elif fe.match_type == "PARTIAL_MATCH":
                            feat_partial_members.append(m.candidate_id)
                for re in getattr(m, "requirement_evaluations", []):
                    if (re.requirement_category in ("FEATURES", "FEATURE") and
                        (re.requirement_key.lower() == f"feature:{fname.lower()}" or fname.lower() in re.requirement_key.lower()) and
                        re.evaluation_status in ("SATISFIED", EvaluationStatus.SATISFIED.value)):
                        feat_satisfied_members.append(m.candidate_id)

            if feat_satisfied_members:
                f_status = BundleEvaluationStatus.SATISFIED.value
                rat = f"Feature '{fname}' satisfied collectively by member(s) {', '.join(feat_satisfied_members)}."
            elif feat_partial_members:
                f_status = BundleEvaluationStatus.PARTIALLY_SATISFIED.value
                rat = f"Feature '{fname}' partially satisfied by member(s) {', '.join(feat_partial_members)}."
            elif any(v.schema_evidence is None or not v.schema_evidence.columns for v in verifications_list):
                f_status = BundleEvaluationStatus.UNKNOWN.value
                rat = f"Feature '{fname}' coverage is unconfirmed due to missing schema evidence."
            else:
                f_status = BundleEvaluationStatus.NOT_SATISFIED.value
                rat = f"Feature '{fname}' is not covered by any member in the bundle."

            is_block = getattr(freq, "requiredness", "USEFUL") == "REQUIRED"
            req_evaluations.append(BundleRequirementEvaluation(
                evaluation_id=f"BREQ-FEAT-{eval_idx:03d}",
                requirement_key=f"feature.{getattr(freq, 'feature_id', fname)}",
                requirement_category="FEATURES",
                requirement_value=fname,
                evaluation_status=f_status,
                is_blocking=is_block,
                satisfied_by_members=feat_satisfied_members or feat_partial_members,
                rationale=rat
            ))
            eval_idx += 1

        # Check Modality Requirement
        mod_req = getattr(drs, "modality_requirements", None)
        mod_val = getattr(mod_req, "primary_modality", "TABULAR") if mod_req else "TABULAR"
        mod_satisfied = []
        for ver in verifications_list:
            if (ver.modality_evidence and ver.modality_evidence.observed_modality == mod_val) or (ver.format_size and mod_val == "TABULAR") or (ver.schema_evidence and mod_val == "TABULAR"):
                mod_satisfied.append(ver.candidate_id)

        req_evaluations.append(BundleRequirementEvaluation(
            evaluation_id=f"BREQ-MOD-{eval_idx:03d}",
            requirement_key="modality.primary",
            requirement_category="MODALITY",
            requirement_value=mod_val,
            evaluation_status=BundleEvaluationStatus.SATISFIED.value if mod_satisfied else BundleEvaluationStatus.NOT_SATISFIED.value,
            is_blocking=True,
            satisfied_by_members=mod_satisfied,
            rationale=f"Primary modality '{mod_val}' satisfied by {len(mod_satisfied)} member(s)."
        ))
        eval_idx += 1

        # Check Linkage / Join Requirement
        # Critical Rule: If bundle has multiple members covering complementary features, join linkage MUST be verified!
        has_multiple_feature_sources = len(set(
            cid for r in req_evaluations if r.requirement_category == "FEATURES" and r.evaluation_status == BundleEvaluationStatus.SATISFIED.value
            for cid in r.satisfied_by_members
        )) > 1

        any_joinable = any(RelationshipType.JOINABLE.value in r.relationship_types for r in relationships)
        has_unknown_rel = any(
            RelationshipType.UNKNOWN.value in r.relationship_types or
            any(k.match_type in (JoinKeyMatchType.UNKNOWN.value, JoinKeyMatchType.POSSIBLE_KEY.value) for k in r.join_keys)
            for r in relationships
        ) or any(v.schema_evidence is None or not v.schema_evidence.columns for v in verifications_list)

        if has_multiple_feature_sources:
            if any_joinable:
                linkage_status = BundleEvaluationStatus.SATISFIED.value
                linkage_rat = "Verified join keys link complementary feature sources across bundle."
            elif has_unknown_rel:
                linkage_status = BundleEvaluationStatus.UNKNOWN.value
                linkage_rat = "Join key linkage across complementary feature sources cannot be confirmed due to unverified schema evidence."
            else:
                linkage_status = BundleEvaluationStatus.NOT_SATISFIED.value
                linkage_rat = "Complementary feature sources lack verified join key linkage."

            req_evaluations.append(BundleRequirementEvaluation(
                evaluation_id=f"BREQ-LNK-{eval_idx:03d}",
                requirement_key="bundle.linkage_integrity",
                requirement_category="JOIN_REQUIREMENTS",
                requirement_value="VERIFIED_JOIN_KEYS",
                evaluation_status=linkage_status,
                is_blocking=True,
                satisfied_by_members=[c.candidate_id for c in candidates_list] if any_joinable else [],
                rationale=linkage_rat
            ))
            eval_idx += 1

        # ---------------------------------------------------------------------
        # 6. Formulate Non-Executing Bundle Compatibility Plan
        # ---------------------------------------------------------------------
        req_ops: List[str] = []
        join_ops: List[str] = []
        norm_reqs: List[str] = []
        align_reqs: List[str] = []
        risk_flags = list(set(all_risks))

        for rel in relationships:
            c1 = cand_map[rel.source_candidate_id].name
            c2 = cand_map[rel.target_candidate_id].name
            for jk in rel.join_keys:
                if jk.match_type in (JoinKeyMatchType.EXACT_KEY_MATCH.value, JoinKeyMatchType.DOCUMENTED_RELATIONSHIP.value, JoinKeyMatchType.SEMANTIC_KEY_MATCH.value):
                    join_ops.append(f"Join '{c1}' and '{c2}' on key '{jk.source_column}' ↔ '{jk.target_column}' ({jk.cardinality}).")
                elif jk.match_type == JoinKeyMatchType.POSSIBLE_KEY.value:
                    unresolved_questions.append(f"Potential join key '{jk.source_column}' ↔ '{jk.target_column}' between '{c1}' and '{c2}' requires foreign key confirmation.")

            if rel.entity_alignment == EntityAlignmentStatus.HIERARCHICALLY_COMPATIBLE.value:
                align_reqs.append(f"Hierarchical entity aggregation required between '{c1}' and '{c2}'.")

            if rel.temporal_alignment == TemporalAlignmentStatus.OVERLAPPING_PERIOD.value and JoinRiskType.TEMPORAL_MISMATCH.value in rel.risks:
                norm_reqs.append(f"Timezone alignment required between '{c1}' and '{c2}'.")

            if rel.spatial_alignment == SpatialAlignmentStatus.CRS_MISMATCH.value:
                norm_reqs.append(f"Spatial Coordinate Reference System (CRS) reprojection required between '{c1}' and '{c2}'.")

        if join_ops:
            req_ops.append("Relational table join execution")
        if norm_reqs:
            req_ops.append("Field-level representation normalization")
        if align_reqs:
            req_ops.append("Entity granularity aggregation")

        compatibility_plan = BundleCompatibilityPlan(
            required_operations=req_ops,
            join_operations=join_ops,
            normalization_requirements=norm_reqs,
            alignment_requirements=align_reqs,
            risk_flags=risk_flags,
            unresolved_questions=list(set(unresolved_questions))
        )

        # ---------------------------------------------------------------------
        # 7. Compute Transparent Descriptive Coverage Metrics
        # ---------------------------------------------------------------------
        total_reqs = len(req_evaluations)
        sat_cnt = sum(1 for e in req_evaluations if e.evaluation_status == BundleEvaluationStatus.SATISFIED.value)
        part_cnt = sum(1 for e in req_evaluations if e.evaluation_status == BundleEvaluationStatus.PARTIALLY_SATISFIED.value)
        not_sat_cnt = sum(1 for e in req_evaluations if e.evaluation_status == BundleEvaluationStatus.NOT_SATISFIED.value)
        unk_cnt = sum(1 for e in req_evaluations if e.evaluation_status == BundleEvaluationStatus.UNKNOWN.value)
        conf_cnt = sum(1 for e in req_evaluations if e.evaluation_status == BundleEvaluationStatus.CONFLICTING.value)
        na_cnt = sum(1 for e in req_evaluations if e.evaluation_status == BundleEvaluationStatus.NOT_APPLICABLE.value)

        hard_reqs = [e for e in req_evaluations if e.is_blocking]
        blocking_failures = [e for e in hard_reqs if e.evaluation_status == BundleEvaluationStatus.NOT_SATISFIED.value]
        blocking_unknowns = [e for e in hard_reqs if e.evaluation_status == BundleEvaluationStatus.UNKNOWN.value]

        eval_count = total_reqs - na_cnt
        cov_pct = round((sat_cnt / max(1, eval_count)) * 100.0, 1) if eval_count > 0 else 0.0

        rel_verified = sum(1 for r in relationships if RelationshipType.JOINABLE.value in r.relationship_types or RelationshipType.COMPLEMENTARY.value in r.relationship_types)
        rel_unk = sum(1 for r in relationships if RelationshipType.UNKNOWN.value in r.relationship_types)

        coverage_summary = BundleCoverageMetrics(
            member_count=len(members),
            total_requirements=total_reqs,
            evaluated_count=eval_count,
            satisfied_count=sat_cnt,
            partially_satisfied_count=part_cnt,
            not_satisfied_count=not_sat_cnt,
            unknown_count=unk_cnt,
            conflicting_count=conf_cnt,
            not_applicable_count=na_cnt,
            blocking_failures_count=len(blocking_failures) + len(gov_blocking),
            coverage_percentage=cov_pct,
            relationships_verified_count=rel_verified,
            relationships_unknown_count=rel_unk,
            schema_conflicts_count=len(all_conflicts),
            governance_conflicts_count=len(gov_conflicts)
        )

        # ---------------------------------------------------------------------
        # 8. Deterministic Bundle Status Resolution
        # ---------------------------------------------------------------------
        blocking_issues: List[str] = [f"Blocking requirement '{e.requirement_key}' failed: {e.rationale}" for e in blocking_failures]
        blocking_issues.extend(gov_blocking)

        conditional_reqs: List[str] = []
        for ver in verifications_list:
            acc = ver.accessibility
            acc_st = getattr(acc, "status", getattr(acc, "access_status", "UNKNOWN")) if acc else "UNKNOWN"
            if acc and (acc_st == "AUTH_REQUIRED" or getattr(acc, "authentication_required", False)):
                conditional_reqs.append(f"Member '{ver.candidate_id}' requires provider credentials before bundle download.")

        if blocking_issues:
            overall_status = BundleStatus.BUNDLE_INCOMPATIBLE.value
        elif len(blocking_unknowns) >= 1 or unk_cnt >= 3 or (has_multiple_feature_sources and not any_joinable):
            overall_status = BundleStatus.BUNDLE_INSUFFICIENT_EVIDENCE.value
        elif conditional_reqs:
            overall_status = BundleStatus.BUNDLE_CONDITIONAL.value
        elif part_cnt > 0 or unk_cnt > 0:
            overall_status = BundleStatus.BUNDLE_PARTIALLY_COMPATIBLE.value
        else:
            overall_status = BundleStatus.BUNDLE_COMPATIBLE.value

        # ---------------------------------------------------------------------
        # 9. Structured Bundle Explanation Generation
        # ---------------------------------------------------------------------
        lines = [
            f"BUNDLE_STATUS: {overall_status}",
            f"MEMBERS: {len(members)} datasets ({', '.join(m.dataset_name for m in members)})",
            f"COLLECTIVE REQUIREMENT COVERAGE: {sat_cnt} satisfied, {part_cnt} partial, {not_sat_cnt} unsatisfied, {unk_cnt} unknown.",
            f"GOVERNANCE COMPATIBILITY: {gov_status} ({gov_summary})"
        ]

        if join_ops:
            lines.append("\nVERIFIED JOIN OPERATIONS:")
            for j in join_ops:
                lines.append(f"- {j}")

        if risk_flags:
            lines.append("\nBUNDLE RISKS & NORMALIZATION:")
            for r in risk_flags:
                lines.append(f"- {r}")

        if blocking_issues:
            lines.append("\nBLOCKING INCOMPATIBILITIES:")
            for b in blocking_issues:
                lines.append(f"- {b}")

        if unresolved_questions:
            lines.append("\nUNRESOLVED QUESTIONS:")
            for u in unresolved_questions[:4]:
                lines.append(f"- {u}")

        explanation_text = "\n".join(lines)

        # ---------------------------------------------------------------------
        # 10. Assemble Canonical Bundle Record
        # ---------------------------------------------------------------------
        return DatasetBundleRecord(
            bundle_schema_version="1.0",
            bundle_id=b_id,
            problem_id=problem.problem_id,
            requirement_id=drs.requirement_id,
            version_index=version_index,
            bundle_status=overall_status,
            members=members,
            relationships=relationships,
            compatibility_plan=compatibility_plan,
            requirement_evaluations=req_evaluations,
            coverage_summary=coverage_summary,
            schema_compatibility=relationships[0].conflicts and "CONFLICTING" or "COMPATIBLE" if relationships else "UNKNOWN",
            entity_compatibility=relationships[0].entity_alignment if relationships else "UNKNOWN",
            temporal_compatibility=relationships[0].temporal_alignment if relationships else "UNKNOWN",
            spatial_compatibility=relationships[0].spatial_alignment if relationships else "UNKNOWN",
            governance_compatibility=gov_status,
            duplication_conflicts=all_conflicts,
            unresolved_questions=list(set(unresolved_questions)),
            blocking_issues=blocking_issues,
            conditional_requirements=conditional_reqs,
            evidence_summary={
                "member_count": len(members),
                "total_pairwise_relationships": len(relationships),
                "verified_join_keys_count": sum(len(r.join_keys) for r in relationships),
                "total_evidence_references": sum(len(m.evidence_references) for m in members)
            },
            explanation=explanation_text,
            generated_at=datetime.now(timezone.utc).isoformat(),
            provenance_chain={
                "problem_id": problem.problem_id,
                "requirement_id": drs.requirement_id,
                "bundle_id": b_id,
                "member_candidate_ids": [c.candidate_id for c in candidates_list],
                "member_verification_ids": [v.verification_id for v in verifications_list],
                "version_index": version_index,
                "generated_at": datetime.now(timezone.utc).isoformat()
            }
        )
