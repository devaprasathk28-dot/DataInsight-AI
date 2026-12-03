"""
Phase 26: Problem–Dataset–Algorithm Intelligence Engine (Master Orchestrator).
Executes deterministic, evidence-backed three-way compatibility analysis.
CRITICAL INVARIANTS:
- Descriptive knowledge only.
- NO model training, benchmarking, ranking, recommendations, or suitability scores.
- UNKNOWN and CONFLICT states preserved as first-class citizens.
"""

from typing import Optional, List, Dict, Any
from datetime import datetime, timezone
import uuid

from src.ml.problem_intelligence.problem_schema import ProblemSpecification
from src.ml.data_requirements.requirement_schema import DatasetRequirementSpecification
from src.ml.dataset_discovery.discovery_schema import DatasetDiscoveryCandidate
from src.ml.dataset_verification.verification_schema import DatasetVerificationRecord
from src.ml.dataset_matching.matching_schema import DatasetMatchRecord
from src.ml.dataset_bundle.bundle_schema import DatasetBundleRecord
from src.ml.algorithm_registry.registry_schema import AlgorithmCapabilityRecord

from src.ml.problem_dataset_algorithm.pda_enums import (
    PDACompatibilityStatus,
    ConflictSeverity,
    ConflictResolutionStatus,
)
from src.ml.problem_dataset_algorithm.pda_schemas import (
    ProblemDatasetAlgorithmAnalysisInput,
    ProblemDatasetAlgorithmAnalysisRecord,
    ProblemDatasetAlgorithmRequirementEvaluation,
    PDAFeatureEvaluation,
    PDATargetEvaluation,
    PDACapabilityEvaluation,
    PDAConflictRecord,
    PDAUnresolvedQuestion,
    PDAAnalysisSnapshot,
)
from src.ml.problem_dataset_algorithm.requirement_extractor import RequirementExtractor
from src.ml.problem_dataset_algorithm.dataset_adapter import DatasetAdapter
from src.ml.problem_dataset_algorithm.algorithm_adapter import AlgorithmAdapter
from src.ml.problem_dataset_algorithm.evaluators.task_evaluator import TaskEvaluator
from src.ml.problem_dataset_algorithm.evaluators.modality_evaluator import ModalityEvaluator
from src.ml.problem_dataset_algorithm.evaluators.feature_evaluator import FeatureEvaluator
from src.ml.problem_dataset_algorithm.evaluators.target_evaluator import TargetEvaluator
from src.ml.problem_dataset_algorithm.evaluators.temporal_spatial_evaluator import TemporalSpatialEvaluator
from src.ml.problem_dataset_algorithm.evaluators.data_quality_evaluator import DataQualityEvaluator
from src.ml.problem_dataset_algorithm.evaluators.bundle_evaluator import BundleEvaluator
from src.ml.problem_dataset_algorithm.evaluators.implementation_evaluator import ImplementationEvaluator
from src.ml.problem_dataset_algorithm.explanation_engine import ExplanationEngine
from src.ml.problem_dataset_algorithm.status_engine import StatusEngine


class ProblemDatasetAlgorithmEngine:
    """
    Main compatibility intelligence engine. Analyzes the compatibility between a problem,
    verified dataset(s), and registered algorithm capabilities.
    """

    def __init__(self):
        pass

    def analyze(
        self,
        problem: ProblemSpecification,
        drs: Optional[DatasetRequirementSpecification],
        candidate: Optional[DatasetDiscoveryCandidate],
        verification: DatasetVerificationRecord,
        match: DatasetMatchRecord,
        algorithm: AlgorithmCapabilityRecord,
        algorithm_registry_snapshot_id: str,
        bundle: Optional[DatasetBundleRecord] = None,
        implementation_id: Optional[str] = None,
        custom_analysis_id: Optional[str] = None,
    ) -> ProblemDatasetAlgorithmAnalysisRecord:
        analysis_id = custom_analysis_id or f"PDA-{uuid.uuid4().hex[:8].upper()}"

        # 1. Extract profiles
        problem_reqs = RequirementExtractor.extract(problem, drs)
        dataset_facts = DatasetAdapter.extract_facts(candidate, verification, match, bundle)
        algo_caps = AlgorithmAdapter.extract_capabilities(algorithm, implementation_id)

        # 2. Check for conflicts
        conflicts: List[PDAConflictRecord] = []
        if dataset_facts.conflicts:
            for idx, c in enumerate(dataset_facts.conflicts):
                p_name = c.get("field_name", c.get("property_name", c.get("claim_key", "UNKNOWN_FIELD")))
                c_sources = c.get("conflicting_sources")
                if not c_sources:
                    sa = c.get("source_a")
                    sb = c.get("source_b")
                    c_sources = [str(sa), str(sb)] if (sa and sb) else ["DATASET_VERIFICATION"]
                c_vals = c.get("conflicting_values")
                if not c_vals:
                    va = c.get("value_a", c.get("claimed_value"))
                    vb = c.get("value_b", c.get("observed_value"))
                    c_vals = [str(va), str(vb)] if (va is not None and vb is not None) else []
                r_notes = c.get("description", c.get("resolution_notes", "Unresolved disagreement in verification evidence"))

                conflicts.append(
                    PDAConflictRecord(
                        conflict_id=f"PDA-CONF-{idx+1:03d}",
                        analysis_id=analysis_id,
                        property_name=p_name,
                        conflicting_sources=c_sources,
                        conflicting_values=c_vals,
                        severity=ConflictSeverity.WARNING,
                        resolution_status=ConflictResolutionStatus.UNRESOLVED,
                        resolution_notes=r_notes,
                        evidence_ids=dataset_facts.evidence_ids,
                    )
                )

        # 3. Run all modular evaluators
        requirement_evaluations: List[ProblemDatasetAlgorithmRequirementEvaluation] = []
        feature_evaluations: List[PDAFeatureEvaluation] = []
        target_evaluations: List[PDATargetEvaluation] = []
        capability_evaluations: List[PDACapabilityEvaluation] = []

        # Task & Paradigm
        task_evals = TaskEvaluator.evaluate(analysis_id, problem_reqs, dataset_facts, algo_caps)
        requirement_evaluations.extend(task_evals)

        # Modality
        mod_evals = ModalityEvaluator.evaluate(analysis_id, problem_reqs, dataset_facts, algo_caps)
        requirement_evaluations.extend(mod_evals)

        # Features
        feat_req_evals, feat_evals = FeatureEvaluator.evaluate(analysis_id, problem_reqs, dataset_facts, algo_caps)
        requirement_evaluations.extend(feat_req_evals)
        feature_evaluations.extend(feat_evals)

        # Target
        target_req_evals, targ_evals = TargetEvaluator.evaluate(analysis_id, problem_reqs, dataset_facts, algo_caps)
        requirement_evaluations.extend(target_req_evals)
        target_evaluations.extend(targ_evals)

        # Temporal & Spatial
        temp_spat_evals = TemporalSpatialEvaluator.evaluate(analysis_id, problem_reqs, dataset_facts, algo_caps)
        requirement_evaluations.extend(temp_spat_evals)

        # Data Quality & Scaling
        dq_req_evals, cap_evals = DataQualityEvaluator.evaluate(analysis_id, problem_reqs, dataset_facts, algo_caps)
        requirement_evaluations.extend(dq_req_evals)
        capability_evaluations.extend(cap_evals)

        # Bundle
        if bundle:
            bundle_evals = BundleEvaluator.evaluate(analysis_id, problem_reqs, dataset_facts, algo_caps)
            requirement_evaluations.extend(bundle_evals)

        # Implementation
        if implementation_id:
            impl_evals = ImplementationEvaluator.evaluate(analysis_id, implementation_id, problem_reqs, dataset_facts, algo_caps)
            requirement_evaluations.extend(impl_evals)

        # Normalize unique evaluation IDs
        for idx, re in enumerate(requirement_evaluations):
            re.analysis_id = analysis_id
            if not re.evaluation_id.startswith(analysis_id):
                re.evaluation_id = f"{analysis_id}:{re.evaluation_id}:{idx+1:02d}"

        # 4. Extract unresolved questions, prerequisites, and limitations
        unresolved_questions: List[PDAUnresolvedQuestion] = []
        q_idx = 1
        for ev in requirement_evaluations:
            for q in ev.unresolved_questions:
                unresolved_questions.append(
                    PDAUnresolvedQuestion(
                        question_id=f"{analysis_id}:Q-{q_idx:03d}",
                        analysis_id=analysis_id,
                        domain=ev.requirement_type.value,
                        question=q,
                        potential_impact=f"Unresolved property in {ev.requirement_type.value} may affect model feasibility.",
                    )
                )
                q_idx += 1

        conditions_and_prerequisites: List[str] = []
        for ev in requirement_evaluations:
            for p in ev.prerequisites:
                if p not in conditions_and_prerequisites:
                    conditions_and_prerequisites.append(p)

        limitations_and_caveats: List[str] = []
        for lim in algo_caps.limitations:
            desc = lim.get("description", str(lim))
            if desc not in limitations_and_caveats:
                limitations_and_caveats.append(desc)

        # 5. Collect all evidence and provenance IDs
        all_evidence_ids = list(set(dataset_facts.evidence_ids + algo_caps.evidence_ids))
        all_provenance_ids = list(set(dataset_facts.provenance_ids + algo_caps.provenance_ids))

        # 6. Compute aggregate status & evidence state
        has_conflicts = len(conflicts) > 0 or any(e.compatibility_state == PDACompatibilityStatus.CONFLICTING for e in requirement_evaluations)
        overall_status = StatusEngine.compute_aggregate_status(requirement_evaluations, has_conflicts=has_conflicts)
        evidence_state = StatusEngine.derive_evidence_state(
            overall_status=overall_status,
            evidence_count=len(all_evidence_ids),
            conflicts_count=len(conflicts),
            unresolved_count=len(unresolved_questions),
        )

        # 7. Generate factual explanation summary
        explanation_summary = ExplanationEngine.generate_analysis_summary(
            algorithm_name=algo_caps.canonical_name,
            overall_status=overall_status,
            evaluations=requirement_evaluations,
            conflicts_count=len(conflicts),
            unresolved_count=len(unresolved_questions),
            prereqs_count=len(conditions_and_prerequisites),
        )

        # 8. Create snapshot
        snapshot_id = f"PDA-SNAP-{analysis_id}"
        impl_record = algo_caps.implementations.get(implementation_id, {}) if implementation_id else {}
        impl_ver = impl_record.get("library_version") or impl_record.get("version") or impl_record.get("implementation_version") or ("1.0.0" if implementation_id else None)
        bundle_ver = getattr(bundle, "record_version", getattr(bundle, "schema_version", "1.0.0")) if bundle else None

        snapshot = PDAAnalysisSnapshot(
            snapshot_id=snapshot_id,
            analysis_id=analysis_id,
            problem_specification_version=problem.record_version if hasattr(problem, "record_version") else "1.0.0",
            dataset_requirement_version=drs.version if (drs and hasattr(drs, "version")) else "1.0.0",
            dataset_verification_version="1.0.0",
            dataset_match_version="1.0.0",
            bundle_version=bundle_ver,
            algorithm_registry_snapshot_id=algorithm_registry_snapshot_id,
            implementation_version=impl_ver,
            overall_status=overall_status,
            frozen_summary={
                "algorithm_id": algo_caps.algorithm_id,
                "problem_id": problem_reqs.problem_id,
                "dataset_id": dataset_facts.candidate_id,
                "overall_status": overall_status.value,
                "evidence_count": len(all_evidence_ids),
                "evaluations_count": len(requirement_evaluations),
                "conflicts_count": len(conflicts),
                "unresolved_count": len(unresolved_questions),
            }
        )

        now_iso = datetime.now(timezone.utc).isoformat()

        return ProblemDatasetAlgorithmAnalysisRecord(
            analysis_id=analysis_id,
            record_version="1.0.0",
            problem_id=problem_reqs.problem_id,
            requirement_id=problem_reqs.requirement_id,
            dataset_id=dataset_facts.candidate_id,
            verification_id=dataset_facts.verification_id,
            match_id=dataset_facts.match_id,
            bundle_id=dataset_facts.bundle_id,
            algorithm_id=algo_caps.algorithm_id,
            implementation_id=implementation_id,
            algorithm_registry_snapshot_id=algorithm_registry_snapshot_id,
            overall_status=overall_status,
            evidence_state=evidence_state,
            requirement_evaluations=requirement_evaluations,
            feature_evaluations=feature_evaluations,
            target_evaluations=target_evaluations,
            capability_evaluations=capability_evaluations,
            conflicts=conflicts,
            unresolved_questions=unresolved_questions,
            conditions_and_prerequisites=conditions_and_prerequisites,
            limitations_and_caveats=limitations_and_caveats,
            all_evidence_ids=all_evidence_ids,
            all_provenance_ids=all_provenance_ids,
            explanation_summary=explanation_summary,
            snapshot=snapshot,
            created_at=now_iso,
            updated_at=now_iso,
        )
