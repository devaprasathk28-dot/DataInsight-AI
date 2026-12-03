"""
Phase 26: Problem–Dataset–Algorithm Intelligence Service.
Coordinates dependency verification, compatibility analysis execution, persistence, and queries.
CRITICAL: Pure descriptive intelligence. Does NOT rank or recommend algorithms.
"""

from typing import List, Optional, Dict, Any

from src.ml.problem_dataset_algorithm.pda_enums import (
    PDACompatibilityStatus,
    PDARequirementType,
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
from src.ml.problem_dataset_algorithm.pda_engine import ProblemDatasetAlgorithmEngine
from src.ml.problem_dataset_algorithm.pda_store import ProblemDatasetAlgorithmStore


class ProblemDatasetAlgorithmService:
    """Service layer for Phase 26 compatibility analysis and inquiries."""

    def __init__(self, store: Optional[ProblemDatasetAlgorithmStore] = None):
        self.store = store or ProblemDatasetAlgorithmStore()
        self.engine = ProblemDatasetAlgorithmEngine()

    def analyze(self, input_data: ProblemDatasetAlgorithmAnalysisInput) -> ProblemDatasetAlgorithmAnalysisRecord:
        """
        Executes a compatibility analysis across Problem, Dataset, and Algorithm layers.
        Strictly validates that all referenced upstream entities exist.
        """
        # 1. Resolve Problem
        try:
            from src.services.problem_intelligence_service import ProblemIntelligenceRegistry, ProblemIntelligenceService
            problem = ProblemIntelligenceRegistry.get_specification(input_data.problem_specification_id)
            if not problem:
                prob_svc = ProblemIntelligenceService()
                problem = prob_svc.get_problem_by_id(input_data.problem_specification_id)
        except Exception:
            problem = None
        if not problem:
            raise ValueError(f"Referenced ProblemSpecification '{input_data.problem_specification_id}' not found.")

        # 2. Resolve DRS
        try:
            from src.services.data_requirement_service import DataRequirementRegistry, DataRequirementService
            drs = DataRequirementRegistry.get_by_id(input_data.dataset_requirement_specification_id)
            if not drs:
                drs_svc = DataRequirementService()
                drs = drs_svc.get_requirement(input_data.dataset_requirement_specification_id)
        except Exception:
            drs = None
        if not drs:
            raise ValueError(f"Referenced DatasetRequirementSpecification '{input_data.dataset_requirement_specification_id}' not found.")

        # 3. Resolve Dataset Candidate
        try:
            from src.services.dataset_discovery_service import DiscoveryRegistry, DatasetDiscoveryService
            candidate = DiscoveryRegistry.get_candidate(input_data.dataset_candidate_id)
            if not candidate:
                disc_svc = DatasetDiscoveryService()
                candidate = disc_svc.get_candidate_by_id(input_data.dataset_candidate_id)
        except Exception:
            candidate = None
        if not candidate:
            raise ValueError(f"Referenced DatasetCandidate '{input_data.dataset_candidate_id}' not found.")

        # 4. Resolve Verification
        try:
            from src.services.dataset_verification_service import DatasetVerificationRegistry, DatasetVerificationService
            verification = DatasetVerificationRegistry.get_record(input_data.dataset_verification_id)
            if not verification:
                ver_svc = DatasetVerificationService()
                verification = ver_svc.get_record(input_data.dataset_verification_id)
        except Exception:
            verification = None
        if not verification:
            raise ValueError(f"Referenced DatasetVerificationRecord '{input_data.dataset_verification_id}' not found.")

        # 5. Resolve Match
        try:
            from src.services.dataset_matching_service import DatasetMatchingRegistry, DatasetMatchingService
            match = DatasetMatchingRegistry.get_match(input_data.dataset_match_id)
            if not match:
                match_svc = DatasetMatchingService()
                match = match_svc.get_match(input_data.dataset_match_id)
        except Exception:
            match = None
        if not match:
            raise ValueError(f"Referenced DatasetMatchRecord '{input_data.dataset_match_id}' not found.")

        # 6. Optional Bundle
        bundle = None
        if input_data.dataset_bundle_id:
            try:
                from src.services.dataset_bundle_service import DatasetBundleRegistry, DatasetBundleService
                bundle = DatasetBundleRegistry.get_bundle(input_data.dataset_bundle_id)
                if not bundle:
                    bundle_svc = DatasetBundleService()
                    bundle = bundle_svc.get_bundle(input_data.dataset_bundle_id)
            except Exception:
                bundle = None
            if not bundle:
                raise ValueError(f"Referenced DatasetBundleRecord '{input_data.dataset_bundle_id}' not found.")

        # 7. Resolve Algorithm & Snapshot
        try:
            from src.services.algorithm_registry_service import AlgorithmRegistryService
            algo_svc = AlgorithmRegistryService()
            algorithm = algo_svc.get_algorithm(input_data.algorithm_id)
        except Exception:
            algorithm = None
        if not algorithm:
            try:
                from src.ml.algorithm_registry.seed_registry import get_curated_seed_algorithms
                aid_norm = input_data.algorithm_id.strip().lower()
                for seed in get_curated_seed_algorithms():
                    aliases_lower = [a.lower() for a in (seed.aliases or [])]
                    if (
                        seed.algorithm_id.lower() == aid_norm
                        or aid_norm in aliases_lower
                        or aid_norm in seed.canonical_name.lower()
                        or seed.algorithm_id.lower().startswith(aid_norm)
                        or aid_norm in seed.algorithm_id.lower()
                    ):
                        algorithm = seed
                        break
            except Exception:
                pass
        if not algorithm:
            raise ValueError(f"Referenced AlgorithmCapabilityRecord '{input_data.algorithm_id}' not found in registry.")

        # 8. Run Engine
        analysis = self.engine.analyze(
            problem=problem,
            drs=drs,
            candidate=candidate,
            verification=verification,
            match=match,
            algorithm=algorithm,
            algorithm_registry_snapshot_id=input_data.algorithm_registry_snapshot_id,
            bundle=bundle,
            implementation_id=input_data.implementation_id,
        )

        # 9. Save and return
        self.store.save_analysis(analysis)
        return analysis

    def get_analysis(self, analysis_id: str) -> Optional[ProblemDatasetAlgorithmAnalysisRecord]:
        return self.store.get_analysis(analysis_id)

    def list_analyses(
        self,
        problem_id: Optional[str] = None,
        dataset_id: Optional[str] = None,
        algorithm_id: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 100,
    ) -> List[ProblemDatasetAlgorithmAnalysisRecord]:
        return self.store.list_analyses(
            problem_id=problem_id,
            dataset_id=dataset_id,
            algorithm_id=algorithm_id,
            status=status,
            limit=limit,
        )

    def get_requirements(self, analysis_id: str) -> Optional[List[Dict[str, Any]]]:
        rec = self.get_analysis(analysis_id)
        if not rec:
            return None
        return [r.model_dump() for r in rec.requirement_evaluations]

    def get_features(self, analysis_id: str) -> Optional[List[Dict[str, Any]]]:
        rec = self.get_analysis(analysis_id)
        if not rec:
            return None
        return [f.model_dump() for f in rec.feature_evaluations]

    def get_target(self, analysis_id: str) -> Optional[List[Dict[str, Any]]]:
        rec = self.get_analysis(analysis_id)
        if not rec:
            return None
        return [t.model_dump() for t in rec.target_evaluations]

    def get_capabilities(self, analysis_id: str) -> Optional[List[Dict[str, Any]]]:
        rec = self.get_analysis(analysis_id)
        if not rec:
            return None
        return [c.model_dump() for c in rec.capability_evaluations]

    def get_evidence(self, analysis_id: str) -> Optional[Dict[str, Any]]:
        rec = self.get_analysis(analysis_id)
        if not rec:
            return None
        return {
            "analysis_id": analysis_id,
            "evidence_state": rec.evidence_state,
            "all_evidence_ids": rec.all_evidence_ids,
            "all_provenance_ids": rec.all_provenance_ids,
        }

    def get_conflicts(self, analysis_id: str) -> Optional[List[Dict[str, Any]]]:
        rec = self.get_analysis(analysis_id)
        if not rec:
            return None
        return [c.model_dump() for c in rec.conflicts]

    def get_unresolved(self, analysis_id: str) -> Optional[List[Dict[str, Any]]]:
        rec = self.get_analysis(analysis_id)
        if not rec:
            return None
        return [q.model_dump() for q in rec.unresolved_questions]

    def get_snapshot(self, analysis_id: str) -> Optional[Dict[str, Any]]:
        snap = self.store.get_snapshot(analysis_id)
        if not snap:
            return None
        return snap.model_dump()

    def refresh_analysis(self, analysis_id: str) -> ProblemDatasetAlgorithmAnalysisRecord:
        """Re-runs compatibility analysis with latest upstream records and produces updated snapshot."""
        existing = self.get_analysis(analysis_id)
        if not existing:
            raise KeyError(f"Analysis '{analysis_id}' not found.")

        input_data = ProblemDatasetAlgorithmAnalysisInput(
            problem_specification_id=existing.problem_id,
            dataset_requirement_specification_id=existing.requirement_id,
            dataset_candidate_id=existing.dataset_id,
            dataset_verification_id=existing.verification_id,
            dataset_match_id=existing.match_id,
            algorithm_id=existing.algorithm_id,
            algorithm_registry_snapshot_id=existing.algorithm_registry_snapshot_id,
            dataset_bundle_id=existing.bundle_id,
            implementation_id=existing.implementation_id,
        )

        return self.analyze(input_data)

    def search_analyses(self, query: str, limit: int = 50) -> List[ProblemDatasetAlgorithmAnalysisRecord]:
        return self.store.search_analyses(query_str=query, limit=limit)

    def list_statuses(self) -> List[str]:
        return [s.value for s in PDACompatibilityStatus]

    def list_requirement_types(self) -> List[str]:
        return [r.value for r in PDARequirementType]
