"""
Phase 27: Algorithm Decision Service.
Orchestrates criteria profiles, decision profiles, evaluations, trade-offs, snapshots,
and search across candidate algorithms.
"""

from typing import Dict, Any, List, Optional
from datetime import datetime, timezone

from src.ml.algorithm_decision.decision_enums import (
    SuitabilityState,
    CriterionAlignmentState,
    CriterionPriority,
    CriterionDirection,
    CriterionCategory,
)
from src.ml.algorithm_decision.decision_schemas import (
    DecisionCriterion,
    DecisionCriteriaProfile,
    DecisionProfile,
    AlgorithmDecisionRecord,
    SuitabilityEvaluation,
    SuitabilityTradeoffRecord,
    SuitabilityConflictRecord,
)
from src.ml.algorithm_decision.criteria_registry import CriteriaRegistry
from src.ml.algorithm_decision.decision_engine import DecisionEngine
from src.ml.algorithm_decision.decision_store import DecisionStore
from src.ml.algorithm_decision.evaluators.base_evaluator import (
    get_pda_algo_id,
    get_pda_status,
)


class AlgorithmDecisionService:
    """Service layer exposing Phase 27 Decision Intelligence capabilities."""

    def __init__(
        self,
        store: Optional[DecisionStore] = None,
        pda_service: Optional[Any] = None,
        algo_service: Optional[Any] = None,
    ):
        self.store = store or DecisionStore()
        if pda_service is None:
            from src.services.problem_dataset_algorithm_service import ProblemDatasetAlgorithmService
            self.pda_service = ProblemDatasetAlgorithmService()
        else:
            self.pda_service = pda_service

        if algo_service is None:
            from src.services.algorithm_registry_service import AlgorithmRegistryService
            self.algo_service = AlgorithmRegistryService()
        else:
            self.algo_service = algo_service

        self.engine = DecisionEngine()

    def create_and_evaluate_decision(
        self,
        problem_id: str,
        dataset_id: str,
        candidate_algorithms: List[str],
        criteria: List[Dict[str, Any]],
        pda_analysis_ids: Optional[List[str]] = None,
        bundle_id: Optional[str] = None,
        decision_id: Optional[str] = None,
        conflicting_evidence_map: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    ) -> AlgorithmDecisionRecord:
        """
        Builds a DecisionProfile from explicit user criteria, loads verified PDA analysis records,
        evaluates suitability across all dimensions, identifies trade-offs, and persists the immutable record.
        """
        dec_id = decision_id or f"DEC-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"

        # Parse criteria
        parsed_criteria: List[DecisionCriterion] = []
        for idx, c in enumerate(criteria, start=1):
            crit_id = c.get("criterion_id") or f"CRIT-{idx:03d}"
            name = c.get("name") or f"criterion_{idx}"
            
            # Look up standard catalog if available for default category
            catalog_item = CriteriaRegistry.get_criterion(name)
            default_cat = catalog_item["category"] if catalog_item else CriterionCategory.CUSTOM

            cat = CriterionCategory(c.get("category", default_cat.value)) if isinstance(c.get("category"), str) else c.get("category", default_cat)
            prio = CriterionPriority(c.get("priority", CriterionPriority.MEDIUM.value)) if isinstance(c.get("priority"), str) else c.get("priority", CriterionPriority.MEDIUM)
            dirn = CriterionDirection(c.get("direction", CriterionDirection.REQUIRED.value)) if isinstance(c.get("direction"), str) else c.get("direction", CriterionDirection.REQUIRED)

            parsed_criteria.append(DecisionCriterion(
                criterion_id=crit_id,
                name=name,
                category=cat,
                priority=prio,
                direction=dirn,
                hard_constraint=c.get("hard_constraint", False),
                target_value=c.get("target_value"),
                unit=c.get("unit"),
                user_defined=c.get("user_defined", True),
                description=c.get("description", f"User defined criterion for {name}"),
            ))

        criteria_profile = DecisionCriteriaProfile(
            profile_id=f"PROF-{dec_id}",
            criteria=parsed_criteria,
            user_defined=True,
            created_at=datetime.now(timezone.utc).isoformat(),
        )

        # Collect PDA analysis records for candidate algorithms
        pda_analyses = {}
        analysis_ids_used = []
        snapshot_ids = {}

        for algo_id in candidate_algorithms:
            # Look up existing PDA analysis or execute one
            pda_analysis = None
            if pda_analysis_ids:
                for aid in pda_analysis_ids:
                    pda_rec = self.pda_service.get_analysis(aid)
                    if pda_rec and get_pda_algo_id(pda_rec) == algo_id:
                        pda_analysis = pda_rec
                        break
            
            if not pda_analysis:
                # Search PDA analyses in store
                all_pdas = self.pda_service.list_analyses()
                for p_meta in all_pdas:
                    p_rec = self.pda_service.get_analysis(p_meta["analysis_id"])
                    if p_rec and get_pda_algo_id(p_rec) == algo_id:
                        pda_analysis = p_rec
                        break

            if not pda_analysis:
                # If still not found, raise explicit error
                raise ValueError(f"No Phase 26 PDA analysis found for candidate algorithm {algo_id}")

            pda_analyses[algo_id] = pda_analysis
            analysis_ids_used.append(pda_analysis.analysis_id)
            snap_val = getattr(pda_analysis, "snapshot_id", None)
            if not snap_val and hasattr(pda_analysis, "snapshot") and pda_analysis.snapshot:
                snap_val = getattr(pda_analysis.snapshot, "snapshot_id", None)
            snapshot_ids[f"pda_{algo_id}"] = snap_val or "SNAP-DEFAULT"

        # Collect Algorithm records from registry
        algorithm_records = {}
        for algo_id in candidate_algorithms:
            algo_rec = self.algo_service.get_algorithm(algo_id)
            if algo_rec:
                if hasattr(algo_rec, "model_dump"):
                    algorithm_records[algo_id] = algo_rec.model_dump()
                else:
                    algorithm_records[algo_id] = dict(algo_rec)
            else:
                algorithm_records[algo_id] = {"algorithm_id": algo_id}

        decision_profile = DecisionProfile(
            decision_id=dec_id,
            problem_id=problem_id,
            dataset_id=dataset_id,
            bundle_id=bundle_id,
            candidate_algorithms=candidate_algorithms,
            criteria_profile=criteria_profile,
            pda_analysis_ids=analysis_ids_used,
            snapshot_ids=snapshot_ids,
            created_at=datetime.now(timezone.utc).isoformat(),
        )

        # Run deterministic evaluation
        record = self.engine.evaluate_decision(
            decision_profile=decision_profile,
            pda_analyses=pda_analyses,
            algorithm_records=algorithm_records,
            conflicting_evidence_map=conflicting_evidence_map,
        )

        # Save in persistent store
        self.store.save_decision_record(record)
        return record

    def get_decision(self, decision_id: str) -> Optional[AlgorithmDecisionRecord]:
        """Retrieves an existing decision record."""
        return self.store.get_decision_record(decision_id)

    def list_decisions(self) -> List[Dict[str, Any]]:
        """Lists metadata of all decisions."""
        return self.store.list_decision_records()

    def get_criteria(self, decision_id: str) -> Optional[List[DecisionCriterion]]:
        """Gets criteria profile for a decision."""
        rec = self.get_decision(decision_id)
        if not rec:
            return None
        return rec.decision_profile.criteria_profile.criteria

    def get_evaluations(self, decision_id: str, algorithm_id: Optional[str] = None) -> Optional[List[SuitabilityEvaluation]]:
        """Gets all suitability evaluations for a decision."""
        rec = self.get_decision(decision_id)
        if not rec:
            return None
        if algorithm_id:
            return [e for e in rec.evaluations if e.algorithm_id == algorithm_id]
        return rec.evaluations

    def get_tradeoffs(self, decision_id: str) -> Optional[List[SuitabilityTradeoffRecord]]:
        """Gets all multi-criteria trade-offs for a decision."""
        rec = self.get_decision(decision_id)
        if not rec:
            return None
        return rec.tradeoffs

    def get_conflicts(self, decision_id: str) -> Optional[List[SuitabilityConflictRecord]]:
        """Gets all conflicting evidence records for a decision."""
        rec = self.get_decision(decision_id)
        if not rec:
            return None
        return rec.conflicts

    def get_evidence(self, decision_id: str) -> Optional[Dict[str, Any]]:
        """Gets evidence graph, evidence citations, and provenance citations for a decision."""
        rec = self.get_decision(decision_id)
        if not rec:
            return None
        return {
            "decision_id": rec.decision_id,
            "evidence_graph": rec.evidence_graph.model_dump(),
            "all_evidence_ids": rec.all_evidence_ids,
            "all_provenance_ids": rec.all_provenance_ids,
        }

    def get_unresolved(self, decision_id: str) -> Optional[List[str]]:
        """Gets aggregated unresolved questions across all candidate algorithms."""
        rec = self.get_decision(decision_id)
        if not rec:
            return None
        unresolved = []
        for summary in rec.summaries.values():
            unresolved.extend(summary.unresolved_questions)
        return sorted(list(set(unresolved)))

    def get_snapshot(self, decision_id: str) -> Optional[Dict[str, Any]]:
        """Gets immutable snapshot verification metadata."""
        rec = self.get_decision(decision_id)
        if not rec:
            return None
        return {
            "snapshot_id": rec.snapshot_id,
            "decision_id": rec.decision_id,
            "created_at": rec.created_at,
            "is_immutable": True,
            "upstream_snapshot_ids": rec.decision_profile.snapshot_ids,
            "evaluations_count": len(rec.evaluations),
            "tradeoffs_count": len(rec.tradeoffs),
            "conflicts_count": len(rec.conflicts),
        }

    def refresh_decision(self, decision_id: str) -> Optional[AlgorithmDecisionRecord]:
        """Refreshes and re-evaluates a decision against current upstream versions."""
        old_rec = self.get_decision(decision_id)
        if not old_rec:
            return None
        
        prof = old_rec.decision_profile
        criteria_dict = [c.model_dump() for c in prof.criteria_profile.criteria]
        
        return self.create_and_evaluate_decision(
            problem_id=prof.problem_id,
            dataset_id=prof.dataset_id,
            candidate_algorithms=prof.candidate_algorithms,
            criteria=criteria_dict,
            pda_analysis_ids=prof.pda_analysis_ids,
            bundle_id=prof.bundle_id,
            decision_id=prof.decision_id,
        )

    def get_statuses(self) -> Dict[str, Any]:
        """Returns vocabulary of suitability states and alignment states."""
        return {
            "suitability_states": [s.value for s in SuitabilityState],
            "criterion_alignment_states": [c.value for c in CriterionAlignmentState],
            "priorities": [p.value for p in CriterionPriority],
            "directions": [d.value for d in CriterionDirection],
            "categories": [cat.value for cat in CriterionCategory],
        }

    def get_criteria_types(self) -> List[Dict[str, Any]]:
        """Returns catalog of standard criteria."""
        return CriteriaRegistry.list_standard_criteria()

    def search_decisions(
        self,
        query: Optional[str] = None,
        status: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Unranked keyword and filter search."""
        all_recs = self.list_decisions()
        results = []

        for item in all_recs:
            rec = self.get_decision(item["decision_id"])
            if not rec:
                continue

            match = True
            if query:
                q = query.lower()
                text_corpus = f"{rec.decision_id} {rec.decision_profile.problem_id} {rec.decision_profile.dataset_id} {' '.join(rec.decision_profile.candidate_algorithms)}".lower()
                if q not in text_corpus:
                    match = False

            if status and match:
                # Check if any algorithm in summary matches overall status
                matched_status = any(s.overall_suitability_state.value == status.upper() for s in rec.summaries.values())
                if not matched_status:
                    match = False

            if match:
                results.append({
                    "decision_id": rec.decision_id,
                    "problem_id": rec.decision_profile.problem_id,
                    "dataset_id": rec.decision_profile.dataset_id,
                    "candidate_algorithms": rec.decision_profile.candidate_algorithms,
                    "criteria_count": len(rec.decision_profile.criteria_profile.criteria),
                    "created_at": rec.created_at,
                    "snapshot_id": rec.snapshot_id,
                })

        return results
