"""Phase 39: Thread-Safe In-Memory Crisis Persistence Store."""

import threading
from typing import Dict, List, Optional
from src.ml.model_crisis.crisis_schemas import (
    CrisisRecord,
    CrisisSignalRecord,
    CrisisAssessmentRecord,
    CrisisContextRecord,
    CrisisScopeRecord,
    CrisisAffectedAssetRecord,
    CrisisAffectedPartyRecord,
    CrisisImpactRecord,
    CrisisScenarioRecord,
    CrisisOptionRecord,
    CrisisOptionEvaluationRecord,
    CrisisTradeoffRecord,
    CrisisDependencyRecord,
    CrisisConstraintRecord,
    CrisisAssumptionRecord,
    CrisisDecisionRecord,
    CrisisDecisionAuthorityRecord,
    CrisisDecisionEvidenceRecord,
    CrisisActionRecommendationRecord,
    CrisisActionExecutionRecord,
    CrisisTimelineRecord,
    CrisisReviewRecord,
    CrisisClosureRecord,
    CrisisSnapshotRecord,
    CrisisProvenanceRecord,
    CrisisConflictRecord,
)


class CrisisStore:
    """Thread-safe store for all Phase 39 Crisis Intelligence artifacts."""

    def __init__(self):
        self._lock = threading.Lock()
        self.crises: Dict[str, CrisisRecord] = {}
        self.signals: Dict[str, List[CrisisSignalRecord]] = {}
        self.assessments: Dict[str, List[CrisisAssessmentRecord]] = {}
        self.contexts: Dict[str, CrisisContextRecord] = {}
        self.scopes: Dict[str, List[CrisisScopeRecord]] = {}
        self.affected_assets: Dict[str, List[CrisisAffectedAssetRecord]] = {}
        self.affected_parties: Dict[str, List[CrisisAffectedPartyRecord]] = {}
        self.impacts: Dict[str, List[CrisisImpactRecord]] = {}
        self.scenarios: Dict[str, List[CrisisScenarioRecord]] = {}
        self.options: Dict[str, List[CrisisOptionRecord]] = {}
        self.option_evaluations: Dict[str, List[CrisisOptionEvaluationRecord]] = {}
        self.tradeoffs: Dict[str, List[CrisisTradeoffRecord]] = {}
        self.dependencies: Dict[str, List[CrisisDependencyRecord]] = {}
        self.constraints: Dict[str, List[CrisisConstraintRecord]] = {}
        self.assumptions: Dict[str, List[CrisisAssumptionRecord]] = {}
        self.decisions: Dict[str, List[CrisisDecisionRecord]] = {}
        self.decision_authorities: Dict[str, List[CrisisDecisionAuthorityRecord]] = {}
        self.decision_evidences: Dict[str, List[CrisisDecisionEvidenceRecord]] = {}
        self.recommendations: Dict[str, List[CrisisActionRecommendationRecord]] = {}
        self.executions: Dict[str, List[CrisisActionExecutionRecord]] = {}
        self.timelines: Dict[str, List[CrisisTimelineRecord]] = {}
        self.reviews: Dict[str, List[CrisisReviewRecord]] = {}
        self.closures: Dict[str, CrisisClosureRecord] = {}
        self.snapshots: Dict[str, List[CrisisSnapshotRecord]] = {}
        self.provenance: Dict[str, CrisisProvenanceRecord] = {}
        self.conflicts: Dict[str, List[CrisisConflictRecord]] = {}

    def save_crisis(self, crisis: CrisisRecord):
        with self._lock:
            self.crises[crisis.crisis_id] = crisis

    def get_crisis(self, crisis_id: str) -> Optional[CrisisRecord]:
        with self._lock:
            return self.crises.get(crisis_id)

    def list_crises(self) -> List[CrisisRecord]:
        with self._lock:
            return list(self.crises.values())

    def add_signal(self, signal: CrisisSignalRecord):
        with self._lock:
            self.signals.setdefault(signal.crisis_id, []).append(signal)

    def get_signals(self, crisis_id: str) -> List[CrisisSignalRecord]:
        with self._lock:
            return list(self.signals.get(crisis_id, []))

    def add_assessment(self, assessment: CrisisAssessmentRecord):
        with self._lock:
            self.assessments.setdefault(assessment.crisis_id, []).append(assessment)

    def get_assessments(self, crisis_id: str) -> List[CrisisAssessmentRecord]:
        with self._lock:
            return list(self.assessments.get(crisis_id, []))

    def set_context(self, context: CrisisContextRecord):
        with self._lock:
            self.contexts[context.crisis_id] = context

    def get_context(self, crisis_id: str) -> Optional[CrisisContextRecord]:
        with self._lock:
            return self.contexts.get(crisis_id)

    def add_scope(self, scope: CrisisScopeRecord):
        with self._lock:
            self.scopes.setdefault(scope.crisis_id, []).append(scope)

    def get_scopes(self, crisis_id: str) -> List[CrisisScopeRecord]:
        with self._lock:
            return list(self.scopes.get(crisis_id, []))

    def add_affected_asset(self, asset: CrisisAffectedAssetRecord):
        with self._lock:
            self.affected_assets.setdefault(asset.crisis_id, []).append(asset)

    def get_affected_assets(self, crisis_id: str) -> List[CrisisAffectedAssetRecord]:
        with self._lock:
            return list(self.affected_assets.get(crisis_id, []))

    def add_affected_party(self, party: CrisisAffectedPartyRecord):
        with self._lock:
            self.affected_parties.setdefault(party.crisis_id, []).append(party)

    def get_affected_parties(self, crisis_id: str) -> List[CrisisAffectedPartyRecord]:
        with self._lock:
            return list(self.affected_parties.get(crisis_id, []))

    def add_impact(self, impact: CrisisImpactRecord):
        with self._lock:
            self.impacts.setdefault(impact.crisis_id, []).append(impact)

    def get_impacts(self, crisis_id: str) -> List[CrisisImpactRecord]:
        with self._lock:
            return list(self.impacts.get(crisis_id, []))

    def add_scenario(self, scenario: CrisisScenarioRecord):
        with self._lock:
            self.scenarios.setdefault(scenario.crisis_id, []).append(scenario)

    def get_scenarios(self, crisis_id: str) -> List[CrisisScenarioRecord]:
        with self._lock:
            return list(self.scenarios.get(crisis_id, []))

    def add_option(self, option: CrisisOptionRecord):
        with self._lock:
            self.options.setdefault(option.crisis_id, []).append(option)

    def get_options(self, crisis_id: str) -> List[CrisisOptionRecord]:
        with self._lock:
            return list(self.options.get(crisis_id, []))

    def add_option_evaluation(self, eval_rec: CrisisOptionEvaluationRecord):
        with self._lock:
            self.option_evaluations.setdefault(eval_rec.crisis_id, []).append(eval_rec)

    def get_option_evaluations(self, crisis_id: str) -> List[CrisisOptionEvaluationRecord]:
        with self._lock:
            return list(self.option_evaluations.get(crisis_id, []))

    def add_tradeoff(self, tradeoff: CrisisTradeoffRecord):
        with self._lock:
            self.tradeoffs.setdefault(tradeoff.crisis_id, []).append(tradeoff)

    def get_tradeoffs(self, crisis_id: str) -> List[CrisisTradeoffRecord]:
        with self._lock:
            return list(self.tradeoffs.get(crisis_id, []))

    def add_dependency(self, dep: CrisisDependencyRecord):
        with self._lock:
            self.dependencies.setdefault(dep.crisis_id, []).append(dep)

    def get_dependencies(self, crisis_id: str) -> List[CrisisDependencyRecord]:
        with self._lock:
            return list(self.dependencies.get(crisis_id, []))

    def add_constraint(self, cst: CrisisConstraintRecord):
        with self._lock:
            self.constraints.setdefault(cst.crisis_id, []).append(cst)

    def get_constraints(self, crisis_id: str) -> List[CrisisConstraintRecord]:
        with self._lock:
            return list(self.constraints.get(crisis_id, []))

    def add_assumption(self, asm: CrisisAssumptionRecord):
        with self._lock:
            self.assumptions.setdefault(asm.crisis_id, []).append(asm)

    def get_assumptions(self, crisis_id: str) -> List[CrisisAssumptionRecord]:
        with self._lock:
            return list(self.assumptions.get(crisis_id, []))

    def add_decision(self, dec: CrisisDecisionRecord):
        with self._lock:
            self.decisions.setdefault(dec.crisis_id, []).append(dec)

    def get_decisions(self, crisis_id: str) -> List[CrisisDecisionRecord]:
        with self._lock:
            return list(self.decisions.get(crisis_id, []))

    def add_decision_authority(self, auth: CrisisDecisionAuthorityRecord):
        with self._lock:
            self.decision_authorities.setdefault(auth.crisis_id, []).append(auth)

    def get_decision_authorities(self, crisis_id: str) -> List[CrisisDecisionAuthorityRecord]:
        with self._lock:
            return list(self.decision_authorities.get(crisis_id, []))

    def add_decision_evidence(self, dev: CrisisDecisionEvidenceRecord):
        with self._lock:
            self.decision_evidences.setdefault(dev.crisis_id, []).append(dev)

    def get_decision_evidences(self, crisis_id: str) -> List[CrisisDecisionEvidenceRecord]:
        with self._lock:
            return list(self.decision_evidences.get(crisis_id, []))

    def add_recommendation(self, rec: CrisisActionRecommendationRecord):
        with self._lock:
            self.recommendations.setdefault(rec.crisis_id, []).append(rec)

    def get_recommendations(self, crisis_id: str) -> List[CrisisActionRecommendationRecord]:
        with self._lock:
            return list(self.recommendations.get(crisis_id, []))

    def add_execution(self, exe: CrisisActionExecutionRecord):
        with self._lock:
            self.executions.setdefault(exe.crisis_id, []).append(exe)

    def get_executions(self, crisis_id: str) -> List[CrisisActionExecutionRecord]:
        with self._lock:
            return list(self.executions.get(crisis_id, []))

    def add_timeline(self, tml: CrisisTimelineRecord):
        with self._lock:
            self.timelines.setdefault(tml.crisis_id, []).append(tml)

    def get_timelines(self, crisis_id: str) -> List[CrisisTimelineRecord]:
        with self._lock:
            return list(self.timelines.get(crisis_id, []))

    def add_review(self, rev: CrisisReviewRecord):
        with self._lock:
            self.reviews.setdefault(rev.crisis_id, []).append(rev)

    def get_reviews(self, crisis_id: str) -> List[CrisisReviewRecord]:
        with self._lock:
            return list(self.reviews.get(crisis_id, []))

    def set_closure(self, cls_rec: CrisisClosureRecord):
        with self._lock:
            self.closures[cls_rec.crisis_id] = cls_rec

    def get_closure(self, crisis_id: str) -> Optional[CrisisClosureRecord]:
        with self._lock:
            return self.closures.get(crisis_id)

    def add_snapshot(self, snap: CrisisSnapshotRecord):
        with self._lock:
            self.snapshots.setdefault(snap.crisis_id, []).append(snap)

    def get_snapshots(self, crisis_id: str) -> List[CrisisSnapshotRecord]:
        with self._lock:
            return list(self.snapshots.get(crisis_id, []))

    def set_provenance(self, prov: CrisisProvenanceRecord):
        with self._lock:
            self.provenance[prov.crisis_id] = prov

    def get_provenance(self, crisis_id: str) -> Optional[CrisisProvenanceRecord]:
        with self._lock:
            return self.provenance.get(crisis_id)

    def add_conflict(self, conf: CrisisConflictRecord):
        with self._lock:
            self.conflicts.setdefault(conf.crisis_id, []).append(conf)

    def get_conflicts(self, crisis_id: str) -> List[CrisisConflictRecord]:
        with self._lock:
            return list(self.conflicts.get(crisis_id, []))

    def clear(self):
        with self._lock:
            self.crises.clear()
            self.signals.clear()
            self.assessments.clear()
            self.contexts.clear()
            self.scopes.clear()
            self.affected_assets.clear()
            self.affected_parties.clear()
            self.impacts.clear()
            self.scenarios.clear()
            self.options.clear()
            self.option_evaluations.clear()
            self.tradeoffs.clear()
            self.dependencies.clear()
            self.constraints.clear()
            self.assumptions.clear()
            self.decisions.clear()
            self.decision_authorities.clear()
            self.decision_evidences.clear()
            self.recommendations.clear()
            self.executions.clear()
            self.timelines.clear()
            self.reviews.clear()
            self.closures.clear()
            self.snapshots.clear()
            self.provenance.clear()
            self.conflicts.clear()


# Global in-memory singleton instance
global_crisis_store = CrisisStore()
