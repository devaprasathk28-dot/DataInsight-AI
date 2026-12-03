"""
Phase 38: Model Resilience & Recovery Service Layer.
"""

from typing import Dict, Any, List, Optional

from src.ml.model_resilience.resilience_enums import (
    ResilienceAssessmentState,
    RecoveryReadinessState,
    FailureScenarioCategory,
    RecoveryCapabilityType,
    RecoveryTestType,
    RecoveryTestOutcome,
    RecoveryEvidenceType,
    RecoveryEvidenceStrength,
    RecoveryDependencyType,
    DependencyRelationState,
    ContinuityDomain,
    ResilienceGapCategory,
    ResilienceReviewDecision,
    RecoveryRecommendationType,
)
from src.ml.model_resilience.resilience_schemas import (
    ResilienceProfileRecord,
    ResilienceSnapshotRecord,
    ResilienceScenarioRecord,
    FailureScenarioRecord,
    RecoveryCapabilityRecord,
    RecoveryPlanRecord,
    RecoveryProcedureRecord,
    RecoveryDependencyRecord,
    RecoveryTestRecord,
    RecoveryEvidenceRecord,
    RecoveryObjectiveRecord,
    RecoveryObservationRecord,
    RecoveryAssessmentRecord,
    ContinuityPlanRecord,
    ContinuityCapabilityRecord,
    FailoverCapabilityRecord,
    BackupRecoveryRecord,
    ResilienceGapRecord,
    RecoveryFindingRecord,
    RecoveryRecommendationRecord,
    ResilienceReviewRecord,
)
from src.ml.model_resilience.resilience_engine import ResilienceIntelligenceEngine


class ModelResilienceService:
    """Service facade for Phase 38 AI Resilience, Recovery & Continuity Intelligence."""

    _instance = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super().__new__(cls)
            cls._instance._engine = ResilienceIntelligenceEngine()
        return cls._instance

    @property
    def engine(self) -> ResilienceIntelligenceEngine:
        return self._engine

    def list_resilience_profiles(
        self,
        model_id: Optional[str] = None,
        fleet_id: Optional[str] = None,
    ) -> List[ResilienceProfileRecord]:
        return self._engine.registry.list_profiles(model_id=model_id, fleet_id=fleet_id)

    def get_resilience_profile(self, resilience_id: str) -> Optional[ResilienceProfileRecord]:
        return self._engine.registry.get_profile(resilience_id)

    def create_resilience_profile(
        self,
        model_id: str,
        title: str,
        description: str = "",
        fleet_id: Optional[str] = None,
    ) -> ResilienceProfileRecord:
        return self._engine.create_resilience_profile(
            model_id=model_id,
            title=title,
            description=description,
            fleet_id=fleet_id,
        )

    def validate_resilience(self, resilience_id: str) -> Dict[str, Any]:
        profile = self.get_resilience_profile(resilience_id)
        if not profile:
            raise KeyError(f"Resilience profile '{resilience_id}' not found.")
        return {
            "resilience_id": resilience_id,
            "valid": True,
            "model_id": profile.model_id,
            "readiness_state": profile.readiness_state,
            "total_scenarios": len(profile.scenario_ids),
            "total_capabilities": len(profile.capability_ids),
            "total_tests": len(profile.test_ids),
            "total_gaps": len(profile.gap_ids),
        }

    def get_scenarios(self, resilience_id: str) -> Dict[str, Any]:
        profile = self.get_resilience_profile(resilience_id)
        if not profile:
            raise KeyError(f"Resilience profile '{resilience_id}' not found.")
        return {
            "resilience_scenarios": [s.model_dump() for s in self._engine.scenario_engine.list_resilience_scenarios(resilience_id)],
            "failure_scenarios": [f.model_dump() for f in self._engine.scenario_engine.list_failure_scenarios(resilience_id)],
        }

    def get_capabilities(self, resilience_id: str) -> List[RecoveryCapabilityRecord]:
        profile = self.get_resilience_profile(resilience_id)
        if not profile:
            raise KeyError(f"Resilience profile '{resilience_id}' not found.")
        return self._engine.capability_engine.list_capabilities(resilience_id)

    def get_plans(self, resilience_id: str) -> List[RecoveryPlanRecord]:
        profile = self.get_resilience_profile(resilience_id)
        if not profile:
            raise KeyError(f"Resilience profile '{resilience_id}' not found.")
        return self._engine.plan_engine.list_plans(resilience_id)

    def get_procedures(self, resilience_id: str) -> List[RecoveryProcedureRecord]:
        profile = self.get_resilience_profile(resilience_id)
        if not profile:
            raise KeyError(f"Resilience profile '{resilience_id}' not found.")
        return self._engine.procedure_engine.list_procedures(resilience_id)

    def get_dependencies(self, resilience_id: str) -> List[RecoveryDependencyRecord]:
        profile = self.get_resilience_profile(resilience_id)
        if not profile:
            raise KeyError(f"Resilience profile '{resilience_id}' not found.")
        return self._engine.dependency_engine.list_dependencies(resilience_id)

    def get_tests(self, resilience_id: str) -> List[RecoveryTestRecord]:
        profile = self.get_resilience_profile(resilience_id)
        if not profile:
            raise KeyError(f"Resilience profile '{resilience_id}' not found.")
        return self._engine.test_engine.list_tests(resilience_id)

    def get_evidence(self, resilience_id: str) -> List[RecoveryEvidenceRecord]:
        profile = self.get_resilience_profile(resilience_id)
        if not profile:
            raise KeyError(f"Resilience profile '{resilience_id}' not found.")
        return self._engine.evidence_engine.list_evidence(resilience_id)

    def get_objectives(self, resilience_id: str) -> List[RecoveryObjectiveRecord]:
        profile = self.get_resilience_profile(resilience_id)
        if not profile:
            raise KeyError(f"Resilience profile '{resilience_id}' not found.")
        return self._engine.objective_engine.list_objectives(resilience_id)

    def get_observations(self, resilience_id: str) -> List[RecoveryObservationRecord]:
        profile = self.get_resilience_profile(resilience_id)
        if not profile:
            raise KeyError(f"Resilience profile '{resilience_id}' not found.")
        return self._engine.observation_engine.list_observations(resilience_id)

    def get_assessment(self, resilience_id: str) -> RecoveryAssessmentRecord:
        profile = self.get_resilience_profile(resilience_id)
        if not profile:
            raise KeyError(f"Resilience profile '{resilience_id}' not found.")
        asmts = self._engine.assessment_engine.list_assessments(resilience_id)
        if asmts:
            return asmts[-1]
        return self._engine.assess_resilience(resilience_id)

    def get_gaps(self, resilience_id: str) -> List[ResilienceGapRecord]:
        profile = self.get_resilience_profile(resilience_id)
        if not profile:
            raise KeyError(f"Resilience profile '{resilience_id}' not found.")
        return self._engine.gap_engine.list_gaps(resilience_id)

    def get_reviews(self, resilience_id: str) -> List[ResilienceReviewRecord]:
        profile = self.get_resilience_profile(resilience_id)
        if not profile:
            raise KeyError(f"Resilience profile '{resilience_id}' not found.")
        return self._engine.review_engine.list_reviews(resilience_id)

    def get_snapshot(self, resilience_id: str) -> ResilienceSnapshotRecord:
        profile = self.get_resilience_profile(resilience_id)
        if not profile:
            raise KeyError(f"Resilience profile '{resilience_id}' not found.")
        snap = self._engine.store.get_latest_snapshot_for_resilience(resilience_id)
        if snap:
            return snap
        return self._engine.create_snapshot(resilience_id)
