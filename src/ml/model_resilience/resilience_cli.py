"""
Phase 38: Canonical CLI Command Suite for AI Resilience, Recovery & Continuity Intelligence.

Implements exactly the 12 canonical CLI commands:
1. resilience-list
2. resilience-show
3. resilience-create
4. resilience-validate
5. resilience-scenarios
6. resilience-capabilities
7. resilience-plans
8. resilience-dependencies
9. resilience-tests
10. resilience-assess
11. resilience-review
12. resilience-snapshot
"""

from typing import Dict, Any, List, Optional

from src.ml.model_resilience.resilience_enums import (
    ResilienceAssessmentState,
    RecoveryReadinessState,
    FailureScenarioCategory,
    RecoveryCapabilityType,
    RecoveryTestType,
    RecoveryTestOutcome,
    RecoveryDependencyType,
    DependencyRelationState,
    ContinuityDomain,
    ResilienceGapCategory,
    ResilienceReviewDecision,
    RecoveryRecommendationType,
)
from src.ml.model_resilience.resilience_service import ModelResilienceService


class ResilienceCLI:
    """CLI executor for Phase 38 Canonical commands."""

    def __init__(self, service: Optional[ModelResilienceService] = None):
        self.service = service or ModelResilienceService()

    def resilience_list(
        self,
        model_id: Optional[str] = None,
        fleet_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """1. resilience-list: Lists all resilience profiles."""
        profiles = self.service.list_resilience_profiles(model_id=model_id, fleet_id=fleet_id)
        return [p.model_dump() for p in profiles]

    def resilience_show(self, resilience_id: str) -> Dict[str, Any]:
        """2. resilience-show: Retrieves a detailed resilience profile."""
        prof = self.service.get_resilience_profile(resilience_id)
        if not prof:
            raise ValueError(f"Resilience profile '{resilience_id}' not found.")
        return prof.model_dump()

    def resilience_create(
        self,
        model_id: str,
        title: str,
        description: str = "",
        fleet_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """3. resilience-create: Creates a new resilience profile."""
        prof = self.service.create_resilience_profile(
            model_id=model_id,
            title=title,
            description=description,
            fleet_id=fleet_id,
        )
        return prof.model_dump()

    def resilience_validate(self, resilience_id: str) -> Dict[str, Any]:
        """4. resilience-validate: Validates data integrity and references."""
        return self.service.validate_resilience(resilience_id)

    def resilience_scenarios(self, resilience_id: str) -> Dict[str, Any]:
        """5. resilience-scenarios: Shows failure and resilience scenarios."""
        return self.service.get_scenarios(resilience_id)

    def resilience_capabilities(self, resilience_id: str) -> Dict[str, Any]:
        """6. resilience-capabilities: Shows recovery capabilities."""
        caps = self.service.get_capabilities(resilience_id)
        return {"capabilities": [c.model_dump() for c in caps]}

    def resilience_plans(self, resilience_id: str) -> Dict[str, Any]:
        """7. resilience-plans: Shows recovery plans and procedures."""
        plans = self.service.get_plans(resilience_id)
        return {"plans": [p.model_dump() for p in plans]}

    def resilience_dependencies(self, resilience_id: str) -> Dict[str, Any]:
        """8. resilience-dependencies: Shows recovery dependencies and SPOFs."""
        deps = self.service.get_dependencies(resilience_id)
        return {"dependencies": [d.model_dump() for d in deps]}

    def resilience_tests(self, resilience_id: str) -> Dict[str, Any]:
        """9. resilience-tests: Shows recovery drills, tests, and simulations."""
        tests = self.service.get_tests(resilience_id)
        return {"tests": [t.model_dump() for t in tests]}

    def resilience_assess(self, resilience_id: str) -> Dict[str, Any]:
        """10. resilience-assess: Produces a holistic multi-dimensional resilience assessment."""
        asmt = self.service.get_assessment(resilience_id)
        return asmt.model_dump()

    def resilience_review(
        self,
        resilience_id: str,
        reviewer: Optional[str] = None,
        decision: Optional[str] = None,
        rationale: Optional[str] = None,
    ) -> Dict[str, Any]:
        """11. resilience-review: Records or retrieves human governance reviews."""
        if reviewer and decision and rationale:
            dec = ResilienceReviewDecision(decision.upper())
            rev = self.service._engine.record_review(
                resilience_id=resilience_id,
                reviewer=reviewer,
                decision=dec,
                rationale=rationale,
            )
            return rev.model_dump()
        revs = self.service.get_reviews(resilience_id)
        return {"reviews": [r.model_dump() for r in revs]}

    def resilience_snapshot(self, resilience_id: str) -> Dict[str, Any]:
        """12. resilience-snapshot: Creates and retrieves immutable cryptographic snapshot."""
        snap = self.service.get_snapshot(resilience_id)
        return snap.model_dump()
