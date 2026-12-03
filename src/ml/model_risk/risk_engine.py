"""
Phase 36: Model Risk Intelligence Engine Coordinator.

High-level coordinator synthesizing evidence across model benchmarks, monitoring, fleets, and governance.
CRITICAL INVARIANTS:
- Consumes P30-P35 without mutating upstream data contracts.
- P34 fleet risk signal != P36 model-specific risk confirmation.
- Shared dependency != Shared risk confirmation.
- Output is advisory risk intelligence, not automatic actions.
"""

from typing import Dict, Any, List, Optional

from src.ml.model_risk.risk_enums import (
    RiskCategory,
    RiskState,
    LikelihoodLevel,
    ImpactSeverity,
    ConfidenceLevel,
    ImpactDomain,
    PartyCertainty,
    ControlState,
    RiskScope,
    RiskEvidenceStrength,
    ResponsibleAIDimension,
)
from src.ml.model_risk.risk_registry import RiskRegistry
from src.ml.model_risk.risk_store import RiskStore


class RiskEngine:
    """
    Main entry point for evaluating and synthesizing AI risk posture.
    """

    def __init__(self, store: Optional[RiskStore] = None):
        self.store = store or RiskStore()

    def create_risk_registry(
        self,
        name: str,
        category: RiskCategory = RiskCategory.UNKNOWN,
        description: str = "",
        scope: RiskScope = RiskScope.MODEL_SPECIFIC,
        model_id: Optional[str] = None,
        fleet_id: Optional[str] = None,
        provenance: Optional[Dict[str, Any]] = None
    ) -> RiskRegistry:
        """
        Creates, initializes, and persists a new RiskRegistry.
        """
        registry = RiskRegistry.create(
            name=name,
            category=category,
            description=description,
            scope=scope,
            model_id=model_id,
            fleet_id=fleet_id,
            status=RiskState.IDENTIFIED,
            provenance=provenance
        )
        self.store.save(registry)
        return registry

    def synthesize_model_risk_profile(
        self,
        model_id: str,
        benchmark_results: Optional[Dict[str, Any]] = None,
        drift_results: Optional[Dict[str, Any]] = None,
        robustness_results: Optional[Dict[str, Any]] = None,
        governance_findings: Optional[List[Dict[str, Any]]] = None
    ) -> RiskRegistry:
        """
        Synthesizes upstream technical indicators into an evidence-backed RiskRegistry.
        """
        reg = self.create_risk_registry(
            name=f"Comprehensive Risk Profile: {model_id}",
            category=RiskCategory.MODEL_PERFORMANCE,
            description=f"Synthesized multi-factor risk profile for model '{model_id}'.",
            scope=RiskScope.MODEL_SPECIFIC,
            model_id=model_id
        )

        # 1. Attach benchmark evidence if provided
        if benchmark_results:
            reg.add_evidence(
                source="BENCHMARK_SERVICE",
                source_type="EMPIRICAL_BENCHMARK",
                dimension="PERFORMANCE_EVALUATION",
                observed_content=benchmark_results,
                strength=RiskEvidenceStrength.EMPIRICAL_BENCHMARK,
                verified=True,
                notes="Standard cross-validated benchmark performance."
            )

        # 2. Attach drift evidence if provided
        if drift_results:
            reg.add_evidence(
                source="DRIFT_MONITORING_SERVICE",
                source_type="MONITORING_TELEMETRY",
                dimension="DATA_DRIFT",
                observed_content=drift_results,
                strength=RiskEvidenceStrength.STATISTICAL_TEST,
                verified=True,
                notes="Statistical drift metrics."
            )

        # 3. Attach robustness evidence if provided
        if robustness_results:
            reg.add_evidence(
                source="ROBUSTNESS_SERVICE",
                source_type="EMPIRICAL_BENCHMARK",
                dimension="ROBUSTNESS_EVALUATION",
                observed_content=robustness_results,
                strength=RiskEvidenceStrength.EMPIRICAL_BENCHMARK,
                verified=True,
                notes="Perturbation and stress test telemetry."
            )

        # 4. Standard default affected party
        reg.add_affected_party(
            party_type="END_USER",
            description="End users receiving downstream predictions or classifications.",
            relationship_to_model="DIRECT_CONSUMER",
            impact_domains=[ImpactDomain.INDIVIDUAL, ImpactDomain.OPERATIONAL],
            certainty=PartyCertainty.POSSIBLE
        )

        # 5. Core initial assessment
        has_drift = bool(drift_results and drift_results.get("drift_detected"))
        low_robustness = bool(robustness_results and robustness_results.get("pass_rate", 1.0) < 0.8)

        if has_drift or low_robustness:
            lh = LikelihoodLevel.POSSIBLE
            imp = ImpactSeverity.MODERATE
            conf = ConfidenceLevel.HIGH
        else:
            lh = LikelihoodLevel.UNLIKELY if (benchmark_results or drift_results) else LikelihoodLevel.UNKNOWN
            imp = ImpactSeverity.LOW if (benchmark_results or drift_results) else ImpactSeverity.UNKNOWN
            conf = ConfidenceLevel.MEDIUM if (benchmark_results or drift_results) else ConfidenceLevel.UNKNOWN

        reg.add_assessment(
            likelihood=lh,
            impact=imp,
            confidence=conf,
            assessment_method="AUTOMATED_MULTI_SOURCE_SYNTHESIS"
        )

        reg.add_impact(
            potential_impact_description=f"Potential operational variance or prediction latency in model {model_id}.",
            impact_domains=[ImpactDomain.OPERATIONAL, ImpactDomain.BUSINESS],
            severity=imp,
            observed_harm_confirmed=False
        )

        reg.refresh_findings()
        self.store.save(reg)
        return reg
