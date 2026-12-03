"""Phase 34: Fleet Risk Engine.

Evaluates discrete, unweighted portfolio risk dimensions across data concentration,
feature concentration, infrastructure, governance, and monitoring gaps.
"""

from typing import Dict, List, Optional
import uuid

from src.ml.model_fleet.fleet_enums import FindingSeverity, PortfolioRiskCategory
from src.ml.model_fleet.fleet_schemas import (
    LifecycleCoverageMatrix,
    ModelAssetRecord,
    PortfolioRiskRecord,
    SharedResourceRecord,
)


class FleetRiskEngine:
    """Evaluates transparent, non-composite portfolio risks."""

    @staticmethod
    def identify_fleet_risks(
        fleet_id: str,
        models: List[ModelAssetRecord],
        shared_resources: List[SharedResourceRecord],
        coverage_matrices: List[LifecycleCoverageMatrix],
    ) -> List[PortfolioRiskRecord]:
        """Scans for discrete risk dimensions across the fleet."""
        risks: List[PortfolioRiskRecord] = []

        # 1. Resource Concentration Risks
        for res in shared_resources:
            if len(res.dependent_model_ids) >= 3:
                cat = (
                    PortfolioRiskCategory.DATA_CONCENTRATION
                    if "DATASET" in res.resource_type.upper()
                    else (
                        PortfolioRiskCategory.FEATURE_CONCENTRATION
                        if "FEATURE" in res.resource_type.upper()
                        else PortfolioRiskCategory.INFRASTRUCTURE_CONCENTRATION
                    )
                )
                risks.append(
                    PortfolioRiskRecord(
                        fleet_id=fleet_id,
                        risk_category=cat,
                        severity=res.concentration_severity,
                        affected_model_ids=res.dependent_model_ids,
                        claim=f"High concentration on shared resource '{res.resource_name}' ({len(res.dependent_model_ids)} models).",
                        evidence_source=f"SharedResource:{res.resource_id}",
                    )
                )

        # 2. Governance Gap Risks
        for cov in coverage_matrices:
            if cov.has_governance_gaps:
                risks.append(
                    PortfolioRiskRecord(
                        fleet_id=fleet_id,
                        risk_category=PortfolioRiskCategory.GOVERNANCE_GAP,
                        severity=FindingSeverity.MEDIUM,
                        affected_model_ids=[cov.model_id],
                        claim=f"Model '{cov.model_id}' missing governance layers: {', '.join(cov.missing_layers)}",
                        evidence_source=f"CoverageMatrix:{cov.model_id}",
                    )
                )

        # 3. Ownership Concentration Risks
        owner_counts: Dict[str, List[str]] = {}
        for m in models:
            for o in m.owners:
                owner_counts.setdefault(o.owner_id, []).append(m.model_id)

        for o_id, mod_ids in owner_counts.items():
            if len(mod_ids) >= 5:
                risks.append(
                    PortfolioRiskRecord(
                        fleet_id=fleet_id,
                        risk_category=PortfolioRiskCategory.OWNERSHIP_CONCENTRATION,
                        severity=FindingSeverity.LOW,
                        affected_model_ids=mod_ids,
                        claim=f"Single owner '{o_id}' responsible for {len(mod_ids)} models in fleet.",
                        evidence_source=f"Owner:{o_id}",
                    )
                )

        return risks
