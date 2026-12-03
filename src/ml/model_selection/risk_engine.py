"""
Phase 30: Risk Engine.

Compiles and manages the deployment risk register with categories, severity, and mitigations.
"""

from typing import Dict, Any, List, Optional
import uuid

from src.ml.model_selection.selection_enums import (
    RiskSeverity,
    RiskLikelihood,
)
from src.ml.model_selection.selection_schemas import DeploymentRiskRecord


class RiskEngine:
    """
    Manages explicit deployment risks.
    """

    @staticmethod
    def compile_risks(
        candidate_evaluation: Optional[Dict[str, Any]] = None,
        operational_metrics: Optional[Dict[str, Any]] = None,
        custom_risks: Optional[List[Dict[str, Any]]] = None,
    ) -> List[DeploymentRiskRecord]:
        """
        Compiles risk records from evaluation, telemetry, and explicit inputs.
        """
        risks: List[DeploymentRiskRecord] = []

        # 1. Unknowns Risk
        if candidate_evaluation and candidate_evaluation.get("unknowns"):
            for unk in candidate_evaluation.get("unknowns", []):
                risks.append(
                    DeploymentRiskRecord(
                        risk_id=str(uuid.uuid4()),
                        category="EPISTEMIC_UNKNOWN",
                        description=f"Unresolved epistemic uncertainty: {unk}",
                        severity=RiskSeverity.MEDIUM,
                        likelihood=RiskLikelihood.HIGH,
                        evidence="P29 Decision Analysis",
                        mitigation="Run additional empirical stress tests before traffic ramp-up.",
                        status="OPEN",
                    )
                )

        # 2. Conflicts Risk
        if candidate_evaluation and candidate_evaluation.get("conflicts"):
            for conf in candidate_evaluation.get("conflicts", []):
                risks.append(
                    DeploymentRiskRecord(
                        risk_id=str(uuid.uuid4()),
                        category="EVIDENCE_CONFLICT",
                        description=f"Active evidence conflict: {conf}",
                        severity=RiskSeverity.HIGH,
                        likelihood=RiskLikelihood.MEDIUM,
                        evidence="P29 Conflict Engine",
                        mitigation="Require human stakeholder review and acknowledge tension.",
                        status="OPEN",
                    )
                )

        # 3. Custom / Injected Risks
        if custom_risks:
            for r in custom_risks:
                risks.append(
                    DeploymentRiskRecord(
                        risk_id=r.get("risk_id") or str(uuid.uuid4()),
                        category=r.get("category", "OPERATIONAL"),
                        description=r.get("description", "Unspecified operational risk"),
                        severity=RiskSeverity(r.get("severity", "MEDIUM")),
                        likelihood=RiskLikelihood(r.get("likelihood", "MEDIUM")),
                        evidence=r.get("evidence", ""),
                        mitigation=r.get("mitigation", ""),
                        owner=r.get("owner", ""),
                        status=r.get("status", "OPEN"),
                    )
                )

        return risks
