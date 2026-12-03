"""
Phase 36: Security Risk Engine.

Evaluates adversarial vulnerability, attack surfaces, and security findings.
CRITICAL INVARIANTS:
- Security signal != Confirmed attack.
- Vulnerability detection != Real-time exploit execution.
- Security states: OBSERVED, SUSPECTED, SUPPORTED, CONFIRMED, UNKNOWN, CONFLICTING.
"""

from typing import Dict, Any, List, Optional
from src.ml.model_risk.risk_enums import SecurityFindingState


class SecurityRiskEngine:
    """
    Evaluates technical security risk signals and findings.
    """

    @classmethod
    def evaluate_security_findings(
        cls,
        vulnerabilities: Optional[List[Dict[str, Any]]] = None,
        adversarial_tests_conducted: bool = False,
        adversarial_pass_rate: Optional[float] = None,
        attack_surface_tags: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Structures security risk state and findings.
        """
        vulns = vulnerabilities or []
        tags = attack_surface_tags or []

        if not vulns and not adversarial_tests_conducted:
            state = SecurityFindingState.UNKNOWN
            summary = "No vulnerability scan or adversarial testing records available."
        elif vulns:
            state = SecurityFindingState.OBSERVED
            summary = f"Identified {len(vulns)} security/dependency observations."
        elif adversarial_pass_rate is not None and adversarial_pass_rate < 0.80:
            state = SecurityFindingState.SUPPORTED
            summary = f"Adversarial robustness pass rate ({adversarial_pass_rate * 100:.1f}%) indicates elevated vulnerability."
        else:
            state = SecurityFindingState.OBSERVED
            summary = "Adversarial tests completed without critical vulnerability flags."

        return {
            "security_state": state,
            "vulnerability_count": len(vulns),
            "vulnerabilities": vulns,
            "adversarial_tests_conducted": adversarial_tests_conducted,
            "adversarial_pass_rate": adversarial_pass_rate,
            "attack_surface_tags": tags,
            # CRITICAL INVARIANT:
            "is_confirmed_attack": False,
            "summary": summary
        }
