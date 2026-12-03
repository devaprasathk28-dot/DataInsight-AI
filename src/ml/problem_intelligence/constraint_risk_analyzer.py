"""
Phase 19: Constraint, Risk, and Deployment Analyzer.
Extracts operational constraints, success criteria, risk sensitivity context,
deployment profiles, and label availability indicators.
"""

import re
from typing import List, Tuple
from src.ml.problem_intelligence.problem_schema import (
    ConstraintItem, SuccessCriterion, DeploymentContext, RiskContext,
    LabelRequirement, LabelAvailability, MLParadigm
)


class ConstraintRiskAnalyzer:
    """Extracts operational constraints, evaluation criteria, risk sensitivity, and deployment context."""

    @classmethod
    def extract_constraints(cls, text: str) -> List[ConstraintItem]:
        low_text = text.lower()
        items = []

        patterns = [
            (r"\b(real-?time|low latency|latency\s*(?:<|under|less than)?\s*\d+\s*(?:ms|milliseconds))\b", "LATENCY", "Real-time or low latency requirement", True),
            (r"\b(edge\s+devices?|on-?device|mobile\s+devices?|embedded\s+systems?)\b", "DEPLOYMENT", "Edge / embedded hardware deployment", True),
            (r"\b(lightweight\s+model|low memory|compact model)\b", "EFFICIENCY", "Lightweight model footprint constraint", False),
            (r"\b(open\s+license|open-?source|public\s+dataset|creative commons)\b", "LICENSE", "Open-source / public license requirement", False),
            (r"\b(privacy(?:\s+sensitive)?|hipaa|gdpr|confidential|anonymized)\b", "PRIVACY", "Data privacy or regulatory constraint", True),
            (r"\b(minimum\s+\d+\s+(?:years?|months?|records?)|at least\s+\d+\s+(?:years?|months?|records?))\b", "DATA_SIZE", "Minimum historical data or volume constraint", True),
            (r"\b(interpretable|explainable|white-?box)\b", "INTERPRETABILITY", "Explainability or interpretability requirement", False)
        ]

        for pat, ctype, desc, is_hard in patterns:
            m = re.search(pat, low_text)
            if m:
                items.append(
                    ConstraintItem(
                        constraint_type=ctype,
                        description=desc,
                        source_span=text[m.start():m.end()],
                        is_hard_constraint=is_hard
                    )
                )

        return items

    @classmethod
    def extract_success_criteria(cls, text: str) -> List[SuccessCriterion]:
        low_text = text.lower()
        criteria = []

        patterns = [
            (r"\bmaximize\s+recall\b", "Recall", "MAXIMIZE", None),
            (r"\bminimize\s+false\s+negatives\b", "False Negatives", "MINIMIZE", None),
            (r"\b(high|maximize)\s+precision\b", "Precision", "MAXIMIZE", None),
            (r"\b(maximize\s+f1|high\s+f1)\b", "F1 Score", "MAXIMIZE", None),
            (r"\b(minimize\s+error|within\s+\d+%\s+error)\b", "Prediction Error", "MINIMIZE", None),
            (r"\bminimize\s+(loss|cost|waste|delay|waiting\s+time)\b", "Cost / Loss", "MINIMIZE", None)
        ]

        for pat, metric, direction, thresh in patterns:
            m = re.search(pat, low_text)
            if m:
                criteria.append(
                    SuccessCriterion(
                        metric=metric,
                        direction=direction,
                        threshold=thresh,
                        priority="HIGH",
                        source_span=text[m.start():m.end()]
                    )
                )

        return criteria

    @classmethod
    def extract_deployment_context(cls, text: str) -> str:
        low_text = text.lower()

        if re.search(r"\b(edge|iot|microcontroller|embedded)\b", low_text):
            return DeploymentContext.EDGE.value
        if re.search(r"\b(on-?device|mobile phone|smartphone)\b", low_text):
            return DeploymentContext.ON_DEVICE.value
        if re.search(r"\b(real-?time|streaming|live inference)\b", low_text):
            return DeploymentContext.REAL_TIME.value
        if re.search(r"\b(batch|offline scoring|nightly job)\b", low_text):
            return DeploymentContext.BATCH.value
        if re.search(r"\b(cloud|api endpoint|server)\b", low_text):
            return DeploymentContext.CLOUD.value
        if re.search(r"\b(research|study|benchmark)\b", low_text):
            return DeploymentContext.RESEARCH.value

        return DeploymentContext.UNKNOWN.value

    @classmethod
    def extract_risk_context(cls, domain: str, text: str) -> Tuple[bool, str]:
        low_text = text.lower()

        # Check explicit high-risk keywords
        high_risk_patterns = [
            r"\b(medical|diagnosis|clinical|patient care|cancer|icu|life-threatening)\b",
            r"\b(fraud|financial crime|money laundering|credit default)\b",
            r"\b(nuclear|aviation|flight control|autonomous driving|collision)\b",
            r"\b(safety-critical|hazard|disaster)\b"
        ]
        for pat in high_risk_patterns:
            if re.search(pat, low_text):
                return True, RiskContext.HIGH.value

        # High-risk domain defaults
        if domain in ["Healthcare", "Cybersecurity"]:
            return True, RiskContext.HIGH.value
        if domain in ["Finance", "Energy", "Transportation"]:
            return True, RiskContext.MODERATE.value

        return False, RiskContext.LOW.value

    @classmethod
    def extract_label_status(
        cls, paradigm: str, text: str
    ) -> Tuple[str, str]:
        """Returns (label_requirements, label_availability)."""
        low_text = text.lower()

        # 1. Determine Label Requirements from Paradigm
        if paradigm == MLParadigm.SUPERVISED_LEARNING.value:
            req = LabelRequirement.REQUIRED.value
        elif paradigm == MLParadigm.UNSUPERVISED_LEARNING.value:
            req = LabelRequirement.NOT_REQUIRED.value
        elif paradigm == MLParadigm.SEMI_SUPERVISED_LEARNING.value:
            req = LabelRequirement.PARTIAL.value
        elif paradigm == MLParadigm.REINFORCEMENT_LEARNING.value:
            req = LabelRequirement.NOT_APPLICABLE.value
        elif paradigm == MLParadigm.SELF_SUPERVISED_LEARNING.value:
            req = LabelRequirement.GENERATED_OR_INTRINSIC.value
        else:
            req = LabelRequirement.UNKNOWN.value

        # 2. Determine Label Availability from Text
        if re.search(r"\b(have labeled|with labels|labeled dataset|labeled records|ground truth available)\b", low_text):
            avail = LabelAvailability.LABELED_AVAILABLE.value
        elif re.search(r"\b(partially labeled|only\s+\d+.*labeled|few labeled|some labeled)\b", low_text):
            avail = LabelAvailability.PARTIALLY_LABELED.value
        elif re.search(r"\b(unlabeled|no labels|without labels|raw data only|only raw data)\b", low_text):
            avail = LabelAvailability.UNLABELED.value
        else:
            avail = LabelAvailability.UNKNOWN.value

        return req, avail
