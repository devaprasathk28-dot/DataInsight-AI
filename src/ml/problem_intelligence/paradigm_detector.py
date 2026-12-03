"""
Phase 19: ML Paradigm Detector.
Identifies whether the problem falls under Supervised, Unsupervised, Semi-Supervised,
Reinforcement Learning, Self-Supervised, or remains Unknown with explicit evidence tracking.
"""

import re
from typing import Tuple, List
from src.ml.problem_intelligence.problem_schema import (
    MLParadigm, EvidenceSpan, EvidenceLevel
)


class ParadigmDetector:
    """Detects ML Paradigm with confidence and supporting evidence spans."""

    @classmethod
    def detect(cls, text: str) -> Tuple[str, float, str, List[EvidenceSpan]]:
        low_text = text.lower()
        spans = []

        # 1. Reinforcement Learning
        rl_patterns = [
            (r"\breinforcement learning\b", "Explicit reinforcement learning mention"),
            (r"\b(agent|policy)\b.*?\b(reward|action|environment|state)\b", "Agent/policy with reward/action/environment context"),
            (r"\breward\b.*?\b(action|agent|optimize)\b", "Reward optimization mechanism"),
            (r"\bsequential decision\b", "Sequential decision making"),
            (r"\b(q-learning|markov decision process|mdp)\b", "RL framework mention"),
            (r"\bcontrol\b.*?\b(reward|actions?)\b", "Control policy with reward/action")
        ]
        rl_matches = []
        for pat, reason in rl_patterns:
            for match in re.finditer(pat, low_text):
                rl_matches.append(
                    EvidenceSpan(
                        field="ml_paradigm",
                        span_text=text[match.start():match.end()],
                        start_char=match.start(),
                        end_char=match.end(),
                        reasoning=reason
                    )
                )
        if rl_matches:
            return MLParadigm.REINFORCEMENT_LEARNING.value, 0.94, EvidenceLevel.EXPLICIT.value, rl_matches

        # 2. Semi-Supervised Learning
        semi_patterns = [
            (r"\bsemi-supervised\b", "Explicit semi-supervised mention"),
            (r"\bpartially labeled\b", "Partially labeled data mention"),
            (r"\b(only\s+)?\d+(\.\d+)?\s*(%|percent)?\s*(are\s+)?labeled\b.*?\b(unlabeled|raw)\b", "Mixed labeled and unlabeled split"),
            (r"\b\d+[\d,]*\s+.*?\b(but|and|yet)?\s*(only\s+)?\d+[\d,]*\s*(are\s+)?labeled\b", "Large record count with small labeled subset"),
            (r"\bonly\s+[\d,]+(\s+\w+)?\s*(are\s+)?labeled\b", "Only subset of records labeled"),
            (r"\b(small|few|limited)\s+labeled\b.*?\b(large|many|unlabeled)\b", "Small labeled set with large unlabeled corpus"),
            (r"\b(pseudo-labeling|label propagation)\b", "Semi-supervised algorithm mention")
        ]
        semi_matches = []
        for pat, reason in semi_patterns:
            for match in re.finditer(pat, low_text):
                semi_matches.append(
                    EvidenceSpan(
                        field="ml_paradigm",
                        span_text=text[match.start():match.end()],
                        start_char=match.start(),
                        end_char=match.end(),
                        reasoning=reason
                    )
                )
        if semi_matches:
            return MLParadigm.SEMI_SUPERVISED_LEARNING.value, 0.92, EvidenceLevel.STRONGLY_INFERRED.value, semi_matches

        # 3. Self-Supervised Learning
        self_patterns = [
            (r"\bself-supervised\b", "Explicit self-supervised mention"),
            (r"\bcontrastive learning\b", "Contrastive learning methodology"),
            (r"\bmasked (language|image|prediction)\b", "Masked pretraining methodology"),
            (r"\bpretrain(ing)?\b.*?\bwithout (human )?labels\b", "Pretraining representation without human labels")
        ]
        self_matches = []
        for pat, reason in self_patterns:
            for match in re.finditer(pat, low_text):
                self_matches.append(
                    EvidenceSpan(
                        field="ml_paradigm",
                        span_text=text[match.start():match.end()],
                        start_char=match.start(),
                        end_char=match.end(),
                        reasoning=reason
                    )
                )
        if self_matches:
            return MLParadigm.SELF_SUPERVISED_LEARNING.value, 0.92, EvidenceLevel.STRONGLY_INFERRED.value, self_matches

        # 4. Unsupervised Learning
        unsup_patterns = [
            (r"\bunsupervised\b", "Explicit unsupervised mention"),
            (r"\b(find|discover)\s+(natural\s+)?(groups?|clusters?|patterns?|segments?)\b", "Grouping or pattern discovery without target"),
            (r"\bsegment(ing)?\s+customers?\b", "Customer segmentation"),
            (r"\bcluster(ing)?\b", "Clustering intent"),
            (r"\banomaly detection\b.*?\bwithout (labels?|supervision)\b", "Unsupervised anomaly detection"),
            (r"\bdetect\s+unusual\b.*?\bwithout labels?\b", "Unlabeled anomaly detection"),
            (r"\b(dimensionality reduction|pca|t-sne)\b", "Dimensionality reduction intent"),
            (r"\bassociation rules?\b", "Association analysis")
        ]
        unsup_matches = []
        for pat, reason in unsup_patterns:
            for match in re.finditer(pat, low_text):
                unsup_matches.append(
                    EvidenceSpan(
                        field="ml_paradigm",
                        span_text=text[match.start():match.end()],
                        start_char=match.start(),
                        end_char=match.end(),
                        reasoning=reason
                    )
                )
        if unsup_matches:
            return MLParadigm.UNSUPERVISED_LEARNING.value, 0.90, EvidenceLevel.STRONGLY_INFERRED.value, unsup_matches

        # 5. Supervised Learning
        sup_patterns = [
            (r"\bsupervised\b", "Explicit supervised learning mention"),
            (r"\bpredict\b", "Prediction intent with target mapping"),
            (r"\bforecast(ing)?\b", "Forecasting future values"),
            (r"\bclassif(y|ication)\b", "Classification task"),
            (r"\bestimate\b.*?\b(price|cost|score|amount|time|value)\b", "Estimation of target quantity"),
            (r"\bdetect\b.*?\b(fraud|churn|defect|cancer|disease)\b", "Detection of specific labeled condition")
        ]
        sup_matches = []
        for pat, reason in sup_patterns:
            for match in re.finditer(pat, low_text):
                sup_matches.append(
                    EvidenceSpan(
                        field="ml_paradigm",
                        span_text=text[match.start():match.end()],
                        start_char=match.start(),
                        end_char=match.end(),
                        reasoning=reason
                    )
                )
        if sup_matches:
            return MLParadigm.SUPERVISED_LEARNING.value, 0.88, EvidenceLevel.STRONGLY_INFERRED.value, sup_matches

        # If too vague or unknown
        return MLParadigm.UNKNOWN.value, 0.20, EvidenceLevel.UNKNOWN.value, []
