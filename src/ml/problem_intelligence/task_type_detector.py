"""
Phase 19: Task Type Detector.
Infers specific ML task types (Binary Classification, Multiclass, Multilabel,
Regression, Time-Series Forecasting, Clustering, Anomaly Detection, Control, etc.)
with confidence, rationale, and evidence spans.
"""

import re
from typing import Tuple, List
from src.ml.problem_intelligence.problem_schema import (
    TaskType, MLParadigm, EvidenceSpan, EvidenceLevel
)


class TaskTypeDetector:
    """Detects specific machine learning task type based on linguistic cues and learning paradigm."""

    @classmethod
    def detect(cls, text: str, paradigm: str) -> Tuple[str, float, str, List[EvidenceSpan]]:
        low_text = text.lower()
        spans = []

        # 1. Reinforcement Learning Subtasks
        if paradigm == MLParadigm.REINFORCEMENT_LEARNING.value:
            if re.search(r"\b(control|traffic light|signal|robot|actuator)\b", low_text):
                match = re.search(r"\b(control|traffic light|signal|robot|actuator)\b", low_text)
                spans.append(EvidenceSpan(
                    field="task_type",
                    span_text=text[match.start():match.end()],
                    start_char=match.start(),
                    end_char=match.end(),
                    reasoning="Control environment interaction"
                ))
                return TaskType.CONTROL.value, 0.92, EvidenceLevel.STRONGLY_INFERRED.value, spans
            return TaskType.SEQUENTIAL_DECISION_MAKING.value, 0.88, EvidenceLevel.STRONGLY_INFERRED.value, spans

        # 2. Semi-Supervised Subtasks
        if paradigm == MLParadigm.SEMI_SUPERVISED_LEARNING.value:
            if re.search(r"\b(price|amount|continuous|cost)\b", low_text):
                return TaskType.SEMI_SUPERVISED_REGRESSION.value, 0.85, EvidenceLevel.STRONGLY_INFERRED.value, spans
            return TaskType.SEMI_SUPERVISED_CLASSIFICATION.value, 0.88, EvidenceLevel.STRONGLY_INFERRED.value, spans

        # 3. Self-Supervised Subtasks
        if paradigm == MLParadigm.SELF_SUPERVISED_LEARNING.value:
            if re.search(r"\bcontrastive\b", low_text):
                return TaskType.CONTRASTIVE_LEARNING.value, 0.90, EvidenceLevel.STRONGLY_INFERRED.value, spans
            if re.search(r"\bmasked\b", low_text):
                return TaskType.MASKED_PREDICTION.value, 0.90, EvidenceLevel.STRONGLY_INFERRED.value, spans
            return TaskType.REPRESENTATION_LEARNING.value, 0.85, EvidenceLevel.STRONGLY_INFERRED.value, spans

        # 4. Unsupervised Subtasks
        if paradigm == MLParadigm.UNSUPERVISED_LEARNING.value:
            if re.search(r"\b(cluster(ing)?|segment(ation|ing)?|natural groups?|grouping)\b", low_text):
                m = re.search(r"\b(cluster(ing)?|segment(ation|ing)?|natural groups?|grouping)\b", low_text)
                spans.append(EvidenceSpan(
                    field="task_type",
                    span_text=text[m.start():m.end()],
                    start_char=m.start(),
                    end_char=m.end(),
                    reasoning="Unsupervised clustering or segmentation"
                ))
                return TaskType.CLUSTERING.value, 0.92, EvidenceLevel.STRONGLY_INFERRED.value, spans
            if re.search(r"\b(anomaly|outlier|unusual)\b", low_text):
                m = re.search(r"\b(anomaly|outlier|unusual)\b", low_text)
                spans.append(EvidenceSpan(
                    field="task_type",
                    span_text=text[m.start():m.end()],
                    start_char=m.start(),
                    end_char=m.end(),
                    reasoning="Unsupervised anomaly detection"
                ))
                return TaskType.ANOMALY_DETECTION.value, 0.90, EvidenceLevel.STRONGLY_INFERRED.value, spans
            if re.search(r"\b(dimension(ality)? reduction|pca|t-sne)\b", low_text):
                return TaskType.DIMENSIONALITY_REDUCTION.value, 0.90, EvidenceLevel.STRONGLY_INFERRED.value, spans
            if re.search(r"\bassociation (rules?|analysis)\b", low_text):
                return TaskType.ASSOCIATION_ANALYSIS.value, 0.88, EvidenceLevel.STRONGLY_INFERRED.value, spans
            return TaskType.CLUSTERING.value, 0.70, EvidenceLevel.WEAKLY_INFERRED.value, spans

        # 5. Supervised Subtasks
        # Check Multilabel first
        multilabel_patterns = [
            r"\bmultiple (tags?|labels?|categories|diseases|defects)\b",
            r"\bmultilabel\b",
            r"\btag\s+with\s+(multiple|several)\b",
            r"\bassign\s+several\s+labels\b"
        ]
        for mp in multilabel_patterns:
            m = re.search(mp, low_text)
            if m:
                spans.append(EvidenceSpan(
                    field="task_type",
                    span_text=text[m.start():m.end()],
                    start_char=m.start(),
                    end_char=m.end(),
                    reasoning="Multiple simultaneous target labels"
                ))
                return TaskType.MULTILABEL_CLASSIFICATION.value, 0.90, EvidenceLevel.STRONGLY_INFERRED.value, spans

        # Check Time-Series Forecasting
        forecast_patterns = [
            r"\bforecast(ing)?\b",
            r"\btomorrow('s)?\b",
            r"\bnext\s+\d+\s+(days?|hours?|months?|weeks?)\b",
            r"\bfuture\s+(traffic|demand|consumption|price|sales|values?)\b",
            r"\bover\s+time\b.*?\b(predict|forecast)\b",
            r"\bpredict\b.*?\bover\s+time\b"
        ]
        for fp in forecast_patterns:
            m = re.search(fp, low_text)
            if m:
                spans.append(EvidenceSpan(
                    field="task_type",
                    span_text=text[m.start():m.end()],
                    start_char=m.start(),
                    end_char=m.end(),
                    reasoning="Temporal forward projection / forecasting"
                ))
                return TaskType.TIME_SERIES_FORECASTING.value, 0.91, EvidenceLevel.STRONGLY_INFERRED.value, spans

        # Check Survival Analysis
        survival_patterns = [
            r"\btime\s+to\s+event\b",
            r"\bsurvival\s+(analysis|time|duration)\b",
            r"\bhow\s+long\s+until\b",
            r"\btime\s+until\s+(failure|churn|death|event)\b"
        ]
        for sp in survival_patterns:
            m = re.search(sp, low_text)
            if m:
                spans.append(EvidenceSpan(
                    field="task_type",
                    span_text=text[m.start():m.end()],
                    start_char=m.start(),
                    end_char=m.end(),
                    reasoning="Time-to-event survival analysis"
                ))
                return TaskType.SURVIVAL_ANALYSIS.value, 0.90, EvidenceLevel.STRONGLY_INFERRED.value, spans

        # Check Ranking
        if re.search(r"\b(rank(ing)?|order of relevance|relevance score)\b", low_text):
            m = re.search(r"\b(rank(ing)?|order of relevance|relevance score)\b", low_text)
            spans.append(EvidenceSpan(
                field="task_type",
                span_text=text[m.start():m.end()],
                start_char=m.start(),
                end_char=m.end(),
                reasoning="Information retrieval or entity ranking"
            ))
            return TaskType.RANKING.value, 0.88, EvidenceLevel.STRONGLY_INFERRED.value, spans

        # Check Binary Classification
        binary_patterns = [
            (r"\bwhether\s+(a\s+)?(customer|user|patient|subscriber|client)?\s*(will\s+)?(leave|churn|cancel|stay|buy|default|survive|click)\b", "Dichotomous outcome condition"),
            (r"\b(fraud|fraudulent)\s+(or\s+legitimate|vs\s+legitimate|detection)?\b", "Binary fraud detection"),
            (r"\b(customer\s+)?churn(\s+prediction)?\b", "Binary customer churn"),
            (r"\bpredict\s+.*?\b(churn|fraud|default|spam|attrition)\b", "Standard binary target prediction"),
            (r"\b(yes\s+or\s+no|true\s+or\s+false|binary)\b", "Explicit binary decision"),
            (r"\bwill\s+(they\s+|it\s+|customer\s+)?(leave|fail|churn|default|convert|die)\b", "Dichotomous forward outcome"),
            (r"\bpredict\s+(a\s+|an\s+|the\s+)?(customer\s+|user\s+)?(churn|spam|default|attrition)\b", "Standard binary label")
        ]
        for bp, reason in binary_patterns:
            m = re.search(bp, low_text)
            if m:
                spans.append(EvidenceSpan(
                    field="task_type",
                    span_text=text[m.start():m.end()],
                    start_char=m.start(),
                    end_char=m.end(),
                    reasoning=reason
                ))
                return TaskType.BINARY_CLASSIFICATION.value, 0.93, EvidenceLevel.STRONGLY_INFERRED.value, spans

        # Check Multiclass Classification
        multiclass_patterns = [
            (r"\b(low,\s*medium\s*(,|or)\s*high|low\s+or\s+medium\s+or\s+high)\b", "Multi-level ordinal/categorical outcome"),
            (r"\bclassif(y|ication)\b.*?\binto\s+\d+\s+categories\b", "Discrete category classification"),
            (r"\b(sentiment|rating)\s+analysis\b", "Multi-category sentiment classification"),
            (r"\bwhich\s+category\b", "Single-choice category assignment"),
            (r"\btype\s+of\s+(defect|disease|failure|fault)\b", "Discrete fault/disease type classification")
        ]
        for mcp, reason in multiclass_patterns:
            m = re.search(mcp, low_text)
            if m:
                spans.append(EvidenceSpan(
                    field="task_type",
                    span_text=text[m.start():m.end()],
                    start_char=m.start(),
                    end_char=m.end(),
                    reasoning=reason
                ))
                return TaskType.MULTICLASS_CLASSIFICATION.value, 0.89, EvidenceLevel.STRONGLY_INFERRED.value, spans

        # Check Regression
        regression_patterns = [
            (r"\b(house\s+price(s)?|property\s+price(s)?|home\s+values?)\b", "Continuous real estate price"),
            (r"\b(price|cost|salary|revenue|sales\s+amount|energy\s+consumption|temperature|distance|speed|waiting\s+time|score)\b", "Continuous numeric target"),
            (r"\bcontinuous\s+(value|target|variable)\b", "Explicit continuous target"),
            (r"\bpredict\s+(the\s+)?(price|cost|amount|number|count|quantity)\b", "Continuous prediction objective")
        ]
        for rp, reason in regression_patterns:
            m = re.search(rp, low_text)
            if m:
                spans.append(EvidenceSpan(
                    field="task_type",
                    span_text=text[m.start():m.end()],
                    start_char=m.start(),
                    end_char=m.end(),
                    reasoning=reason
                ))
                return TaskType.REGRESSION.value, 0.91, EvidenceLevel.STRONGLY_INFERRED.value, spans

        # Fallback for generic supervised
        if paradigm == MLParadigm.SUPERVISED_LEARNING.value:
            if re.search(r"\bclassif(y|ication)\b", low_text):
                return TaskType.BINARY_CLASSIFICATION.value, 0.70, EvidenceLevel.WEAKLY_INFERRED.value, spans
            return TaskType.REGRESSION.value, 0.65, EvidenceLevel.WEAKLY_INFERRED.value, spans

        return TaskType.UNKNOWN.value, 0.20, EvidenceLevel.UNKNOWN.value, []
