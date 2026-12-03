"""
Phase 19: Ambiguity and Clarification Engine.
Detects ambiguities, identifies missing critical fields (unknowns), formulates
high-information-gain clarification questions, evaluates overall interpretation status,
and provides security input sanitization.
"""

import re
from typing import List, Tuple, Dict, Any
from src.ml.problem_intelligence.problem_schema import (
    ClarificationQuestion, InterpretationStatus, MLParadigm, TaskType,
    TargetStatus, TemporalRequirement, SpatialRequirement
)


class AmbiguityClarificationEngine:
    """Detects ambiguities, identifies unknowns, and creates prioritized clarification questions."""

    @classmethod
    def sanitize_input(cls, text: str) -> str:
        """Sanitizes untrusted natural-language input against injection attacks."""
        if not text:
            return ""
        # Remove potential script tags or direct code injection patterns
        sanitized = re.sub(r"<script.*?>.*?</script>", "", text, flags=re.IGNORECASE | re.DOTALL)
        # Clean null bytes and control chars
        sanitized = "".join(ch for ch in sanitized if ord(ch) >= 32 or ch in "\n\r\t")
        return sanitized.strip()

    @classmethod
    def normalize_terminology(cls, text: str) -> str:
        """Normalizes standard domain abbreviations while preserving intent."""
        # Replace common abbreviations with canonical forms for analysis
        norm = text
        norm = re.sub(r"\bml\b", "machine learning", norm, flags=re.IGNORECASE)
        norm = re.sub(r"\bai\b", "artificial intelligence", norm, flags=re.IGNORECASE)
        norm = re.sub(r"\brl\b", "reinforcement learning", norm, flags=re.IGNORECASE)
        return norm

    @classmethod
    def evaluate(
        cls,
        text: str,
        paradigm: str,
        task_type: str,
        target_concept: str,
        target_status: str,
        temporal_req: TemporalRequirement,
        spatial_req: SpatialRequirement,
        label_availability: str,
        inputs_count: int,
        has_success_criteria: bool = False
    ) -> Tuple[List[str], List[str], List[ClarificationQuestion], str]:
        """
        Returns:
            (ambiguities, unknowns, clarification_questions, interpretation_status)
        """
        low_text = text.lower()
        ambiguities = []
        unknowns = []
        questions = []

        # Check for explicit ambiguities first (e.g. 'customer behavior')
        if re.search(r"\bcustomer behavior\b", low_text) and not target_concept:
            ambiguities.append(
                "Target 'customer behavior' is ambiguous: it could represent churn, repeat purchase, lifetime value, or engagement."
            )
            questions.append(
                ClarificationQuestion(
                    question_id="Q-AMB-01",
                    question="Which specific customer behavior do you want to model?",
                    field_affected="target_concept",
                    priority="HIGH",
                    options=["Customer churn / cancellation", "Repeat purchase", "Customer lifetime value (CLV)", "Engagement / activity"]
                )
            )
            return (
                ambiguities,
                ["Target behavior unspecified", "Historical window unspecified"],
                questions,
                InterpretationStatus.AMBIGUOUS.value
            )

        # 1. Check for Insufficient Information
        cleaned_words = [w for w in low_text.split() if len(w) > 2]
        if len(cleaned_words) < 3:
            return (
                ["Prompt is too brief to formulate a concrete machine learning problem."],
                ["Objective unspecified", "Target unspecified", "Inputs unspecified"],
                [
                    ClarificationQuestion(
                        question_id="Q-001",
                        question="What specific real-world problem or business decision are you trying to solve?",
                        field_affected="objective",
                        priority="HIGH",
                        options=["Customer churn", "Sales forecasting", "Fraud detection", "Anomaly detection", "Clustering"]
                    ),
                    ClarificationQuestion(
                        question_id="Q-002",
                        question="What outcome or prediction do you want the model to generate?",
                        field_affected="target_concept",
                        priority="HIGH"
                    )
                ],
                InterpretationStatus.INSUFFICIENT_INFORMATION.value
            )

        if paradigm == MLParadigm.UNKNOWN.value and task_type == TaskType.UNKNOWN.value:
            if re.search(r"\b(build an ai|build a model|machine learning system|ai system for my)\b", low_text):
                return (
                    ["General intent stated without specifying a learning task or target."],
                    ["ML Paradigm unknown", "Task type unknown", "Target unknown"],
                    [
                        ClarificationQuestion(
                            question_id="Q-001",
                            question="What specific outcome or decision should the AI system predict or optimize?",
                            field_affected="objective",
                            priority="HIGH",
                            options=["Predict a category/class", "Forecast numerical values over time", "Find natural clusters/groups", "Control an automated process"]
                        )
                    ],
                    InterpretationStatus.INSUFFICIENT_INFORMATION.value
                )

        # 2. Check for Ambiguities
        if re.search(r"\bcustomer behavior\b", low_text) and not target_concept:
            ambiguities.append(
                "Target 'customer behavior' is ambiguous: it could represent churn, repeat purchase, lifetime value, or engagement."
            )
            questions.append(
                ClarificationQuestion(
                    question_id="Q-AMB-01",
                    question="Which specific customer behavior do you want to model?",
                    field_affected="target_concept",
                    priority="HIGH",
                    options=["Customer churn / cancellation", "Repeat purchase", "Customer lifetime value (CLV)", "Engagement / activity"]
                )
            )

        if re.search(r"\b(optimize performance|system performance)\b", low_text) and paradigm != MLParadigm.REINFORCEMENT_LEARNING.value:
            ambiguities.append(
                "'System performance' is ambiguous without an explicit target metric or optimization action."
            )

        # 3. Check for Unknowns
        # Supervised target check
        if paradigm == MLParadigm.SUPERVISED_LEARNING.value:
            if target_status == TargetStatus.TARGET_UNKNOWN.value or not target_concept:
                unknowns.append("Specific target variable / outcome is not clearly defined.")
                questions.append(
                    ClarificationQuestion(
                        question_id="Q-TGT-01",
                        question="What specific target outcome should the model predict for each observation?",
                        field_affected="target_concept",
                        priority="HIGH"
                    )
                )

        # Temporal check
        if temporal_req.has_temporal_component:
            if temporal_req.temporal_type == "FORECASTING" and not temporal_req.forecast_horizon:
                unknowns.append("Forecast horizon is not specified (e.g. 1 hour, 24 hours, 30 days).")
                questions.append(
                    ClarificationQuestion(
                        question_id="Q-HOR-01",
                        question="How far ahead in time should the model forecast?",
                        field_affected="forecast_horizon",
                        priority="MEDIUM",
                        options=["Next 24 hours", "Next 7 days", "Next 30 days", "Next quarter"]
                    )
                )
            if not temporal_req.historical_window:
                unknowns.append("Historical lookback window is not specified.")

        # Spatial check
        if spatial_req.requires_spatial_data and spatial_req.spatial_level == "UNKNOWN":
            unknowns.append("Geographic resolution / spatial granularity is not specified.")
            questions.append(
                ClarificationQuestion(
                    question_id="Q-SPA-01",
                    question="At what geographic level should predictions be generated?",
                    field_affected="spatial_level",
                    priority="LOW",
                    options=["GPS / Precise Location", "City Level", "District / County Level", "State / Regional Level"]
                )
            )

        # Label Availability check
        if paradigm == MLParadigm.SUPERVISED_LEARNING.value and label_availability == "UNKNOWN":
            unknowns.append("Dataset ground truth label availability is unknown.")
            questions.append(
                ClarificationQuestion(
                    question_id="Q-LBL-01",
                    question="Do you already have labeled historical outcomes for training?",
                    field_affected="label_availability",
                    priority="MEDIUM",
                    options=["Yes, historical data is fully labeled", "Partially labeled", "Unlabeled raw data only"]
                )
            )

        # Geographic scope check
        if not spatial_req.requires_spatial_data:
            unknowns.append("Geographic scope / spatial granularity not specified.")

        # Success criteria check
        if not has_success_criteria:
            unknowns.append("Success metric / evaluation preference not specified.")

        # Input features check
        if inputs_count == 0:
            unknowns.append("Candidate input variables / features are not mentioned.")
            questions.append(
                ClarificationQuestion(
                    question_id="Q-INP-01",
                    question="What input attributes, features, or historical data will be available at prediction time?",
                    field_affected="input_concepts",
                    priority="MEDIUM"
                )
            )

        # 4. Determine Overall Interpretation Status
        if ambiguities:
            status = InterpretationStatus.AMBIGUOUS.value
        elif paradigm == MLParadigm.UNKNOWN.value or task_type == TaskType.UNKNOWN.value or (paradigm == MLParadigm.SUPERVISED_LEARNING.value and target_status == TargetStatus.TARGET_UNKNOWN.value):
            status = InterpretationStatus.PARTIALLY_SPECIFIED.value
        else:
            status = InterpretationStatus.COMPLETE.value

        return ambiguities, unknowns, questions, status
