"""
Phase 19: Problem Formulator & Orchestrator.
Assembles sub-analyzers into the canonical ProblemSpecification contract,
calculates composite field confidence, traces evidence spans, and manages
the non-destructive iterative refinement workflow.
"""

import re
from datetime import datetime, timezone
from typing import Optional, Dict, List, Any

from src.ml.problem_intelligence.problem_schema import (
    ProblemSpecification, FieldConfidence, EvidenceSpan, EvidenceLevel,
    RefinementStep, InterpretationStatus, MLParadigm, TaskType,
    TargetStatus, TargetType
)
from src.ml.problem_intelligence.domain_analyzer import DomainAnalyzer
from src.ml.problem_intelligence.paradigm_detector import ParadigmDetector
from src.ml.problem_intelligence.task_type_detector import TaskTypeDetector
from src.ml.problem_intelligence.concept_extractor import ConceptExtractor
from src.ml.problem_intelligence.temporal_spatial_analyzer import TemporalSpatialAnalyzer
from src.ml.problem_intelligence.constraint_risk_analyzer import ConstraintRiskAnalyzer
from src.ml.problem_intelligence.ambiguity_clarification_engine import AmbiguityClarificationEngine


class ProblemFormulator:
    """Orchestrates structured problem formulation and iterative refinement."""

    @classmethod
    def formulate(cls, prompt: str, problem_id: str = "PI-0001") -> ProblemSpecification:
        """Parses a natural-language prompt into a structured, validated ProblemSpecification."""
        sanitized_prompt = AmbiguityClarificationEngine.sanitize_input(prompt)
        norm_prompt = AmbiguityClarificationEngine.normalize_terminology(sanitized_prompt)

        created_at = datetime.now(timezone.utc).isoformat()
        evidence_spans: List[EvidenceSpan] = []
        field_confidence: Dict[str, FieldConfidence] = {}

        # 1. Domain Analysis
        domain, subdomain, domain_conf, domain_spans = DomainAnalyzer.analyze(norm_prompt)
        evidence_spans.extend(domain_spans)
        field_confidence["domain"] = FieldConfidence(
            field_name="domain",
            value=domain,
            confidence=domain_conf,
            evidence_level=EvidenceLevel.STRONGLY_INFERRED.value if domain_conf >= 0.70 else EvidenceLevel.WEAKLY_INFERRED.value,
            reasoning=f"Identified domain '{domain}' with subdomain '{subdomain}'"
        )

        # 2. ML Paradigm Detection
        paradigm, paradigm_conf, paradigm_level, paradigm_spans = ParadigmDetector.detect(norm_prompt)
        evidence_spans.extend(paradigm_spans)
        field_confidence["ml_paradigm"] = FieldConfidence(
            field_name="ml_paradigm",
            value=paradigm,
            confidence=paradigm_conf,
            evidence_level=paradigm_level,
            reasoning=f"Detected learning paradigm: {paradigm}"
        )

        # 3. Task Type Detection
        task_type, task_conf, task_level, task_spans = TaskTypeDetector.detect(norm_prompt, paradigm)
        evidence_spans.extend(task_spans)
        field_confidence["task_type"] = FieldConfidence(
            field_name="task_type",
            value=task_type,
            confidence=task_conf,
            evidence_level=task_level,
            reasoning=f"Detected specific task type: {task_type}"
        )

        # 4. Target Extraction
        target_concept, target_status, target_type, output_desc, target_spans = ConceptExtractor.extract_target(
            sanitized_prompt, paradigm, task_type
        )
        evidence_spans.extend(target_spans)
        tgt_conf = 0.92 if target_status == TargetStatus.TARGET_EXPLICIT.value else (
            0.80 if target_status == TargetStatus.TARGET_INFERRED.value else (
                0.95 if target_status == TargetStatus.TARGET_NOT_APPLICABLE.value else 0.30
            )
        )
        field_confidence["target_concept"] = FieldConfidence(
            field_name="target_concept",
            value=target_concept or "None",
            confidence=tgt_conf,
            evidence_level=EvidenceLevel.EXPLICIT.value if target_status == TargetStatus.TARGET_EXPLICIT.value else EvidenceLevel.STRONGLY_INFERRED.value,
            reasoning=f"Target status: {target_status}, type: {target_type}"
        )

        # 5. Input Concept Extraction
        input_concepts = ConceptExtractor.extract_inputs(sanitized_prompt)

        # 6. Entity Extraction
        primary_entity, entity_conf, entity_concepts = ConceptExtractor.extract_entity(sanitized_prompt)
        field_confidence["entity"] = FieldConfidence(
            field_name="entity",
            value=primary_entity,
            confidence=entity_conf,
            evidence_level=EvidenceLevel.STRONGLY_INFERRED.value if entity_conf > 0.6 else EvidenceLevel.UNKNOWN.value,
            reasoning=f"Primary modeling entity: {primary_entity}"
        )

        # 7. Temporal & Spatial Analysis
        temporal_req = TemporalSpatialAnalyzer.analyze_temporal(norm_prompt)
        spatial_req = TemporalSpatialAnalyzer.analyze_spatial(sanitized_prompt)

        # 8. Modality Extraction
        modality, modality_conf = ConceptExtractor.extract_modality(sanitized_prompt, task_type=task_type)
        field_confidence["data_modality"] = FieldConfidence(
            field_name="data_modality",
            value=modality,
            confidence=modality_conf,
            evidence_level=EvidenceLevel.STRONGLY_INFERRED.value,
            reasoning=f"Inferred data modality: {modality}"
        )

        # 9. Constraints, Risk, Deployment, and Label Requirements
        constraints = ConstraintRiskAnalyzer.extract_constraints(sanitized_prompt)
        success_criteria = ConstraintRiskAnalyzer.extract_success_criteria(sanitized_prompt)
        deployment_ctx = ConstraintRiskAnalyzer.extract_deployment_context(sanitized_prompt)
        risk_sens, risk_ctx = ConstraintRiskAnalyzer.extract_risk_context(domain, sanitized_prompt)
        label_req, label_avail = ConstraintRiskAnalyzer.extract_label_status(paradigm, sanitized_prompt)

        # 10. Ambiguity, Unknowns, and Clarification Questions
        ambiguities, unknowns, clarification_questions, interp_status = AmbiguityClarificationEngine.evaluate(
            text=sanitized_prompt,
            paradigm=paradigm,
            task_type=task_type,
            target_concept=target_concept,
            target_status=target_status,
            temporal_req=temporal_req,
            spatial_req=spatial_req,
            label_availability=label_avail,
            inputs_count=len(input_concepts),
            has_success_criteria=len(success_criteria) > 0
        )

        # 11. Objective and Problem Statement Synthesis
        objective = cls._synthesize_objective(
            paradigm=paradigm,
            task_type=task_type,
            target_concept=target_concept,
            entity=primary_entity,
            domain=domain,
            subdomain=subdomain,
            prompt=sanitized_prompt
        )
        problem_stmt = cls._synthesize_problem_statement(
            objective=objective,
            entity=primary_entity,
            target_concept=target_concept,
            input_concepts=input_concepts,
            temporal_req=temporal_req,
            spatial_req=spatial_req
        )

        # 12. Calculate Overall Confidence
        conf_scores = [fc.confidence for fc in field_confidence.values()]
        overall_conf = round(sum(conf_scores) / len(conf_scores), 2) if conf_scores else 0.50

        return ProblemSpecification(
            schema_version="1.0",
            problem_id=problem_id,
            created_at=created_at,
            original_user_prompt=sanitized_prompt,
            domain=domain,
            subdomain=subdomain,
            objective=objective,
            problem_statement=problem_stmt,
            ml_paradigm=paradigm,
            task_type=task_type,
            target_concept=target_concept,
            target_status=target_status,
            target_type=target_type,
            output_description=output_desc,
            input_concepts=input_concepts,
            entity_concepts=entity_concepts,
            temporal_requirements=temporal_req,
            spatial_requirements=spatial_req,
            data_modality=modality,
            label_requirements=label_req,
            label_availability=label_avail,
            expected_prediction_horizon=temporal_req.forecast_horizon,
            granularity=spatial_req.spatial_level if spatial_req.requires_spatial_data else None,
            constraints=constraints,
            success_criteria=success_criteria,
            evaluation_preferences=[sc.metric for sc in success_criteria],
            deployment_context=deployment_ctx,
            risk_sensitivity=risk_sens,
            risk_context=risk_ctx,
            known_assumptions=[],
            unknowns=unknowns,
            ambiguities=ambiguities,
            clarification_questions=clarification_questions,
            field_confidence=field_confidence,
            evidence_spans=evidence_spans,
            overall_confidence=overall_conf,
            interpretation_status=interp_status,
            refinement_history=[]
        )

    @classmethod
    def refine(
        cls,
        spec: ProblemSpecification,
        refinement_text: str,
        answers: Optional[Dict[str, str]] = None
    ) -> ProblemSpecification:
        """
        Updates an existing ProblemSpecification in-place based on user clarifications
        or follow-up answers, recording the step in refinement_history.
        """
        prev_status = spec.interpretation_status
        timestamp = datetime.now(timezone.utc).isoformat()
        updated_fields = []

        combined_text = f"{spec.original_user_prompt}. {refinement_text}"
        if answers:
            for k, v in answers.items():
                combined_text += f". {k}: {v}"

        # Re-formulate on combined context
        updated_spec = cls.formulate(prompt=combined_text, problem_id=spec.problem_id)

        # Track which core fields evolved
        if updated_spec.target_concept != spec.target_concept:
            updated_fields.append("target_concept")
        if updated_spec.task_type != spec.task_type:
            updated_fields.append("task_type")
        if updated_spec.ml_paradigm != spec.ml_paradigm:
            updated_fields.append("ml_paradigm")
        if len(updated_spec.input_concepts) != len(spec.input_concepts):
            updated_fields.append("input_concepts")
        if updated_spec.expected_prediction_horizon != spec.expected_prediction_horizon:
            updated_fields.append("expected_prediction_horizon")
        if updated_spec.temporal_requirements.historical_window != spec.temporal_requirements.historical_window:
            updated_fields.append("historical_window")
        if len(updated_spec.success_criteria) != len(spec.success_criteria):
            updated_fields.append("success_criteria")
        if len(updated_spec.constraints) != len(spec.constraints):
            updated_fields.append("constraints")
        if updated_spec.label_availability != spec.label_availability:
            updated_fields.append("label_availability")
        if updated_spec.interpretation_status != spec.interpretation_status:
            updated_fields.append("interpretation_status")

        if not updated_fields:
            updated_fields.append("clarification_details")

        # Preserve creation timestamp and append refinement step
        updated_spec.created_at = spec.created_at
        step = RefinementStep(
            timestamp=timestamp,
            user_input=refinement_text,
            updated_fields=updated_fields,
            previous_status=prev_status,
            new_status=updated_spec.interpretation_status
        )
        updated_spec.refinement_history = list(spec.refinement_history) + [step]

        return updated_spec

    @classmethod
    def _synthesize_objective(
        cls,
        paradigm: str,
        task_type: str,
        target_concept: Optional[str],
        entity: Optional[str],
        domain: str,
        subdomain: Optional[str],
        prompt: str
    ) -> str:
        """Synthesizes a clean, non-hallucinatory objective statement."""
        if subdomain and subdomain != "General":
            return f"{subdomain} prediction / optimization"

        if target_concept:
            return f"{target_concept} prediction"

        if task_type == TaskType.CLUSTERING.value:
            ent = entity if entity != "UNKNOWN" else "entities"
            return f"Unsupervised {ent.lower()} clustering and segmentation"

        if task_type == TaskType.ANOMALY_DETECTION.value:
            return f"Anomaly and outlier detection in {domain.lower()} events"

        if paradigm == MLParadigm.REINFORCEMENT_LEARNING.value:
            return "Reinforcement learning policy optimization and control"

        # Fallback to truncated prompt
        words = prompt.split()[:6]
        return " ".join(words).title()

    @classmethod
    def _synthesize_problem_statement(
        cls,
        objective: str,
        entity: Optional[str],
        target_concept: Optional[str],
        input_concepts: List[Any],
        temporal_req: Any,
        spatial_req: Any
    ) -> str:
        """Produces a concise, structured problem statement faithful to user inputs."""
        ent_str = f"for each {entity.lower()}" if entity and entity != "UNKNOWN" else "across observations"

        target_str = f"predict {target_concept.lower()}" if target_concept else f"execute {objective.lower()}"

        inputs_str = ""
        if input_concepts:
            names = [c.name for c in input_concepts[:3]]
            inputs_str = f" based on {', '.join(names)}"

        temporal_str = ""
        if temporal_req.forecast_horizon:
            temporal_str = f" over a horizon of {temporal_req.forecast_horizon}"
        elif temporal_req.historical_window:
            temporal_str = f" using {temporal_req.historical_window}"

        spatial_str = ""
        if spatial_req.spatial_entity:
            spatial_str = f" within {spatial_req.spatial_entity}"

        stmt = f"{target_str.capitalize()} {ent_str}{inputs_str}{temporal_str}{spatial_str}."
        # Clean double spaces
        return re.sub(r"\s+", " ", stmt).strip()
