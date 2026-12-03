"""
Phase 23: Target & Paradigm Matcher.
Evaluates problem target, label availability, and ML paradigm compatibility against verified dataset evidence.
CRITICAL RULES:
- Missing target in UNSUPERVISED is NOT a failure (status = NOT_APPLICABLE).
- Column named "target" is NOT a verified target without explicit evidence.
- Reinforcement Learning requires explicit state/action/reward structure evidence.
"""

from typing import List, Dict, Any, Tuple, Optional
from src.ml.data_requirements.requirement_schema import (
    DatasetRequirementSpecification, TargetRequirement, LabelRequirementSpec, RLRequirement
)
from src.ml.dataset_verification.verification_schema import DatasetVerificationRecord
from src.ml.dataset_matching.matching_schema import (
    RequirementEvaluation, EvaluationStatus, RequirementCategory, TargetMatchType
)


class TargetMatcher:
    """Evaluates task type, ML paradigm, target variable, and label requirements."""

    @classmethod
    def match_target_and_paradigm(
        cls,
        drs: DatasetRequirementSpecification,
        verification: DatasetVerificationRecord,
        match_id: str
    ) -> List[RequirementEvaluation]:
        """
        Evaluates task, paradigm, target, and label requirements based strictly on verified evidence.
        """
        evaluations: List[RequirementEvaluation] = []
        eval_idx = 1

        # 1. Paradigm Matching
        req_paradigm = (drs.ml_paradigm or "SUPERVISED_LEARNING").upper()
        target_ev = verification.target_evidence
        modality_ev = verification.modality_evidence
        target_ev_ids = target_ev.evidence_ids if target_ev else []

        if req_paradigm in ("UNSUPERVISED_LEARNING", "UNSUPERVISED", "CLUSTERING", "DIMENSIONALITY_REDUCTION"):
            # Unsupervised: Target is not required
            eval_paradigm = RequirementEvaluation(
                evaluation_id=f"EVAL-PRD-{eval_idx:03d}",
                requirement_key="ml_paradigm",
                requirement_category=RequirementCategory.PARADIGM.value,
                requirement_value=req_paradigm,
                dataset_value="UNSUPERVISED_COMPATIBLE",
                evaluation_status=EvaluationStatus.SATISFIED.value,
                is_blocking=True,
                requiredness="REQUIRED",
                confidence=1.0,
                rationale="Unsupervised paradigm does not require supervision targets.",
                evidence_ids=list(target_ev_ids)
            )
            evaluations.append(eval_paradigm)
            eval_idx += 1

            # Target is explicitly not applicable for unsupervised
            eval_tgt = RequirementEvaluation(
                evaluation_id=f"EVAL-TGT-{eval_idx:03d}",
                requirement_key="target.variable",
                requirement_category=RequirementCategory.TARGET.value,
                requirement_value="NONE_REQUIRED",
                dataset_value=target_ev.target_name if target_ev else "NONE",
                evaluation_status=EvaluationStatus.NOT_APPLICABLE.value,
                is_blocking=False,
                requiredness="NOT_REQUIRED",
                confidence=1.0,
                rationale="Target variable is not required for unsupervised learning tasks.",
                evidence_ids=list(target_ev_ids)
            )
            evaluations.append(eval_tgt)
            eval_idx += 1

        elif req_paradigm in ("REINFORCEMENT_LEARNING", "REINFORCEMENT", "RL_CONTROL", "RL_POLICY"):
            # Reinforcement Learning requires explicit state/action/reward structure
            rl_req = drs.rl_requirements
            has_rl_evidence = False
            # Check if columns or documentation confirm state, action, reward
            col_names = []
            if verification.schema_evidence and verification.schema_evidence.columns:
                col_names = [c.name.lower() for c in verification.schema_evidence.columns]

            has_action = any("action" in c for c in col_names)
            has_reward = any("reward" in c for c in col_names)
            has_state = any("state" in c or "obs" in c for c in col_names)

            if has_action and has_reward:
                has_rl_evidence = True
                eval_status = EvaluationStatus.SATISFIED.value
                rat = "Verified schema contains explicit action and reward columns for RL."
            elif not col_names:
                eval_status = EvaluationStatus.UNKNOWN.value
                rat = "Schema uninspected; RL trajectory structures (state/action/reward) cannot be confirmed."
            else:
                eval_status = EvaluationStatus.NOT_SATISFIED.value
                rat = "Dataset does not contain verified state/action/reward structure required for Reinforcement Learning."

            eval_rl = RequirementEvaluation(
                evaluation_id=f"EVAL-RL-{eval_idx:03d}",
                requirement_key="rl_structure",
                requirement_category=RequirementCategory.PARADIGM.value,
                requirement_value="STATE_ACTION_REWARD_TRANSITIONS",
                dataset_value="RL_TRAJECTORY_OBSERVED" if has_rl_evidence else "ORDINARY_RECORDS",
                evaluation_status=eval_status,
                is_blocking=True,
                requiredness="REQUIRED",
                confidence=1.0,
                rationale=rat,
                evidence_ids=list(target_ev_ids)
            )
            evaluations.append(eval_rl)
            eval_idx += 1

        else:
            # Supervised or Semi-Supervised Learning
            target_req = drs.target_requirements
            req_target_name = (target_req.target_name or "").lower().strip() if target_req else ""
            target_status = target_ev.status if target_ev else "UNVERIFIED"
            obs_target = (target_ev.target_name or "").lower().strip() if target_ev else ""
            target_role_confirmed = target_ev.target_role_confirmed if target_ev else False

            if not req_target_name:
                # Target concept is generic/unspecified in DRS
                if target_role_confirmed and obs_target:
                    eval_status = EvaluationStatus.SATISFIED.value
                    rat = f"Verified target variable '{obs_target}' available from provider documentation."
                elif target_status in ("UNVERIFIED", "UNKNOWN"):
                    eval_status = EvaluationStatus.UNKNOWN.value
                    rat = "Target role for dataset columns is unverified."
                else:
                    eval_status = EvaluationStatus.UNKNOWN.value
                    rat = "Target variable requirement cannot be verified."
            else:
                # Specific target required
                if target_role_confirmed and obs_target and (req_target_name == obs_target or req_target_name in obs_target or obs_target in req_target_name):
                    eval_status = EvaluationStatus.SATISFIED.value
                    rat = f"Exact target match '{obs_target}' confirmed by dataset verification evidence."
                elif target_status in ("UNVERIFIED", "UNKNOWN", "NOT_VERIFIED") or target_ev is None:
                    eval_status = EvaluationStatus.UNKNOWN.value
                    rat = f"Required target '{req_target_name}' is unverified in candidate dataset."
                elif target_role_confirmed and obs_target:
                    eval_status = EvaluationStatus.NOT_SATISFIED.value
                    rat = f"Verified target '{obs_target}' differs from requested target '{req_target_name}'."
                else:
                    eval_status = EvaluationStatus.NOT_SATISFIED.value
                    rat = f"Target '{req_target_name}' has no verified evidence establishing its target role."

            eval_tgt = RequirementEvaluation(
                evaluation_id=f"EVAL-TGT-{eval_idx:03d}",
                requirement_key="target.variable",
                requirement_category=RequirementCategory.TARGET.value,
                requirement_value=req_target_name or "ANY_VALID_TARGET",
                dataset_value=obs_target if target_role_confirmed else "UNVERIFIED_ROLE",
                evaluation_status=eval_status,
                is_blocking=True,
                requiredness="REQUIRED",
                confidence=1.0,
                rationale=rat,
                evidence_ids=list(target_ev_ids),
                unknown_reason="Target role not explicitly confirmed by metadata or docs" if eval_status == EvaluationStatus.UNKNOWN.value else None
            )
            evaluations.append(eval_tgt)
            eval_idx += 1

            eval_prd = RequirementEvaluation(
                evaluation_id=f"EVAL-PRD-{eval_idx:03d}",
                requirement_key="ml_paradigm",
                requirement_category=RequirementCategory.PARADIGM.value,
                requirement_value=req_paradigm,
                dataset_value="SUPERVISED_COMPATIBLE" if (target_ev and target_ev.target_role_confirmed) else "UNVERIFIED_PARADIGM",
                evaluation_status=EvaluationStatus.SATISFIED.value if (target_ev and target_ev.target_role_confirmed) else EvaluationStatus.UNKNOWN.value,
                is_blocking=True,
                requiredness="REQUIRED",
                confidence=1.0,
                rationale="Supervised paradigm requirement satisfied by verified target evidence." if (target_ev and target_ev.target_role_confirmed) else "Target role unverified for supervised paradigm.",
                evidence_ids=list(target_ev_ids)
            )
            evaluations.append(eval_prd)
            eval_idx += 1

        # 2. Task Type Matching
        req_task = (drs.task_type or "UNKNOWN").upper()
        target_status = target_ev.status if target_ev else "UNVERIFIED"
        obs_target_type = (target_ev.target_type or "").upper() if target_ev else ""

        if target_ev and target_ev.target_role_confirmed:
            is_mismatch = False
            if "REGRESSION" in req_task and obs_target_type in ("BINARY", "CATEGORICAL", "MULTICLASS"):
                is_mismatch = True
                task_status = EvaluationStatus.NOT_SATISFIED.value
                task_dataset_val = obs_target_type
                task_rat = f"Task type mismatch: Problem requires '{req_task}', but dataset target is discrete/categorical '{obs_target_type}'."
            elif ("CLASSIFICATION" in req_task or "BINARY" in req_task) and obs_target_type in ("CONTINUOUS", "REGRESSION", "FLOAT"):
                is_mismatch = True
                task_status = EvaluationStatus.NOT_SATISFIED.value
                task_dataset_val = obs_target_type
                task_rat = f"Task type mismatch: Problem requires '{req_task}', but dataset target is continuous '{obs_target_type}'."

            if not is_mismatch:
                task_status = EvaluationStatus.SATISFIED.value
                task_dataset_val = req_task
                task_rat = f"Task type '{req_task}' confirmed via verified target role."
        elif target_status in ("UNVERIFIED", "UNKNOWN", "NOT_VERIFIED") or target_ev is None:
            task_status = EvaluationStatus.UNKNOWN.value
            task_dataset_val = "UNVERIFIED_TASK"
            task_rat = f"Task type '{req_task}' cannot be confirmed because dataset target is unverified."
        else:
            task_status = EvaluationStatus.PARTIALLY_SATISFIED.value
            task_dataset_val = "UNVERIFIED_TASK"
            task_rat = f"Task type '{req_task}' evaluated against verified dataset structure."

        task_eval = RequirementEvaluation(
            evaluation_id=f"EVAL-TSK-{eval_idx:03d}",
            requirement_key="task_type",
            requirement_category=RequirementCategory.TASK.value,
            requirement_value=req_task,
            dataset_value=task_dataset_val,
            evaluation_status=task_status,
            is_blocking=True,
            requiredness="REQUIRED",
            confidence=0.9,
            rationale=task_rat,
            evidence_ids=list(target_ev_ids)
        )
        evaluations.append(task_eval)
        eval_idx += 1

        # 3. Label Completeness / Quality
        label_req = drs.label_requirements
        if label_req and label_req.labels_required == "REQUIRED":
            label_eval = RequirementEvaluation(
                evaluation_id=f"EVAL-LBL-{eval_idx:03d}",
                requirement_key="label.availability",
                requirement_category=RequirementCategory.LABEL.value,
                requirement_value="LABELS_REQUIRED",
                dataset_value="LABELS_PRESENT" if (target_ev and target_ev.target_role_confirmed) else "UNKNOWN",
                evaluation_status=EvaluationStatus.SATISFIED.value if (target_ev and target_ev.target_role_confirmed) else EvaluationStatus.UNKNOWN.value,
                is_blocking=False,
                requiredness="REQUIRED",
                confidence=0.8,
                rationale="Ground truth label presence verified from metadata." if (target_ev and target_ev.target_role_confirmed) else "Label completeness is unverified.",
                evidence_ids=list(target_ev_ids)
            )
            evaluations.append(label_eval)
            eval_idx += 1

        return evaluations
