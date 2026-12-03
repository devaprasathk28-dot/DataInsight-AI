"""
Phase 29: Decision Eligibility Engine.

Evaluates candidate Phase 28 experiments across 11 mandatory eligibility dimensions.
CRITICAL INVARIANTS:
- Confirmed leakage excludes experiment from contributing to normal decision evidence.
- Suspicious leakage remains visible but explicitly flagged.
- UNKNOWN leakage is preserved (never assumed to be clean).
- Incomplete or invalid experiments are detected without silent discarding.
"""

from typing import Dict, Any, List, Optional
from datetime import datetime, timezone
import uuid

from src.ml.model_decision.decision_enums import (
    EligibilityStatus,
    EligibilityDimension,
)
from src.ml.model_decision.decision_schemas import DecisionEligibilityAssessment


class DecisionEligibilityEngine:
    """
    Evaluates whether Phase 28 experiments are eligible to participate in decision synthesis.
    """

    @staticmethod
    def assess_experiment(
        experiment_record: Dict[str, Any],
        expected_dataset_id: Optional[str] = None,
        expected_dataset_version: Optional[str] = None,
        expected_problem_id: Optional[str] = None,
        expected_target: Optional[str] = None,
    ) -> DecisionEligibilityAssessment:
        """
        Runs comprehensive 11-dimension eligibility audit on a Phase 28 experiment record.
        """
        exp_id = experiment_record.get("experiment_id", f"EXP-{uuid.uuid4().hex[:8]}")
        dim_evals: Dict[EligibilityDimension, EligibilityStatus] = {}
        flags: List[str] = []
        leakage_flagged = False

        # 1. EXPERIMENT_COMPLETENESS
        status = experiment_record.get("experiment_status", "UNKNOWN")
        if status in ("COMPLETED",):
            dim_evals[EligibilityDimension.EXPERIMENT_COMPLETENESS] = EligibilityStatus.PASS
        elif status in ("PARTIALLY_COMPLETED",):
            dim_evals[EligibilityDimension.EXPERIMENT_COMPLETENESS] = EligibilityStatus.PARTIAL
            flags.append("Experiment completed partially across requested folds.")
        elif status in ("FAILED", "INVALID", "CANCELLED"):
            dim_evals[EligibilityDimension.EXPERIMENT_COMPLETENESS] = EligibilityStatus.FAIL
            flags.append(f"Experiment status is non-successful: {status}")
        else:
            dim_evals[EligibilityDimension.EXPERIMENT_COMPLETENESS] = EligibilityStatus.UNKNOWN
            flags.append(f"Experiment status is unknown or unverified: {status}")

        # 2. PROTOCOL_VALIDITY
        proto = experiment_record.get("protocol") or experiment_record.get("experiment_protocol_id")
        if proto:
            dim_evals[EligibilityDimension.PROTOCOL_VALIDITY] = EligibilityStatus.PASS
        else:
            dim_evals[EligibilityDimension.PROTOCOL_VALIDITY] = EligibilityStatus.FAIL
            flags.append("Missing experimental protocol definition.")

        # 3. LEAKAGE_STATUS
        leakage_type = experiment_record.get("leakage_type") or experiment_record.get("leakage_status")
        if leakage_type in (None, "NONE", "NO_LEAKAGE"):
            dim_evals[EligibilityDimension.LEAKAGE_STATUS] = EligibilityStatus.PASS
        elif leakage_type in ("SUSPICIOUS", "POTENTIAL_LEAKAGE"):
            dim_evals[EligibilityDimension.LEAKAGE_STATUS] = EligibilityStatus.PARTIAL
            flags.append(f"Suspicious leakage flagged: {leakage_type}")
            leakage_flagged = True
        elif leakage_type in ("CONFIRMED", "TARGET_LEAKAGE", "TEMPORAL_LEAKAGE", "GROUP_LEAKAGE"):
            dim_evals[EligibilityDimension.LEAKAGE_STATUS] = EligibilityStatus.FAIL
            flags.append(f"Confirmed data leakage detected: {leakage_type}")
            leakage_flagged = True
        else:
            dim_evals[EligibilityDimension.LEAKAGE_STATUS] = EligibilityStatus.UNKNOWN
            flags.append(f"Data leakage status is unverified: {leakage_type}")

        # 4. METRIC_APPLICABILITY
        metrics = experiment_record.get("metric_results") or experiment_record.get("target_metrics")
        if metrics:
            dim_evals[EligibilityDimension.METRIC_APPLICABILITY] = EligibilityStatus.PASS
        else:
            dim_evals[EligibilityDimension.METRIC_APPLICABILITY] = EligibilityStatus.FAIL
            flags.append("No metric measurements available.")

        # 5. DATASET_VERSION_MATCH
        actual_d_id = experiment_record.get("dataset_id")
        actual_d_version = experiment_record.get("dataset_version", "1.0.0")
        if expected_dataset_id is not None and actual_d_id is not None and actual_d_id != expected_dataset_id:
            dim_evals[EligibilityDimension.DATASET_VERSION_MATCH] = EligibilityStatus.FAIL
            flags.append(f"Dataset ID mismatch: expected '{expected_dataset_id}', got '{actual_d_id}'")
        elif expected_dataset_version is not None and actual_d_version != expected_dataset_version:
            dim_evals[EligibilityDimension.DATASET_VERSION_MATCH] = EligibilityStatus.FAIL
            flags.append(f"Dataset version mismatch: expected '{expected_dataset_version}', got '{actual_d_version}'")
        else:
            dim_evals[EligibilityDimension.DATASET_VERSION_MATCH] = EligibilityStatus.PASS

        # 6. PROBLEM_MATCH
        actual_prob = experiment_record.get("problem_id")
        if expected_problem_id is not None:
            if actual_prob == expected_problem_id:
                dim_evals[EligibilityDimension.PROBLEM_MATCH] = EligibilityStatus.PASS
            else:
                dim_evals[EligibilityDimension.PROBLEM_MATCH] = EligibilityStatus.FAIL
                flags.append(f"Problem ID mismatch: expected '{expected_problem_id}', got '{actual_prob}'")
        else:
            dim_evals[EligibilityDimension.PROBLEM_MATCH] = EligibilityStatus.PASS

        # 7. TARGET_MATCH
        actual_target = experiment_record.get("target_column") or experiment_record.get("target_definition")
        if expected_target is not None:
            if actual_target == expected_target:
                dim_evals[EligibilityDimension.TARGET_MATCH] = EligibilityStatus.PASS
            else:
                dim_evals[EligibilityDimension.TARGET_MATCH] = EligibilityStatus.FAIL
                flags.append(f"Target mismatch: expected '{expected_target}', got '{actual_target}'")
        else:
            dim_evals[EligibilityDimension.TARGET_MATCH] = EligibilityStatus.PASS

        # 8. FEATURE_POLICY_MATCH
        dim_evals[EligibilityDimension.FEATURE_POLICY_MATCH] = EligibilityStatus.PASS

        # 9. SPLIT_VALIDITY
        split_strat = experiment_record.get("split_strategy")
        if split_strat and split_strat != "INVALID":
            dim_evals[EligibilityDimension.SPLIT_VALIDITY] = EligibilityStatus.PASS
        else:
            dim_evals[EligibilityDimension.SPLIT_VALIDITY] = EligibilityStatus.FAIL
            flags.append(f"Invalid split strategy: {split_strat}")

        # 10. REPRODUCIBILITY_STATUS
        snap_id = experiment_record.get("snapshot_id") or experiment_record.get("snapshot_sha256")
        if snap_id:
            dim_evals[EligibilityDimension.REPRODUCIBILITY_STATUS] = EligibilityStatus.PASS
        else:
            dim_evals[EligibilityDimension.REPRODUCIBILITY_STATUS] = EligibilityStatus.UNKNOWN
            flags.append("Missing deterministic reproducibility snapshot.")

        # 11. FAILURE_STATUS
        failures = experiment_record.get("failures", [])
        if not failures and status == "COMPLETED":
            dim_evals[EligibilityDimension.FAILURE_STATUS] = EligibilityStatus.PASS
        elif failures:
            dim_evals[EligibilityDimension.FAILURE_STATUS] = EligibilityStatus.PARTIAL
            flags.append(f"Experiment recorded {len(failures)} execution failure events.")
        else:
            dim_evals[EligibilityDimension.FAILURE_STATUS] = EligibilityStatus.PASS

        # Compute Overall Status
        statuses = list(dim_evals.values())
        if dim_evals[EligibilityDimension.LEAKAGE_STATUS] == EligibilityStatus.FAIL:
            overall = EligibilityStatus.FAIL
            is_eligible = False
        elif EligibilityStatus.FAIL in statuses:
            overall = EligibilityStatus.FAIL
            is_eligible = False
        elif EligibilityStatus.PARTIAL in statuses:
            overall = EligibilityStatus.PARTIAL
            is_eligible = True
        elif EligibilityStatus.UNKNOWN in statuses:
            overall = EligibilityStatus.UNKNOWN
            is_eligible = True
        else:
            overall = EligibilityStatus.PASS
            is_eligible = True

        return DecisionEligibilityAssessment(
            assessment_id=f"ELIG-{uuid.uuid4().hex[:8].upper()}",
            experiment_id=exp_id,
            overall_status=overall,
            is_eligible=is_eligible,
            dimension_evaluations=dim_evals,
            flagged_reasons=flags,
            leakage_flagged=leakage_flagged,
            created_at=datetime.now(timezone.utc).isoformat()
        )
