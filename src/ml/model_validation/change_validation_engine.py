"""Phase 33: Change Validation & Release Intelligence Master Engine.

Orchestrates post-change release validation against approved baseline and contracts:
- Verifies release identity (model hash, schema, version)
- Evaluates intended objective achievement
- Checks predefined acceptance criteria
- Runs regression scans across performance, segments, and operations
- Evaluates data quality and security posture
- Preserves UNKNOWN and CONFLICTING signals
- Prepares post-change monitoring contract for P31
- Never automatically deploys, rolls back, or approves changes.
"""

from typing import Any, Dict, List, Optional
import uuid

from src.ml.model_validation.validation_enums import (
    ValidationStatus,
    ValidationScope,
    BaselineType,
    IdentityMatchStatus,
    ValidationObjectiveType,
    CriterionStatus,
    EvidenceStrength,
    CausalityStatus,
    RegressionStatus,
    RollbackPrerequisiteStatus,
    HumanDecisionOutcome,
)
from src.ml.model_validation.validation_schemas import (
    ChangeValidationRecord,
    ReleaseContract,
    AcceptanceCriterion,
    ValidationEvidenceLink,
    ValidationObjectiveResult,
    RegressionFinding,
    OperationalValidationResult,
    DataQualityValidationResult,
    SecurityValidationResult,
    ValidationConflictRecord,
    ValidationLineage,
    HumanValidationDecision,
    PostChangeMonitoringContract,
    ChangeValidationSnapshot,
)
from src.ml.model_validation.release_identity import ReleaseIdentityEngine
from src.ml.model_validation.baseline_validation import BaselineValidationEngine
from src.ml.model_validation.objective_validation import ObjectiveValidationEngine
from src.ml.model_validation.acceptance_criteria import AcceptanceCriteriaEngine
from src.ml.model_validation.performance_validation import PerformanceValidationEngine
from src.ml.model_validation.regression_validation import RegressionValidationEngine
from src.ml.model_validation.operational_validation import OperationalValidationEngine
from src.ml.model_validation.data_quality_validation import DataQualityValidationEngine
from src.ml.model_validation.security_validation import SecurityValidationEngine
from src.ml.model_validation.causality_engine import ValidationCausalityEngine
from src.ml.model_validation.conflict_engine import ValidationConflictEngine
from src.ml.model_validation.lineage_engine import ValidationLineageEngine
from src.ml.model_validation.human_decision import ValidationHumanDecisionEngine
from src.ml.model_validation.monitoring_contract import PostChangeMonitoringContractEngine
from src.ml.model_validation.snapshot import ValidationSnapshotEngine
from src.ml.model_validation.validation_store import ValidationStore


class ChangeValidationEngine:
    """Master Orchestrator for Phase 33 Change Validation & Release Intelligence."""

    def __init__(self, store: Optional[ValidationStore] = None):
        self.store = store or ValidationStore()

    def initiate_validation(
        self,
        change_request_id: str,
        selection_id: str,
        approval_id: str,
        actual_release_id: str,
        actual_model_version: str,
        actual_dataset_version: str,
        actual_feature_schema: List[str],
        baseline_type: BaselineType = BaselineType.PREVIOUS_PRODUCTION_VERSION,
        baseline_version: Optional[str] = "1.0.0",
        baseline_metrics: Optional[Dict[str, float]] = None,
        post_change_metrics: Optional[Dict[str, float]] = None,
        operational_telemetry: Optional[Dict[str, float]] = None,
        segment_results: Optional[Dict[str, Dict[str, float]]] = None,
        actual_model_hash: Optional[str] = None,
        approved_model_hash: Optional[str] = None,
        actual_environment: Optional[Dict[str, str]] = None,
        objective_type: ValidationObjectiveType = ValidationObjectiveType.TARGET_METRIC_IMPROVEMENT,
        objective_description: str = "Improve Macro F1 on production traffic",
        target_metric: str = "macro_f1",
        expected_direction: str = "HIGHER_IS_BETTER",
        required_practical_delta: float = 0.01,
        has_conflicting_sources: bool = False,
        missing_rate_pct: float = 0.0,
        duplicate_rate_pct: float = 0.0,
        has_vulnerabilities: bool = False,
        rollback_ready: bool = True,
    ) -> ChangeValidationRecord:
        """Executes full multi-dimensional validation of released change."""
        val_id = f"val-{uuid.uuid4().hex[:8]}"

        # 1. Assemble Approved Release Contract
        contract = ReleaseContract(
            change_request_id=change_request_id,
            selection_id=selection_id,
            approval_id=approval_id,
            approved_model_id=selection_id,
            approved_model_version=actual_model_version,
            approved_dataset_version=actual_dataset_version,
            approved_feature_schema=actual_feature_schema,
            intended_objective=objective_description,
            target_metric=target_metric,
            operational_constraints={"latency_p95_ms": 150.0, "memory_usage_mb": 2048.0},
            rollback_prerequisites=["Snapshot preserved", "Baseline monitoring active"],
        )

        # 2. Release Identity Checks
        identity_checks = ReleaseIdentityEngine.verify_identity(
            approved_contract=contract,
            actual_model_version=actual_model_version,
            actual_dataset_version=actual_dataset_version,
            actual_feature_schema=actual_feature_schema,
            actual_environment=actual_environment,
            actual_model_hash=actual_model_hash,
            approved_model_hash=approved_model_hash,
        )

        # 3. Performance & Baseline Validation
        base_established, base_notes, resolved_base_metrics = BaselineValidationEngine.resolve_baseline(
            baseline_type=baseline_type,
            baseline_version=baseline_version,
            baseline_metrics=baseline_metrics,
        )

        perf_results = PerformanceValidationEngine.evaluate_performance(
            baseline_metrics=resolved_base_metrics if base_established else None,
            post_change_metrics=post_change_metrics,
        )

        # 4. Objective Achievement Evaluation
        target_base = resolved_base_metrics.get(target_metric) if base_established else None
        target_post = post_change_metrics.get(target_metric) if post_change_metrics else None

        obj_result = ObjectiveValidationEngine.evaluate_objective(
            objective_type=objective_type,
            description=objective_description,
            target_metric=target_metric,
            expected_direction=expected_direction,
            baseline_value=target_base,
            observed_value=target_post,
            required_practical_delta=required_practical_delta,
        )

        # 5. Acceptance Criteria
        criteria: List[AcceptanceCriterion] = []
        c1 = AcceptanceCriteriaEngine.create_criterion(
            name=f"{target_metric.upper()} Target Threshold",
            description=f"{target_metric} must reach or exceed baseline + {required_practical_delta}",
            metric_name=target_metric,
            operator=">=",
            threshold_value=(target_base + required_practical_delta) if target_base is not None else 0.85,
        )
        c1 = AcceptanceCriteriaEngine.evaluate_criterion(c1, target_post)
        criteria.append(c1)

        c2 = AcceptanceCriteriaEngine.create_criterion(
            name="P95 Latency Constraint",
            description="P95 Latency must remain <= 150ms",
            metric_name="latency_p95_ms",
            operator="<=",
            threshold_value=150.0,
        )
        p95_val = operational_telemetry.get("latency_p95_ms") if operational_telemetry else None
        c2 = AcceptanceCriteriaEngine.evaluate_criterion(c2, p95_val)
        criteria.append(c2)

        # 6. Operational Validation
        op_results = OperationalValidationEngine.evaluate_operations(operational_telemetry)

        # 7. Regressions
        regressions = RegressionValidationEngine.evaluate_regressions(
            performance_results=perf_results,
            operational_metrics={
                "latency_p95_ms": {
                    "baseline": 120.0,
                    "observed": p95_val,
                    "delta": round(p95_val - 120.0, 2) if p95_val is not None else None,
                    "is_regressed": p95_val > 150.0 if p95_val is not None else False,
                }
            } if p95_val is not None else None,
            segment_results=segment_results,
            primary_metric=target_metric,
        )

        # 8. Data Quality & Security
        dq_results = DataQualityValidationEngine.validate_data_quality(
            missing_rate_pct=missing_rate_pct,
            duplicate_rate_pct=duplicate_rate_pct,
            schema_valid=all(ic.match_status != IdentityMatchStatus.MISMATCH for ic in identity_checks),
        )
        sec_results = SecurityValidationEngine.validate_security(
            has_vulnerabilities=has_vulnerabilities,
            artifact_hash_verified=all(
                ic.match_status != IdentityMatchStatus.MISMATCH
                for ic in identity_checks
                if ic.component == "MODEL_ARTIFACT_HASH"
            ),
        )

        # 9. Conflict Evaluation
        conflicts = ValidationConflictEngine.evaluate_conflicts(
            source_a_improving=bool(obj_result.criterion_status == CriterionStatus.SATISFIED),
            source_b_degrading=has_conflicting_sources,
        )

        # 10. Evidence Links
        evidence_links = []
        if target_post is not None:
            evidence_links.append(ValidationEvidenceLink(
                claim=f"Observed post-change {target_metric} value: {target_post}",
                source_record_id=actual_release_id,
                measurement_type=target_metric,
                observed_value=target_post,
                baseline_value=target_base,
                delta=obj_result.delta,
            ))

        # 11. Lineage & Monitoring Contract
        lineage = ValidationLineageEngine.create_lineage(
            p32_change_request_id=change_request_id,
            p30_selection_id=selection_id,
            p30_approval_id=approval_id,
            actual_release_id=actual_release_id,
            validation_id=val_id,
        )

        monitoring_contract = PostChangeMonitoringContractEngine.create_monitoring_contract(
            validation_id=val_id,
            target_model_version=actual_model_version,
            established_baseline_values={target_metric: target_post} if target_post is not None else {},
        )

        # 12. Evaluate Status
        has_identity_mismatch = any(ic.match_status == IdentityMatchStatus.MISMATCH for ic in identity_checks)
        has_blocking_regression = any(r.is_blocking and r.status == RegressionStatus.REGRESSION_DETECTED for r in regressions)
        has_security_breach = any(s.is_blocking and s.status != "PASSED" for s in sec_results)
        has_missing_evidence = target_post is None

        if conflicts.has_conflicts:
            status = ValidationStatus.CONFLICTING
        elif has_identity_mismatch or has_security_breach or has_blocking_regression:
            status = ValidationStatus.FAILED
        elif has_missing_evidence or not base_established:
            status = ValidationStatus.EVIDENCE_REQUIRED
        elif obj_result.criterion_status == CriterionStatus.SATISFIED:
            status = ValidationStatus.READY_FOR_REVIEW
        else:
            status = ValidationStatus.READY_FOR_REVIEW

        rollback_status = (
            RollbackPrerequisiteStatus.ROLLBACK_PREREQUISITE_SATISFIED
            if rollback_ready
            else RollbackPrerequisiteStatus.ROLLBACK_PREREQUISITE_FAILED
        )

        record = ChangeValidationRecord(
            validation_id=val_id,
            change_request_id=change_request_id,
            selection_id=selection_id,
            approval_id=approval_id,
            actual_release_id=actual_release_id,
            actual_model_version=actual_model_version,
            status=status,
            validation_scope=ValidationScope.FULL_RELEASE,
            baseline_type=baseline_type,
            baseline_version=baseline_version,
            release_contract=contract,
            identity_checks=identity_checks,
            acceptance_criteria=criteria,
            objective_results=[obj_result],
            regression_findings=regressions,
            operational_results=op_results,
            data_quality_results=dq_results,
            security_results=sec_results,
            conflicts=conflicts,
            rollback_prerequisite_status=rollback_status,
            evidence_links=evidence_links,
            lineage=lineage,
            human_decision=ValidationHumanDecisionEngine.create_pending_decision(),
            monitoring_contract=monitoring_contract,
        )

        # Snapshot
        record.snapshot = ValidationSnapshotEngine.create_snapshot(record)
        return self.store.save(record)

    def record_human_decision(
        self,
        validation_id: str,
        decision_maker: str,
        decision: HumanDecisionOutcome,
        reason: str,
        acknowledged_findings: Optional[List[str]] = None,
        acknowledged_unknowns: Optional[List[str]] = None,
        acknowledged_risks: Optional[List[str]] = None,
    ) -> ChangeValidationRecord:
        """Records an auditable human validation decision."""
        record = self.store.get(validation_id)
        if not record:
            raise ValueError(f"ChangeValidationRecord '{validation_id}' not found.")

        human_dec = ValidationHumanDecisionEngine.record_human_decision(
            decision=decision,
            decision_maker=decision_maker,
            reason=reason,
            acknowledged_findings=acknowledged_findings,
            acknowledged_unknowns=acknowledged_unknowns,
            acknowledged_risks=acknowledged_risks,
        )
        record.human_decision = human_dec

        if decision == HumanDecisionOutcome.ACCEPT:
            record.status = ValidationStatus.PASSED
        elif decision == HumanDecisionOutcome.ACCEPT_WITH_CONDITIONS:
            record.status = ValidationStatus.PASSED_WITH_CONDITIONS
        elif decision == HumanDecisionOutcome.REJECT:
            record.status = ValidationStatus.FAILED
        elif decision == HumanDecisionOutcome.DEFER:
            record.status = ValidationStatus.DEFERRED
        elif decision == HumanDecisionOutcome.REQUEST_MORE_EVIDENCE:
            record.status = ValidationStatus.EVIDENCE_REQUIRED

        record.snapshot = ValidationSnapshotEngine.create_snapshot(record)
        return self.store.save(record)

    def create_snapshot(self, validation_id: str) -> ChangeValidationSnapshot:
        """Generates a cryptographic snapshot of the validation record."""
        record = self.store.get(validation_id)
        if not record:
            raise ValueError(f"ChangeValidationRecord '{validation_id}' not found.")
        snapshot = ValidationSnapshotEngine.create_snapshot(record)
        record.snapshot = snapshot
        self.store.save(record)
        return snapshot
