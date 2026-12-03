"""Phase 33: Model Validation Service.

High-level application service connecting CLI, REST API, and domain engines.
"""

from typing import Any, Dict, List, Optional

from src.ml.model_validation.validation_enums import (
    ValidationStatus,
    BaselineType,
    ValidationObjectiveType,
    HumanDecisionOutcome,
)
from src.ml.model_validation.validation_schemas import (
    ChangeValidationRecord,
    ChangeValidationSnapshot,
    ReleaseContract,
    AcceptanceCriterion,
    ValidationObjectiveResult,
    RegressionFinding,
    OperationalValidationResult,
    DataQualityValidationResult,
    SecurityValidationResult,
    ValidationEvidenceLink,
    ValidationLineage,
    HumanValidationDecision,
)
from src.ml.model_validation.change_validation_engine import ChangeValidationEngine
from src.ml.model_validation.validation_store import ValidationStore


class ModelValidationService:
    """Service layer for Change Validation & Release Intelligence."""

    def __init__(self, storage_dir: str = "data/validations"):
        self.store = ValidationStore(storage_dir)
        self.engine = ChangeValidationEngine(self.store)

    def create_validation(
        self,
        change_request_id: str,
        selection_id: str,
        approval_id: str,
        actual_release_id: str,
        actual_model_version: str,
        actual_dataset_version: str,
        actual_feature_schema: List[str],
        baseline_type: str = "PREVIOUS_PRODUCTION_VERSION",
        baseline_version: Optional[str] = None,
        baseline_metrics: Optional[Dict[str, float]] = None,
        post_change_metrics: Optional[Dict[str, float]] = None,
        operational_telemetry: Optional[Dict[str, float]] = None,
        segment_results: Optional[Dict[str, Dict[str, float]]] = None,
        actual_model_hash: Optional[str] = None,
        approved_model_hash: Optional[str] = None,
        actual_environment: Optional[Dict[str, str]] = None,
        objective_type: str = "TARGET_METRIC_IMPROVEMENT",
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
        """Creates and evaluates a post-change validation record."""
        b_type = BaselineType(baseline_type) if baseline_type in BaselineType._value2member_map_ else BaselineType.PREVIOUS_PRODUCTION_VERSION
        obj_type = ValidationObjectiveType(objective_type) if objective_type in ValidationObjectiveType._value2member_map_ else ValidationObjectiveType.TARGET_METRIC_IMPROVEMENT

        return self.engine.initiate_validation(
            change_request_id=change_request_id,
            selection_id=selection_id,
            approval_id=approval_id,
            actual_release_id=actual_release_id,
            actual_model_version=actual_model_version,
            actual_dataset_version=actual_dataset_version,
            actual_feature_schema=actual_feature_schema,
            baseline_type=b_type,
            baseline_version=baseline_version,
            baseline_metrics=baseline_metrics,
            post_change_metrics=post_change_metrics,
            operational_telemetry=operational_telemetry,
            segment_results=segment_results,
            actual_model_hash=actual_model_hash,
            approved_model_hash=approved_model_hash,
            actual_environment=actual_environment,
            objective_type=obj_type,
            objective_description=objective_description,
            target_metric=target_metric,
            expected_direction=expected_direction,
            required_practical_delta=required_practical_delta,
            has_conflicting_sources=has_conflicting_sources,
            missing_rate_pct=missing_rate_pct,
            duplicate_rate_pct=duplicate_rate_pct,
            has_vulnerabilities=has_vulnerabilities,
            rollback_ready=rollback_ready,
        )

    def get_validation(self, validation_id: str) -> Optional[ChangeValidationRecord]:
        """Retrieves a validation record."""
        return self.store.get(validation_id)

    def list_validations(
        self,
        status: Optional[str] = None,
        change_request_id: Optional[str] = None,
    ) -> List[ChangeValidationRecord]:
        """Lists validation records."""
        return self.store.list_all(status=status, change_request_id=change_request_id)

    def record_decision(
        self,
        validation_id: str,
        decision_maker: str,
        decision: str,
        reason: str,
        acknowledged_findings: Optional[List[str]] = None,
        acknowledged_unknowns: Optional[List[str]] = None,
        acknowledged_risks: Optional[List[str]] = None,
    ) -> ChangeValidationRecord:
        """Records human decision on validation."""
        dec_enum = HumanDecisionOutcome(decision) if decision in HumanDecisionOutcome._value2member_map_ else HumanDecisionOutcome.ACCEPT
        return self.engine.record_human_decision(
            validation_id=validation_id,
            decision_maker=decision_maker,
            decision=dec_enum,
            reason=reason,
            acknowledged_findings=acknowledged_findings,
            acknowledged_unknowns=acknowledged_unknowns,
            acknowledged_risks=acknowledged_risks,
        )

    def create_snapshot(self, validation_id: str) -> ChangeValidationSnapshot:
        """Creates an immutable snapshot."""
        return self.engine.create_snapshot(validation_id)
