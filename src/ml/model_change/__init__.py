"""Phase 32: Continuous Improvement & Model Change Intelligence Module.

Exports all engines, schemas, enums, and persistence interfaces for Phase 32.
"""

from src.ml.model_change.change_enums import (
    ChangeRequestStatus,
    TriggerType,
    TriggerSeverity,
    ChangeHypothesisType,
    HypothesisStatus,
    ModelChangeType,
    ChangeScope,
    RetrainingEligibilityStatus,
    DataChangeOperation,
    FeatureChangeOperation,
    ChangeRiskCategory,
    ChangeRiskLevel,
    BaselineCompatibilityStatus,
    ChangeApprovalStatus,
    ChangeFreezeReason,
    ImprovementPriority,
    PrioritySource,
)
from src.ml.model_change.change_schemas import (
    ChangeTrigger,
    ChangeEvidenceLink,
    ChangeHypothesis,
    RetrainingEligibilityEvaluation,
    DataChangePlan,
    FeatureChangeItem,
    FeatureChangePlan,
    LabelChangePlan,
    ExperimentSpecification,
    RetrainingPlan,
    ChangeRiskEvaluation,
    ChangeImpactEvaluation,
    BaselineCompatibilityEvaluation,
    ChangeFreezeRecord,
    ChangeConflictRecord,
    ModelChangeLineage,
    ChangeApprovalDecision,
    ModelChangeDecisionCard,
    ModelChangeRequest,
    ModelChangeSnapshot,
)
from src.ml.model_change.trigger_engine import TriggerEngine, ChangeEvidenceEngine
from src.ml.model_change.hypothesis_engine import ChangeHypothesisEngine
from src.ml.model_change.retraining_eligibility import RetrainingEligibilityEngine
from src.ml.model_change.data_change_plan import DataChangePlanEngine
from src.ml.model_change.feature_change_plan import FeatureChangePlanEngine
from src.ml.model_change.label_change_plan import LabelChangePlanEngine
from src.ml.model_change.experiment_specification import ExperimentSpecificationEngine
from src.ml.model_change.retraining_plan import RetrainingPlanEngine
from src.ml.model_change.risk_engine import ChangeRiskEngine
from src.ml.model_change.impact_engine import ChangeImpactEngine
from src.ml.model_change.baseline_compatibility import BaselineCompatibilityEngine
from src.ml.model_change.freeze_engine import ChangeFreezeEngine
from src.ml.model_change.conflict_engine import ChangeConflictEngine
from src.ml.model_change.change_lineage import ChangeLineageEngine
from src.ml.model_change.approval_engine import ChangeApprovalEngine
from src.ml.model_change.decision_card import ChangeDecisionCardEngine
from src.ml.model_change.snapshot import ChangeSnapshotEngine, ChangeProvenanceEngine
from src.ml.model_change.change_request import ModelChangeRequestEngine
from src.ml.model_change.change_store import ModelChangeStore, get_model_change_store
from src.ml.model_change.model_change_engine import ModelChangeEngine

__all__ = [
    # Enums
    "ChangeRequestStatus",
    "TriggerType",
    "TriggerSeverity",
    "ChangeHypothesisType",
    "HypothesisStatus",
    "ModelChangeType",
    "ChangeScope",
    "RetrainingEligibilityStatus",
    "DataChangeOperation",
    "FeatureChangeOperation",
    "ChangeRiskCategory",
    "ChangeRiskLevel",
    "BaselineCompatibilityStatus",
    "ChangeApprovalStatus",
    "ChangeFreezeReason",
    "ImprovementPriority",
    "PrioritySource",
    # Schemas
    "ChangeTrigger",
    "ChangeEvidenceLink",
    "ChangeHypothesis",
    "RetrainingEligibilityEvaluation",
    "DataChangePlan",
    "FeatureChangeItem",
    "FeatureChangePlan",
    "LabelChangePlan",
    "ExperimentSpecification",
    "RetrainingPlan",
    "ChangeRiskEvaluation",
    "ChangeImpactEvaluation",
    "BaselineCompatibilityEvaluation",
    "ChangeFreezeRecord",
    "ChangeConflictRecord",
    "ModelChangeLineage",
    "ChangeApprovalDecision",
    "ModelChangeDecisionCard",
    "ModelChangeRequest",
    "ModelChangeSnapshot",
    # Engines
    "TriggerEngine",
    "ChangeEvidenceEngine",
    "ChangeHypothesisEngine",
    "RetrainingEligibilityEngine",
    "DataChangePlanEngine",
    "FeatureChangePlanEngine",
    "LabelChangePlanEngine",
    "ExperimentSpecificationEngine",
    "RetrainingPlanEngine",
    "ChangeRiskEngine",
    "ChangeImpactEngine",
    "BaselineCompatibilityEngine",
    "ChangeFreezeEngine",
    "ChangeConflictEngine",
    "ChangeLineageEngine",
    "ChangeApprovalEngine",
    "ChangeDecisionCardEngine",
    "ChangeSnapshotEngine",
    "ChangeProvenanceEngine",
    "ModelChangeRequestEngine",
    "ModelChangeStore",
    "get_model_change_store",
    "ModelChangeEngine",
]
