"""Phase 33: Regression Validation Engine.

Enforces regression detection across primary, secondary, segment, operational,
data quality, calibration, and security dimensions.
"""

from typing import Any, Dict, List, Optional
import uuid

from src.ml.model_validation.validation_enums import (
    RegressionStatus,
    RegressionCategory,
    SegmentType,
)
from src.ml.model_validation.validation_schemas import RegressionFinding


class RegressionValidationEngine:
    """Detects and isolates regressions across multiple independent dimensions."""

    @staticmethod
    def evaluate_regressions(
        performance_results: Optional[Dict[str, Dict[str, Any]]] = None,
        operational_metrics: Optional[Dict[str, Dict[str, Any]]] = None,
        segment_results: Optional[Dict[str, Dict[str, float]]] = None,
        data_quality_issues: Optional[List[str]] = None,
        security_issues: Optional[List[str]] = None,
        primary_metric: str = "macro_f1",
    ) -> List[RegressionFinding]:
        """Scans for regressions across all dimensions."""
        findings: List[RegressionFinding] = []

        # 1. Performance Metric Regressions
        if performance_results:
            for metric, res in performance_results.items():
                is_regressed = res.get("is_regressed", False)
                delta = res.get("delta")
                base_val = res.get("baseline")
                post_val = res.get("post_change")

                if is_regressed:
                    is_primary = (metric.lower() == primary_metric.lower())
                    category = (
                        RegressionCategory.PRIMARY_METRIC_REGRESSION
                        if is_primary
                        else RegressionCategory.SECONDARY_METRIC_REGRESSION
                    )
                    findings.append(RegressionFinding(
                        category=category,
                        metric_or_dimension=metric,
                        status=RegressionStatus.REGRESSION_DETECTED,
                        baseline_value=base_val,
                        post_change_value=post_val,
                        delta=delta,
                        regression_severity="HIGH" if is_primary else "MEDIUM",
                        segment_type=SegmentType.OVERALL,
                        description=f"Performance regression detected on {metric}: delta={delta}",
                        is_blocking=is_primary,
                        mitigation_required=True,
                    ))

        # 2. Segment-level Regressions
        if segment_results:
            for seg_name, seg_data in segment_results.items():
                base_seg = seg_data.get("baseline")
                post_seg = seg_data.get("post_change")
                if base_seg is not None and post_seg is not None and post_seg < (base_seg - 0.02):
                    delta = round(post_seg - base_seg, 4)
                    findings.append(RegressionFinding(
                        category=RegressionCategory.SEGMENT_REGRESSION,
                        metric_or_dimension=f"slice_{seg_name}",
                        status=RegressionStatus.REGRESSION_DETECTED,
                        baseline_value=base_seg,
                        post_change_value=post_seg,
                        delta=delta,
                        regression_severity="HIGH",
                        segment=seg_name,
                        segment_type=SegmentType.COHORT,
                        description=f"Segment '{seg_name}' experienced unacceptable degradation: delta={delta}",
                        is_blocking=True,
                        mitigation_required=True,
                    ))

        # 3. Operational Regressions (e.g. Latency / Memory)
        if operational_metrics:
            for op_dim, op_data in operational_metrics.items():
                if op_data.get("is_regressed"):
                    findings.append(RegressionFinding(
                        category=(
                            RegressionCategory.LATENCY_REGRESSION
                            if "latency" in op_dim.lower()
                            else RegressionCategory.MEMORY_REGRESSION
                        ),
                        metric_or_dimension=op_dim,
                        status=RegressionStatus.REGRESSION_DETECTED,
                        baseline_value=op_data.get("baseline"),
                        post_change_value=op_data.get("observed"),
                        delta=op_data.get("delta"),
                        regression_severity="MEDIUM",
                        description=f"Operational constraint breached on {op_dim}",
                        is_blocking=False,
                        mitigation_required=True,
                    ))

        # 4. Data Quality Regressions
        if data_quality_issues:
            for dq in data_quality_issues:
                findings.append(RegressionFinding(
                    category=RegressionCategory.DATA_QUALITY_REGRESSION,
                    metric_or_dimension="data_quality",
                    status=RegressionStatus.REGRESSION_DETECTED,
                    description=dq,
                    regression_severity="MEDIUM",
                    is_blocking=False,
                ))

        # 5. Security Regressions
        if security_issues:
            for sec in security_issues:
                findings.append(RegressionFinding(
                    category=RegressionCategory.SECURITY_REGRESSION,
                    metric_or_dimension="security_compliance",
                    status=RegressionStatus.REGRESSION_DETECTED,
                    description=sec,
                    regression_severity="CRITICAL",
                    is_blocking=True,
                ))

        return findings
