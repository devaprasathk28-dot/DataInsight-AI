"""
Phase 29: Decision Snapshot Engine.

Creates tamper-evident, deterministic SHA-256 reproducibility snapshots of decision analyses.
CRITICAL INVARIANTS:
- Analysis outputs must be reproducible from frozen inputs.
- Snapshots are immutable.
"""

from typing import Dict, Any, List, Optional
from datetime import datetime, timezone
import hashlib
import json
import uuid

from src.ml.model_decision.decision_schemas import DecisionAnalysisSnapshot


class SnapshotEngine:
    """
    Creates and verifies deterministic decision analysis snapshots.
    """

    @staticmethod
    def create_snapshot(
        analysis_id: str,
        dataset_version: str,
        experiment_ids: List[str],
        decision_profile_id: Optional[str],
        analysis_data: Dict[str, Any]
    ) -> DecisionAnalysisSnapshot:
        """
        Computes SHA-256 hash across serialized analysis inputs and outputs.
        """
        # Exclude dynamic timestamps/keys from deterministic hash payload
        hash_payload = {
            "analysis_id": analysis_id,
            "dataset_version": dataset_version,
            "experiment_ids": sorted(experiment_ids),
            "decision_profile_id": decision_profile_id,
            "candidate_algorithms": sorted(analysis_data.get("candidate_algorithms", [])),
            "comparison_metrics": sorted(analysis_data.get("comparison_metrics", [])),
            "performance_summaries": [
                {
                    "algo": p.get("algorithm_id"),
                    "metric": p.get("metric_name"),
                    "mean": p.get("mean_value"),
                    "std": p.get("std_value")
                }
                for p in analysis_data.get("performance_summaries", [])
            ],
            "criterion_evaluations": [
                {
                    "crit": c.get("criterion_id"),
                    "algo": c.get("algorithm_id"),
                    "status": c.get("status")
                }
                for c in analysis_data.get("criterion_evaluations", [])
            ],
        }

        canonical_json = json.dumps(hash_payload, sort_keys=True)
        sha256 = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()

        return DecisionAnalysisSnapshot(
            snapshot_id=f"DSNAP-{uuid.uuid4().hex[:8].upper()}",
            analysis_id=analysis_id,
            snapshot_sha256=sha256,
            dataset_version=dataset_version,
            decision_profile_id=decision_profile_id,
            experiment_ids=experiment_ids,
            created_at=datetime.now(timezone.utc).isoformat()
        )
