"""Lifecycle Provenance Engine.

Computes reproducible SHA-256 provenance digests tracking deployment configuration,
baseline references, monitoring policy version, and runtime telemetry.
"""

import hashlib
import json
from typing import Any, Dict


class LifecycleProvenanceEngine:
    """Computes cryptographic provenance hashes for monitoring cycles."""

    @staticmethod
    def compute_provenance_digest(
        lifecycle_id: str,
        deployment_id: str,
        model_version: str,
        baseline_id: str,
        policy_id: str,
        upstream_p30_hash: str = "",
        extra_meta: Dict[str, Any] = None,
    ) -> Dict[str, str]:
        """Calculates deterministic SHA-256 digests across monitoring components."""
        meta = extra_meta or {}
        policy_block = json.dumps({"policy_id": policy_id, "meta": meta.get("policy", {})}, sort_keys=True)
        policy_hash = hashlib.sha256(policy_block.encode("utf-8")).hexdigest()

        baseline_block = json.dumps({"baseline_id": baseline_id, "meta": meta.get("baseline", {})}, sort_keys=True)
        baseline_hash = hashlib.sha256(baseline_block.encode("utf-8")).hexdigest()

        overall_block = json.dumps({
            "lifecycle_id": lifecycle_id,
            "deployment_id": deployment_id,
            "model_version": model_version,
            "baseline_hash": baseline_hash,
            "policy_hash": policy_hash,
            "upstream_p30_hash": upstream_p30_hash,
        }, sort_keys=True)
        overall_hash = hashlib.sha256(overall_block.encode("utf-8")).hexdigest()

        return {
            "overall_provenance_hash": overall_hash,
            "policy_hash": policy_hash,
            "baseline_hash": baseline_hash,
            "upstream_p30_hash": upstream_p30_hash,
        }
