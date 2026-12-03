"""
Phase 30: Selection Provenance Engine.

Maintains deterministic cryptographic SHA-256 provenance chains connecting
P25 capabilities, P26 compatibility, P27 criteria, P28 experiments, P29 evidence,
and P30 selection & approval decisions.
"""

from typing import Dict, Any, List, Optional
import hashlib
import json


class SelectionProvenanceEngine:
    """
    Computes cryptographic provenance hashes across the decision pipeline.
    """

    @staticmethod
    def compute_selection_provenance(
        selection_id: str,
        policy_dict: Dict[str, Any],
        candidate_list: List[Dict[str, Any]],
        human_decision_dict: Optional[Dict[str, Any]] = None,
        approval_dict: Optional[Dict[str, Any]] = None,
        upstream_p29_hash: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Computes SHA-256 hash chains across inputs and outputs.
        """
        policy_hash = hashlib.sha256(
            json.dumps(policy_dict, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()

        candidates_hash = hashlib.sha256(
            json.dumps(candidate_list, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()

        decision_hash = ""
        if human_decision_dict:
            decision_hash = hashlib.sha256(
                json.dumps(human_decision_dict, sort_keys=True, default=str).encode("utf-8")
            ).hexdigest()

        approval_hash = ""
        if approval_dict:
            approval_hash = hashlib.sha256(
                json.dumps(approval_dict, sort_keys=True, default=str).encode("utf-8")
            ).hexdigest()

        chain_source = f"{selection_id}:{policy_hash}:{candidates_hash}:{decision_hash}:{approval_hash}:{upstream_p29_hash or ''}"
        overall_provenance_hash = hashlib.sha256(chain_source.encode("utf-8")).hexdigest()

        return {
            "selection_id": selection_id,
            "policy_hash": policy_hash,
            "candidates_hash": candidates_hash,
            "decision_hash": decision_hash,
            "approval_hash": approval_hash,
            "upstream_p29_hash": upstream_p29_hash,
            "overall_provenance_hash": overall_provenance_hash,
        }
