"""Phase 32: Model Change Provenance Engine.

Computes cryptographic provenance hashes and verifies upstream artifact linkages.
"""

from src.ml.model_change.snapshot import ChangeProvenanceEngine

__all__ = ["ChangeProvenanceEngine"]
