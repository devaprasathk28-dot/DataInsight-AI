"""Phase 32: Change Evidence Engine.

Provides utilities for assembling and validating upstream evidence links.
"""

from typing import List, Optional
from src.ml.model_change.change_schemas import ChangeEvidenceLink
from src.ml.model_change.trigger_engine import ChangeEvidenceEngine

__all__ = ["ChangeEvidenceEngine", "ChangeEvidenceLink"]
