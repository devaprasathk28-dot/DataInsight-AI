"""
Phase 36: Model Risk Service Entrypoint.

Exposes ModelRiskService to the global services layer.
"""

from src.ml.model_risk.risk_service import ModelRiskService

__all__ = ["ModelRiskService"]
