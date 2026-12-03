"""
Phase 38: Service-level re-export of ModelResilienceService.
"""

from src.ml.model_resilience.resilience_service import ModelResilienceService

ResilienceService = ModelResilienceService

__all__ = ["ResilienceService", "ModelResilienceService"]
