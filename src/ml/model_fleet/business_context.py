"""Phase 34: Business Context Engine.

Tracks business domain, product, service, and workflow context for models
with explicit evidence validation.
"""

from typing import Dict, List, Optional
import uuid

from src.ml.model_fleet.fleet_enums import OwnershipStatus
from src.ml.model_fleet.fleet_schemas import BusinessContextRecord


class BusinessContextEngine:
    """Evaluates and records operational business context."""

    @staticmethod
    def create_business_context(
        business_domain: Optional[str] = None,
        product: Optional[str] = None,
        service: Optional[str] = None,
        application: Optional[str] = None,
        workflow: Optional[str] = None,
        business_process: Optional[str] = None,
        customer_process: Optional[str] = None,
        internal_process: Optional[str] = None,
        business_impact: Optional[str] = None,
        status: OwnershipStatus = OwnershipStatus.UNKNOWN,
        evidence_source: Optional[str] = None,
    ) -> BusinessContextRecord:
        """Constructs a business context record."""
        return BusinessContextRecord(
            business_domain=business_domain.strip() if business_domain else None,
            product=product.strip() if product else None,
            service=service.strip() if service else None,
            application=application.strip() if application else None,
            workflow=workflow.strip() if workflow else None,
            business_process=business_process.strip() if business_process else None,
            customer_process=customer_process.strip() if customer_process else None,
            internal_process=internal_process.strip() if internal_process else None,
            business_impact=business_impact.strip() if business_impact else None,
            status=status,
            evidence_source=evidence_source.strip() if evidence_source else None,
        )

