"""Phase 35: Audit Package Engine.

Generates reproducible, evidence-linked audit packages for human auditors.
"""

from typing import Dict, List, Optional, Any
from datetime import datetime, timezone
import hashlib
import json
import uuid

from src.ml.governance.governance_enums import RequirementScope
from src.ml.governance.governance_schemas import (
    AuditPackageRecord,
    GovernanceRegistryRecord,
)
from src.ml.governance.governance_coverage import GovernanceCoverageEngine
from src.ml.governance.governance_snapshot import GovernanceSnapshotEngine


class AuditPackageEngine:
    """Constructs reproducible audit dossiers."""

    @staticmethod
    def generate_audit_package(
        registry: GovernanceRegistryRecord,
        package_name: Optional[str] = None,
    ) -> AuditPackageRecord:
        """Assembles a verifiable audit package from a governance registry."""
        pkg_name = package_name or f"Audit Package for {registry.governance_name}"
        subject_id = registry.model_id or registry.fleet_id or registry.governance_id

        # Calculate multidimensional coverage
        coverage = GovernanceCoverageEngine.calculate_coverage(
            subject_id=subject_id,
            requirements=registry.requirements,
            controls=registry.controls,
            assessments=registry.assessments,
            evidence_records=registry.evidence_records,
        )

        # Create snapshot
        snapshot = GovernanceSnapshotEngine.create_snapshot(registry)

        package = AuditPackageRecord(
            package_name=pkg_name,
            scope=registry.scope,
            subject_ids=[subject_id],
            fleet_id=registry.fleet_id,
            requirements=registry.requirements,
            controls=registry.controls,
            assessments=registry.assessments,
            findings=registry.findings,
            evidence_records=registry.evidence_records,
            conflicts=registry.conflicts,
            human_reviews=registry.reviews,
            coverage=coverage,
            source_versions={"policy": registry.policy.version, "engine": "1.0.0"},
            generated_at=datetime.now(timezone.utc).isoformat(),
            snapshot_id=snapshot.snapshot_id,
            provenance={"governance_id": registry.governance_id, "snapshot_hash": snapshot.content_hash},
        )

        # Calculate package digest
        payload_dict = package.model_dump(exclude={"digest_sha256"})
        canonical_json = json.dumps(payload_dict, sort_keys=True, default=str)
        package.digest_sha256 = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()

        return package
