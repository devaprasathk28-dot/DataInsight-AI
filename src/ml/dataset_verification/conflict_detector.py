"""
Phase 22: Evidence Conflict Detector.
Identifies and tracks contradictory evidence across multiple sources/methods.
CRITICAL RULE: Conflicting evidence is NEVER silently resolved or hidden.
"""

from typing import List, Dict, Any, Optional
import hashlib
from src.ml.dataset_discovery.discovery_schema import DatasetDiscoveryCandidate
from src.ml.dataset_verification.verification_schema import (
    ConflictRecord, ConflictSeverity, ConflictResolution, EvidenceItem
)


class EvidenceConflictDetector:
    """Detects and reports factual contradictions across evidence items."""

    @classmethod
    def detect_conflicts(
        cls,
        candidate: DatasetDiscoveryCandidate,
        evidence_items: List[EvidenceItem],
        verification_id: str
    ) -> List[ConflictRecord]:
        conflicts: List[ConflictRecord] = []
        c_idx = 1

        # Check 1: Size/Row Count Conflicts (e.g. metadata declared vs description stated)
        desc = (candidate.description or "").lower()
        if candidate.row_count and any(w in desc for w in ("rows", "instances", "samples", "observations", "records")):
            import re
            numbers = re.findall(r'(\d+[\d,]*)\s*(?:rows|instances|samples|observations|records)', desc)
            if numbers:
                clean_num_str = numbers[0].replace(",", "")
                try:
                    desc_rows = int(clean_num_str)
                    if abs(desc_rows - candidate.row_count) > max(10, int(0.05 * candidate.row_count)):
                        conf_id = f"CONF-{verification_id[-6:] if len(verification_id) >= 6 else '000000'}-{c_idx:02d}"
                        c_idx += 1
                        conf = ConflictRecord(
                            conflict_id=conf_id,
                            verification_id=verification_id,
                            candidate_id=candidate.candidate_id,
                            claim_type="SIZE",
                            field_name="row_count",
                            source_a="PROVIDER_METADATA",
                            value_a=candidate.row_count,
                            source_b="DATASET_DESCRIPTION",
                            value_b=desc_rows,
                            severity=ConflictSeverity.MAJOR.value,
                            resolution_status=ConflictResolution.UNRESOLVED.value,
                            resolution_notes="Discrepancy between structured metadata row count and text description."
                        )
                        conflicts.append(conf)
                except ValueError:
                    pass

        # Check 2: Format Contradiction (e.g., declared as CSV but URL indicates image folder)
        fmt = (candidate.format or "").lower()
        file_types = [f.lower() for f in (candidate.file_types or [])]
        if fmt == "csv" and any(f in ("png", "jpg", "jpeg", "image_folder") for f in file_types):
            conf_id = f"CONF-{verification_id[-6:] if len(verification_id) >= 6 else '000000'}-{c_idx:02d}"
            c_idx += 1
            conf = ConflictRecord(
                conflict_id=conf_id,
                verification_id=verification_id,
                candidate_id=candidate.candidate_id,
                claim_type="FORMAT",
                field_name="format",
                source_a="DECLARED_FORMAT",
                value_a=fmt,
                source_b="FILE_TYPES",
                value_b=file_types,
                severity=ConflictSeverity.CRITICAL.value,
                resolution_status=ConflictResolution.UNRESOLVED.value,
                resolution_notes="Declared format contradicts detected file extension types."
            )
            conflicts.append(conf)

        # Check 3: License Conflict (e.g., public domain claim with proprietary restrictions)
        raw_lic = (candidate.license or "").lower()
        if "cc0" in raw_lic or "public domain" in raw_lic:
            if "non-commercial" in desc or "permission required" in desc:
                conf_id = f"CONF-{verification_id[-6:] if len(verification_id) >= 6 else '000000'}-{c_idx:02d}"
                c_idx += 1
                conf = ConflictRecord(
                    conflict_id=conf_id,
                    verification_id=verification_id,
                    candidate_id=candidate.candidate_id,
                    claim_type="LICENSE",
                    field_name="license_rights",
                    source_a="LICENSE_METADATA",
                    value_a=candidate.license,
                    source_b="DESCRIPTION_RESTRICTION",
                    value_b="Non-commercial restrictions mentioned in documentation",
                    severity=ConflictSeverity.CRITICAL.value,
                    resolution_status=ConflictResolution.UNRESOLVED.value,
                    resolution_notes="Open license metadata contradicted by usage restrictions in documentation."
                )
                conflicts.append(conf)

        return conflicts


ConflictDetector = EvidenceConflictDetector
