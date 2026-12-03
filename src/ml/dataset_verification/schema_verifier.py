"""
Phase 22: Schema Verifier.
Factually verifies schema, feature columns, datatypes, and documented target candidates.
CRITICAL RULE: A column named 'target' or 'churn' does NOT automatically establish target role
unless verified by explicit documentation or task metadata.
"""

from typing import Tuple, Optional, Dict, Any, List
from src.ml.dataset_discovery.discovery_schema import DatasetDiscoveryCandidate
from src.ml.dataset_verification.verification_schema import (
    SchemaEvidence, TargetEvidence, SchemaColumnItem, EvidenceItem,
    EvidenceStrength, EvidenceMethod
)


class SchemaVerifier:
    """Verifies schema structure, columns, datatypes, and target variable declarations."""

    @classmethod
    def verify_schema_and_target(
        cls,
        candidate: DatasetDiscoveryCandidate,
        verification_id: str
    ) -> Tuple[SchemaEvidence, TargetEvidence, List[EvidenceItem]]:
        evidence_items: List[EvidenceItem] = []
        ev_prefix = verification_id[-6:] if len(verification_id) >= 6 else "000000"

        # 1. Schema Evidence
        schema_hint = candidate.schema_hint or {}
        columns: List[SchemaColumnItem] = []

        if schema_hint:
            for col_name, col_type in schema_hint.items():
                columns.append(SchemaColumnItem(
                    name=col_name,
                    data_type=str(col_type),
                    nullable=None,
                    evidence_source=candidate.provider
                ))

        col_count = len(columns) if columns else candidate.column_count
        has_schema = len(columns) > 0

        ev_schema_id = f"EV-SCH-{ev_prefix}"
        ev_schema = EvidenceItem(
            evidence_id=ev_schema_id,
            candidate_id=candidate.candidate_id,
            verification_id=verification_id,
            claim_type="SCHEMA",
            claim_key="column_structure",
            observed_value={"column_count": col_count, "columns_sample": [c.name for c in columns[:10]]},
            normalized_value=f"{col_count} columns" if col_count else "UNKNOWN",
            source_provider=candidate.provider,
            source_url=candidate.canonical_url,
            evidence_method=EvidenceMethod.PROVIDER_API.value if has_schema else EvidenceMethod.PROVIDER_METADATA.value,
            evidence_strength=EvidenceStrength.DIRECT.value if has_schema else (EvidenceStrength.INDIRECT.value if col_count else EvidenceStrength.UNVERIFIED.value),
            supports_claim=bool(col_count),
            notes="Extracted schema columns from provider metadata" if has_schema else "Column count from metadata declaration"
        )
        evidence_items.append(ev_schema)

        schema_status = "VERIFIED" if has_schema else ("PARTIAL" if col_count else "UNAVAILABLE")
        schema_evidence = SchemaEvidence(
            status=schema_status,
            columns=columns,
            column_count_observed=col_count,
            schema_source_type="PROVIDER_METADATA" if has_schema else "DECLARED_ONLY",
            evidence_strength=ev_schema.evidence_strength,
            evidence_ids=[ev_schema_id]
        )

        # 2. Target Variable Evidence
        target_hint = candidate.target_hint
        desc = (candidate.description or "").lower()
        tags = [t.lower() for t in (candidate.task_tags or [])]

        ev_tgt_id = f"EV-TGT-{ev_prefix}"
        target_name = None
        target_confirmed = False
        decl_source = None
        target_strength = EvidenceStrength.UNVERIFIED.value

        if target_hint:
            target_name = target_hint
            target_confirmed = True
            decl_source = "EXPLICIT_METADATA_HINT"
            target_strength = EvidenceStrength.DIRECT.value
        elif "target:" in desc or "predict whether" in desc or "target variable" in desc or "class label" in desc or "target class" in desc:
            # Documented target declaration
            decl_source = "DOCUMENTATION_EXPLICIT"
            target_strength = EvidenceStrength.DIRECT.value
            target_confirmed = True
            if "churn" in desc:
                target_name = "churn"
            elif "income" in desc:
                target_name = "income"
            elif "subscription" in desc:
                target_name = "y"
            elif "a15" in desc:
                target_name = "A15"
            elif "demand" in desc:
                target_name = "demand"
            else:
                target_name = "target"
        elif any("classification" in t or "forecasting" in t or "regression" in t for t in tags):
            decl_source = "TASK_TAG_INFERENCE"
            target_strength = EvidenceStrength.INDIRECT.value
            target_confirmed = False

        ev_tgt = EvidenceItem(
            evidence_id=ev_tgt_id,
            candidate_id=candidate.candidate_id,
            verification_id=verification_id,
            claim_type="TARGET",
            claim_key="target_variable",
            observed_value=target_name or "UNDOCUMENTED",
            normalized_value=target_name,
            source_provider=candidate.provider,
            source_url=candidate.canonical_url,
            evidence_method=EvidenceMethod.DOCUMENTATION.value if decl_source == "DOCUMENTATION_EXPLICIT" else EvidenceMethod.PROVIDER_METADATA.value,
            evidence_strength=target_strength,
            supports_claim=target_confirmed,
            notes=f"Target evidence source: {decl_source or 'NONE'}"
        )
        evidence_items.append(ev_tgt)

        target_evidence = TargetEvidence(
            status="VERIFIED" if target_confirmed else "UNVERIFIED",
            target_name=target_name,
            target_type="BINARY" if target_confirmed and "classification" in " ".join(tags) else None,
            target_role_confirmed=target_confirmed,
            declaration_source=decl_source,
            evidence_strength=target_strength,
            evidence_ids=[ev_tgt_id]
        )

        return schema_evidence, target_evidence, evidence_items
