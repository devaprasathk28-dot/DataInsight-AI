"""
Phase 24: Join Key Analyzer.
Evaluates evidence-based join key compatibility, key classification,
datatype safety, cardinality risks, and relationship validity between dataset candidates.
CRITICAL RULES:
- id ↔ id MUST NOT automatically establish a join.
- customer_id ↔ account_id MUST NOT automatically become a verified join without documentation.
- Different datatypes must NOT be silently cast.
- Many-to-many risks must be explicitly surfaced.
"""

from typing import List, Dict, Any, Optional, Tuple
import re
from src.ml.dataset_verification.verification_schema import (
    DatasetVerificationRecord, SchemaColumnItem
)
from src.ml.dataset_bundle.bundle_schema import (
    JoinKeyEvaluation, JoinKeyMatchType, JoinCardinality, JoinRiskType
)


class JoinKeyAnalyzer:
    """Analyzes schema columns and verification evidence for valid, safe join keys."""

    GENERIC_ID_NAMES = {"id", "idx", "index", "key", "pk", "fk", "num", "code", "no"}

    # Standard entity identifier patterns that carry domain-specific semantics
    DOMAIN_ENTITY_KEY_PATTERNS = {
        "customer_id", "client_id", "user_id", "account_id", "patient_id",
        "device_id", "session_id", "transaction_id", "order_id", "product_id",
        "store_id", "vehicle_id", "vin", "zipcode", "postal_code", "country_code",
        "iso_code", "fips_code", "isin", "cusip", "ticker", "ip_address"
    }

    @classmethod
    def analyze_pairwise_keys(
        cls,
        ver_a: DatasetVerificationRecord,
        ver_b: DatasetVerificationRecord
    ) -> List[JoinKeyEvaluation]:
        """
        Discovers and evaluates candidate join keys between two verified datasets.
        """
        cols_a: List[SchemaColumnItem] = []
        if ver_a.schema_evidence and ver_a.schema_evidence.columns:
            cols_a = ver_a.schema_evidence.columns

        cols_b: List[SchemaColumnItem] = []
        if ver_b.schema_evidence and ver_b.schema_evidence.columns:
            cols_b = ver_b.schema_evidence.columns

        # If schema evidence is absent in either candidate, keys remain UNKNOWN
        if not cols_a or not cols_b:
            return [
                JoinKeyEvaluation(
                    source_column="UNKNOWN",
                    target_column="UNKNOWN",
                    match_type=JoinKeyMatchType.UNKNOWN.value,
                    cardinality=JoinCardinality.UNKNOWN.value,
                    confidence=0.0,
                    rationale="Schema evidence unavailable for one or both candidates; join keys cannot be established.",
                    risks=[JoinRiskType.UNVERIFIED_RELATIONSHIP.value]
                )
            ]

        evaluations: List[JoinKeyEvaluation] = []
        doc_a = (ver_a.documentation_evidence.excerpt_bounded or "").lower() if ver_a.documentation_evidence else ""
        doc_b = (ver_b.documentation_evidence.excerpt_bounded or "").lower() if ver_b.documentation_evidence else ""
        combined_docs = f"{doc_a} {doc_b}"

        # Compare column pairs
        for ca in cols_a:
            name_a = ca.name.lower().strip()
            clean_a = re.sub(r'[^a-z0-9_]', '', name_a)
            type_a = (ca.data_type or "UNKNOWN").upper()

            for cb in cols_b:
                name_b = cb.name.lower().strip()
                clean_b = re.sub(r'[^a-z0-9_]', '', name_b)
                type_b = (cb.data_type or "UNKNOWN").upper()

                # Rule 1: id ↔ id alone is NOT sufficient evidence
                if clean_a in cls.GENERIC_ID_NAMES and clean_b in cls.GENERIC_ID_NAMES:
                    # Generic ID vs Generic ID without explicit entity context
                    # Check if documentation explicitly connects them
                    if "foreign key" in combined_docs or ("join" in combined_docs and clean_a in combined_docs):
                        evaluations.append(
                            cls._build_evaluation(
                                ca, cb, ver_a, ver_b,
                                match_type=JoinKeyMatchType.DOCUMENTED_RELATIONSHIP.value,
                                confidence=0.85,
                                rationale=f"Generic key '{ca.name}' ↔ '{cb.name}' supported by explicit documentation foreign key declaration."
                            )
                        )
                    else:
                        evaluations.append(
                            cls._build_evaluation(
                                ca, cb, ver_a, ver_b,
                                match_type=JoinKeyMatchType.POSSIBLE_KEY.value,
                                confidence=0.30,
                                rationale=f"Generic identifier '{ca.name}' ↔ '{cb.name}' lacks domain entity context. Cannot assume semantic equivalence without foreign key documentation.",
                                extra_risks=[JoinRiskType.SEMANTIC_KEY_UNCERTAIN.value, JoinRiskType.UNVERIFIED_RELATIONSHIP.value]
                            )
                        )
                    continue

                # Rule 2: Exact Key Match (e.g. customer_id ↔ customer_id)
                if clean_a == clean_b and (clean_a in cls.DOMAIN_ENTITY_KEY_PATTERNS or "_id" in clean_a or "_code" in clean_a or clean_a in ("vin", "zipcode", "country")):
                    evaluations.append(
                        cls._build_evaluation(
                            ca, cb, ver_a, ver_b,
                            match_type=JoinKeyMatchType.EXACT_KEY_MATCH.value,
                            confidence=0.95,
                            rationale=f"Exact domain entity identifier match '{ca.name}' ↔ '{cb.name}' observed across verified schemas."
                        )
                    )
                    continue

                # Rule 3: Documented foreign key relationship
                if (clean_a in combined_docs and clean_b in combined_docs and 
                    ("foreign key" in combined_docs or "references" in combined_docs or "linked by" in combined_docs or "join on" in combined_docs)):
                    evaluations.append(
                        cls._build_evaluation(
                            ca, cb, ver_a, ver_b,
                            match_type=JoinKeyMatchType.DOCUMENTED_RELATIONSHIP.value,
                            confidence=0.90,
                            rationale=f"Documented relationship explicitly links column '{ca.name}' in candidate A to '{cb.name}' in candidate B."
                        )
                    )
                    continue

                # Rule 4: Semantic key match (e.g. client_id ↔ customer_id, cust_id ↔ customer_id)
                if cls._is_semantic_key_match(clean_a, clean_b):
                    evaluations.append(
                        cls._build_evaluation(
                            ca, cb, ver_a, ver_b,
                            match_type=JoinKeyMatchType.SEMANTIC_KEY_MATCH.value,
                            confidence=0.80,
                            rationale=f"Semantic identifier alignment '{ca.name}' ↔ '{cb.name}' via controlled entity key mapping."
                        )
                    )
                    continue

                # Rule 5: Dissimilar keys (e.g. customer_id vs account_id) without doc
                if ("_id" in clean_a and "_id" in clean_b) and clean_a != clean_b:
                    # Different entity prefixes -> POSSIBLE_KEY only, flagged with uncertainty
                    evaluations.append(
                        cls._build_evaluation(
                            ca, cb, ver_a, ver_b,
                            match_type=JoinKeyMatchType.POSSIBLE_KEY.value,
                            confidence=0.35,
                            rationale=f"Distinct entity identifiers '{ca.name}' and '{cb.name}' cannot be assumed equivalent without explicit schema foreign-key evidence.",
                            extra_risks=[JoinRiskType.SEMANTIC_KEY_UNCERTAIN.value, JoinRiskType.UNVERIFIED_RELATIONSHIP.value]
                        )
                    )
                    continue

                # Rule 6: Identical non-identifier attribute column names (e.g. tag ↔ tag, category ↔ category)
                if clean_a == clean_b:
                    evaluations.append(
                        cls._build_evaluation(
                            ca, cb, ver_a, ver_b,
                            match_type=JoinKeyMatchType.POSSIBLE_KEY.value,
                            confidence=0.40,
                            rationale=f"Matching attribute column '{ca.name}' ↔ '{cb.name}' observed. Not an established primary identifier; potential many-to-many relationship.",
                            extra_risks=[JoinRiskType.MANY_TO_MANY_RISK.value, JoinRiskType.SEMANTIC_KEY_UNCERTAIN.value]
                        )
                    )
                    continue

        # Filter and prioritize evaluations
        valid_keys = [e for e in evaluations if e.match_type in (
            JoinKeyMatchType.EXACT_KEY_MATCH.value,
            JoinKeyMatchType.DOCUMENTED_RELATIONSHIP.value,
            JoinKeyMatchType.SEMANTIC_KEY_MATCH.value
        )]
        if valid_keys:
            return valid_keys

        possible_keys = [e for e in evaluations if e.match_type == JoinKeyMatchType.POSSIBLE_KEY.value]
        if possible_keys:
            return possible_keys[:3]

        return [
            JoinKeyEvaluation(
                source_column="NONE",
                target_column="NONE",
                match_type=JoinKeyMatchType.NO_KEY.value,
                cardinality=JoinCardinality.UNKNOWN.value,
                confidence=0.0,
                rationale="Verified schemas analyzed; no join keys or shared domain entity identifiers discovered.",
                risks=[]
            )
        ]

    @classmethod
    def _is_semantic_key_match(cls, clean_a: str, clean_b: str) -> bool:
        """Evaluates whether two column names represent a controlled semantic identifier pair."""
        aliases = [
            ({"customer_id", "client_id", "cust_id", "customerid", "clientid"}, "customer"),
            ({"user_id", "account_id", "userid", "accountid"}, "user_account"),
            ({"product_id", "item_id", "sku", "productid", "itemid"}, "product"),
            ({"postal_code", "zipcode", "zip_code", "zip"}, "postal"),
            ({"country_code", "iso_country", "country_iso", "country"}, "country")
        ]
        for alias_set, _ in aliases:
            if clean_a in alias_set and clean_b in alias_set and clean_a != clean_b:
                return True
        return False

    @classmethod
    def _build_evaluation(
        cls,
        ca: SchemaColumnItem,
        cb: SchemaColumnItem,
        ver_a: DatasetVerificationRecord,
        ver_b: DatasetVerificationRecord,
        match_type: str,
        confidence: float,
        rationale: str,
        extra_risks: Optional[List[str]] = None
    ) -> JoinKeyEvaluation:
        """Constructs a detailed JoinKeyEvaluation with datatype compatibility and cardinality risks."""
        type_a = (ca.data_type or "UNKNOWN").upper()
        type_b = (cb.data_type or "UNKNOWN").upper()

        datatypes_compatible = False
        risks: List[str] = list(extra_risks or [])

        # Datatype compatibility check
        if type_a == type_b and type_a != "UNKNOWN":
            datatypes_compatible = True
        elif {type_a, type_b}.issubset({"INT", "INTEGER", "BIGINT", "SMALLINT"}):
            datatypes_compatible = True
        elif {type_a, type_b}.issubset({"STRING", "TEXT", "VARCHAR"}):
            datatypes_compatible = True
        elif {type_a, type_b}.issubset({"FLOAT", "DOUBLE", "NUMERIC", "DECIMAL"}):
            datatypes_compatible = True
        else:
            datatypes_compatible = False
            risks.append(JoinRiskType.TYPE_MISMATCH.value)

        # Nullability risk
        if getattr(ca, "nullable", True) or getattr(cb, "nullable", True):
            risks.append(JoinRiskType.NULL_KEY_RISK.value)

        # Cardinality Analysis
        unique_a = getattr(ca, "unique_count", None)
        total_a = ver_a.format_size.row_count if ver_a.format_size else None
        is_pk_a = (unique_a is not None and total_a is not None and unique_a == total_a) or getattr(ca, "is_primary_key", False)

        unique_b = getattr(cb, "unique_count", None)
        total_b = ver_b.format_size.row_count if ver_b.format_size else None
        is_pk_b = (unique_b is not None and total_b is not None and unique_b == total_b) or getattr(cb, "is_primary_key", False)

        if is_pk_a and is_pk_b:
            cardinality = JoinCardinality.ONE_TO_ONE.value
        elif is_pk_a and not is_pk_b:
            cardinality = JoinCardinality.ONE_TO_MANY.value
        elif not is_pk_a and is_pk_b:
            cardinality = JoinCardinality.MANY_TO_ONE.value
        elif total_a is not None and total_b is not None and not is_pk_a and not is_pk_b:
            cardinality = JoinCardinality.MANY_TO_MANY.value
            risks.append(JoinRiskType.MANY_TO_MANY_RISK.value)
            risks.append(JoinRiskType.DUPLICATE_KEY_RISK.value)
        else:
            cardinality = JoinCardinality.UNKNOWN.value
            risks.append(JoinRiskType.MANY_TO_MANY_RISK.value)

        # Collect evidence IDs
        ev_ids: List[str] = []
        if ver_a.schema_evidence and ver_a.schema_evidence.evidence_ids:
            ev_ids.extend(ver_a.schema_evidence.evidence_ids)
        if ver_b.schema_evidence and ver_b.schema_evidence.evidence_ids:
            ev_ids.extend(ver_b.schema_evidence.evidence_ids)

        return JoinKeyEvaluation(
            source_column=ca.name,
            target_column=cb.name,
            match_type=match_type,
            source_datatype=type_a,
            target_datatype=type_b,
            datatypes_compatible=datatypes_compatible,
            cardinality=cardinality,
            confidence=confidence,
            rationale=rationale,
            evidence_ids=list(set(ev_ids)),
            risks=list(set(risks))
        )
