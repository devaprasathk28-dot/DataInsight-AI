"""
Phase 23: Feature Matcher.
Conservative, evidence-backed matching between DRS feature requirements and verified dataset schema.
CRITICAL RULE: Controlled equivalence only; NO unconstrained LLM guessing or superficial string similarity.
"""

from typing import List, Dict, Any, Tuple, Optional
import re
from src.ml.data_requirements.requirement_schema import FeatureRequirement
from src.ml.dataset_verification.verification_schema import (
    DatasetVerificationRecord, SchemaColumnItem
)
from src.ml.dataset_matching.matching_schema import (
    FeatureEvaluationItem, FeatureMatchType, SemanticMatchMethod,
    RequirementEvaluation, EvaluationStatus, RequirementCategory
)


class FeatureMatcher:
    """Evaluates conceptual feature requirements against verified schema evidence."""

    # Controlled synonyms dictionary for validated ML problem concepts
    CONTROLLED_SYNONYMS: Dict[str, List[str]] = {
        "churn": ["cancellation", "churned", "attrition", "left", "terminated", "inactive"],
        "usage": ["consumption", "volume", "activity", "units", "calls", "minutes", "history", "usage_history"],
        "price": ["cost", "amount", "charge", "fee", "rate", "fare", "payment"],
        "income": ["salary", "earnings", "revenue", "compensation", "wage"],
        "age": ["customer_age", "client_age", "years", "dob"],
        "tenure": ["duration", "length_of_stay", "membership_length", "account_age", "usage_history", "history"],
        "credit_score": ["fico", "credit_rating", "risk_score", "score"],
        "balance": ["current_balance", "account_balance", "outstanding_amount", "debt"],
        "timestamp": ["time", "datetime", "date", "recorded_at", "event_time"],
        "location": ["city", "state", "region", "country", "zipcode", "postal_code", "geo"]
    }

    @classmethod
    def match_features(
        cls,
        feature_requirements: List[FeatureRequirement],
        verification: DatasetVerificationRecord,
        match_id: str
    ) -> Tuple[List[FeatureEvaluationItem], List[RequirementEvaluation]]:
        """
        Conservatively compares conceptual feature requirements with verified dataset columns.
        """
        feature_items: List[FeatureEvaluationItem] = []
        requirement_evaluations: List[RequirementEvaluation] = []

        # Extract verified columns from schema evidence
        verified_columns: List[SchemaColumnItem] = []
        if verification.schema_evidence and verification.schema_evidence.columns:
            verified_columns = verification.schema_evidence.columns

        observed_col_names = [c.name.lower().strip() for c in verified_columns]
        col_name_map = {c.name.lower().strip(): c for c in verified_columns}

        # If schema is completely unavailable/unknown
        schema_status = verification.schema_evidence.status if verification.schema_evidence else "UNVERIFIED"
        schema_evidence_ids = verification.schema_evidence.evidence_ids if verification.schema_evidence else []

        eval_idx = 1
        for freq in feature_requirements:
            req_name = getattr(freq, "feature_name", None) or getattr(freq, "concept", "") or getattr(freq, "concept_name", "") or ""
            req_concept = req_name.lower().strip()
            req_concept_clean = re.sub(r'[^a-z0-9_]', '', req_concept.replace(" ", "_"))

            matched_col: Optional[str] = None
            match_type = FeatureMatchType.NO_MATCH.value
            method = SemanticMatchMethod.NONE.value
            confidence = 1.0
            rationale = ""
            matched_evidence_ids: List[str] = list(schema_evidence_ids)

            if not observed_col_names or schema_status in ("UNVERIFIED", "UNAVAILABLE"):
                match_type = FeatureMatchType.UNKNOWN.value
                rationale = "Dataset schema is unverified or unavailable; feature presence cannot be confirmed."
                eval_status = EvaluationStatus.UNKNOWN.value
            else:
                ID_TOKENS = {"id", "identifier", "key", "guid", "hash", "code", "pk", "fk"}
                DISCRETIZATION_TOKENS = {"group", "bin", "binned", "bracket", "tier", "range", "category", "bucket"}
                ESTIMATION_TOKENS = {"probability", "prob", "score", "prediction", "pred", "estimate", "estimated", "forecast", "likelihood"}
                AGGREGATION_TOKENS = {"count", "total", "sum", "avg", "mean", "min", "max"}

                req_tokens_set = set(req_concept_clean.split("_"))
                req_has_id = bool(req_tokens_set & ID_TOKENS)
                req_has_disc = bool(req_tokens_set & DISCRETIZATION_TOKENS)
                req_has_est = bool(req_tokens_set & ESTIMATION_TOKENS)
                req_has_history = "history" in req_tokens_set or "sequence" in req_tokens_set

                # 1. Exact Match Check (case-insensitive, normalized punctuation/spacing)
                exact_cand = None
                req_alphanumeric = re.sub(r'[^a-z0-9]', '', req_concept)
                for c in observed_col_names:
                    c_alphanumeric = re.sub(r'[^a-z0-9]', '', c)
                    if req_concept_clean == c or (req_alphanumeric and req_alphanumeric == c_alphanumeric):
                        exact_cand = c
                        break

                if exact_cand:
                    matched_col = exact_cand
                    match_type = FeatureMatchType.EXACT_MATCH.value
                    rationale = f"Exact column name match '{matched_col}' observed in verified schema."
                    eval_status = EvaluationStatus.SATISFIED.value
                else:
                    # 2. Explicit Documentation Evidence Check
                    doc_matched_col = None
                    if (verification.documentation_evidence and 
                        verification.documentation_evidence.excerpt_bounded):
                        doc_text = verification.documentation_evidence.excerpt_bounded.lower()
                        req_tokens = [t for t in re.split(r'[^a-z0-9]', req_concept) if len(t) > 2]
                        for c in observed_col_names:
                            if c in doc_text and any(t in doc_text for t in req_tokens):
                                doc_matched_col = c
                                break

                    if doc_matched_col:
                        matched_col = doc_matched_col
                        match_type = FeatureMatchType.SEMANTIC_MATCH.value
                        method = SemanticMatchMethod.EXPLICIT_DOCUMENTATION.value
                        confidence = 0.90
                        rationale = (
                            f"Verified documentation evidence explicitly links column '{matched_col}' "
                            f"to concept '{req_name}'."
                        )
                        eval_status = EvaluationStatus.SATISFIED.value
                        if verification.documentation_evidence.evidence_ids:
                            matched_evidence_ids.extend(verification.documentation_evidence.evidence_ids)
                    else:
                        # 3. Controlled Synonym Semantic Match Check (Token-level matching with semantic guardrails)
                        synonym_found = None
                        for key, syns in cls.CONTROLLED_SYNONYMS.items():
                            all_syns_set = set([key] + syns)
                            if (req_tokens_set & all_syns_set) or (req_concept_clean in all_syns_set):
                                for col in observed_col_names:
                                    col_tokens = set(col.split("_"))
                                    col_has_id = bool(col_tokens & ID_TOKENS)
                                    col_has_disc = bool(col_tokens & DISCRETIZATION_TOKENS)
                                    col_has_est = bool(col_tokens & ESTIMATION_TOKENS)
                                    col_has_count = bool(col_tokens & AGGREGATION_TOKENS)

                                    # Guardrail: Never synonym-match an ID column to a substantive concept
                                    if col_has_id and not req_has_id:
                                        continue
                                    # Guardrail: Never synonym-match a discretized group/bin or estimation prob/score as direct equivalent
                                    if (col_has_disc and not req_has_disc) or (col_has_est and not req_has_est):
                                        continue
                                    # Guardrail: Never synonym-match a scalar count to a history requirement
                                    if req_has_history and col_has_count:
                                        continue

                                    if (col in all_syns_set) or (col_tokens & all_syns_set):
                                        synonym_found = (col, key)
                                        break
                            if synonym_found:
                                break

                        if synonym_found:
                            matched_col = synonym_found[0]
                            match_type = FeatureMatchType.SEMANTIC_MATCH.value
                            method = SemanticMatchMethod.CONTROLLED_SYNONYM.value
                            confidence = 0.85
                            rationale = (
                                f"Verified column '{matched_col}' matches requirement concept '{req_name}' "
                                f"via controlled domain terminology dictionary."
                            )
                            eval_status = EvaluationStatus.SATISFIED.value
                        else:
                            # 4. Partial Match Check (e.g. usage_totals vs monthly_usage, age_group vs customer_age)
                            partial_cand = None
                            stopwords = {"", "total", "amount", "data", "value", "customer", "user", "client", "account", "record", "flag", "is", "num", "no", "item", "agent"}
                            for c in observed_col_names:
                                clean_c = c.lower().strip()
                                c_tokens = set(clean_c.split("_"))

                                # Guardrail: Disqualify pure ID columns from matching non-ID concepts as partial match
                                if (c_tokens & ID_TOKENS) and not req_has_id:
                                    continue

                                # Substring match (must not be purely entity/stopwords)
                                req_parts = [t for t in req_concept_clean.split("_") if t not in stopwords and len(t) > 2]
                                col_parts = [t for t in clean_c.split("_") if t not in stopwords and len(t) > 2]
                                if (req_concept_clean in clean_c or clean_c in req_concept_clean) and len(clean_c) > 3 and req_parts and col_parts:
                                    if any(rp in clean_c or cp in req_concept_clean for rp in req_parts for cp in col_parts):
                                        partial_cand = c
                                        break

                                # Significant token overlap excluding generic entity modifiers
                                req_tokens = {t for t in re.split(r'[^a-z0-9]+', req_concept) if t not in stopwords and len(t) > 2}
                                col_tokens = {t for t in re.split(r'[^a-z0-9]+', clean_c) if t not in stopwords and len(t) > 2}
                                if req_tokens and col_tokens and (req_tokens & col_tokens):
                                    partial_cand = c
                                    break

                            if partial_cand:
                                matched_col = partial_cand
                                match_type = FeatureMatchType.PARTIAL_MATCH.value
                                confidence = 0.65
                                rationale = f"Partial match '{matched_col}' found for concept '{req_name}'."
                                eval_status = EvaluationStatus.PARTIALLY_SATISFIED.value
                            else:
                                match_type = FeatureMatchType.NO_MATCH.value
                                matched_col = None
                                rationale = f"No corresponding column found in verified dataset schema for feature '{req_name}'."
                                eval_status = EvaluationStatus.NOT_SATISFIED.value

            # Build FeatureEvaluationItem
            item = FeatureEvaluationItem(
                feature_id=freq.feature_id,
                requirement_concept=req_name,
                dataset_column_matched=matched_col,
                match_type=match_type,
                semantic_match_method=method,
                confidence=confidence,
                rationale=rationale,
                evidence_ids=matched_evidence_ids
            )
            feature_items.append(item)

            # Build RequirementEvaluation for this feature
            is_blocking = (getattr(freq, "requiredness", "USEFUL") == "REQUIRED")
            req_eval = RequirementEvaluation(
                evaluation_id=f"EVAL-FEAT-{eval_idx:03d}",
                requirement_key=f"feature.{freq.feature_id}",
                requirement_category=RequirementCategory.FEATURES.value,
                requirement_value=freq.feature_name,
                dataset_value=matched_col or "NONE",
                evaluation_status=eval_status,
                is_blocking=is_blocking,
                requiredness=freq.requiredness,
                confidence=confidence,
                rationale=rationale,
                evidence_ids=matched_evidence_ids,
                unknown_reason="Schema not inspected" if eval_status == EvaluationStatus.UNKNOWN.value else None
            )
            requirement_evaluations.append(req_eval)
            eval_idx += 1

        return feature_items, requirement_evaluations
