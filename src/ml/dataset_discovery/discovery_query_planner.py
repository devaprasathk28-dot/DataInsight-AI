"""
Phase 21: Discovery Query Planner.
Transforms a DatasetRequirementSpecification (DRS v1.0) into a structured, deterministic
DiscoveryQueryPlan with multiple query variants, source provenance, and safety limits.
"""

from typing import List, Dict, Any, Optional
import hashlib
from datetime import datetime, timezone

from src.ml.data_requirements.requirement_schema import DatasetRequirementSpecification
from src.ml.dataset_discovery.discovery_schema import DiscoveryQuery, DiscoveryQueryPlan
from src.ml.dataset_discovery.query_expander import QueryExpander


class DiscoveryQueryPlanner:
    """Plans deterministic, multi-variant discovery queries grounded in DRS requirements."""

    @classmethod
    def plan_queries(
        cls,
        drs: DatasetRequirementSpecification,
        providers: Optional[List[str]] = None,
        max_queries_per_provider: int = 5,
        max_results_per_provider: int = 25
    ) -> DiscoveryQueryPlan:
        plan_id = f"PLAN-{drs.requirement_id}-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
        target_providers = [p.lower() for p in (providers or ["huggingface", "kaggle", "openml", "uci"])]

        # Extract core concepts grounded in DRS
        domain = getattr(drs, "domain", "") or ""
        subdomain = getattr(drs, "subdomain", "") or ""
        task_family = getattr(drs, "task_family", "") or ""
        primary_entity = drs.entities[0].entity_name if drs.entities else ""
        target_name = drs.target_requirements.target_name if drs.target_requirements else ""
        primary_modality = drs.modality_requirements.primary_modality if drs.modality_requirements else "TABULAR"
        features = [f.concept for f in drs.features if f.concept]

        neutral_concepts: List[str] = []

        # 1. Primary Problem Concept
        if target_name and primary_entity:
            neutral_concepts.append(f"{primary_entity} {target_name}".strip())
        elif target_name:
            neutral_concepts.append(target_name.strip())
        elif domain and task_family:
            neutral_concepts.append(f"{domain} {task_family.lower()}".strip())

        # 2. Domain + Task Variant
        if domain:
            neutral_concepts.append(f"{domain} {primary_entity}".strip() if primary_entity else domain)

        # 3. Feature Concept Variant
        if features and primary_entity:
            neutral_concepts.append(f"{primary_entity} {features[0]}".strip())
        elif features:
            neutral_concepts.append(features[0].strip())

        # 4. Controlled Synonym Expansions
        for term in [target_name, domain, primary_entity]:
            if term:
                expansions = QueryExpander.expand_concept(term)
                for exp_term, _ in expansions:
                    if exp_term not in neutral_concepts:
                        neutral_concepts.append(exp_term)

        # Clean and deduplicate neutral concepts
        clean_concepts = []
        for c in neutral_concepts:
            c_clean = " ".join(c.replace("/", " ").replace("-", " ").split()).strip()
            if c_clean and c_clean.lower() not in [x.lower() for x in clean_concepts]:
                clean_concepts.append(c_clean)

        # Build queries per provider with provenance
        generated_queries: List[DiscoveryQuery] = []
        q_idx = 1

        for provider in target_providers:
            provider_concept_subset = clean_concepts[:max_queries_per_provider]
            for c_text in provider_concept_subset:
                query_id = f"Q-{drs.requirement_id[-4:] if len(drs.requirement_id) >= 4 else '0000'}-{provider[:2].upper()}-{q_idx:02d}"
                
                # Derive provenance fields
                source_fields = ["entities", "target_requirements"]
                if any(f.lower() in c_text.lower() for f in features):
                    source_fields.append("features")
                if domain.lower() in c_text.lower():
                    source_fields.append("domain")
                if primary_modality.lower() in c_text.lower():
                    source_fields.append("modality_requirements")

                q = DiscoveryQuery(
                    query_id=query_id,
                    provider=provider,
                    query_text=c_text,
                    query_variant="PROBLEM_CONCEPT" if q_idx == 1 else "VARIANT_EXPANSION",
                    generated_from_requirement=drs.requirement_id,
                    source_fields=source_fields,
                    transformation_reason=f"Derived from DRS {drs.requirement_id} concepts: '{c_text}'",
                    filters={"modality": primary_modality} if primary_modality != "TABULAR" else {}
                )
                generated_queries.append(q)
                q_idx += 1

        return DiscoveryQueryPlan(
            plan_id=plan_id,
            requirement_id=drs.requirement_id,
            neutral_concepts=clean_concepts,
            queries=generated_queries,
            max_queries_per_provider=max_queries_per_provider,
            max_results_per_provider=max_results_per_provider
        )
