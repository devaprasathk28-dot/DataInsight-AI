"""
Phase 21: Discovery Executor.
Orchestrates multi-source dataset discovery from a DatasetRequirementSpecification.
Gathers candidates, enforces timeouts and rate limits, handles partial failures gracefully,
normalizes and deduplicates candidates, and produces a complete DiscoverySession.
"""

from typing import List, Dict, Any, Optional
import time
from datetime import datetime, timezone

from src.ml.data_requirements.requirement_schema import DatasetRequirementSpecification
from src.ml.dataset_discovery.discovery_schema import (
    DiscoverySession, DiscoveryStatus, DatasetDiscoveryCandidate,
    DiscoveryQuery, ProviderError
)
from src.ml.dataset_discovery.discovery_query_planner import DiscoveryQueryPlanner
from src.ml.dataset_discovery.provider_registry import DatasetSourceRegistry
from src.ml.dataset_discovery.deduplication_engine import DeduplicationEngine
from src.ml.dataset_discovery.cache_manager import DiscoveryCacheManager
from src.ml.dataset_discovery.rate_limit_manager import RateLimitManager
from src.ml.dataset_discovery.error_handler import ErrorHandler


class DiscoveryExecutor:
    """Orchestrates end-to-end multi-source dataset discovery."""

    def __init__(
        self,
        registry: Optional[DatasetSourceRegistry] = None,
        cache_manager: Optional[DiscoveryCacheManager] = None,
        offline_mode: bool = False
    ):
        self.offline_mode = offline_mode
        self.registry = registry or DatasetSourceRegistry(offline_mode=offline_mode)
        self.cache_manager = cache_manager or DiscoveryCacheManager()
        self.rate_limiter = RateLimitManager()

    def execute_discovery(
        self,
        drs: DatasetRequirementSpecification,
        discovery_id: str,
        providers: Optional[List[str]] = None,
        max_results_per_provider: int = 25,
        max_queries_per_provider: int = 5,
        use_cache: bool = True
    ) -> DiscoverySession:
        """
        Executes discovery workflow:
        DRS -> Query Planning -> Provider Execution -> Normalization -> Deduplication -> DiscoverySession
        """
        start_time = datetime.now(timezone.utc)
        active_providers = self.registry.list_enabled_providers(providers)

        # 1. Generate Discovery Query Plan
        provider_ids = [p.provider_id for p in active_providers]
        plan = DiscoveryQueryPlanner.plan_queries(
            drs=drs,
            providers=provider_ids,
            max_queries_per_provider=max_queries_per_provider,
            max_results_per_provider=max_results_per_provider
        )

        all_candidates: List[DatasetDiscoveryCandidate] = []
        executed_queries: List[DiscoveryQuery] = []
        errors: List[ProviderError] = []

        providers_succeeded = set()
        providers_failed = set()
        provider_statuses: Dict[str, str] = {}

        # 2. Execute Queries across Providers with Isolation
        for query in plan.queries:
            provider = self.registry.get_provider(query.provider)
            if not provider:
                continue

            q_start = time.time()
            try:
                # Check Cache
                cached_res = None
                if use_cache:
                    cached_res = self.cache_manager.get(query.provider, query.query_text, query.filters)

                if cached_res is not None:
                    candidates = cached_res
                else:
                    # Pace request & execute
                    self.rate_limiter.pace_request(query.provider)
                    candidates = RateLimitManager.execute_with_retry(
                        lambda: provider.search(
                            query=query,
                            max_results=max_results_per_provider
                        )
                    )
                    if use_cache:
                        self.cache_manager.set(query.provider, query.query_text, candidates, query.filters)

                duration_ms = (time.time() - q_start) * 1000.0
                query.executed = True
                query.result_count = len(candidates)
                query.execution_duration_ms = round(duration_ms, 2)
                executed_queries.append(query)

                all_candidates.extend(candidates)
                providers_succeeded.add(query.provider)
                provider_statuses[query.provider] = "SUCCESS"

            except Exception as exc:
                duration_ms = (time.time() - q_start) * 1000.0
                query.executed = True
                query.error = str(exc)
                query.execution_duration_ms = round(duration_ms, 2)
                executed_queries.append(query)

                prov_err = ErrorHandler.handle_exception(query.provider, exc, query.query_id)
                errors.append(prov_err)
                providers_failed.add(query.provider)
                provider_statuses[query.provider] = prov_err.error_type

        # 3. Deduplicate Discovered Candidates
        unique_candidates, duplicate_count = DeduplicationEngine.deduplicate(all_candidates)

        # 4. Resolve Aggregate Session Status
        req_providers = set(provider_ids)
        if len(providers_succeeded) == len(req_providers) and len(unique_candidates) > 0:
            status = DiscoveryStatus.SUCCESS.value
            message = f"Discovered {len(unique_candidates)} unique candidate datasets across {len(providers_succeeded)} providers."
        elif len(providers_succeeded) > 0 and len(unique_candidates) > 0:
            status = DiscoveryStatus.PARTIAL_SUCCESS.value
            message = f"Discovered {len(unique_candidates)} unique candidates ({len(providers_succeeded)}/{len(req_providers)} providers succeeded)."
        elif len(all_candidates) == 0 and len(providers_succeeded) > 0:
            status = DiscoveryStatus.NO_RESULTS.value
            message = "No candidates were discovered from the configured sources."
        else:
            status = DiscoveryStatus.FAILED.value
            message = "Discovery failed across all requested providers."

        completed_time = datetime.now(timezone.utc)

        return DiscoverySession(
            schema_version="1.0",
            discovery_id=discovery_id,
            requirement_id=drs.requirement_id,
            started_at=start_time.isoformat(),
            completed_at=completed_time.isoformat(),
            status=status,
            message=message,
            providers_requested=provider_ids,
            providers_succeeded=list(providers_succeeded),
            providers_failed=list(providers_failed),
            provider_statuses=provider_statuses,
            query_count=len(executed_queries),
            candidate_count=len(all_candidates),
            unique_candidate_count=len(unique_candidates),
            duplicate_count=duplicate_count,
            errors=errors,
            configuration_snapshot={
                "max_results_per_provider": max_results_per_provider,
                "max_queries_per_provider": max_queries_per_provider,
                "use_cache": use_cache,
                "offline_mode": self.offline_mode
            },
            candidates=unique_candidates,
            queries=executed_queries
        )
