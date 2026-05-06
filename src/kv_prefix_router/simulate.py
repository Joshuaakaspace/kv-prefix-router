"""Run a workload through a cluster + router and collect metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from .router import Router
from .worker import Cluster
from .workload import Request


@dataclass
class SimulationResult:
    router_name: str
    n_workers: int
    n_requests: int
    total_prefix_tokens: int
    cached_prefix_tokens: int
    recomputed_prefix_tokens: int
    tail_tokens: int
    per_worker_served: List[int] = field(default_factory=list)
    per_worker_cached: List[int] = field(default_factory=list)
    per_worker_recomputed: List[int] = field(default_factory=list)

    @property
    def cache_hit_rate(self) -> float:
        if self.total_prefix_tokens == 0:
            return 0.0
        return self.cached_prefix_tokens / self.total_prefix_tokens

    @property
    def total_compute_tokens(self) -> int:
        """Tokens that actually have to be processed by an attention pass."""
        return self.recomputed_prefix_tokens + self.tail_tokens

    @property
    def load_imbalance(self) -> float:
        """max(served) / mean(served). 1.0 is perfect balance."""
        if not self.per_worker_served:
            return 0.0
        mean = sum(self.per_worker_served) / len(self.per_worker_served)
        if mean == 0:
            return 0.0
        return max(self.per_worker_served) / mean

    def as_dict(self) -> Dict:
        return {
            "router": self.router_name,
            "workers": self.n_workers,
            "requests": self.n_requests,
            "cache_hit_rate": round(self.cache_hit_rate, 4),
            "total_prefix_tokens": self.total_prefix_tokens,
            "cached_prefix_tokens": self.cached_prefix_tokens,
            "recomputed_prefix_tokens": self.recomputed_prefix_tokens,
            "tail_tokens": self.tail_tokens,
            "total_compute_tokens": self.total_compute_tokens,
            "load_imbalance": round(self.load_imbalance, 3),
        }


def simulate(
    requests: List[Request],
    cluster: Cluster,
    router: Router,
) -> SimulationResult:
    for req in requests:
        idx = router.route(req, cluster)
        cluster[idx].serve(req)

    workers = cluster.workers
    return SimulationResult(
        router_name=router.name,
        n_workers=len(workers),
        n_requests=len(requests),
        total_prefix_tokens=sum(r.prefix_len for r in requests),
        cached_prefix_tokens=sum(w.cached_prefix_tokens for w in workers),
        recomputed_prefix_tokens=sum(w.recomputed_prefix_tokens for w in workers),
        tail_tokens=sum(w.tail_tokens for w in workers),
        per_worker_served=[w.served for w in workers],
        per_worker_cached=[w.cached_prefix_tokens for w in workers],
        per_worker_recomputed=[w.recomputed_prefix_tokens for w in workers],
    )
