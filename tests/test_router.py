"""Sanity tests for routing strategies and the prefix-cache simulator."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kv_prefix_router import (
    Cluster,
    PrefixRouter,
    RandomRouter,
    RoundRobinRouter,
    LeastLoadedRouter,
    generate_workload,
    simulate,
)
from kv_prefix_router.workload import WorkloadSpec
from kv_prefix_router.worker import Worker, BLOCK_SIZE


def test_block_chain_repeated_prefix_hits_cache():
    w = Worker(0, capacity_blocks=64)
    spec = WorkloadSpec(n_templates=1, prefix_len_range=(160, 160),
                        tail_len_range=(8, 8), seed=1)
    reqs = generate_workload(2, spec)
    first = w.serve(reqs[0])
    second = w.serve(reqs[1])
    assert first == 0, "first request must miss"
    assert second == reqs[1].prefix_len, "second request must fully hit"


def test_prefix_router_pins_template_to_one_worker():
    spec = WorkloadSpec(n_templates=4, prefix_len_range=(128, 128),
                        tail_len_range=(8, 8), seed=2, zipf_skew=0.0)
    reqs = generate_workload(200, spec)
    cluster = Cluster.with_workers(8, capacity_blocks=64)
    router = PrefixRouter()

    by_template = {}
    for r in reqs:
        idx = router.route(r, cluster)
        by_template.setdefault(r.prefix_id, set()).add(idx)
    for tid, idxs in by_template.items():
        assert len(idxs) == 1, f"template {tid} routed to multiple workers: {idxs}"


def test_prefix_router_beats_round_robin_on_cache_hits():
    spec = WorkloadSpec(seed=3)
    reqs = generate_workload(2000, spec)

    rr = simulate(reqs, Cluster.with_workers(8, capacity_blocks=64), RoundRobinRouter())
    pr = simulate(reqs, Cluster.with_workers(8, capacity_blocks=64), PrefixRouter())

    assert pr.cache_hit_rate > rr.cache_hit_rate
    assert pr.recomputed_prefix_tokens < rr.recomputed_prefix_tokens


def test_all_routers_serve_every_request():
    spec = WorkloadSpec(seed=4)
    reqs = generate_workload(500, spec)
    for router in (RoundRobinRouter(), RandomRouter(seed=7),
                   LeastLoadedRouter(), PrefixRouter()):
        result = simulate(reqs, Cluster.with_workers(4, capacity_blocks=32), router)
        assert sum(result.per_worker_served) == len(reqs)


if __name__ == "__main__":
    test_block_chain_repeated_prefix_hits_cache()
    test_prefix_router_pins_template_to_one_worker()
    test_prefix_router_beats_round_robin_on_cache_hits()
    test_all_routers_serve_every_request()
    print("ok")
