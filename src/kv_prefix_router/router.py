"""Routing strategies.

A Router takes a request and the current cluster state and returns the index
of the worker that should handle the request. The four strategies cover the
realistic spectrum:

- RoundRobinRouter: spreads load evenly, ignores cache locality. This is what
  most off-the-shelf load balancers (HAProxy, AWS ALB) do by default.
- RandomRouter:     statistical baseline; useful as a sanity check.
- LeastLoadedRouter: classic balancing on outstanding work, still cache-blind.
- PrefixRouter:     consistent hash on the first block of the prefix. Two
                    requests with the same template land on the same worker,
                    so the second request enjoys a near-100% cache hit.
"""

from __future__ import annotations

import itertools
import random
from typing import Protocol

from .worker import Cluster, BLOCK_SIZE
from .workload import Request


class Router(Protocol):
    name: str

    def route(self, req: Request, cluster: Cluster) -> int: ...


class RoundRobinRouter:
    name = "round_robin"

    def __init__(self) -> None:
        self._counter = itertools.count()

    def route(self, req: Request, cluster: Cluster) -> int:
        return next(self._counter) % len(cluster)


class RandomRouter:
    name = "random"

    def __init__(self, seed: int = 0xBEEF) -> None:
        self._rng = random.Random(seed)

    def route(self, req: Request, cluster: Cluster) -> int:
        return self._rng.randrange(len(cluster))


class LeastLoadedRouter:
    """Picks the worker that has served the fewest requests so far.

    Cache-blind: it balances load only, which is what most routers ship with.
    """

    name = "least_loaded"

    def route(self, req: Request, cluster: Cluster) -> int:
        return min(range(len(cluster)), key=lambda i: cluster[i].served)


class PrefixRouter:
    """Consistent-hash router keyed by the first block of the prefix.

    Hashing on the first block is enough because in practice the first block
    is dominated by the system prompt, which is what determines cache reuse.
    Using a stable hash (Python's built-in is fine for a single process) means
    template T always maps to the same worker, which is the entire point.
    """

    name = "prefix_hash"

    def route(self, req: Request, cluster: Cluster) -> int:
        first_block = req.prefix_tokens[:BLOCK_SIZE]
        return hash(("kv-prefix", first_block)) % len(cluster)
