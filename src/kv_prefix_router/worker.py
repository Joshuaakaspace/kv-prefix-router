"""Worker model with a bounded prefix KV cache.

This is a faithful simulation of how production engines like vLLM and SGLang
manage prefix caches: the prefix is split into fixed-size blocks (16 tokens by
default), and each block is a unit of cache eviction. A request's "cache hit"
is the longest block-aligned prefix that is currently resident in the worker.

We use an LRU policy at the block level. Blocks are keyed by the cumulative
hash of all preceding token ids, mirroring how real systems form a chain of
content-addressed blocks (so two requests with identical prefixes hash to the
same chain, regardless of which request inserted them first).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import List, Tuple

from .workload import Request


BLOCK_SIZE = 16


def _block_chain(tokens: Tuple[int, ...], block_size: int = BLOCK_SIZE) -> List[int]:
    """Return the chain of block hashes for `tokens`.

    Each block hash incorporates the previous block's hash and its own token
    contents, so block N's hash is unique to the exact prefix [0, N*block_size).
    """
    chain: List[int] = []
    rolling = 0
    for i in range(0, len(tokens) - (len(tokens) % block_size), block_size):
        block = tokens[i : i + block_size]
        rolling = hash((rolling, block))
        chain.append(rolling)
    return chain


@dataclass
class Worker:
    """A single inference worker.

    capacity_blocks: number of prefix blocks the KV cache can hold. Real engines
                     usually express this in GB of GPU memory; for the simulator
                     a block count is the right abstraction.
    """

    worker_id: int
    capacity_blocks: int = 256
    cache: "OrderedDict[int, None]" = field(default_factory=OrderedDict)

    hits: int = 0
    misses: int = 0
    cached_prefix_tokens: int = 0
    recomputed_prefix_tokens: int = 0
    tail_tokens: int = 0
    served: int = 0

    def serve(self, req: Request) -> int:
        """Serve `req`. Returns the number of prefix tokens reused from cache."""
        chain = _block_chain(req.prefix_tokens)

        prefix_hit_blocks = 0
        for h in chain:
            if h in self.cache:
                self.cache.move_to_end(h)
                prefix_hit_blocks += 1
            else:
                break

        for h in chain[prefix_hit_blocks:]:
            self.cache[h] = None
            if len(self.cache) > self.capacity_blocks:
                self.cache.popitem(last=False)

        hit_tokens = prefix_hit_blocks * BLOCK_SIZE
        recomputed = req.prefix_len - hit_tokens

        self.served += 1
        self.cached_prefix_tokens += hit_tokens
        self.recomputed_prefix_tokens += recomputed
        self.tail_tokens += len(req.tail_tokens)
        if hit_tokens > 0:
            self.hits += 1
        else:
            self.misses += 1
        return hit_tokens


@dataclass
class Cluster:
    workers: List[Worker]

    @classmethod
    def with_workers(cls, n: int, capacity_blocks: int = 256) -> "Cluster":
        return cls(workers=[Worker(i, capacity_blocks=capacity_blocks) for i in range(n)])

    def __getitem__(self, idx: int) -> Worker:
        return self.workers[idx]

    def __len__(self) -> int:
        return len(self.workers)
