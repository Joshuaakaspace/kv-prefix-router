"""Synthetic workload generation for the router simulator.

The workload mimics a realistic multi-tenant LLM serving scenario:

- A small number of "templates" (system prompt + few-shot examples) account for
  most traffic. Each template is large (hundreds of tokens) and is shared across
  many requests, so any router that pins requests with the same template to the
  same worker enjoys a much higher KV prefix cache hit rate.
- Each request has a unique tail (the user query). The tail is short and never
  reused across requests, so it never benefits from caching.
- Template selection is skewed (Zipf-like), matching production traffic where a
  handful of system prompts dominate.

Tokens are integers. We do not depend on a real tokenizer because the router's
behavior is independent of tokenizer choice, and shipping a 100MB model file
just to count tokens would be wasteful. Token counts are calibrated so prefix
sizes match what production system prompts actually run (200 to 1200 tokens).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass(frozen=True)
class Request:
    """A single inference request.

    prefix_id     identifies the shared prefix family (template). Two requests
                  with the same prefix_id share their full prefix tokens.
    prefix_tokens the actual list of token ids that make up the prefix. We keep
                  this explicit (rather than just a length) so a router can do
                  block-level prefix matching if desired.
    tail_tokens   per-request unique tokens (the user query). Never cached.
    """

    request_id: int
    prefix_id: int
    prefix_tokens: Tuple[int, ...]
    tail_tokens: Tuple[int, ...]

    @property
    def prefix_len(self) -> int:
        return len(self.prefix_tokens)

    @property
    def total_len(self) -> int:
        return len(self.prefix_tokens) + len(self.tail_tokens)


@dataclass
class WorkloadSpec:
    n_templates: int = 8
    prefix_len_range: Tuple[int, int] = (256, 1024)
    tail_len_range: Tuple[int, int] = (16, 128)
    zipf_skew: float = 1.2
    seed: int = 0xC0FFEE


def _zipf_weights(n: int, s: float) -> List[float]:
    raw = [1.0 / ((k + 1) ** s) for k in range(n)]
    total = sum(raw)
    return [r / total for r in raw]


def generate_workload(n_requests: int, spec: WorkloadSpec | None = None) -> List[Request]:
    """Generate `n_requests` requests with a Zipf-skewed template distribution."""
    spec = spec or WorkloadSpec()
    rng = random.Random(spec.seed)

    templates: List[Tuple[int, ...]] = []
    next_token = 0
    for t in range(spec.n_templates):
        plen = rng.randint(*spec.prefix_len_range)
        templates.append(tuple(range(next_token, next_token + plen)))
        next_token += plen

    weights = _zipf_weights(spec.n_templates, spec.zipf_skew)
    template_ids = list(range(spec.n_templates))

    requests: List[Request] = []
    for i in range(n_requests):
        tid = rng.choices(template_ids, weights=weights, k=1)[0]
        tail_len = rng.randint(*spec.tail_len_range)
        tail = tuple(range(next_token, next_token + tail_len))
        next_token += tail_len
        requests.append(
            Request(
                request_id=i,
                prefix_id=tid,
                prefix_tokens=templates[tid],
                tail_tokens=tail,
            )
        )
    return requests
