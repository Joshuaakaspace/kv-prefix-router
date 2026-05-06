# kv-prefix-router

A simulator and reference router that pins requests with shared system prompts to the same inference worker, so the prefix KV cache is actually reused.

## Problem

Production LLM serving stacks (vLLM, SGLang, TGI) all maintain a per-worker prefix KV cache: if the same system prompt has already been processed, its key/value tensors stay resident on the GPU and the next request can skip recomputing them. The cache is local to a single worker. The moment requests are spread across a cluster by a stock load balancer, the same hot system prompt ends up populating every worker's cache, each worker only sees a fraction of the same-prefix traffic, and the cache evicts before it gets reused. The result: the prefix cache hit rate collapses, GPUs redo the same attention pass thousands of times, and tail latency rises.

The fix is conceptually simple, well documented in the SGLang RadixAttention paper and follow-up work, but absent from most off-the-shelf load balancers: route on the prefix, not on round-robin.

## What this project does

`kv-prefix-router` is a small Python simulator that:

1. Generates a realistic LLM serving workload (Zipf-skewed templates, long shared prefixes, short unique tails).
2. Models a cluster of N workers, each with a bounded block-level LRU prefix cache. Block size and eviction match the layout vLLM and SGLang actually use.
3. Plugs in four routing strategies: round robin, random, least loaded, and a consistent-hash `PrefixRouter` keyed on the first prefix block.
4. Reports cache hit rate, prefix tokens that have to be recomputed, total compute tokens, and load imbalance.
5. Emits a before/after chart so the gain (or any tradeoff) is visible at a glance.

The core router is small enough (about 30 lines, see `src/kv_prefix_router/router.py`) to drop into a real proxy: any L7 router that can compute a stable hash on the first 16 tokens of the prompt body can implement it.

## Why it is interesting

- Most teams running LLM clusters reach for a generic load balancer and never measure their cache hit rate. The simulator quantifies what they are leaving on the table.
- The result is asymmetric: for a workload with eight templates and eight workers, prefix routing takes hit rate from 43.5 percent to 92.2 percent, a 7.2x reduction in prefix tokens recomputed.
- The honest tradeoff (hot templates oversubscribe one worker) shows up directly in the load_imbalance metric. The chart and table do not hide it.

## Architecture

FigJam diagram: https://www.figma.com/board/lkECTLbYqUmjc3p9xdfwW3

The diagram shows how the consistent hash ensures every request that shares a system prompt lands on the same worker, where the KV cache for that prefix is already warm.

```mermaid
graph LR
  Client["Client request"] --> Router["PrefixRouter"]
  Router -->|"hash(prefix_block_0) mod N"| Worker["Selected worker"]
  Worker --> Cache{"Prefix in<br/>KV cache?"}
  Cache -->|"yes"| Reuse["Reuse cached blocks,<br/>compute only the tail"]
  Cache -->|"no"| Compute["Process full prefix,<br/>insert blocks into cache"]
  Reuse --> Out["Response"]
  Compute --> Out
```

## Results

![Before vs After](docs/before_after.png)

The chart compares the four routing strategies on the same 4,000-request workload across 8 workers, each with a 96-block (1,536-token) KV cache.

| router         | cache hit rate | prefix tokens recomputed | total compute tokens | load imbalance |
| -------------- | -------------: | -----------------------: | -------------------: | -------------: |
| round_robin    |          43.5% |                1,312,485 |            1,535,456 |          1.000 |
| random         |          43.6% |                1,310,085 |            1,533,056 |          1.048 |
| least_loaded   |          43.5% |                1,312,485 |            1,535,456 |          1.000 |
| prefix_hash    |      **92.2%** |              **181,221** |          **404,192** |          3.608 |

The metric that matters is "prefix tokens recomputed": every one of those tokens is an attention pass that the GPU did not have to do under prefix routing. On this workload that is a 7.24x reduction. The total compute (prefix recompute plus per-request tail) drops 3.8x.

The cost is visible too: load_imbalance climbs from 1.0 to 3.6, because hot templates (Zipf head) oversubscribe a single worker. In a real deployment that means combining prefix routing with bounded fan-out (consistent-hash with replication factor R per template), which is a one-line change to the router.

Numbers are produced live by `examples/demo.py`. There is no fabricated data anywhere in the chart.

## How to run it

```
pip install -r requirements.txt
python examples/demo.py
```

That prints the comparison table, writes `docs/metrics.json`, and regenerates `docs/before_after.png`.

To run the tests:

```
python tests/test_router.py
```

## Example output

```
workload: 4000 requests, 8 workers, 8 templates, 96 blocks/worker
--------------------------------------------------------------------------------------------
router             hit_rate    recompute_tok    compute_tok   imbalance
--------------------------------------------------------------------------------------------
round_robin           0.435        1,312,485      1,535,456       1.000
random                0.436        1,310,085      1,533,056       1.048
least_loaded          0.435        1,312,485      1,535,456       1.000
prefix_hash           0.922          181,221        404,192       3.608
```

To use the router in a real proxy, the only thing you need from this repo is `src/kv_prefix_router/router.py`. Pass any tokenized prefix and a worker count, get back a worker index, done.
