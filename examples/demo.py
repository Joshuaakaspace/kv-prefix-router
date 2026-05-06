"""End-to-end demo: run the same workload through every router strategy,
print a comparison table, and emit docs/before_after.png.

Run:
    python examples/demo.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kv_prefix_router import (
    Cluster,
    LeastLoadedRouter,
    PrefixRouter,
    RandomRouter,
    RoundRobinRouter,
    generate_workload,
    simulate,
)
from kv_prefix_router.workload import WorkloadSpec


N_WORKERS = 8
WORKER_CAPACITY_BLOCKS = 96
N_REQUESTS = 4000


def fresh_cluster() -> Cluster:
    return Cluster.with_workers(N_WORKERS, capacity_blocks=WORKER_CAPACITY_BLOCKS)


def main() -> None:
    spec = WorkloadSpec(
        n_templates=8,
        prefix_len_range=(384, 960),
        tail_len_range=(16, 96),
        zipf_skew=1.1,
        seed=0xC0FFEE,
    )
    requests = generate_workload(N_REQUESTS, spec)

    routers = [
        RoundRobinRouter(),
        RandomRouter(seed=42),
        LeastLoadedRouter(),
        PrefixRouter(),
    ]

    results = []
    for router in routers:
        result = simulate(requests, fresh_cluster(), router)
        results.append(result)

    print(f"workload: {N_REQUESTS} requests, {N_WORKERS} workers, "
          f"{spec.n_templates} templates, {WORKER_CAPACITY_BLOCKS} blocks/worker")
    print("-" * 92)
    header = f"{'router':<16} {'hit_rate':>10} {'recompute_tok':>16} {'compute_tok':>14} {'imbalance':>11}"
    print(header)
    print("-" * 92)
    for r in results:
        d = r.as_dict()
        print(
            f"{d['router']:<16} "
            f"{d['cache_hit_rate']:>10.3f} "
            f"{d['recomputed_prefix_tokens']:>16,} "
            f"{d['total_compute_tokens']:>14,} "
            f"{d['load_imbalance']:>11.3f}"
        )
    print()

    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    metrics_path = docs / "metrics.json"
    metrics_path.write_text(json.dumps([r.as_dict() for r in results], indent=2))
    print(f"wrote {metrics_path}")

    plot_before_after(results, docs / "before_after.png")
    print(f"wrote {docs / 'before_after.png'}")


def plot_before_after(results, out_path: Path) -> None:
    """Two-panel chart. Left: cache hit rate. Right: total prefix tokens that
    have to be recomputed (lower is better). Both metrics come from the same
    simulation run so the comparison is honest."""
    names = [r.router_name for r in results]
    hit_rates = [100.0 * r.cache_hit_rate for r in results]
    recompute = [r.recomputed_prefix_tokens / 1000.0 for r in results]

    baseline_color = "#888888"
    highlight_color = "#1f77b4"
    colors = [highlight_color if n == "prefix_hash" else baseline_color for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    ax = axes[0]
    bars = ax.bar(names, hit_rates, color=colors)
    ax.set_title("Prefix KV cache hit rate (higher is better)")
    ax.set_ylabel("hit rate (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    for b, v in zip(bars, hit_rates):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%",
                ha="center", va="bottom", fontsize=9)

    ax = axes[1]
    bars = ax.bar(names, recompute, color=colors)
    ax.set_title("Prefix tokens recomputed, in thousands (lower is better)")
    ax.set_ylabel("recomputed prefix tokens (k)")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    top = max(recompute) if recompute else 1
    for b, v in zip(bars, recompute):
        ax.text(b.get_x() + b.get_width() / 2, v + top * 0.02, f"{v:,.0f}k",
                ha="center", va="bottom", fontsize=9)

    fig.suptitle(
        f"kv-prefix-router: {N_REQUESTS} requests, {N_WORKERS} workers, "
        f"{WORKER_CAPACITY_BLOCKS} cache blocks each",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
