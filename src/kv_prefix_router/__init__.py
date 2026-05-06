"""Prefix-aware request routing for LLM inference clusters.

Public API:
    Router       : routing strategy interface
    PrefixRouter : consistent-hash router that pins shared prefixes to workers
    RoundRobinRouter, RandomRouter : baselines
    Worker       : single inference worker with bounded prefix KV cache
    Cluster      : pool of workers driven by a Router
    Request      : a single inference request
    simulate     : run a workload through a cluster and return metrics
"""

from .worker import Worker, Cluster
from .router import (
    Router,
    PrefixRouter,
    RoundRobinRouter,
    RandomRouter,
    LeastLoadedRouter,
)
from .workload import Request, generate_workload
from .simulate import simulate, SimulationResult

__all__ = [
    "Worker",
    "Cluster",
    "Router",
    "PrefixRouter",
    "RoundRobinRouter",
    "RandomRouter",
    "LeastLoadedRouter",
    "Request",
    "generate_workload",
    "simulate",
    "SimulationResult",
]
