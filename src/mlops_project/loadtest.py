"""Counting a canary split, and a load test (adapted from Lab 10).

`split-measure` sends N requests and counts which store version and Knative
revision answered each one. `loadtest` sends them at rising concurrency and
reports throughput, error rate and p50/p95/p99. Both run in the cluster as a Job
(k8s/job.yaml), so the requests take the same route as real traffic.
"""

from __future__ import annotations

import asyncio
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import httpx
import numpy as np

from .smoke import CLEAR_CHURNER

# A legal record. A load test measures the service, not the model.
PROBE = CLEAR_CHURNER


@dataclass
class LoadResult:
    concurrency: int
    requests: int
    wall_seconds: float = 0.0
    latencies_ms: list[float] = field(default_factory=list)
    statuses: Counter = field(default_factory=Counter)
    served_by: Counter = field(default_factory=Counter)  # (store_version, revision) -> n

    @property
    def errors(self) -> int:
        return sum(n for status, n in self.statuses.items() if status != 200)


def percentile(values: list[float], p: float) -> float:
    """Nearest rank: always a latency some request really had."""
    return float(np.percentile(values, p, method="inverted_cdf")) if values else 0.0


async def _one(client: httpx.AsyncClient, result: LoadResult) -> None:
    started = time.perf_counter()
    try:
        response = await client.post("/predict", json=PROBE)
        status = response.status_code
        if status == 200:
            body = response.json()
            result.served_by[(body.get("store_version"), body.get("revision"))] += 1
    except httpx.HTTPError:
        status = 0  # a refused connection is an error, not the end of the run
    result.latencies_ms.append((time.perf_counter() - started) * 1000)
    result.statuses[status] += 1


async def _run(url: str, host: str | None, requests: int, concurrency: int) -> LoadResult:
    result = LoadResult(concurrency=concurrency, requests=requests)
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    gate = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(base_url=url, headers={"Host": host} if host else None,
                                 timeout=10.0, limits=limits) as client:
        async def guarded() -> None:
            async with gate:
                await _one(client, result)

        started = time.perf_counter()
        await asyncio.gather(*(guarded() for _ in range(requests)))
        result.wall_seconds = time.perf_counter() - started
    return result


def run_load(url: str, *, host: str | None = None, requests: int = 200,
             concurrency: int = 1) -> LoadResult:
    return asyncio.run(_run(url, host, requests, concurrency))


def summarise(result: LoadResult) -> dict[str, Any]:
    return {
        "concurrency": result.concurrency, "requests": result.requests,
        "wall_seconds": round(result.wall_seconds, 3),
        "throughput_rps": round(result.requests / result.wall_seconds, 1)
        if result.wall_seconds else 0.0,
        "errors": result.errors,
        "error_rate": round(result.errors / result.requests, 4) if result.requests else 0.0,
        "p50_ms": round(percentile(result.latencies_ms, 50), 2),
        "p95_ms": round(percentile(result.latencies_ms, 95), 2),
        "p99_ms": round(percentile(result.latencies_ms, 99), 2),
        "served_by": {f"{v or '?'} / {r or '?'}": n for (v, r), n in result.served_by.items()},
    }


def format_split(summary: dict[str, Any], declared: int | None = None) -> str:
    total = sum(summary["served_by"].values())
    lines = [f"  {summary['requests']} requests sent from inside the cluster, "
             f"{total} answered 200; by store version / revision:"]
    for key, n in sorted(summary["served_by"].items(), key=lambda kv: -kv[1]):
        lines.append(f"    {key:52} {n:>5}  {100.0 * n / (total or 1):5.1f}%")
    if declared is not None and total:
        p = declared / 100
        se = (p * (1 - p) / total) ** 0.5 * 100
        lines.append(f"  declared canary percentage: {declared}%  "
                     f"(1 standard error at n={total}: +/-{se:.1f} points)")
    if summary["errors"]:
        lines.append(f"  errors: {summary['errors']} of {summary['requests']}")
    return "\n".join(lines)


def format_load(rows: list[dict[str, Any]], max_p95_ms: float | None = None,
                max_error_rate: float | None = None) -> str:
    lines = [f"  {'conc':>4} {'reqs':>5} {'rps':>8} {'errors':>6} {'p50 ms':>8} "
             f"{'p95 ms':>8} {'p99 ms':>8}"]
    for r in rows:
        verdict = ""
        if max_p95_ms is not None and max_error_rate is not None:
            ok = r["p95_ms"] <= max_p95_ms and r["error_rate"] <= max_error_rate
            verdict = "  within" if ok else "  OVER"
        lines.append(f"  {r['concurrency']:>4} {r['requests']:>5} {r['throughput_rps']:>8.1f} "
                     f"{r['errors']:>6} {r['p50_ms']:>8.2f} {r['p95_ms']:>8.2f} "
                     f"{r['p99_ms']:>8.2f}{verdict}")
    if max_p95_ms is not None:
        lines.append(f"  release.yaml: p95 <= {max_p95_ms} ms, error rate <= {max_error_rate}")
    return "\n".join(lines)
