"""The service's Prometheus metrics, and the middleware that measures every request.

Every label value comes from a short list that can be written down:

    method   GET, POST, ...                 (the HTTP methods)
    route    /predict, /health, __unmatched__ (the route TEMPLATE, never the raw path)
    status   200, 404, 422, 500, 503, ...    (the status codes the app returns)
    outcome  churn, stay
    check    the names of the contract's checks (a fixed set, from contract.py)

Anything unbounded (the raw path, a request id, a customer's values) goes in the
JSON access log, not in a label. Run one uvicorn worker per container: each
worker process keeps its own counters.
"""

from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from prometheus_client import REGISTRY as DEFAULT_REGISTRY

# Request latency buckets, in seconds, chosen from measurements: POST /predict takes
# 20-50 ms in-process (most of it the pandera check of the record, then a one-row
# predict_proba); /health and 404s take under 2 ms. So the bounds are dense from
# 10 ms to 150 ms, where p50 and p95 of /predict fall, with one bound at 5 ms for the
# cheap routes. 0.25 s is release.yaml's load.max_p95_ms, so "share of requests under
# the plan's limit" is exact. 0.5-2.5 s catch a throttled or cold pod.
LATENCY_BUCKETS = (0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.25, 0.5, 1.0, 2.5)

# The churn probability, in tenths.
SCORE_BUCKETS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)

# Prometheus scrapes /metrics every few seconds; counting it would drown the rest.
EXCLUDED_PATHS = frozenset({"/metrics"})

# The route label of a request that matched no route (a 404): one value for every
# unknown path, so a scanner cannot create new series.
UNMATCHED_ROUTE = "__unmatched__"


def build_metrics(registry: CollectorRegistry | None = None) -> dict[str, Any]:
    """Create the metric objects on `registry` (a fresh one per test)."""
    reg = registry if registry is not None else DEFAULT_REGISTRY
    return {
        "requests": Counter(
            "http_requests_total",
            "HTTP requests, by method, route template and status code.",
            ["method", "route", "status"], registry=reg),
        "latency": Histogram(
            "http_request_duration_seconds",
            "HTTP request latency in seconds, by method and route template.",
            ["method", "route"], buckets=LATENCY_BUCKETS, registry=reg),
        "in_flight": Gauge(
            "http_requests_in_flight", "Requests being served right now.", registry=reg),
        "predictions": Counter(
            "model_predictions_total", "Predictions returned, by predicted outcome.",
            ["outcome"], registry=reg),
        "score": Histogram(
            "model_churn_probability", "Predicted churn probabilities.",
            buckets=SCORE_BUCKETS, registry=reg),
        # A 422 is the caller's error and is not part of the SLO (slo.yaml), but a
        # rise in it means a caller changed what it sends.
        "violations": Counter(
            "model_contract_violations_total",
            "Request fields rejected by the serving contract, by failed check.",
            ["check"], registry=reg),
        # Always 1; the labels say which model this process serves. Putting the model
        # version on http_requests_total instead would multiply its series.
        "info": Gauge(
            "model_info", "Always 1. The labels identify the loaded model.",
            ["store_version", "run_id", "gate_verdict", "schema_version"], registry=reg),
    }


def route_label(request: Any) -> str:
    """The route template the request matched, or UNMATCHED_ROUTE. Never the raw path."""
    route = request.scope.get("route")
    path = getattr(route, "path", None)
    return str(path) if path else UNMATCHED_ROUTE


def make_middleware(metrics: dict[str, Any], logger: logging.Logger
                    ) -> Callable[[Any, Callable[[Any], Awaitable[Any]]], Awaitable[Any]]:
    """Count and time every request, and write one JSON log line for it.

    Registered with `app.middleware("http")`, it is the outermost layer, so it also
    sees FastAPI's own 422s and any 500.
    """

    async def instrument(request: Any, call_next: Callable[[Any], Awaitable[Any]]) -> Any:
        if request.url.path in EXCLUDED_PATHS:
            return await call_next(request)

        request_id = str(uuid.uuid4())
        request.state.request_id = request_id
        metrics["in_flight"].inc()
        started = time.perf_counter()
        status = 500  # what is reported if call_next raises
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            elapsed = time.perf_counter() - started
            metrics["in_flight"].dec()
            # After call_next: routing is what sets scope["route"].
            route = route_label(request)
            metrics["requests"].labels(method=request.method, route=route,
                                       status=str(status)).inc()
            metrics["latency"].labels(method=request.method, route=route).observe(elapsed)
            logger.info(json.dumps({
                "event": "http_request", "request_id": request_id,
                "method": request.method, "route": route, "path": request.url.path,
                "status": status, "duration_ms": round(elapsed * 1000, 3),
            }, sort_keys=True))

    return instrument


def build_logger(name: str = "telco.access") -> logging.Logger:
    """One JSON object per line on stdout. propagate=False: uvicorn must not print it twice."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def set_model_info(metrics: dict[str, Any], provenance: dict[str, Any],
                   schema_version: str) -> None:
    metrics["info"].labels(
        store_version=str(provenance.get("store_version") or "none"),
        run_id=str(provenance.get("run_id") or "none"),
        gate_verdict=str(provenance.get("gate_verdict") or "none"),
        schema_version=schema_version,
    ).set(1)


def render(registry: CollectorRegistry | None = None) -> str:
    """The exposition text, for tests and `make metrics-show`."""
    return generate_latest(registry if registry is not None else DEFAULT_REGISTRY).decode()
