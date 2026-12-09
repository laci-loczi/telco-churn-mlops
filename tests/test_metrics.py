"""R6: the request metrics, with a fresh registry per test (no server)."""

from __future__ import annotations

import pytest
import yaml
from prometheus_client import CollectorRegistry

from mlops_project.config import PROJECT_ROOT
from mlops_project.metrics import LATENCY_BUCKETS, UNMATCHED_ROUTE, render
from mlops_project.smoke import CLEAR_CHURNER


@pytest.fixture
def registry() -> CollectorRegistry:
    return CollectorRegistry()


def series(registry: CollectorRegistry, name: str) -> dict[tuple, float]:
    """Every sample of one metric, keyed by its sorted labels."""
    return {tuple(sorted(s.labels.items())): s.value
            for metric in registry.collect() for s in metric.samples if s.name == name}


def test_two_paths_that_do_not_exist_give_one_series(make_client, registry):
    client = make_client(registry=registry)
    assert client.get("/customers/9300-AGZNL").status_code == 404
    assert client.get("/wp-admin/setup.php").status_code == 404

    counted = series(registry, "http_requests_total")
    assert len(counted) == 1, f"two unknown paths made {len(counted)} series: {counted}"
    labels, value = next(iter(counted.items()))
    assert dict(labels) == {"method": "GET", "route": UNMATCHED_ROUTE, "status": "404"}
    assert value == 2


def test_the_raw_path_is_never_a_label_value(make_client, registry):
    client = make_client(registry=registry)
    client.get("/customers/9300-AGZNL")
    assert "9300-AGZNL" not in render(registry)


def test_requests_are_counted_by_method_route_template_and_status(make_client, registry):
    client = make_client(registry=registry)
    client.post("/predict", json=CLEAR_CHURNER)
    client.post("/predict", json=CLEAR_CHURNER)
    client.post("/predict", json={**CLEAR_CHURNER, "tenure": -1})
    client.get("/health")
    assert series(registry, "http_requests_total") == {
        (("method", "POST"), ("route", "/predict"), ("status", "200")): 2,
        (("method", "POST"), ("route", "/predict"), ("status", "422")): 1,
        (("method", "GET"), ("route", "/health"), ("status", "200")): 1,
    }


def test_latency_is_observed_in_the_chosen_buckets(make_client, registry):
    make_client(registry=registry).post("/predict", json=CLEAR_CHURNER)
    buckets = {dict(k)["le"] for k in series(registry, "http_request_duration_seconds_bucket")}
    assert buckets == {str(b) for b in LATENCY_BUCKETS} | {"+Inf"}
    count = series(registry, "http_request_duration_seconds_count")
    assert count[(("method", "POST"), ("route", "/predict"))] == 1


def test_the_buckets_are_sorted_and_include_the_release_plans_latency_limit():
    assert list(LATENCY_BUCKETS) == sorted(set(LATENCY_BUCKETS))
    limit_s = yaml.safe_load((PROJECT_ROOT / "release.yaml").read_text())["load"]["max_p95_ms"] / 1000
    assert limit_s in LATENCY_BUCKETS


def test_the_metrics_endpoint_does_not_count_itself(make_client, registry):
    client = make_client(registry=registry)
    for _ in range(3):
        assert client.get("/metrics").status_code == 200
    assert not any(dict(k)["route"] == "/metrics" for k in series(registry, "http_requests_total"))


def test_a_contract_violation_is_counted_by_check_name(make_client, registry):
    make_client(registry=registry).post("/predict", json={**CLEAR_CHURNER, "tenure": -1})
    assert series(registry, "model_contract_violations_total") == {
        (("check", "greater_than_or_equal_to(0)"),): 1}


def test_model_info_names_the_loaded_model(make_client, registry):
    make_client("v1", registry=registry)
    info = dict(next(iter(series(registry, "model_info"))))
    assert info["store_version"] == "v1" and info["gate_verdict"] == "GO"
