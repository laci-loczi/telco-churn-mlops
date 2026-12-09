"""R7: slo.yaml, the error budget, and the rules derived from it."""

from __future__ import annotations

import re

import yaml

from mlops_project.config import PROJECT_ROOT
from mlops_project.slo import budget_minutes, burn_threshold, load_slo

RULES = PROJECT_ROOT / "prometheus" / "rules" / "service.yml"


def rules() -> dict:
    return {r["alert"]: r for g in yaml.safe_load(RULES.read_text())["groups"] for r in g["rules"]}


def test_the_slo_names_its_indicator_target_and_window():
    objective = load_slo()["objectives"]["availability"]
    assert objective["route"] == "/predict"
    assert {"valid", "good"} <= set(objective["sli"])
    assert 0.9 < objective["target"] < 1
    assert objective["window_days"] == 30


def test_the_error_budget_arithmetic():
    assert budget_minutes(0.995, 30) == 216.0          # 0.005 x 43,200 min
    assert budget_minutes(0.99, 30) == 432.0
    assert burn_threshold(0.995, 14.4) == 0.072


def test_the_burn_rate_rule_uses_the_threshold_slo_yaml_implies():
    slo = load_slo()
    target = slo["objectives"]["availability"]["target"]
    fast = next(a for a in slo["burn_rate_alerts"] if a["name"] == "fast")
    expr = rules()["PredictAvailabilityBudgetBurnFast"]["expr"]
    thresholds = {float(x) for x in re.findall(r">\s*([0-9.]+)", expr)}
    assert thresholds == {burn_threshold(target, fast["burn_rate"])}
    # 422s are excluded from valid requests on both sides of the ratio
    assert expr.count('status!~"4.."') == 2 and expr.count('route="/predict"') == 4


def test_every_alert_says_whether_it_pages():
    for name, rule in rules().items():
        assert rule["labels"]["severity"] in {"page", "ticket"}, name
    assert rules()["ServiceDown"]["labels"]["severity"] == "page"


def test_prometheus_scrapes_the_api_by_its_compose_service_name():
    config = yaml.safe_load((PROJECT_ROOT / "prometheus" / "prometheus.yml").read_text())
    job = next(j for j in config["scrape_configs"] if j["job_name"] == "telco-churn-api")
    assert job["static_configs"][0]["targets"] == ["api:8000"]
    compose = yaml.safe_load((PROJECT_ROOT / "compose.yaml").read_text())
    assert "api" in compose["services"] and "prometheus" in compose["services"]
    assert rules()["ServiceDown"]["expr"] == 'up{job="telco-churn-api"} == 0'
