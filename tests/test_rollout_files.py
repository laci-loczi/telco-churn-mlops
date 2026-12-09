"""R3/R5: release.yaml and the k8s manifests agree with each other and with the code."""

from __future__ import annotations

import copy

import yaml

from mlops_project.config import PROJECT_ROOT
from mlops_project.release import PLACEHOLDER, load_release, problems
from mlops_project.store import MODEL_FILE

K8S = PROJECT_ROOT / "k8s"


def manifest(name: str) -> dict:
    return yaml.safe_load((K8S / name).read_text())


def env(isvc: dict) -> dict:
    container = isvc["spec"]["predictor"]["containers"][0]
    return {e["name"]: e["value"] for e in container["env"]}


def test_the_release_plan_is_complete():
    assert problems(load_release()) == []


def test_the_release_check_finds_a_placeholder_and_a_bad_percentage():
    release = copy.deepcopy(load_release())
    release["load"]["max_p95_ms"] = PLACEHOLDER
    release["canary"]["percent"] = 90
    found = problems(release)
    assert any("load.max_p95_ms" in p for p in found)
    release["load"]["max_p95_ms"] = 250
    assert any("canary.percent" in p for p in problems(release))


def test_the_base_manifest_serves_the_version_being_replaced():
    release = load_release()
    assert env(manifest("inferenceservice.yaml"))["STORAGE_URI"] == \
        f"pvc://telco-models/{release['model']['replaces']}"


def test_the_canary_manifest_serves_the_candidate_at_the_plans_percentage():
    release = load_release()
    canary = manifest("inferenceservice-canary.yaml")
    assert canary["spec"]["predictor"]["canaryTrafficPercent"] == release["canary"]["percent"]
    assert env(canary)["STORAGE_URI"] == f"pvc://telco-models/{release['model']['candidate']}"


def test_the_canary_differs_from_the_base_only_in_percentage_and_model():
    base, canary = manifest("inferenceservice.yaml"), manifest("inferenceservice-canary.yaml")
    canary["spec"]["predictor"].pop("canaryTrafficPercent")
    for isvc in (base, canary):
        for e in isvc["spec"]["predictor"]["containers"][0]["env"]:
            if e["name"] == "STORAGE_URI":
                e["value"] = "pvc://telco-models/vX"
    assert base == canary


def test_kserve_mounts_the_model_where_the_app_reads_it():
    for name in ("inferenceservice.yaml", "inferenceservice-canary.yaml"):
        isvc = manifest(name)
        container = isvc["spec"]["predictor"]["containers"][0]
        assert container["name"] == "kserve-container"  # only this one gets /mnt/models
        assert env(isvc)["MODEL_PATH"] == f"/mnt/models/{MODEL_FILE}"
        assert container["readinessProbe"]["httpGet"]["path"] == "/health"
        assert container["image"] == "telco-churn-api:local"


def test_the_store_volume_is_the_folder_kind_mounts():
    kind = manifest("kind-cluster.yaml")
    mount = kind["nodes"][0]["extraMounts"][0]
    assert mount["hostPath"] == "./model-store"
    volume, _claim = yaml.safe_load_all((K8S / "model-store.yaml").read_text())
    assert volume["spec"]["hostPath"]["path"] == mount["containerPath"]
