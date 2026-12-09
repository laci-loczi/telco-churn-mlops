"""Shared fixtures for the HW4 tests: a model store with a GO and a NO-GO version.

No dataset, no Docker, no cluster: the models are trained on the synthetic Telco
rows of test_smoke.py, and the verdict of each one comes from the REAL gate
(`gates.evaluate_gate`) with the committed acceptance criteria (params.yaml) and
baseline (metrics/baseline.json). So "the bad model" is a model our gate refuses,
not a file with NO-GO typed into it.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pytest
import yaml
from fastapi.testclient import TestClient

from mlops_project.config import PROJECT_ROOT
from mlops_project.data import clean, features_and_target, split
from mlops_project.gates import evaluate_gate
from mlops_project.model import build_model, evaluate_model
from mlops_project.store import MODEL_FILE, PROVENANCE_FILE

from .test_smoke import synthetic_telco

GOOD_PARAMS = {"family": "logreg", "C": 1.0, "max_iter": 1000, "class_weight": "balanced"}
# The same family, regularised until it predicts "stays" for everyone: recall 0.
BAD_PARAMS = {"family": "logreg", "C": 0.0001, "max_iter": 1000, "class_weight": "none"}


def _publish(store: Path, version: str, train_params: dict) -> dict:
    df = clean(synthetic_telco(n=600, seed=1))
    train_df, test_df = split(df, test_size=0.25, seed=0)
    model = build_model(train_params, seed=0).fit(*features_and_target(train_df))
    metrics = evaluate_model(model, *features_and_target(test_df))
    acceptance = yaml.safe_load((PROJECT_ROOT / "params.yaml").read_text())["acceptance"]
    baseline = json.loads((PROJECT_ROOT / "metrics" / "baseline.json").read_text())
    run_id = f"run-{version}"
    gate = evaluate_gate(metrics, {}, baseline, acceptance, run_id)
    target = store / version
    target.mkdir(parents=True)
    joblib.dump(model, target / MODEL_FILE)
    record = {"store_version": version, "model_version": None, "run_id": run_id,
              "gate_verdict": gate["verdict"], "gate_reasons": gate["reasons"],
              "criteria_version": gate["criteria_version"], "metrics": metrics,
              "train_params": train_params, "source": f"model store {version}"}
    (target / PROVENANCE_FILE).write_text(json.dumps(record))
    return record


@pytest.fixture(scope="session")
def store(tmp_path_factory) -> Path:
    """model-store/ with v1 (GO) and v3 (the model the gate refuses)."""
    root = tmp_path_factory.mktemp("model-store")
    _publish(root, "v1", GOOD_PARAMS)
    _publish(root, "v3", BAD_PARAMS)
    return root


@pytest.fixture
def make_client(store, monkeypatch):
    """A TestClient over the real app serving one store version, with its own registry."""
    from prometheus_client import CollectorRegistry

    from mlops_project.api import create_app

    def build(version: str = "v1", registry: CollectorRegistry | None = None) -> TestClient:
        monkeypatch.setenv("MODEL_PATH", str(store / version / MODEL_FILE))
        monkeypatch.delenv("PREDICTION_LOG_PATH", raising=False)
        return TestClient(create_app(registry or CollectorRegistry()))

    return build
