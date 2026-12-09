"""R4: the smoke test fails a model our gate refuses, and passes a good one.

The refused model (conftest BAD_PARAMS, NO-GO from the real gate) loads, answers
/health with 200 and scores every request with HTTP 200: a readiness probe would
send it traffic. The smoke test must still fail it, and say which checks failed.
"""

from __future__ import annotations

import json

import pytest

from mlops_project.cli import main
from mlops_project.smoke import run_smoke
from mlops_project.store import MODEL_FILE, PROVENANCE_FILE


def test_the_refused_model_is_refused_by_the_gate(store):
    record = json.loads((store / "v3" / PROVENANCE_FILE).read_text())
    assert record["gate_verdict"] == "NO-GO"
    assert {"floor.recall", "floor.f1"} <= set(record["gate_reasons"])


def test_the_refused_model_looks_healthy_to_kubernetes(make_client):
    client = make_client("v3")
    assert client.get("/health").status_code == 200
    from mlops_project.smoke import CLEAR_CHURNER

    assert client.post("/predict", json=CLEAR_CHURNER).status_code == 200


def test_the_smoke_test_fails_the_refused_model_and_names_the_checks(make_client):
    report = run_smoke(make_client("v3"), expect_version="v3", min_spread=0.5)
    assert report["verdict"] == "FAIL"
    assert set(report["failed"]) == {
        "identity.gate",                      # its recorded verdict is NO-GO
        "behaviour.churner_predicted_churn",  # it predicts "stays" for the clear churner
        "behaviour.not_flat",                 # both ends get the same probability
    }
    passed = {c["name"] for c in report["checks"] if c["passed"]}
    assert {"identity.health", "identity.version", "contract.forbidden_rejected",
            "behaviour.stayer_predicted_stay"} <= passed


def test_the_smoke_test_passes_the_good_model(make_client):
    report = run_smoke(make_client("v1"), expect_version="v1", min_spread=0.5)
    assert report["verdict"] == "PASS", report


def test_the_smoke_test_catches_the_wrong_version(make_client):
    report = run_smoke(make_client("v1"), expect_version="v2")
    assert report["failed"] == ["identity.version"]


def test_the_smoke_command_exits_non_zero_on_the_refused_model(store, monkeypatch, capsys):
    monkeypatch.setenv("MODEL_PATH", str(store / "v3" / MODEL_FILE))
    with pytest.raises(SystemExit) as stopped:
        main(["smoke", "--min-spread", "0.5"])
    assert stopped.value.code == 1
    assert "FAIL" in capsys.readouterr().out


def test_the_smoke_command_exits_zero_on_the_good_model(store, monkeypatch, capsys):
    monkeypatch.setenv("MODEL_PATH", str(store / "v1" / MODEL_FILE))
    main(["smoke", "--min-spread", "0.5"])  # no SystemExit
    assert "PASS" in capsys.readouterr().out
