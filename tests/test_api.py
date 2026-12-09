"""R1: the prediction service, with FastAPI's TestClient (no server, no Docker)."""

from __future__ import annotations

from fastapi.testclient import TestClient
from prometheus_client import CollectorRegistry

from mlops_project.api import PredictionRequest, create_app
from mlops_project.contract import PREDICTION_SCHEMA, contract_columns
from mlops_project.data import FEATURES
from mlops_project.schemas import ModelInputSchema
from mlops_project.smoke import CLEAR_CHURNER, CLEAR_STAYER


# ── the field lists: the request model repeats the contract's columns ────────

def test_the_request_model_lists_the_same_fields_as_the_contract():
    assert set(PredictionRequest.model_fields) == set(contract_columns())
    assert len(PredictionRequest.model_fields) == len(contract_columns())


def test_the_serving_contract_is_the_hw2_contract_without_the_label():
    training = ModelInputSchema.to_schema()
    assert set(training.columns) - set(PREDICTION_SCHEMA.columns) == {"Churn"}
    assert set(PREDICTION_SCHEMA.columns) == set(FEATURES)
    for name, column in PREDICTION_SCHEMA.columns.items():
        # the same checks, not a copy that can drift away from them
        assert [str(c) for c in column.checks] == [str(c) for c in training.columns[name].checks]
    assert PREDICTION_SCHEMA.strict


# ── /predict ─────────────────────────────────────────────────────────────────

def test_a_valid_record_is_scored(make_client):
    response = make_client("v1").post("/predict", json=CLEAR_CHURNER)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["probability"] <= 1.0
    assert body["store_version"] == "v1"


def test_an_impossible_value_gets_a_422_naming_the_failed_check(make_client):
    response = make_client().post("/predict", json={**CLEAR_CHURNER, "tenure": -1})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["failed_checks"] == ["greater_than_or_equal_to(0)"]
    assert detail["failures"] == [{"column": "tenure", "check": "greater_than_or_equal_to(0)",
                                   "value": -1}]


def test_every_failed_check_is_named_not_only_the_first(make_client):
    record = {**CLEAR_STAYER, "MonthlyCharges": 5695.0, "Contract": "Three year",
              "SeniorCitizen": 2}
    detail = make_client().post("/predict", json=record).json()["detail"]
    assert set(detail["failed_checks"]) == {
        "less_than_or_equal_to(150.0)",
        "isin(['Month-to-month', 'One year', 'Two year'])",
        "isin(['0', '1'])",
    }


def test_an_extra_field_is_rejected(make_client):
    response = make_client().post("/predict", json={**CLEAR_CHURNER, "customerID": "9300-AGZNL"})
    assert response.status_code == 422  # strict: an identifier must never reach the model


def test_a_missing_field_is_rejected(make_client):
    record = {k: v for k, v in CLEAR_CHURNER.items() if k != "TotalCharges"}
    assert make_client().post("/predict", json=record).status_code == 422


def test_a_wrong_type_is_rejected(make_client):
    response = make_client().post("/predict", json={**CLEAR_CHURNER, "tenure": "one"})
    assert response.status_code == 422


def test_field_order_does_not_matter(make_client):
    client = make_client()
    forward = client.post("/predict", json=CLEAR_CHURNER).json()
    backward = client.post("/predict", json=dict(reversed(list(CLEAR_CHURNER.items())))).json()
    assert forward["probability"] == backward["probability"]


# ── /health ──────────────────────────────────────────────────────────────────

def test_health_reports_version_run_and_gate_verdict(make_client):
    response = make_client("v1").get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["store_version"] == "v1"
    assert body["run_id"] == "run-v1"
    assert body["gate_verdict"] == "GO"
    assert body["model_path"].endswith("model.joblib")


def test_health_is_503_until_a_model_is_loaded(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "v9" / "model.joblib"))
    client = TestClient(create_app(CollectorRegistry()))
    assert client.get("/health").status_code == 503
    assert client.post("/predict", json=CLEAR_CHURNER).status_code == 503


def test_health_does_not_hide_a_refused_model(make_client):
    """The NO-GO model loads and answers 200: /health must still say what it is."""
    body = make_client("v3").get("/health").json()
    assert body["status"] == "ok"
    assert body["gate_verdict"] == "NO-GO"
