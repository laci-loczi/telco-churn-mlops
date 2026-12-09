"""The prediction service: POST /predict, GET /health, GET /metrics.

    pydantic   checks that every field is present, has the right type, and that
               there is no extra field                         -> 422 from FastAPI
    pandera    checks the values against the HW2 contract
               (contract.PREDICTION_SCHEMA)                    -> 422 naming the check
    the model  scores only a record that passed both

Which model, and what it is, is read from files next to it, never from the
registry (an alias can move after a release; this process cannot):

    MODEL_PATH=<store>/vN/model.joblib -> provenance.json beside it (model store, KServe)
    /mnt/models/model.joblib           -> provenance.json beside it (KServe's mount)
    models/model.joblib + baked.json   -> the serving image (`make image`)
    models/model.joblib alone          -> the working tree (models/run.json + reports/gate.json)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, REGISTRY, CollectorRegistry, generate_latest
from pydantic import BaseModel, ConfigDict, Field

from .config import PROJECT_ROOT
from .contract import SCHEMA_VERSION, check_record, record_to_frame
from .data import FEATURES
from .metrics import build_logger, build_metrics, make_middleware, set_model_info
from .prediction_log import PredictionLog
from .store import MODEL_FILE, PROVENANCE_FILE

# The decision threshold the gate's metrics were computed with (model.predict).
THRESHOLD = 0.5
MOUNT_DIR_ENV = "KSERVE_MODEL_DIR"
DEFAULT_MOUNT_DIR = "/mnt/models"
BAKED_FILE = "baked.json"


class PredictionRequest(BaseModel):
    """One customer, as the raw data has it, without customerID and Churn.

    The fields repeat the contract's columns; tests/test_api.py checks that the two
    lists agree. Allowed VALUES are not repeated here: pandera checks them, so the
    422 names the contract's check.
    """

    model_config = ConfigDict(extra="forbid")  # mirrors the contract's strict=True

    gender: str = Field(..., examples=["Male"])
    SeniorCitizen: int = Field(..., description="0 or 1", examples=[0])
    Partner: str = Field(..., examples=["No"])
    Dependents: str = Field(..., examples=["No"])
    tenure: int = Field(..., description="months with the company, 0-72", examples=[1])
    PhoneService: str = Field(..., examples=["Yes"])
    MultipleLines: str = Field(..., examples=["Yes"])
    InternetService: str = Field(..., examples=["Fiber optic"])
    OnlineSecurity: str = Field(..., examples=["No"])
    OnlineBackup: str = Field(..., examples=["No"])
    DeviceProtection: str = Field(..., examples=["No"])
    TechSupport: str = Field(..., examples=["No"])
    StreamingTV: str = Field(..., examples=["Yes"])
    StreamingMovies: str = Field(..., examples=["Yes"])
    Contract: str = Field(..., examples=["Month-to-month"])
    PaperlessBilling: str = Field(..., examples=["Yes"])
    PaymentMethod: str = Field(..., examples=["Electronic check"])
    MonthlyCharges: float = Field(..., description="15-150", examples=[94.0])
    TotalCharges: float = Field(..., description="0 for a customer never billed",
                                examples=[94.0])


class PredictionResponse(BaseModel):
    prediction: int = Field(..., description="1 = predicted to churn")
    probability: float
    store_version: str | None
    model_version: str | None
    revision: str | None
    schema_version: str


class HealthResponse(BaseModel):
    status: str
    store_version: str | None
    model_version: str | None
    run_id: str | None
    gate_verdict: str | None
    criteria_version: str | None
    schema_version: str
    model_source: str
    model_path: str
    revision: str | None


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def model_location(project_root: Path = PROJECT_ROOT) -> tuple[Path, str]:
    """The model file this process loads, and how it got there."""
    explicit = os.getenv("MODEL_PATH")
    if explicit:
        return Path(explicit), f"MODEL_PATH={explicit}"
    mounted = Path(os.getenv(MOUNT_DIR_ENV, DEFAULT_MOUNT_DIR)) / MODEL_FILE
    if mounted.exists():
        return mounted, "fetched by KServe's storage initializer"
    local = project_root / "models" / MODEL_FILE
    if (project_root / "models" / BAKED_FILE).exists():
        return local, "baked into the image"
    return local, "working tree"


def provenance(model_path: Path, project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """What the loaded model is: run id, gate verdict and store version."""
    beside = _read_json(model_path.parent / PROVENANCE_FILE)
    if beside:
        return beside
    baked = _read_json(project_root / "models" / BAKED_FILE)
    if baked:  # build args default to the string "none" for a value that was unknown
        return {key: None if value == "none" else value for key, value in baked.items()}
    # Working tree: the verdict counts only if it was recorded for THIS run.
    run_id = _read_json(project_root / "models" / "run.json").get("run_id")
    gate = _read_json(project_root / "reports" / "gate.json")
    matches = bool(run_id) and gate.get("run_id") == run_id
    return {"store_version": None, "model_version": None, "run_id": run_id,
            "gate_verdict": gate.get("verdict") if matches else None,
            "criteria_version": gate.get("criteria_version") if matches else None}


def create_app(registry: CollectorRegistry | None = None) -> FastAPI:
    """Build the app. A test passes a fresh registry, so it can build many apps."""
    registry = registry if registry is not None else CollectorRegistry()
    model_path, origin = model_location()
    identity = provenance(model_path)
    revision = os.getenv("K_REVISION")  # set by Knative in every container it runs

    app = FastAPI(title="Telco churn prediction", version=SCHEMA_VERSION,
                  description="Scores one customer's churn risk. The request is checked "
                              "against the HW2 model-input contract before the model runs.")
    # Loaded once. If it is missing, /health says 503 and the pod never gets traffic.
    app.state.model = joblib.load(model_path) if model_path.exists() else None
    app.state.identity = identity

    metrics = build_metrics(registry)
    logger = build_logger()
    set_model_info(metrics, identity, SCHEMA_VERSION)
    app.middleware("http")(make_middleware(metrics, logger))
    predictions = PredictionLog.from_env()
    if predictions.enabled:
        logger.info(json.dumps({"event": "prediction_log_enabled",
                                "path": str(predictions.path),
                                "max_rows": predictions.max_rows}))

    @app.get("/metrics", include_in_schema=False)
    def metrics_endpoint() -> Response:
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """200 with the loaded model's identity; 503 until a model is loaded."""
        if app.state.model is None:
            raise HTTPException(status_code=503,
                                detail=f"model not loaded from {model_path}: not ready")
        return HealthResponse(
            status="ok",
            store_version=identity.get("store_version"),
            model_version=identity.get("model_version"),
            run_id=identity.get("run_id"),
            gate_verdict=identity.get("gate_verdict"),
            criteria_version=identity.get("criteria_version"),
            schema_version=SCHEMA_VERSION,
            model_source=origin,
            model_path=str(model_path),
            revision=revision,
        )

    @app.post("/predict", response_model=PredictionResponse,
              responses={422: {"description": "the record failed the contract"},
                         503: {"description": "no model loaded"}})
    def predict(body: PredictionRequest, request: Request) -> PredictionResponse:
        if app.state.model is None:
            raise HTTPException(status_code=503, detail="model not loaded")
        record = body.model_dump()
        report = check_record(record)
        if not report["passed"]:
            for check, count in report["by_check"].items():
                metrics["violations"].labels(check=check).inc(count)
            raise HTTPException(status_code=422, detail={
                "message": "the record failed the model-input contract",
                "contract": report["contract"], "schema_version": SCHEMA_VERSION,
                "failed_checks": sorted(report["by_check"]),
                "failures": report["failures"],
            })

        frame = record_to_frame(record)[FEATURES]
        probability = float(app.state.model.predict_proba(frame)[0, 1])
        prediction = int(probability >= THRESHOLD)
        metrics["predictions"].labels(outcome="churn" if prediction else "stay").inc()
        metrics["score"].observe(probability)
        predictions.record(record, probability, prediction, identity.get("store_version"),
                           getattr(request.state, "request_id", None))
        return PredictionResponse(
            prediction=prediction, probability=round(probability, 4),
            store_version=identity.get("store_version"),
            model_version=identity.get("model_version"),
            revision=revision, schema_version=SCHEMA_VERSION,
        )

    return app


def __getattr__(name: str) -> Any:
    """`uvicorn mlops_project.api:app` builds the served app on first access.

    Lazily, so importing this module (tests, the CLI) loads no model. The served app
    uses the global registry, which adds the process_* and python_* metrics.
    """
    if name == "app":
        globals()["app"] = create_app(REGISTRY)
        return globals()["app"]
    raise AttributeError(name)
