# The serving image (HW4 R2). `make image` builds it, and only after a GO for the run
# in models/run.json. The model is copied in at build time, so the container starts
# without MLflow, Silo or a network. On KServe, MODEL_PATH points at the store version
# the storage initializer mounted instead (k8s/inferenceservice*.yaml).
FROM python:3.12-slim

# Provenance from `make image`: OCI labels for `docker inspect`, baked.json for /health.
ARG RUN_ID="none"
ARG GATE_VERDICT="none"
ARG CRITERIA_VERSION="none"
ARG MODEL_VERSION="none"

LABEL org.opencontainers.image.title="telco-churn-api" \
      mlops.telco.run-id="${RUN_ID}" \
      mlops.telco.gate-verdict="${GATE_VERDICT}" \
      mlops.telco.criteria-version="${CRITERIA_VERSION}" \
      mlops.telco.model-version="${MODEL_VERSION}"

WORKDIR /app
COPY --from=ghcr.io/astral-sh/uv:0.12.21 /uv /usr/local/bin/uv

# Locked dependencies first, so a code change does not reinstall them. --no-dev leaves
# out the test and drift groups (no pytest, no Evidently in the image).
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN uv sync --locked --no-dev

# The model, and the note saying which model it is (read by /health).
COPY models/model.joblib ./models/model.joblib
RUN printf '{"store_version": null, "model_version": "%s", "run_id": "%s", "gate_verdict": "%s", "criteria_version": "%s", "source": "baked into the image by make image"}\n' \
      "${MODEL_VERSION}" "${RUN_ID}" "${GATE_VERDICT}" "${CRITERIA_VERSION}" \
      > ./models/baked.json

# The prediction log's directory (bind-mounted by compose.yaml), owned by the image.
RUN mkdir -p /app/predictions
ENV PYTHONUNBUFFERED=1
EXPOSE 8000

# One worker: each worker process keeps its own metric counters.
CMD ["uv", "run", "--no-dev", "--no-sync", "uvicorn", "mlops_project.api:app", \
     "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
