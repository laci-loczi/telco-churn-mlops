"""Prefect tasks for the training flow (HW3).

Read the `retries=` arguments as a map of where this pipeline crosses the
network and is safe to repeat. Four tasks have them; the other five do not,
and docs/hw3.md (R2) gives the reason for each one.

The logic lives in plain functions (`orchestration.py`, `pipeline.py`,
`registry.py`); a task here only adds the retry policy and the run record.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys

from prefect import get_run_logger, task
from prefect.tasks import exponential_backoff

from . import orchestration
from .config import Settings
from .pipeline import GateRefused
from .registry import publish_decision
from .tracking import mlflow_available


def _log():
    """The run logger inside a run, a plain logger outside one (so `task.fn` works)."""
    try:
        return get_run_logger()
    except Exception:  # noqa: BLE001 -- MissingContextError outside a run
        return logging.getLogger(__name__)


def _dvc(settings: Settings, *args: str) -> subprocess.CompletedProcess:
    """Run `python -m dvc ...` in the project root. AWS_* come from .env (load_settings)."""
    return subprocess.run([sys.executable, "-m", "dvc", *args], cwd=settings.project_root,
                          capture_output=True, text=True, encoding="utf-8", errors="replace",
                          check=False)


def _retry_transient_dvc(task, task_run, state) -> bool:
    """retry_condition_fn: do not retry a dvc failure that a retry cannot fix."""
    try:
        error = state.result(raise_on_failure=False)
    except Exception as exc:  # noqa: BLE001
        error = exc
    return orchestration.is_transient_dvc_error(str(error))


# ── retry policies: one place, so the policy is visible ─────────────────────

# Silo (dvc pull/push): idempotent, content-addressed transfers. Delays 2, 4, 8 s
# (+ up to 50% jitter), only for errors a retry can fix.
STORAGE_RETRIES = {
    "retries": 3,
    "retry_delay_seconds": exponential_backoff(backoff_factor=2),
    "retry_jitter_factor": 0.5,
    "retry_condition_fn": _retry_transient_dvc,
}

# MLflow health check: read-only. 2, 4, 8, 16 s (+ jitter): ~30 s for a restart.
MLFLOW_RETRIES = {
    "retries": 4,
    "retry_delay_seconds": exponential_backoff(backoff_factor=2),
    "retry_jitter_factor": 0.5,
}

# Registry: NOT idempotent (each call can create a version); safe to retry only
# because registry.register() looks for an existing version of this run first.
REGISTRY_RETRIES = {
    "retries": 2,
    "retry_delay_seconds": exponential_backoff(backoff_factor=3),
    "retry_jitter_factor": 0.5,
}


# ── no retries: local and deterministic ─────────────────────────────────────


@task
def check_params_committed(settings: Settings) -> str:
    """'committed' or 'uncommitted' (staged or unstaged changes to params.yaml)."""
    status = orchestration.params_status(settings.project_root)
    _log().info("params.yaml is %s", status)
    return status


@task
def run_pipeline(settings: Settings) -> dict:
    """`dvc repro` as ONE task: DVC decides which of the five stages are stale.

    Returns the stage summary when the run succeeded or stopped at the gate (a
    NO-GO is an answer; `enforce_gate` turns it into the refusal). Raises
    PipelineFailed for anything else. No retries: a failing stage is a data,
    code or config fault and fails again the same way.
    """
    logger = _log()
    result = _dvc(settings, "repro")
    output = (result.stdout or "") + "\n" + (result.stderr or "")
    for line in output.splitlines():
        if line.strip() and "it/s]" not in line:     # skip MLflow progress bars
            logger.info("dvc | %s", line.rstrip())
    summary = orchestration.repro_summary(output)
    logger.info("DVC stages ran=%s skipped=%s failed=%s not_reached=%s",
                summary["ran"], summary["skipped"], summary["failed"], summary["not_reached"])
    outcome = orchestration.classify_repro(result.returncode, output)
    if outcome == "failed":
        tail = "\n  ".join((result.stderr or "").strip().splitlines()[-4:])
        raise orchestration.PipelineFailed(
            f"dvc repro failed at stage '{summary['failed']}' (exit {result.returncode}); "
            f"stages never started: {summary['not_reached']}\n  {tail}", summary)
    return summary


@task
def read_params_used(settings: Settings) -> dict:
    """The `train` stage's parameter values, from dvc.lock."""
    params = orchestration.read_params_used(settings.project_root / "dvc.lock")
    _log().info("train used %s", params)
    return params


@task
def enforce_gate(settings: Settings) -> dict:
    """Raise GateRefused unless reports/gate.json is a GO for the model in models/run.json.

    The same `publish_decision` that `register` uses, so the flow cannot publish
    what the HW2 gate refused. No retries: a verdict is an answer, not a glitch.
    """
    gate = json.loads(settings.gate_path.read_text(encoding="utf-8")) \
        if settings.gate_path.exists() else None
    run_id = json.loads(settings.run_info_path.read_text(encoding="utf-8")).get("run_id") \
        if settings.run_info_path.exists() else None
    allowed, reason = publish_decision(gate, run_id)
    _log().info("gate: %s", reason)
    if not allowed:
        raise GateRefused(reason)
    return {"verdict": gate["verdict"], "criteria_version": gate.get("criteria_version"),
            "summary": gate.get("summary"), "run_id": run_id}


@task
def record_run(settings: Settings, record: dict) -> str:
    """Append the run record to reports/flow_runs.jsonl and log it in a fixed format.

    Runs on success AND failure (the flow calls it in `finally`). No retries:
    appending is not idempotent (a retry after a partial write duplicates the
    line), and a full or read-only disk is not transient.
    """
    line = orchestration.append_record(settings.project_root / orchestration.RECORD_PATH,
                                       record)
    _log().info("FLOW-RUN-RECORD %s", line)
    return line


# ── retries: the network edges ──────────────────────────────────────────────


@task(**MLFLOW_RETRIES)
def wait_for_mlflow(settings: Settings) -> bool:
    """Fail (and retry) until MLflow answers /health.

    Without this, `train` would quietly train without logging a run when MLflow
    is restarting, and the gate would later refuse a model with no run id.
    """
    if not mlflow_available(settings, timeout=3.0):
        raise ConnectionError(f"MLflow not reachable at {settings.mlflow_tracking_uri}")
    return True


@task(**STORAGE_RETRIES)
def pull_data(settings: Settings) -> bool:
    """`dvc pull` of the dataset pointer from Silo. Idempotent: same md5, same bytes."""
    result = _dvc(settings, "pull", "data/telco_churn.csv.dvc")
    if result.returncode != 0:
        detail = ((result.stderr or "") + (result.stdout or "")).strip().splitlines()[-4:]
        raise RuntimeError("dvc pull failed: " + " | ".join(detail))
    _log().info("dvc pull: %s", (result.stdout or "").strip().splitlines()[-1:] or "ok")
    return True


@task(**STORAGE_RETRIES)
def push_data(settings: Settings) -> bool:
    """`dvc push` of the data and pipeline outputs. Idempotent for the same reason."""
    result = _dvc(settings, "push")
    if result.returncode != 0:
        detail = ((result.stderr or "") + (result.stdout or "")).strip().splitlines()[-4:]
        raise RuntimeError("dvc push failed: " + " | ".join(detail))
    _log().info("dvc push: %s", (result.stdout or "").strip().splitlines()[-1:] or "ok")
    return True


@task(**REGISTRY_RETRIES)
def register_model(settings: Settings) -> str:
    """Register the gated model and move the alias. NOT idempotent by itself.

    `registry.register` re-checks the gate verdict, then searches for a version
    of this run before creating one, so a retry after a lost response finds the
    version the first attempt created instead of registering a duplicate.
    """
    from .registry import register

    result = register(settings)
    _log().info("%s version %s, alias @%s (%s)", result["name"], result["version"],
                result["alias"],
                "already registered" if result["already_registered"] else "new version")
    return str(result["version"])
