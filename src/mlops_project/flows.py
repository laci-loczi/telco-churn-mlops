"""The training flow (HW3).

    check_params_committed -> wait_for_mlflow -> [pull_data] -> run_pipeline
    -> read_params_used -> enforce_gate -> [push_data] -> [register_model]
    and, on every path, record_run.

`run_pipeline` is `dvc repro` (validate -> prepare -> train -> evaluate -> gate):
DVC decides what is stale, Prefect records what ran, retries the network edges
and keeps the history.

Flow parameters choose what a run DOES (pull, push, register, refuse an
uncommitted params.yaml). They never change how the model is built: the
hyperparameters stay in params.yaml, which DVC hashes and Git versions.
Parameters are plain booleans so a scheduled run can validate them.
"""

from __future__ import annotations

from prefect import flow, get_run_logger

from . import orchestration
from .config import load_settings
from .tasks import (
    check_params_committed,
    enforce_gate,
    pull_data,
    push_data,
    read_params_used,
    record_run,
    register_model,
    run_pipeline,
    wait_for_mlflow,
)


def _runtime_names() -> tuple[str | None, str | None]:
    """(flow-run name, deployment name or None) from Prefect's runtime context."""
    try:
        from prefect.runtime import deployment, flow_run

        return flow_run.name, deployment.name
    except Exception:  # noqa: BLE001
        return None, None


def _current_run_id(settings) -> str | None:
    import json

    if not settings.run_info_path.exists():
        return None
    return json.loads(settings.run_info_path.read_text(encoding="utf-8")).get("run_id")


@flow(name="telco-churn-training", log_prints=True)
def training_flow(
    pull: bool = False,
    push: bool = False,
    register_model_version: bool = False,
    require_committed_params: bool = False,
) -> dict:
    """Train, gate and (optionally) publish the churn model, recording every run.

    `register_model_version`, not `register`: that name shadows an attribute of
    the pydantic model Prefect builds from this signature.
    """
    settings = load_settings()
    logger = get_run_logger()
    flow_run, deployment = _runtime_names()
    record = orchestration.new_record(
        {"pull": pull, "push": push, "register_model_version": register_model_version,
         "require_committed_params": require_committed_params},
        flow_run, deployment)
    record["git_commit"] = _git_commit(settings)

    step = "check_params_committed"
    error: BaseException | None = None
    try:
        record["params_yaml"] = check_params_committed(settings)
        if require_committed_params and record["params_yaml"] != "committed":
            raise orchestration.UncommittedParams(orchestration.UNCOMMITTED_PARAMS_MESSAGE)
        record["tasks_completed"].append(step)

        step = "wait_for_mlflow"
        wait_for_mlflow(settings)
        record["tasks_completed"].append(step)

        if pull:
            step = "pull_data"
            pull_data(settings)
            record["tasks_completed"].append(step)

        step = "run_pipeline"
        record["dvc_stages"] = run_pipeline(settings)
        record["tasks_completed"].append(step)

        step = "read_params_used"
        record["params_used"] = read_params_used(settings)
        record["mlflow_run_id"] = _current_run_id(settings)
        record["tasks_completed"].append(step)

        step = "enforce_gate"
        verdict = enforce_gate(settings)          # raises GateRefused on a NO-GO
        record["gate_verdict"] = verdict["verdict"]
        record["tasks_completed"].append(step)

        if push:
            step = "push_data"
            push_data(settings)
            record["tasks_completed"].append(step)

        if register_model_version:
            step = "register_model"
            record["registered_version"] = register_model(settings)
            record["tasks_completed"].append(step)
        return verdict

    except BaseException as exc:  # noqa: BLE001 -- recorded, then re-raised
        error = exc
        if isinstance(exc, orchestration.PipelineFailed) and exc.summary:
            record["dvc_stages"] = exc.summary
        if record["gate_verdict"] is None and step == "enforce_gate":
            record["gate_verdict"] = "NO-GO"
        if record["mlflow_run_id"] is None and step in ("read_params_used", "enforce_gate"):
            record["mlflow_run_id"] = _current_run_id(settings)
        logger.error("flow failed in task %s: %s", step, exc)
        raise

    finally:
        # The failure path reports too: the record is written whatever happened.
        orchestration.finish_record(record, error, step if error else None)
        record_run(settings, record)


def _git_commit(settings) -> str | None:
    from .versioning import git_commit

    return git_commit(settings.project_root)


def scheduled_run() -> dict:
    """Exactly what the deployment runs: the same flow with the same parameters."""
    return training_flow(**orchestration.SCHEDULED_PARAMETERS)


def serve(cron: str = orchestration.DEFAULT_CRON) -> None:
    """Create/update the deployment and execute its scheduled runs in this process.

    Stopping the process (Ctrl-C) pauses the schedule; no run starts and none fails.
    """
    from prefect.schedules import Cron

    training_flow.serve(
        name=orchestration.DEPLOYMENT_NAME,
        schedules=[Cron(cron, timezone=orchestration.TIMEZONE)],
        parameters=orchestration.SCHEDULED_PARAMETERS,
        description="Weekly retrain: pull data, dvc repro, gate, push. Never registers.",
        tags=["telco-churn", "scheduled"],
    )
