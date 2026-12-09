"""The training flow's logic (HW3 R9). No Docker, no external Prefect server.

Two kinds of test, as in the Week 8 lab:
- plain functions and `task.fn(...)`: the decisions, at no cost;
- real task and flow runs inside `prefect_test_harness` (a temporary local
  server, once per session): retries really retrying, the flow's order, the
  refusals and the failure record.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
import subprocess

import pytest
import yaml

from mlops_project import orchestration, tasks
from mlops_project.config import PROJECT_ROOT, load_settings
from mlops_project.pipeline import GateRefused


@pytest.fixture(scope="session")
def prefect_harness():
    from prefect.testing.utilities import prefect_test_harness

    with prefect_test_harness():
        yield


@pytest.fixture
def sandbox(tmp_path):
    return dataclasses.replace(load_settings(), project_root=tmp_path)


def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


# ── R1: client and server pinned together ───────────────────────────────────


def test_prefect_client_and_server_image_are_the_same_version():
    client, server = orchestration.pinned_versions(PROJECT_ROOT)
    assert client and client == server, f"pyproject prefect=={client}, compose image {server}"


# ── R2: the retry policy ────────────────────────────────────────────────────

ALL_TASKS = ["check_params_committed", "run_pipeline", "read_params_used", "enforce_gate",
             "record_run", "wait_for_mlflow", "pull_data", "push_data", "register_model"]


def test_only_the_network_tasks_retry():
    retrying = {name for name in ALL_TASKS if getattr(tasks, name).retries}
    assert retrying == {"wait_for_mlflow", "pull_data", "push_data", "register_model"}


def test_network_retries_back_off_exponentially_with_jitter():
    for network_task in (tasks.wait_for_mlflow, tasks.pull_data, tasks.push_data,
                         tasks.register_model):
        delays = network_task.retry_delay_seconds
        assert isinstance(delays, list) and len(delays) == network_task.retries
        assert all(a < b for a, b in zip(delays, delays[1:])), delays
        assert network_task.retry_jitter_factor > 0


@pytest.mark.parametrize("message, transient", [
    ("dvc pull failed: Could not connect to the endpoint URL", True),
    ("dvc push failed: Connection reset by peer", True),
    ("dvc pull failed: InvalidAccessKeyId: The Access Key Id does not exist", False),
    ("dvc pull failed: 1 file missing from remote", False),
])
def test_only_transient_dvc_errors_are_retried(message, transient):
    assert orchestration.is_transient_dvc_error(message) is transient


# ── R3: parameters in a commit ──────────────────────────────────────────────


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_params_status_sees_unstaged_and_staged_changes(tmp_path):
    (tmp_path / "params.yaml").write_text("train:\n  C: 1.0\n")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "params.yaml")
    _git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@example.com",
         "commit", "-q", "-m", "params")
    assert orchestration.params_status(tmp_path) == "committed"

    (tmp_path / "params.yaml").write_text("train:\n  C: 0.5\n")
    assert orchestration.params_status(tmp_path) == "uncommitted"      # unstaged
    _git(tmp_path, "add", "params.yaml")
    assert orchestration.params_status(tmp_path) == "uncommitted"      # staged


def test_params_used_come_from_dvc_lock_not_params_yaml(tmp_path):
    lock = {"stages": {"train": {"params": {"params.yaml": {
        "random_seed": 42, "train": {"C": 0.5, "family": "logreg"}}}}}}
    (tmp_path / "dvc.lock").write_text(yaml.safe_dump(lock))
    (tmp_path / "params.yaml").write_text("train:\n  C: 99\n")
    assert orchestration.read_params_used(tmp_path / "dvc.lock") == {
        "random_seed": 42, "train.C": 0.5, "train.family": "logreg"}


# ── reading dvc repro ───────────────────────────────────────────────────────

GATE_FAILED = """Stage 'validate' didn't change, skipping
Stage 'prepare' didn't change, skipping
Running stage 'train':
Running stage 'evaluate':
Running stage 'gate':
ERROR: failed to reproduce 'gate': failed to run: uv run python src/main.py gate, exited with 1
"""
VALIDATE_FAILED = """Running stage 'validate':
ERROR: failed to reproduce 'validate': failed to run: uv run python src/main.py validate
"""


def test_a_gate_refusal_is_told_apart_from_a_pipeline_fault():
    assert orchestration.classify_repro(0, "Data and pipelines are up to date.") == "ok"
    assert orchestration.classify_repro(1, GATE_FAILED) == "gate"
    assert orchestration.classify_repro(1, VALIDATE_FAILED) == "failed"
    summary = orchestration.repro_summary(VALIDATE_FAILED)
    assert summary["failed"] == "validate"
    assert summary["not_reached"] == ["prepare", "train", "evaluate", "gate"]


# ── R5: the record ──────────────────────────────────────────────────────────


def test_record_run_appends_one_json_line_per_run(sandbox):
    record = orchestration.new_record({"pull": False}, "a-run", None)
    orchestration.finish_record(record, GateRefused("gate verdict is NO-GO"), "enforce_gate")
    tasks.record_run.fn(sandbox, record)
    tasks.record_run.fn(sandbox, record)
    rows = orchestration.read_records(sandbox.project_root / orchestration.RECORD_PATH)
    assert len(rows) == 2
    assert rows[0]["status"] == "NO-GO" and rows[0]["failed_task"] == "enforce_gate"


# ── the flow, with stub tasks, as real flow runs ────────────────────────────


def _stub_flow(monkeypatch, sandbox, *, params="committed", repro_error=None, gate="GO"):
    from mlops_project import flows

    calls: dict = {"order": [], "records": []}

    def stub(name, result=None):
        def run(*_args, **_kwargs):
            calls["order"].append(name)
            return result
        return run

    def run_pipeline(_settings):
        calls["order"].append("run_pipeline")
        if repro_error:
            raise orchestration.PipelineFailed(
                repro_error, orchestration.repro_summary(VALIDATE_FAILED))
        return {"ran": ["train"], "skipped": [], "failed": None, "not_reached": []}

    def enforce_gate(_settings):
        calls["order"].append("enforce_gate")
        if gate != "GO":
            raise GateRefused("gate verdict is NO-GO: f1 0.41 < 0.55")
        return {"verdict": "GO"}

    def record_run(_settings, record):
        calls["order"].append("record_run")
        calls["records"].append(json.loads(json.dumps(record, default=str)))

    monkeypatch.setattr(flows, "load_settings", lambda: sandbox)
    monkeypatch.setattr(flows, "check_params_committed", stub("check_params_committed", params))
    monkeypatch.setattr(flows, "wait_for_mlflow", stub("wait_for_mlflow", True))
    monkeypatch.setattr(flows, "pull_data", stub("pull_data", True))
    monkeypatch.setattr(flows, "run_pipeline", run_pipeline)
    monkeypatch.setattr(flows, "read_params_used", stub("read_params_used", {"train.C": 0.5}))
    monkeypatch.setattr(flows, "enforce_gate", enforce_gate)
    monkeypatch.setattr(flows, "push_data", stub("push_data", True))
    monkeypatch.setattr(flows, "register_model", stub("register_model", "7"))
    monkeypatch.setattr(flows, "record_run", record_run)
    return flows, calls


def test_the_scheduled_parameters_run_the_whole_chain_and_never_register(
        prefect_harness, monkeypatch, sandbox):
    flows, calls = _stub_flow(monkeypatch, sandbox)
    assert flows.scheduled_run()["verdict"] == "GO"
    assert calls["order"] == ["check_params_committed", "wait_for_mlflow", "pull_data",
                              "run_pipeline", "read_params_used", "enforce_gate", "push_data",
                              "record_run"]
    assert calls["records"][-1]["status"] == "COMPLETED"
    assert calls["records"][-1]["params_yaml"] == "committed"


def test_the_scheduled_entry_point_refuses_uncommitted_params_before_training(
        prefect_harness, monkeypatch, sandbox):
    flows, calls = _stub_flow(monkeypatch, sandbox, params="uncommitted")
    with pytest.raises(orchestration.UncommittedParams, match="git restore"):
        flows.scheduled_run()
    assert "run_pipeline" not in calls["order"] and "pull_data" not in calls["order"]
    record = calls["records"][-1]
    assert record["status"] == "FAILED" and record["failed_task"] == "check_params_committed"


def test_a_manual_run_may_train_from_uncommitted_params_and_says_so(
        prefect_harness, monkeypatch, sandbox):
    flows, calls = _stub_flow(monkeypatch, sandbox, params="uncommitted")
    flows.training_flow()
    record = calls["records"][-1]
    assert record["status"] == "COMPLETED"
    assert record["params_yaml"] == "uncommitted"
    assert record["params_used"] == {"train.C": 0.5}


def test_a_refused_model_is_never_registered(prefect_harness, monkeypatch, sandbox):
    flows, calls = _stub_flow(monkeypatch, sandbox, gate="NO-GO")
    with pytest.raises(GateRefused):
        flows.training_flow(push=True, register_model_version=True)
    assert "register_model" not in calls["order"] and "push_data" not in calls["order"]
    assert calls["records"][-1]["status"] == "NO-GO"
    assert calls["records"][-1]["gate_verdict"] == "NO-GO"


def test_a_pipeline_failure_is_recorded_and_the_run_still_fails(
        prefect_harness, monkeypatch, sandbox):
    flows, calls = _stub_flow(monkeypatch, sandbox, repro_error="dvc repro failed at 'validate'")
    with pytest.raises(orchestration.PipelineFailed):
        flows.training_flow()
    assert calls["order"][-1] == "record_run"
    record = calls["records"][-1]
    assert record["status"] == "FAILED" and record["failed_task"] == "run_pipeline"
    assert record["dvc_stages"]["failed"] == "validate"
    assert record["dvc_stages"]["not_reached"] == ["prepare", "train", "evaluate", "gate"]
    assert record["tasks_completed"] == ["check_params_committed", "wait_for_mlflow"]


def test_the_flow_parameters_validate_like_a_scheduled_run():
    from mlops_project.flows import training_flow

    assert training_flow.validate_parameters(dict(orchestration.SCHEDULED_PARAMETERS)) \
        == orchestration.SCHEDULED_PARAMETERS


# ── retries really retry (real task runs, the project's tasks) ──────────────


def _in_a_flow(task_to_run, settings):
    from prefect import flow

    @flow
    def wrapper():
        return task_to_run(settings)

    return wrapper()


def test_wait_for_mlflow_retries_a_transient_outage_and_then_succeeds(
        prefect_harness, monkeypatch, sandbox):
    attempts = {"n": 0}

    def flaky(_settings, timeout=3.0):
        attempts["n"] += 1
        return attempts["n"] >= 3              # down, down, up

    monkeypatch.setattr(tasks, "mlflow_available", flaky)
    fast = tasks.wait_for_mlflow.with_options(retry_delay_seconds=0, retry_jitter_factor=0)
    assert _in_a_flow(fast, sandbox) is True
    assert attempts["n"] == 3


def test_a_permanent_outage_fails_after_every_retry(prefect_harness, monkeypatch, sandbox):
    attempts = {"n": 0}

    def down(_settings, timeout=3.0):
        attempts["n"] += 1
        return False

    monkeypatch.setattr(tasks, "mlflow_available", down)
    fast = tasks.wait_for_mlflow.with_options(retry_delay_seconds=0, retry_jitter_factor=0)
    with pytest.raises(ConnectionError):
        _in_a_flow(fast, sandbox)
    assert attempts["n"] == tasks.wait_for_mlflow.retries + 1


@pytest.mark.parametrize("stderr, expected_attempts", [
    ("ERROR: Could not connect to the endpoint URL", 4),    # transient: 1 + 3 retries
    ("ERROR: 1 file missing from remote", 1),               # permanent: no retry
])
def test_pull_data_retries_only_what_a_retry_can_fix(
        prefect_harness, monkeypatch, sandbox, stderr, expected_attempts):
    attempts = {"n": 0}

    def failing_dvc(_settings, *_args):
        attempts["n"] += 1
        return subprocess.CompletedProcess(["dvc"], 1, stdout="", stderr=stderr)

    monkeypatch.setattr(tasks, "_dvc", failing_dvc)
    fast = tasks.pull_data.with_options(retry_delay_seconds=0, retry_jitter_factor=0)
    with pytest.raises(RuntimeError, match="dvc pull failed"):
        _in_a_flow(fast, sandbox)
    assert attempts["n"] == expected_attempts
