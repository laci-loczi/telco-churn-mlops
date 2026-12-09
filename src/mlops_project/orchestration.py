"""The orchestration logic as plain functions (HW3).

Nothing here imports Prefect. `tasks.py` and `flows.py` put the decorators on
top, so every decision below (is params.yaml committed, which DVC stage
failed, is a dvc error worth retrying, what does a run record look like) is
tested without a server, a flow run or Docker.

None of these modules is a dependency of a DVC stage, so adding the flow does
not make `dvc repro` re-run anything.
"""

from __future__ import annotations

import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import yaml

# The DVC stages, in dvc.yaml order. Used to say which ones never started.
STAGES = ("validate", "prepare", "train", "evaluate", "gate")

# What the deployment runs. `src/main.py flow --scheduled` calls the flow with
# exactly these values, so the manual reproduction of a scheduled run cannot
# drift from the schedule.
SCHEDULED_PARAMETERS = {
    "pull": True,                       # a scheduled run cannot trust the workspace
    "push": True,                       # leave the new outputs in Silo for the next run
    "register_model_version": False,    # a GO is necessary for a release, not sufficient
    "require_committed_params": True,   # nobody is there to say which values were used
}
DEPLOYMENT_NAME = "weekly-retrain"
DEFAULT_CRON = "0 3 * * 1"              # Monday 03:00
TIMEZONE = "Europe/Budapest"

RECORD_PATH = Path("reports") / "flow_runs.jsonl"

UNCOMMITTED_PARAMS_MESSAGE = (
    "params.yaml has uncommitted changes (staged or unstaged), so this run refuses to "
    "train: a scheduled model must come from a configuration that is in Git. Fix: commit "
    "the change (`git add params.yaml && git commit -m \"...\"`) or undo it "
    "(`git restore --staged --worktree params.yaml`), then run again. For an experiment, "
    "run the flow manually without --scheduled; its record will say \"uncommitted\"."
)


class UncommittedParams(RuntimeError):
    """The run requires a committed params.yaml and the file has changes."""


class PipelineFailed(RuntimeError):
    """`dvc repro` failed somewhere other than the gate. Carries the stage summary."""

    def __init__(self, message: str, summary: dict | None = None):
        super().__init__(message, summary)
        self.message, self.summary = message, summary

    def __str__(self) -> str:
        return self.message


# ── params.yaml in Git ──────────────────────────────────────────────────────


def params_status(project_root: Path, path: str = "params.yaml") -> str:
    """'committed' when `path` has no staged or unstaged change, else 'uncommitted'.

    `git status --porcelain` lists both kinds. Anything git cannot answer (not a
    repository, git missing) counts as uncommitted: the safe side for a refusal.
    """
    try:
        result = subprocess.run(["git", "status", "--porcelain", "--", path],
                                cwd=project_root, capture_output=True, text=True, check=False)
    except OSError:
        return "uncommitted"
    if result.returncode != 0:
        return "uncommitted"
    return "committed" if not result.stdout.strip() else "uncommitted"


def read_params_used(lock_path: Path, stage: str = "train") -> dict:
    """The parameter values `stage` last ran with, as dvc.lock records them.

    The lock, not params.yaml: it says what the model was built from, even if
    someone edits params.yaml after the run.
    """
    lock = yaml.safe_load(lock_path.read_text(encoding="utf-8")) or {}
    recorded = (lock.get("stages", {}).get(stage) or {}).get("params") or {}
    flat: dict = {}
    for values in recorded.values():          # one entry per params file
        _flatten(values, "", flat)
    return flat


def _flatten(node, prefix: str, out: dict) -> None:
    """{'train': {'C': 1.0}} -> {'train.C': 1.0} (dvc.lock stores a whole section)."""
    if isinstance(node, dict):
        for key, value in node.items():
            _flatten(value, f"{prefix}.{key}" if prefix else str(key), out)
    else:
        out[prefix] = node


# ── reading `dvc repro` ─────────────────────────────────────────────────────

_RAN = re.compile(r"Running stage '([\w-]+)'")
_SKIPPED = re.compile(r"Stage '([\w-]+)' didn't change, skipping")
_FAILED = re.compile(r"failed to reproduce '([\w-]+)'")


def repro_summary(output: str) -> dict:
    """Which DVC stages ran, were skipped, failed, or never started."""
    ran = list(dict.fromkeys(_RAN.findall(output)))
    skipped = list(dict.fromkeys(_SKIPPED.findall(output)))
    failed = (_FAILED.findall(output) or [None])[-1]
    seen = set(ran) | set(skipped)
    not_reached = [stage for stage in STAGES if stage not in seen] if failed else []
    return {"ran": ran, "skipped": skipped, "failed": failed, "not_reached": not_reached}


def classify_repro(returncode: int, output: str) -> str:
    """'ok', 'gate' (the model gate said NO-GO: an answer) or 'failed' (a fault)."""
    if returncode == 0:
        return "ok"
    return "gate" if repro_summary(output)["failed"] == "gate" else "failed"


# ── which dvc errors are worth a retry ─────────────────────────────────────

# A retry cannot fix these: wrong credentials, a missing object, a bad config.
_PERMANENT_DVC_ERRORS = (
    "InvalidAccessKeyId", "SignatureDoesNotMatch", "AccessDenied", "NoSuchBucket",
    "missing", "not found", "unexpected error: config",
)


def is_transient_dvc_error(message: str) -> bool:
    """False for failures that the same call will repeat; True otherwise."""
    lowered = message.lower()
    return not any(marker.lower() in lowered for marker in _PERMANENT_DVC_ERRORS)


# ── the run record (R5) ─────────────────────────────────────────────────────


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def new_record(parameters: dict, flow_run: str | None, deployment: str | None) -> dict:
    return {
        "started_at": now_iso(),
        "finished_at": None,
        "flow_run": flow_run,
        "trigger": f"deployment:{deployment}" if deployment else "manual",
        "parameters": dict(parameters),
        "status": "RUNNING",
        "failed_task": None,
        "error": None,
        "tasks_completed": [],
        "dvc_stages": None,
        "params_yaml": None,
        "params_used": None,
        "git_commit": None,
        "mlflow_run_id": None,
        "gate_verdict": None,
        "registered_version": None,
    }


def finish_record(record: dict, error: BaseException | None, failed_task: str | None) -> dict:
    """Set status, error and finish time. A gate refusal is NO-GO, not FAILED."""
    from .pipeline import GateRefused

    record["finished_at"] = now_iso()
    if error is None:
        record["status"] = "COMPLETED"
    else:
        record["status"] = "NO-GO" if isinstance(error, GateRefused) else "FAILED"
        record["failed_task"] = failed_task
        record["error"] = f"{type(error).__name__}: {str(error).strip()[:500]}"
    return record


def append_record(path: Path, record: dict) -> str:
    """Append one JSON line (fixed keys, sorted) and return it."""
    line = json.dumps(record, sort_keys=True, default=str)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(line + "\n")
    return line


def read_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def format_record(record: dict) -> str:
    """One human line per run, for the terminal (the JSON line is the record)."""
    params = record.get("params_used") or {}
    values = ", ".join(f"{k}={v}" for k, v in sorted(params.items()))
    parts = [
        f"{record.get('finished_at')} {record.get('flow_run')} [{record.get('trigger')}]",
        f"status={record.get('status')}",
    ]
    if record.get("failed_task"):
        parts.append(f"failed_task={record['failed_task']}")
    if record.get("params_yaml"):
        parts.append(f"params.yaml {record['params_yaml']}")
    if values:
        parts.append(values)
    if record.get("gate_verdict"):
        parts.append(f"gate={record['gate_verdict']}")
    if record.get("registered_version"):
        parts.append(f"registered=v{record['registered_version']}")
    if record.get("error"):
        parts.append(f"error={record['error'].splitlines()[0]}")
    return " | ".join(parts)


# ── the client/server pin ───────────────────────────────────────────────────


def pinned_versions(project_root: Path) -> tuple[str | None, str | None]:
    """(prefect version in pyproject.toml, Prefect image tag in compose.yaml)."""
    pyproject = (project_root / "pyproject.toml").read_text(encoding="utf-8")
    compose = (project_root / "compose.yaml").read_text(encoding="utf-8")
    client = re.search(r'"prefect==([\d.]+)"', pyproject)
    server = re.search(r"image:\s*prefecthq/prefect:([\d.]+)-", compose)
    return (client.group(1) if client else None, server.group(1) if server else None)
