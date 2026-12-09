"""The model store: published model versions the cluster loads at pod start.

    model-store/
      v1/  model.joblib  provenance.json    logreg C=1.0, GO   (the pipeline's model)
      v2/  model.joblib  provenance.json    logreg C=0.1, GO   (the candidate)
      v3/  model.joblib  provenance.json    the NO-GO model, published only with --force

Publishing is a file copy, so it is another way into production next to
`register` and `make image`, and it asks the same question first: is there a GO
recorded for THIS model's run (`registry.publish_decision`)? `--force` publishes
anyway and writes the real verdict into provenance.json, so the pod still says it.

The folder is git-ignored. kind mounts it into the node (k8s/kind-cluster.yaml).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from .config import Settings

MODEL_FILE = "model.joblib"
PROVENANCE_FILE = "provenance.json"
VERSION_PATTERN = re.compile(r"^v\d+$")

# The committed files a training run rewrites (dvc.lock is also STAGED: autostage).
GUARDED = ["params.yaml", "dvc.lock", "models/run.json", "metrics", "reports",
           "data/telco_churn.csv.dvc"]


class PublishRefused(SystemExit):
    """Publishing a model without a GO for its run. Exits non-zero with the reason."""


def store_dir(settings: Settings) -> Path:
    return settings.project_root / "model-store"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _git(settings: Settings, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=settings.project_root, capture_output=True,
                            text=True, check=False)
    return result.stdout.strip()


def registry_version(settings: Settings, run_id: str | None) -> str | None:
    """The registry version made from this run, if any. Never the alias's version."""
    from .tracking import mlflow_available

    if not run_id or not mlflow_available(settings):
        return None
    try:
        from mlflow.tracking import MlflowClient

        found = MlflowClient(settings.mlflow_tracking_uri).search_model_versions(
            f"name='{settings.registered_model_name}' and run_id='{run_id}'")
    except Exception:  # noqa: BLE001 -- the registry is optional here
        return None
    return str(found[0].version) if found else None


def build_provenance(settings: Settings, version: str) -> dict[str, Any]:
    """What the pod will say about this model, from what the pipeline recorded."""
    from .versioning import pointer_md5

    run_id = _read_json(settings.run_info_path).get("run_id")
    gate = _read_json(settings.gate_path)
    for_this_run = bool(run_id) and gate.get("run_id") == run_id
    params = yaml.safe_load(settings.params_path.read_text(encoding="utf-8")) or {}
    return {
        "store_version": version,
        "model_version": registry_version(settings, run_id),
        "run_id": run_id,
        # A verdict recorded for another run says nothing about this model.
        "gate_verdict": gate.get("verdict") if for_this_run else None,
        "gate_reasons": gate.get("reasons", []) if for_this_run else [],
        "criteria_version": gate.get("criteria_version") if for_this_run else None,
        "train_params": params.get("train", {}),
        "metrics": _read_json(settings.metrics_path),
        "data_md5": pointer_md5(settings.pointer_path),
        "git_commit": _git(settings, "rev-parse", "--short", "HEAD") or None,
        "published_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source": f"model store {version}",
    }


def publish_version(settings: Settings, version: str, *, force: bool = False) -> dict[str, Any]:
    """Copy models/model.joblib into model-store/<version>/ with its provenance.

    Refuses (PublishRefused, nothing written) unless reports/gate.json is a GO for
    the run in models/run.json. `force=True` publishes anyway.
    """
    from .registry import publish_decision

    if not VERSION_PATTERN.match(version):
        raise ValueError(f"store version {version!r}: use v1, v2, ...")
    model = settings.model_path
    if not model.exists():
        raise FileNotFoundError(f"{model} does not exist: run `dvc repro` first")

    run_id = _read_json(settings.run_info_path).get("run_id")
    gate = _read_json(settings.gate_path) if settings.gate_path.exists() else None
    allowed, reason = publish_decision(gate, run_id)
    if not allowed and not force:
        raise PublishRefused(
            f"REFUSING to publish {version}: {reason}. Only a model with a GO for its own "
            "run may be published; --force (make ... FORCE=1) publishes it anyway.")

    record = build_provenance(settings, version)
    record["forced"] = bool(force and not allowed)
    target = store_dir(settings) / version
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model, target / MODEL_FILE)
    (target / PROVENANCE_FILE).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n",
                                          encoding="utf-8")
    return {"version": version, "path": target, "provenance": record, "reason": reason}


def list_versions(settings: Settings) -> list[dict[str, Any]]:
    root = store_dir(settings)
    if not root.exists():
        return []
    rows = []
    for path in sorted((p for p in root.iterdir() if p.is_dir()),
                       key=lambda p: (len(p.name), p.name)):
        record = _read_json(path / PROVENANCE_FILE)
        params = record.get("train_params") or {}
        rows.append({
            "version": path.name,
            "has_model": (path / MODEL_FILE).exists(),
            "model": f"{params.get('family')} C={params.get('C')} cw={params.get('class_weight')}",
            "gate_verdict": record.get("gate_verdict"),
            "forced": record.get("forced", False),
            "roc_auc": (record.get("metrics") or {}).get("roc_auc"),
            "recall": (record.get("metrics") or {}).get("recall"),
            "run_id": record.get("run_id"),
        })
    return rows


def format_versions(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "  (the store is empty: make model-publish VERSION=v1)"
    header = (f"  {'version':8} {'model':34} {'gate':6} {'roc_auc':8} {'recall':7} "
              f"{'file':5} run")
    lines = [header, "  " + "-" * (len(header) + 30)]
    for r in rows:
        verdict = f"{r['gate_verdict']}{'*' if r['forced'] else ''}"
        lines.append(f"  {r['version']:8} {r['model']:34} {verdict:6} {str(r['roc_auc']):8} "
                     f"{str(r['recall']):7} {'yes' if r['has_model'] else 'NO':5} "
                     f"{r['run_id'] or '-'}")
    if any(r["forced"] for r in rows):
        lines.append("  * published with --force")
    return "\n".join(lines)


# ── publishing a variant: retrain with other params, publish, restore ────────

def _set_param(text: str, dotted: str, value: str) -> str:
    """Replace one `  key: value` line under a top-level section of params.yaml."""
    section, key = dotted.split(".", 1)
    # The section header, any indented or comment lines, then `  key:` and its value
    # token. Only the token is replaced, so an inline comment after it survives.
    pattern = re.compile(
        rf"(?m)^({re.escape(section)}:[ \t]*\n(?:[ #][^\n]*\n|\n)*?  {re.escape(key)}:)[ \t]+[^\s#]+")
    new, count = pattern.subn(rf"\g<1> {value}", text, count=1)
    if count != 1:
        raise ValueError(f"params.yaml has no `{dotted}` line to change")
    return new


def _run(settings: Settings, *command: str) -> int:
    print(f"$ {' '.join(command)}", flush=True)
    return subprocess.run(list(command), cwd=settings.project_root, check=False).returncode


def restore_committed(settings: Settings) -> None:
    """Back to HEAD: params, lock (also unstaged), outputs; then the model from the cache."""
    print("\n=== restore the committed state (Git + DVC cache, no retraining) ===", flush=True)
    _run(settings, "git", "restore", "--source=HEAD", "--staged", "--worktree", "--", *GUARDED)
    _run(settings, sys.executable, "-m", "dvc", "checkout", "--force")


def publish_variant(settings: Settings, version: str, overrides: dict[str, str],
                    *, force: bool = False) -> int:
    """Retrain with `overrides` (e.g. {"train.C": "0.1"}) through `dvc repro` and the
    gate, publish the result as `version`, then restore the committed state."""
    status = _git(settings, "status", "--porcelain", "--", *GUARDED)
    if status:
        raise SystemExit("refusing: these files differ from HEAD, and the restore at the end "
                         f"would discard them:\n{status}")
    text = settings.params_path.read_text(encoding="utf-8")
    for key, value in overrides.items():
        text = _set_param(text, key, value)
    with open(settings.params_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    print(f"params.yaml: {overrides}", flush=True)
    try:
        code = _run(settings, sys.executable, "-m", "dvc", "repro")
        print(f"[dvc repro exit code {code}: {'GO' if code == 0 else 'stopped (NO-GO?)'}]")
        try:
            result = publish_version(settings, version, force=force)
        except PublishRefused as refusal:
            print(f"\n{refusal}", flush=True)
            return 1
        print(f"\npublished {version} -> {result['path']}"
              f"{'  (FORCED)' if result['provenance']['forced'] else ''}")
        return 0
    finally:
        restore_committed(settings)
