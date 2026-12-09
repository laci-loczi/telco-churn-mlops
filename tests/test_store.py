"""R3: publishing to the model store checks the gate, like every path to production."""

from __future__ import annotations

import json

import pytest

from mlops_project import store as store_module
from mlops_project.config import Settings
from mlops_project.store import (
    MODEL_FILE,
    PROVENANCE_FILE,
    PublishRefused,
    _set_param,
    list_versions,
    publish_version,
)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """A project root with a model, its run id, a gate verdict, params and metrics."""
    monkeypatch.setattr(store_module, "registry_version", lambda settings, run_id: None)
    (tmp_path / "models").mkdir()
    (tmp_path / "reports").mkdir()
    (tmp_path / "metrics").mkdir()
    (tmp_path / "models" / "model.joblib").write_bytes(b"a model")
    (tmp_path / "models" / "run.json").write_text(json.dumps({"run_id": "abc123"}))
    (tmp_path / "metrics" / "metrics.json").write_text(json.dumps({"roc_auc": 0.85}))
    (tmp_path / "params.yaml").write_text("train:\n  family: logreg\n  C: 1.0\n")
    return Settings(project_root=tmp_path)


def gate(settings: Settings, verdict: str, run_id: str = "abc123") -> None:
    settings.gate_path.write_text(json.dumps({
        "verdict": verdict, "run_id": run_id, "criteria_version": "1.0.0",
        "reasons": [] if verdict == "GO" else ["floor.recall"]}))


def test_a_go_model_is_published_with_its_run_id_and_verdict(workspace):
    gate(workspace, "GO")
    result = publish_version(workspace, "v1")
    folder = workspace.project_root / "model-store" / "v1"
    assert (folder / MODEL_FILE).read_bytes() == b"a model"
    record = json.loads((folder / PROVENANCE_FILE).read_text())
    assert record["run_id"] == "abc123"
    assert record["gate_verdict"] == "GO"
    assert record["forced"] is False
    assert result["provenance"] == record


def test_a_no_go_model_is_refused_and_nothing_is_written(workspace):
    gate(workspace, "NO-GO")
    with pytest.raises(PublishRefused, match="REFUSING to publish v3"):
        publish_version(workspace, "v3")
    assert not (workspace.project_root / "model-store" / "v3").exists()


def test_a_go_recorded_for_another_run_does_not_count(workspace):
    gate(workspace, "GO", run_id="an-older-run")
    with pytest.raises(PublishRefused, match="not the current model"):
        publish_version(workspace, "v2")


def test_a_missing_verdict_is_refused(workspace):
    with pytest.raises(PublishRefused):
        publish_version(workspace, "v1")


def test_force_publishes_and_records_the_real_verdict(workspace):
    gate(workspace, "NO-GO")
    publish_version(workspace, "v3", force=True)
    record = json.loads((workspace.project_root / "model-store" / "v3" / PROVENANCE_FILE)
                        .read_text())
    assert record["gate_verdict"] == "NO-GO"
    assert record["gate_reasons"] == ["floor.recall"]
    assert record["forced"] is True


def test_the_listing_shows_each_versions_verdict(workspace):
    gate(workspace, "GO")
    publish_version(workspace, "v1")
    gate(workspace, "NO-GO")
    publish_version(workspace, "v3", force=True)
    rows = {r["version"]: r for r in list_versions(workspace)}
    assert rows["v1"]["gate_verdict"] == "GO" and not rows["v1"]["forced"]
    assert rows["v3"]["gate_verdict"] == "NO-GO" and rows["v3"]["forced"]


def test_a_store_version_must_look_like_one(workspace):
    gate(workspace, "GO")
    with pytest.raises(ValueError):
        publish_version(workspace, "latest")


def test_set_param_changes_only_the_value_and_keeps_the_comment():
    text = "train:\n  family: logreg  # logreg | random_forest\n  # c\n  C: 1.0\n" \
           "  class_weight: balanced  # none | balanced\nother:\n  C: 5\n"
    out = _set_param(_set_param(text, "train.C", "0.1"), "train.class_weight", "none")
    assert out == text.replace("  C: 1.0", "  C: 0.1").replace(
        "class_weight: balanced  #", "class_weight: none  #")
    with pytest.raises(ValueError):
        _set_param(text, "train.missing", "1")
