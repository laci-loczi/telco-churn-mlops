"""Read and check release.yaml, the rollout plan (same keys as Lab 10's)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from .config import PROJECT_ROOT

PLACEHOLDER = "<fill in>"
VERSION_PATTERN = re.compile(r"^v\d+$")
REQUIRED_KEYS = ["model.candidate", "model.replaces", "strategy", "canary.percent",
                 "smoke.min_probability_spread", "load.expected_rps", "load.max_p95_ms",
                 "load.max_error_rate", "promote.when", "rollback.when"]


def release_path(root: Path = PROJECT_ROOT) -> Path:
    return root / "release.yaml"


def load_release(path: Path | None = None) -> dict[str, Any]:
    return yaml.safe_load((path or release_path()).read_text(encoding="utf-8")) or {}


def value(release: dict[str, Any], key: str) -> Any:
    current: Any = release
    for part in key.split("."):
        if not isinstance(current, dict) or part not in current:
            raise KeyError(f"release.yaml has no `{key}`")
        current = current[part]
    return current


def problems(release: dict[str, Any]) -> list[str]:
    """Everything that stops the plan from being used; empty means it is ready."""
    found = []
    for key in REQUIRED_KEYS:
        try:
            if value(release, key) in (None, PLACEHOLDER):
                found.append(f"`{key}` is not filled in")
        except KeyError as missing:
            found.append(str(missing.args[0]))
    if found:
        return found
    model = release["model"]
    for key in ("candidate", "replaces"):
        if not VERSION_PATTERN.match(str(model[key])):
            found.append(f"`model.{key}` is {model[key]!r}; use a store version such as v2")
    if model["candidate"] == model["replaces"]:
        found.append("`model.candidate` and `model.replaces` are the same version")
    percent = release["canary"]["percent"]
    if isinstance(percent, bool) or not isinstance(percent, int) or not 1 <= percent <= 50:
        found.append(f"`canary.percent` is {percent!r}; use a whole number from 1 to 50")
    for key, low, high in (("smoke.min_probability_spread", 0, 1), ("load.expected_rps", 0, 1e4),
                           ("load.max_p95_ms", 0, 6e4), ("load.max_error_rate", 0, 1)):
        number = value(release, key)
        if isinstance(number, bool) or not isinstance(number, (int, float)) \
                or not low < number <= high:
            found.append(f"`{key}` is {number!r}; it must be a number in ({low}, {high}]")
    for section in ("promote", "rollback"):
        conditions = release[section]["when"]
        if not isinstance(conditions, list) or not conditions or not all(
                isinstance(c, str) and c.strip() for c in conditions):
            found.append(f"`{section}.when` must list at least one condition")
    return found
