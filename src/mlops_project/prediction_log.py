"""The prediction log: one JSON line per scored request, so drift can be measured.

Off unless PREDICTION_LOG_PATH is set. Only requests that passed the contract are
scored, so only they are logged: a 422 never appears here (the access log has it).
The file holds customer attributes, so it is git-ignored and bounded in size.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd

PATH_ENV = "PREDICTION_LOG_PATH"
MAX_ROWS_ENV = "PREDICTION_LOG_MAX_ROWS"
DEFAULT_MAX_ROWS = 50_000


class PredictionLog:
    def __init__(self, path: str | Path | None = None, max_rows: int = DEFAULT_MAX_ROWS):
        self.path = Path(path) if path else None
        self.max_rows = int(max_rows)
        self.rows_written = 0
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists():
                with self.path.open(encoding="utf-8") as handle:
                    self.rows_written = sum(1 for line in handle if line.strip())

    @property
    def enabled(self) -> bool:
        return self.path is not None

    @classmethod
    def from_env(cls) -> PredictionLog:
        raw = os.getenv(MAX_ROWS_ENV)
        max_rows = int(raw) if raw else DEFAULT_MAX_ROWS
        if max_rows <= 0:
            raise ValueError(f"{MAX_ROWS_ENV} must be positive, got {max_rows}")
        return cls(os.getenv(PATH_ENV) or None, max_rows)

    def record(self, features: dict[str, Any], probability: float, prediction: int,
               store_version: str | None, request_id: str | None) -> bool:
        """Append one scored request; past max_rows, write nothing (the window goes stale)."""
        if self.path is None or self.rows_written >= self.max_rows:
            return False
        row = {"event": "prediction", "logged_at": time.time(), "request_id": request_id,
               "store_version": store_version, "prediction": int(prediction),
               "probability": float(probability), **features}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        self.rows_written += 1
        return True


def read_log(path: Path) -> pd.DataFrame:
    """The log as a frame, one row per scored request, oldest first."""
    if not path.exists():
        raise FileNotFoundError(f"no prediction log at {path}: set {PATH_ENV} and send traffic")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if not rows:
        raise ValueError(f"the prediction log at {path} has no rows")
    return pd.DataFrame(rows).sort_values("logged_at", kind="stable").reset_index(drop=True)
