"""Send real records to a running service: rows of a CSV in the raw data's format.

Used for Part B: to give Prometheus something to count, and to fill the
prediction log with varied records for the drift report (the same record sent
many times has no distribution, so it can never drift).
"""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

import httpx
import pandas as pd

from .config import ID_COLUMN, TARGET_COLUMN
from .data import FEATURES


def records_from_csv(path: Path, limit: int | None = None) -> list[dict]:
    """Rows of a split or of the raw file, as request bodies (no id, no label)."""
    frame = pd.read_csv(path, keep_default_na=False)
    frame = frame.drop(columns=[c for c in (ID_COLUMN, TARGET_COLUMN) if c in frame.columns])
    if "TotalCharges" in frame.columns:  # the raw file has blanks for tenure 0
        frame["TotalCharges"] = pd.to_numeric(
            frame["TotalCharges"].astype(str).str.strip().replace("", "0"))
    records = frame[FEATURES].to_dict(orient="records")
    return records[:limit] if limit else records


def send(url: str, records: list[dict], rate: float = 50.0, violations_every: int = 0,
         unknown_every: int = 0) -> Counter:
    """POST each record to /predict at about `rate` per second; count the statuses.

    `violations_every=k` replaces every k-th record with one the contract rejects
    (tenure -1); `unknown_every=k` adds a GET to a path that does not exist.
    """
    statuses: Counter = Counter()
    pause = 1.0 / rate if rate > 0 else 0.0
    with httpx.Client(base_url=url, timeout=10.0) as client:
        for i, record in enumerate(records, start=1):
            body = {**record, "tenure": -1} if violations_every and i % violations_every == 0 \
                else record
            try:
                statuses[client.post("/predict", json=body).status_code] += 1
                if unknown_every and i % unknown_every == 0:
                    statuses[client.get(f"/customers/{i}").status_code] += 1
            except httpx.HTTPError:
                statuses["unreachable"] += 1
            if pause:
                time.sleep(pause)
    return statuses
