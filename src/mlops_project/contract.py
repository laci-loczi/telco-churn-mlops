"""The serving contract: the HW2 model-input contract, applied to one request.

`PREDICTION_SCHEMA` is derived from `schemas.ModelInputSchema`, not copied: the
same pandera rules decide which inputs the model may see in training and in
serving. The only difference is the label, which a caller does not have.

A request arrives as the raw data does (`SeniorCitizen` as 0/1), and
`record_to_frame` applies the same conversion as `data.clean` before the check.

This module is not a dependency of any DVC stage, so adding it re-ran nothing.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import pandera.pandas as pa

from .config import TARGET_COLUMN
from .data import FEATURES
from .schemas import ModelInputSchema

CONTRACT_NAME = "PredictionInput"
# Bumped whenever the rules a request is checked against change.
SCHEMA_VERSION = "1.0.0"

# ModelInputSchema without the label. strict=True carries over, so an extra or a
# missing column is still a failure.
PREDICTION_SCHEMA: pa.DataFrameSchema = ModelInputSchema.to_schema().remove_columns([TARGET_COLUMN])
PREDICTION_SCHEMA.name = CONTRACT_NAME


def contract_columns() -> list[str]:
    """The fields the contract checks, in its own order."""
    return list(PREDICTION_SCHEMA.columns)


def record_to_frame(record: dict[str, Any]) -> pd.DataFrame:
    """One request -> a one-row frame with the feature columns in the model's order.

    `SeniorCitizen` becomes a string category exactly as `data.clean` does it, so
    the value the model sees is the value the contract checked.
    """
    row = dict(record)
    if "SeniorCitizen" in row and row["SeniorCitizen"] is not None:
        row["SeniorCitizen"] = str(row["SeniorCitizen"])
    frame = pd.DataFrame([row])
    known = [c for c in FEATURES if c in frame.columns]
    extra = [c for c in frame.columns if c not in FEATURES]
    return frame[known + extra]


def _plain(value: Any) -> Any:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    return value.item() if hasattr(value, "item") else value


def check_frame(frame: pd.DataFrame) -> dict[str, Any]:
    """Validate lazily and report every failed check by name.

    `by_check` (check name -> failing rows) is what the 422 names and what the
    violation counter is labelled with: a check name comes from a fixed set, a
    value does not.
    """
    try:
        PREDICTION_SCHEMA.validate(frame, lazy=True)
    except pa.errors.SchemaErrors as err:
        cases = err.failure_cases
        failures = []
        by_check: dict[str, int] = {}
        for _, case in cases.iterrows():
            column = case["column"] if isinstance(case["column"], str) else "<frame>"
            check = str(case["check"])
            failures.append({"column": column, "check": check,
                             "value": _plain(case["failure_case"])})
            by_check[check] = by_check.get(check, 0) + 1
        return {"contract": CONTRACT_NAME, "passed": False, "failures": failures,
                "by_check": dict(sorted(by_check.items()))}
    return {"contract": CONTRACT_NAME, "passed": True, "failures": [], "by_check": {}}


def check_record(record: dict[str, Any]) -> dict[str, Any]:
    return check_frame(record_to_frame(record))
