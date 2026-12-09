"""The drift report: Evidently compares a reference window with a current window.

    reference  data/processed/train.csv: the rows the model was trained on, from the
               dataset version pinned in drift.yaml (checked against the DVC files)
    current    the newest rows of the prediction log: what the service actually scored

Both windows go through the same filter, the serving contract, so the reference
holds only records the API would have scored. The verdict per feature is
`statistic > threshold`; the report is reports/drift.json (+ Evidently's HTML).

Evidently is imported inside `compute`, so this module imports without it; it is in
the `drift` dependency group, which the serving image does not install.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import pandera.pandas as pa
import yaml

from .config import PROJECT_ROOT
from .contract import PREDICTION_SCHEMA
from .data import FEATURES


def load_policy(path: Path | None = None) -> dict[str, Any]:
    policy = yaml.safe_load((path or PROJECT_ROOT / "drift.yaml").read_text(encoding="utf-8"))
    watched = policy["numeric"] + policy["categorical"]
    if sorted(watched) != sorted(FEATURES):
        raise ValueError(f"drift.yaml must watch exactly the model's features; "
                         f"missing {sorted(set(FEATURES) - set(watched))}, "
                         f"unknown {sorted(set(watched) - set(FEATURES))}")
    return policy


def check_pin(policy: dict[str, Any], root: Path = PROJECT_ROOT) -> str:
    """The reference must come from the pinned dataset version; return that md5."""
    from .versioning import pointer_md5

    pinned = policy["reference"]["dataset_md5"]
    pointer = pointer_md5(root / "data" / "telco_churn.csv.dvc")
    lock = yaml.safe_load((root / "dvc.lock").read_text(encoding="utf-8"))
    used = next((d["md5"] for d in lock["stages"]["prepare"]["deps"]
                 if d["path"] == "data/telco_churn.csv"), None)
    if pointer != pinned or used != pinned:
        raise ValueError(f"drift.yaml pins dataset {pinned}, but data/telco_churn.csv.dvc says "
                         f"{pointer} and dvc.lock's prepare stage used {used}")
    return pinned


def as_model_input(frame: pd.DataFrame) -> pd.DataFrame:
    """The feature columns with the dtypes the contract expects (SeniorCitizen as '0'/'1')."""
    out = frame[FEATURES].copy()
    out["SeniorCitizen"] = out["SeniorCitizen"].astype(int).astype(str)
    out["tenure"] = out["tenure"].astype("int64")
    for column in ("MonthlyCharges", "TotalCharges"):
        out[column] = out[column].astype(float)
    return out.reset_index(drop=True)


def contract_admissible(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop the rows the serving contract rejects, exactly as the API would."""
    try:
        PREDICTION_SCHEMA.validate(frame, lazy=True)
        return frame
    except pa.errors.SchemaErrors as err:
        bad = set(err.failure_cases["index"].dropna().astype(int))
        return frame.drop(index=sorted(bad)).reset_index(drop=True)


def load_reference(policy: dict[str, Any], root: Path = PROJECT_ROOT) -> tuple[pd.DataFrame, int]:
    path = root / policy["reference"]["path"]
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist: run `dvc repro` (prepare) first")
    raw = pd.read_csv(path, dtype={"SeniorCitizen": str})
    return contract_admissible(as_model_input(raw)), len(raw)


def load_current(policy: dict[str, Any], root: Path = PROJECT_ROOT,
                 source: Path | None = None) -> tuple[pd.DataFrame, int, dict[str, Any]]:
    from .prediction_log import read_log

    log = read_log(source or root / policy["current"]["source"])
    window = log.tail(int(policy["current"]["window_rows"]))
    info = {"log_rows": len(log), "first_logged_at": float(window["logged_at"].iloc[0]),
            "last_logged_at": float(window["logged_at"].iloc[-1]),
            "store_versions": window["store_version"].fillna("none").value_counts().to_dict()}
    return contract_admissible(as_model_input(window)), len(window), info


def compute(reference: pd.DataFrame, current: pd.DataFrame, policy: dict[str, Any],
            html_path: Path | None = None) -> dict[str, float]:
    """One statistic per feature from Evidently's ValueDrift, with the policy's method."""
    from evidently import DataDefinition, Dataset, Report
    from evidently.metrics import ValueDrift

    definition = DataDefinition(numerical_columns=list(policy["numeric"]),
                                categorical_columns=list(policy["categorical"]))
    ref = Dataset.from_pandas(reference[FEATURES], data_definition=definition)
    cur = Dataset.from_pandas(current[FEATURES], data_definition=definition)
    metrics = [ValueDrift(column=c, method=policy["method"], threshold=policy["threshold"])
               for c in FEATURES]
    result = Report(metrics).run(cur, ref)  # current first, then reference
    if html_path is not None:
        html_path.parent.mkdir(parents=True, exist_ok=True)
        result.save_html(str(html_path))
    values: dict[str, float] = {}
    for entry in result.dict().get("metrics", []):
        column = (entry.get("config") or {}).get("column")
        if column in FEATURES and column not in values:
            values[column] = float(entry["value"])
    missing = [c for c in FEATURES if c not in values]
    if missing:
        raise RuntimeError(f"Evidently returned no statistic for {missing}")
    return values


def build_report(policy: dict[str, Any], root: Path = PROJECT_ROOT,
                 source: Path | None = None, html_path: Path | None = None) -> dict[str, Any]:
    md5 = check_pin(policy, root)
    reference, reference_raw = load_reference(policy, root)
    current, current_raw, info = load_current(policy, root, source)
    threshold = float(policy["threshold"])
    stats = compute(reference, current, policy, html_path)
    features = [{"feature": c, "kind": "numeric" if c in policy["numeric"] else "categorical",
                 "method": policy["method"], "statistic": round(stats[c], 4),
                 "threshold": threshold, "drifted": stats[c] > threshold} for c in FEATURES]
    drifted = [f["feature"] for f in features if f["drifted"]]
    if len(current) < int(policy["current"]["min_samples"]):
        verdict = "INSUFFICIENT"
    else:
        verdict = "DRIFT" if drifted else "NO_DRIFT"
    return {
        "computed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "verdict": verdict, "method": policy["method"], "threshold": threshold,
        "reference": {"path": policy["reference"]["path"], "dataset_md5": md5,
                      "rows_raw": reference_raw, "rows_after_contract": len(reference)},
        "current": {"source": policy["current"]["source"], "rows_in_window": current_raw,
                    "rows_after_contract": len(current),
                    "min_samples": int(policy["current"]["min_samples"]), **info},
        "drifted_features": drifted,
        "features": sorted(features, key=lambda f: -f["statistic"]),
    }


def format_report(report: dict[str, Any]) -> str:
    ref, cur = report["reference"], report["current"]
    lines = [
        f"  reference: {ref['path']} (dataset md5 {ref['dataset_md5']}): "
        f"{ref['rows_raw']} rows, {ref['rows_after_contract']} after the contract filter",
        f"  current  : {cur['source']}: newest {cur['rows_in_window']} of {cur['log_rows']} "
        f"logged rows, {cur['rows_after_contract']} after the contract filter "
        f"(store versions {cur['store_versions']})",
        f"  method {report['method']}, threshold {report['threshold']} "
        f"(drifted = statistic > threshold), min_samples {cur['min_samples']}",
        "",
        f"  {'feature':18} {'kind':12} {'psi':>8}  drifted",
    ]
    for f in report["features"]:
        lines.append(f"  {f['feature']:18} {f['kind']:12} {f['statistic']:>8.4f}  "
                     f"{'YES' if f['drifted'] else 'no'}")
    lines.append("")
    lines.append(f"  VERDICT: {report['verdict']}"
                 + (f" ({', '.join(report['drifted_features'])})"
                    if report["drifted_features"] else ""))
    return "\n".join(lines)


def write_report(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
