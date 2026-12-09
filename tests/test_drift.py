"""R8: the drift policy and the report's filtering, on synthetic data (no log, no dataset)."""

from __future__ import annotations

import pandas as pd
import pytest

from mlops_project.data import FEATURES, clean
from mlops_project.drift import as_model_input, compute, contract_admissible, load_policy
from mlops_project.prediction_log import PredictionLog, read_log

from .test_smoke import synthetic_telco


def test_the_policy_watches_every_model_feature_once():
    policy = load_policy()
    assert sorted(policy["numeric"] + policy["categorical"]) == sorted(FEATURES)
    assert len(policy["reference"]["dataset_md5"]) == 32


def test_the_reference_is_filtered_by_the_serving_contract():
    frame = as_model_input(clean(synthetic_telco(n=50)))
    frame.loc[3, "MonthlyCharges"] = 5695.0     # the contract allows 15-150
    frame.loc[7, "tenure"] = -1
    kept = contract_admissible(frame)
    assert len(kept) == 48
    assert kept["MonthlyCharges"].max() <= 150 and kept["tenure"].min() >= 0


def test_a_shifted_feature_drifts_and_an_unshifted_one_does_not():
    pytest.importorskip("evidently")
    reference = as_model_input(clean(synthetic_telco(n=800, seed=1)))
    current = as_model_input(clean(synthetic_telco(n=800, seed=2)))
    current["Contract"] = "Month-to-month"      # every new customer on month-to-month
    stats = compute(reference, current, load_policy())
    assert stats["Contract"] > 0.1
    assert stats["gender"] < 0.1


def test_the_prediction_log_keeps_only_what_it_is_given_and_stops_at_its_bound(tmp_path):
    log = PredictionLog(tmp_path / "p.jsonl", max_rows=2)
    for i in range(3):
        log.record({"tenure": i}, 0.5, 1, "v1", f"id-{i}")
    frame = read_log(tmp_path / "p.jsonl")
    assert list(frame["request_id"]) == ["id-0", "id-1"]
    assert isinstance(frame, pd.DataFrame)
