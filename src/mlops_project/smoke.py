"""The smoke test: is this the model we meant to release, and does it behave?

Run once per release, before the new version gets traffic. Every check takes a
client with `.get()` / `.post()`, so the same suite runs in-process (FastAPI's
TestClient over a store version) and against a deployed endpoint (httpx).

  identity   /health answers 200, serves the expected store version, gate verdict GO
  contract   a record the contract forbids (tenure -1) gets a 422 naming the check
  behaviour  a customer at each end of the data gets the expected answer, and the
             two churn probabilities are far apart (the model is not flat)

All checks run; the suite never stops at the first failure, so the report says
everything that is wrong. `make smoke*` exits non-zero on any failure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

# The two ends of the data (data/telco_churn.csv, v2). Every model the project has
# trained puts them at the extremes of the score: docs/hw4.md (R4) says why their
# answers must not change between good models.

# 9300-AGZNL (row 4802): churned. A senior on month-to-month, one month in, fiber
# with streaming but no security/backup/support add-ons, paying 94.00 by electronic
# check: every strong churn signal in the data at once.
CLEAR_CHURNER = {
    "gender": "Male", "SeniorCitizen": 1, "Partner": "No", "Dependents": "No", "tenure": 1,
    "PhoneService": "Yes", "MultipleLines": "Yes", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No",
    "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "Yes",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 94.0, "TotalCharges": 94.0,
}
# 4277-BWBML (row 2340): stayed. 72 months (the maximum), two-year contract, phone
# only at 19.95, automatic bank transfer, partner and dependents.
CLEAR_STAYER = {
    "gender": "Male", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "Yes", "tenure": 72,
    "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "No",
    "OnlineSecurity": "No internet service", "OnlineBackup": "No internet service",
    "DeviceProtection": "No internet service", "TechSupport": "No internet service",
    "StreamingTV": "No internet service", "StreamingMovies": "No internet service",
    "Contract": "Two year", "PaperlessBilling": "No",
    "PaymentMethod": "Bank transfer (automatic)", "MonthlyCharges": 19.95,
    "TotalCharges": 1322.85,
}
# A tenure the contract forbids (ge=0): the check `greater_than_or_equal_to(0)`.
FORBIDDEN = {**CLEAR_CHURNER, "tenure": -1}
FORBIDDEN_CHECK = "greater_than_or_equal_to(0)"

DEFAULT_MIN_SPREAD = 0.5


class Caller(Protocol):
    def get(self, url: str, **kwargs: Any) -> Any: ...
    def post(self, url: str, **kwargs: Any) -> Any: ...


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str


def check_identity(client: Caller, expect_version: str | None = None) -> list[Check]:
    response = client.get("/health")
    if response.status_code != 200:
        return [Check("identity.health", False, f"/health returned {response.status_code}"),
                Check("identity.gate", False, "not checked: /health did not answer 200")]
    body = response.json()
    checks = [Check("identity.health", body.get("status") == "ok",
                    f"status={body.get('status')} source={body.get('model_source')} "
                    f"revision={body.get('revision') or '-'}")]
    if expect_version is not None:
        checks.append(Check("identity.version", body.get("store_version") == expect_version,
                            f"expected {expect_version}, serving {body.get('store_version')} "
                            f"(run {body.get('run_id')})"))
    verdict = body.get("gate_verdict")
    checks.append(Check("identity.gate", verdict == "GO",
                        f"gate_verdict={verdict} (a release needs GO)"))
    return checks


def check_contract(client: Caller) -> list[Check]:
    response = client.post("/predict", json=FORBIDDEN)
    if response.status_code != 422:
        return [Check("contract.forbidden_rejected", False,
                      f"tenure -1 returned {response.status_code}, expected 422")]
    detail = response.json().get("detail")
    named = detail.get("failed_checks", []) if isinstance(detail, dict) else []
    return [Check("contract.forbidden_rejected", FORBIDDEN_CHECK in named,
                  f"422 naming {named or 'no check'}")]


def check_behaviour(client: Caller, min_spread: float = DEFAULT_MIN_SPREAD) -> list[Check]:
    answers: dict[str, dict[str, Any]] = {}
    for label, record in (("churner", CLEAR_CHURNER), ("stayer", CLEAR_STAYER)):
        response = client.post("/predict", json=record)
        if response.status_code != 200:
            return [Check(f"behaviour.{label}", False,
                          f"a legal record returned {response.status_code}")]
        answers[label] = response.json()
    churner, stayer = answers["churner"], answers["stayer"]
    spread = churner["probability"] - stayer["probability"]
    return [
        Check("behaviour.churner_predicted_churn", churner["prediction"] == 1,
              f"9300-AGZNL p={churner['probability']} -> {churner['prediction']}"),
        Check("behaviour.stayer_predicted_stay", stayer["prediction"] == 0,
              f"4277-BWBML p={stayer['probability']} -> {stayer['prediction']}"),
        Check("behaviour.not_flat", spread >= min_spread,
              f"probability spread {spread:.4f} (minimum {min_spread})"),
    ]


def run_smoke(client: Caller, expect_version: str | None = None,
              min_spread: float = DEFAULT_MIN_SPREAD) -> dict[str, Any]:
    checks = [*check_identity(client, expect_version), *check_contract(client),
              *check_behaviour(client, min_spread)]
    failed = [c.name for c in checks if not c.passed]
    return {"verdict": "FAIL" if failed else "PASS", "passed": len(checks) - len(failed),
            "failed": failed,
            "checks": [{"name": c.name, "passed": c.passed, "detail": c.detail} for c in checks]}


def format_smoke(report: dict[str, Any], target: str) -> str:
    lines = [f"  smoke test against {target}"]
    for c in report["checks"]:
        lines.append(f"    {'pass' if c['passed'] else 'FAIL':4}  {c['name']:34} {c['detail']}")
    lines.append(f"  {report['verdict']}: {report['passed']} passed, {len(report['failed'])} failed"
                 + (f" ({', '.join(report['failed'])})" if report["failed"] else ""))
    return "\n".join(lines)
